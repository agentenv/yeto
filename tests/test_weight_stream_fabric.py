"""Unit and end-to-end contract tests for ``yeto.rl.engine.weight_stream_fabric``.

Covers:
  * Unit tests (mock ``FabricClient`` / ``FabricStream``):
    - C5a ``tls_pki.PeerIdentity`` / URN / SPIFFE mapping into
      ``weight_stream.PeerIdentity``,
    - strict ``run_id`` and role rejection on outbound dials, service routes,
      and inbound listeners (plus non-loopback bind rejection),
    - exact error mapping: ``FabricNonDeliveryError`` -> recoverable
      ``FabricStreamNonDeliveryError`` (``fallback_reason="channel_down"``),
      ``FabricUnauthorizedError`` -> fatal ``AuthenticationError``,
      ``FabricTransportError`` / timeouts -> recoverable disconnect errors,
    - dual-tier ``channel_class`` selection (``control`` = 64 KiB vs.
      ``bulk`` = 128 KiB ``TCP_NOTSENT_LOWAT``),
    - ``FabricByteStream`` I/O and ``0600`` Unix Domain Socket listener mode.
  * Real end-to-end tests against compiled ``yeto-fabric gateway`` +
    ``yeto-fabric agent`` (zero external inbound ports on receiver):
    - multi-file weight release streamed via ``DirectStreamSender`` ->
      ``FabricWeightStreamTransport`` -> ``yeto-fabric gateway`` -> TLS 1.3
      mTLS + Yamux -> ``yeto-fabric agent`` -> ``FabricStreamListener`` ->
      ``DirectStreamReceiverServer``,
    - deterministic mid-stream disconnect after verified chunks followed by
      ``RESUME`` skipping already-verified chunks, atomic ``READY`` commit,
      and byte-for-byte SHA-256 verification,
    - control-plane stream isolation (separate ``control`` vs ``bulk`` byte
      counters on gateway metrics), real ``NonDelivery`` / ``Unauthorized``
      classification, and receiver rejection of spoofed ``HELLO`` sender roles.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import struct
import subprocess
import threading
import time
from typing import Any, Mapping

import pytest

from yeto.fabric_client import (
    FabricClient,
    FabricNonDeliveryError,
    FabricTransportError,
    FabricUnauthorizedError,
    NodePoolStatus,
    build_agent_cmd,
    build_gateway_cmd,
    resolve_fabric_binary,
)
from yeto.rl.engine import weight_stream_fabric as wsf
from yeto.rl.engine.policy_release import PolicyRelease, RECORD, SCHEMA
from yeto.rl.engine.weight_stream import (
    AuthenticationError,
    ByteStream,
    DirectStreamReceiverServer,
    DirectStreamSender,
    FRAME_HEADER_FMT,
    FRAME_HEADER_SIZE,
    FRAME_MAGIC,
    FrameType,
    PeerIdentity,
    ReleaseKey,
    SendFileSpec,
    SessionState,
    StreamAbortedError,
    WeightStreamError,
    compute_file_sha256,
    service_route,
)
from yeto.rl.engine.weight_stream_fabric import (
    BULK_TCP_NOTSENT_LOWAT,
    CHANNEL_CLASS_BULK,
    CHANNEL_CLASS_CONTROL,
    CONTROL_TCP_NOTSENT_LOWAT,
    FabricByteStream,
    FabricStreamNonDeliveryError,
    FabricStreamTimeoutError,
    FabricStreamTransportError,
    FabricStreamTuning,
    FabricWeightStreamTransport,
    map_tls_peer_identity,
    resolve_fabric_service,
    validate_peer_identity,
)
from yeto.tls_pki import PeerIdentity as TlsPeerIdentity, RunCa

REPO_ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ mock helpers


class _MockFabricStream:
    """In-memory duck-typed stand-in for ``FabricStream`` used in unit tests."""

    def __init__(
        self,
        *,
        node_id: str,
        service: str,
        channel_class: str,
        metadata: Mapping[str, str],
        rx_data: bytes = b"",
        read_error: BaseException | None = None,
        write_error: BaseException | None = None,
    ) -> None:
        self.node_id = node_id
        self.service = service
        self.channel_class = channel_class
        self.metadata = dict(metadata)
        self._rx = bytearray(rx_data)
        self.tx = bytearray()
        self.bytes_sent = 0
        self.bytes_received = 0
        self.closed = False
        self.write_shutdown = False
        self.timeout_s: float | None = None
        self.flushed = 0
        self._read_error = read_error
        self._write_error = write_error

    def settimeout(self, timeout_s: float | None) -> None:
        self.timeout_s = timeout_s

    def read_exact(self, n: int) -> bytes:
        if self._read_error is not None:
            raise self._read_error
        if len(self._rx) < n:
            raise FabricTransportError("unexpected EOF") from EOFError("short mock rx")
        out = bytes(self._rx[:n])
        del self._rx[:n]
        self.bytes_received += len(out)
        return out

    def write_all(self, data: bytes | bytearray | memoryview) -> int:
        if self._write_error is not None:
            raise self._write_error
        raw = bytes(data)
        self.tx.extend(raw)
        self.bytes_sent += len(raw)
        return len(raw)

    def flush(self) -> None:
        self.flushed += 1

    def shutdown_write(self) -> None:
        self.write_shutdown = True

    def close(self) -> None:
        self.closed = True


class _MockFabricClient:
    """In-memory stand-in for ``FabricClient`` recording calls and injecting errors."""

    def __init__(
        self,
        *,
        open_error: BaseException | None = None,
        nodes: list[NodePoolStatus] | None = None,
        rx_data: bytes = b"",
        stream_read_error: BaseException | None = None,
        stream_write_error: BaseException | None = None,
    ) -> None:
        self.open_error = open_error
        self.nodes = list(nodes or [])
        self.rx_data = rx_data
        self.stream_read_error = stream_read_error
        self.stream_write_error = stream_write_error
        self.calls: list[dict[str, Any]] = []
        self.opened_streams: list[_MockFabricStream] = []

    def open_stream(
        self,
        node_id: str,
        service: str,
        *,
        channel_class: str = "bulk",
        metadata: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> _MockFabricStream:
        self.calls.append(
            {
                "node_id": node_id,
                "service": service,
                "channel_class": channel_class,
                "metadata": dict(metadata or {}),
                "timeout_s": timeout_s,
            }
        )
        if self.open_error is not None:
            raise self.open_error
        stream = _MockFabricStream(
            node_id=node_id,
            service=service,
            channel_class=channel_class,
            metadata=metadata or {},
            rx_data=self.rx_data,
            read_error=self.stream_read_error,
            write_error=self.stream_write_error,
        )
        self.opened_streams.append(stream)
        return stream

    def list_nodes(self, *, timeout_s: float = 5.0) -> list[NodePoolStatus]:
        return list(self.nodes)

    def metrics(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        return {"role": "gateway", "nodes_online": len(self.nodes)}


# ------------------------------------------------------------------ unit tests


def test_peer_identity_mapping_from_tls_pki_urn_and_spiffe() -> None:
    tls_learner = TlsPeerIdentity(run_id="run-1", role="learner", member_id="3")
    mapped_learner = map_tls_peer_identity(tls_learner, cluster_id="b300-west")
    assert mapped_learner == PeerIdentity(
        cluster_id="b300-west",
        node_id="3",
        run_id="run-1",
        role="trainer",
        subject=tls_learner.uri,
    )

    mapped_urn = map_tls_peer_identity(
        "urn:yeto:run:run-1:role:fabric-node:id:mi355x-0",
        cluster_id="mi355x-pool",
    )
    assert mapped_urn.run_id == "run-1"
    assert mapped_urn.node_id == "mi355x-0"
    assert mapped_urn.role == "seed"
    assert mapped_urn.cluster_id == "mi355x-pool"

    mapped_sub = map_tls_peer_identity("urn:yeto:run:run-1:role:subscriber:id:7")
    assert mapped_sub.role == "sampler"

    spiffe_src = PeerIdentity(
        cluster_id="cluster-a", node_id="trainer-0", run_id="run-1", role="trainer"
    )
    mapped_spiffe = map_tls_peer_identity(spiffe_src.spiffe_uri())
    assert mapped_spiffe.cluster_id == "cluster-a"
    assert mapped_spiffe.node_id == "trainer-0"
    assert mapped_spiffe.run_id == "run-1"
    assert mapped_spiffe.role == "trainer"

    with pytest.raises(AuthenticationError, match="unsupported peer identity URI"):
        map_tls_peer_identity("https://example.invalid/peer")
    with pytest.raises(AuthenticationError, match="malformed yeto mTLS URI SAN"):
        map_tls_peer_identity("urn:yeto:run:bad:role:unknown:id:0")
    with pytest.raises(AuthenticationError, match="unsupported peer identity object"):
        map_tls_peer_identity(12345)  # type: ignore[arg-type]


def test_wrong_run_id_and_disallowed_role_rejected() -> None:
    mock_client = _MockFabricClient()
    trainer_ident = TlsPeerIdentity(run_id="run-a", role="learner", member_id="0")

    # Mismatched local identity run_id fails fast at construction.
    with pytest.raises(AuthenticationError, match="local identity run_id"):
        FabricWeightStreamTransport(
            run_id="run-b",
            local_identity=trainer_ident,
            client=mock_client,  # type: ignore[arg-type]
        )

    transport = FabricWeightStreamTransport(
        run_id="run-a",
        local_identity=trainer_ident,
        client=mock_client,  # type: ignore[arg-type]
        peer_identities={
            "bad-run-peer": TlsPeerIdentity(run_id="run-other", role="fabric-node", member_id="bad-run-peer"),
            "bad-role-peer": TlsPeerIdentity(run_id="run-a", role="controller", member_id="bad-role-peer"),
            "good-peer": TlsPeerIdentity(run_id="run-a", role="fabric-node", member_id="good-peer"),
        },
    )

    # Wrong run_id on open_stream.
    with pytest.raises(AuthenticationError, match="requested run_id"):
        transport.open_stream("good-peer", "weight-stream", run_id="run-other")
    assert mock_client.calls == []

    # Wrong run_id or wrong target node embedded in canonical service_route.
    with pytest.raises(AuthenticationError, match="service route run_id"):
        transport.open_stream("good-peer", service_route("run-other", "good-peer"), run_id="run-a")
    with pytest.raises(AuthenticationError, match="service route target node_id"):
        transport.open_stream("good-peer", service_route("run-a", "other-node"), run_id="run-a")

    # Wrong run_id or disallowed role in registered target peer identity.
    with pytest.raises(AuthenticationError, match="peer run_id"):
        transport.open_stream("bad-run-peer", "weight-stream", run_id="run-a")
    with pytest.raises(AuthenticationError, match="peer role"):
        transport.open_stream("bad-role-peer", "weight-stream", run_id="run-a")
    assert mock_client.calls == []

    # Unauthorized local sender role (controller / subscriber) cannot push weights.
    controller_transport = FabricWeightStreamTransport(
        run_id="run-a",
        local_identity=TlsPeerIdentity(run_id="run-a", role="controller", member_id="ctrl-0"),
        client=mock_client,  # type: ignore[arg-type]
    )
    with pytest.raises(AuthenticationError, match="peer role 'controller' is not authorized"):
        controller_transport.open_stream("good-peer", "weight-stream", run_id="run-a")

    # Non-loopback receiver bind host is strictly refused (0 inbound ports invariant).
    with pytest.raises(ValueError, match="refusing non-loopback receiver bind host"):
        FabricWeightStreamTransport(
            run_id="run-a",
            local_identity=PeerIdentity(cluster_id="pool", node_id="n0", run_id="run-a", role="seed"),
            listen_host="0.0.0.0",
        )

    # Inbound listener rejects peer whose resolved identity has wrong run_id or role.
    called = threading.Event()
    bad_inbound = FabricWeightStreamTransport(
        run_id="run-a",
        local_identity=PeerIdentity(cluster_id="pool", node_id="n0", run_id="run-a", role="seed"),
        inbound_peer_identity=PeerIdentity(
            cluster_id="pool", node_id="rogue", run_id="run-wrong", role="trainer"
        ),
    )
    listener = bad_inbound.listen("weight-stream", lambda _s: called.set())
    try:
        with socket.create_connection(("127.0.0.1", listener.port), timeout=2.0) as s:
            s.settimeout(2.0)
            assert s.recv(16) == b""
        deadline = time.monotonic() + 2.0
        while not listener.auth_errors and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not called.is_set()
        assert listener.auth_errors
        assert "run_id" in listener.auth_errors[0]
    finally:
        bad_inbound.close()

    # Validate direct helper error paths as well.
    with pytest.raises(AuthenticationError, match="peer node_id"):
        validate_peer_identity(
            PeerIdentity(cluster_id="c", node_id="n1", run_id="run-a", role="seed"),
            expected_run_id="run-a",
            allowed_roles=frozenset({"seed"}),
            expected_node_id="n2",
        )


def test_error_mapping_non_delivery_unauthorized_transport_and_timeout() -> None:
    trainer_ident = PeerIdentity(
        cluster_id="train", node_id="t0", run_id="run-err", role="trainer"
    )

    # 1. FabricNonDeliveryError -> recoverable FabricStreamNonDeliveryError (ConnectionError + WeightStreamError).
    nd_client = _MockFabricClient(open_error=FabricNonDeliveryError("node offline"))
    nd_transport = FabricWeightStreamTransport(
        run_id="run-err",
        local_identity=trainer_ident,
        client=nd_client,  # type: ignore[arg-type]
    )
    with pytest.raises(FabricStreamNonDeliveryError) as nd_exc:
        nd_transport.open_stream("node-0", "weight-stream", run_id="run-err")
    assert isinstance(nd_exc.value, ConnectionError)
    assert isinstance(nd_exc.value, WeightStreamError)
    assert nd_exc.value.recoverable is True
    assert nd_exc.value.non_delivery is True
    assert nd_exc.value.fallback_reason == "channel_down"
    assert nd_exc.value.peer_id == "node-0"

    # 2. FabricUnauthorizedError -> fatal AuthenticationError.
    unauth_client = _MockFabricClient(open_error=FabricUnauthorizedError("not allowlisted"))
    unauth_transport = FabricWeightStreamTransport(
        run_id="run-err",
        local_identity=trainer_ident,
        client=unauth_client,  # type: ignore[arg-type]
    )
    with pytest.raises(AuthenticationError, match="fabric authorization rejected"):
        unauth_transport.open_stream("node-0", "weight-stream", run_id="run-err")

    # 3. FabricTransportError on open_stream -> recoverable FabricStreamTransportError.
    tr_client = _MockFabricClient(open_error=FabricTransportError("reset by peer"))
    tr_transport = FabricWeightStreamTransport(
        run_id="run-err",
        local_identity=trainer_ident,
        client=tr_client,  # type: ignore[arg-type]
    )
    with pytest.raises(FabricStreamTransportError) as tr_exc:
        tr_transport.open_stream("node-0", "weight-stream", run_id="run-err")
    assert isinstance(tr_exc.value, ConnectionResetError)
    assert tr_exc.value.recoverable is True
    assert tr_exc.value.non_delivery is False
    assert tr_exc.value.fallback_reason == "channel_down"

    # 4. Stream read timeout & write reset mapping on FabricByteStream.
    timeout_err = FabricTransportError("read timed out")
    timeout_err.__cause__ = TimeoutError("timed out")
    io_client = _MockFabricClient(
        stream_read_error=timeout_err,
        stream_write_error=FabricTransportError("broken pipe"),
    )
    io_transport = FabricWeightStreamTransport(
        run_id="run-err",
        local_identity=trainer_ident,
        client=io_client,  # type: ignore[arg-type]
    )
    with io_transport.open_stream("node-0", "weight-stream", run_id="run-err") as stream:
        with pytest.raises(FabricStreamTimeoutError) as to_exc:
            stream.read_exact(4)
        assert isinstance(to_exc.value, TimeoutError)
        assert to_exc.value.fallback_reason == "timeout"

        with pytest.raises(FabricStreamTransportError):
            stream.write_all(b"abc")

    # 5. EOFError cause on read_exact propagates cleanly as EOFError.
    eof_client = _MockFabricClient(rx_data=b"ab")
    eof_transport = FabricWeightStreamTransport(
        run_id="run-err",
        local_identity=trainer_ident,
        client=eof_client,  # type: ignore[arg-type]
    )
    with eof_transport.open_stream("node-0", "weight-stream", run_id="run-err") as stream:
        with pytest.raises(EOFError):
            stream.read_exact(8)

    # 6. verify_node_online=True converts missing/draining pool into FabricStreamNonDeliveryError.
    draining_node = NodePoolStatus(
        node_id="node-0",
        control_conns=1,
        control_healthy_conns=1,
        bulk_conns=2,
        bulk_healthy_conns=0,
        draining_conns=2,
        active_streams=0,
        services=("weight-stream",),
        last_seen_unix_ms=0,
        bytes_tx=0,
        bytes_rx=0,
    )
    online_client = _MockFabricClient(nodes=[draining_node])
    online_transport = FabricWeightStreamTransport(
        run_id="run-err",
        local_identity=trainer_ident,
        client=online_client,  # type: ignore[arg-type]
        verify_node_online=True,
    )
    with pytest.raises(FabricStreamNonDeliveryError, match="no healthy bulk reverse connections"):
        online_transport.open_stream("node-0", "weight-stream", run_id="run-err")
    # Control channel on the same node is still healthy and opens cleanly.
    with online_transport.open_control_stream("node-0", "weight-stream-control", run_id="run-err") as s:
        assert s.channel_class == CHANNEL_CLASS_CONTROL


def test_dual_channel_class_selection_and_notsent_lowat(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = _MockFabricClient(rx_data=b"ok")
    tuning = FabricStreamTuning(
        service_channel_classes={"custom-meta-svc": "control"},
    )
    transport = FabricWeightStreamTransport(
        run_id="run-cls",
        local_identity=PeerIdentity(cluster_id="c", node_id="t0", run_id="run-cls", role="trainer"),
        client=mock_client,  # type: ignore[arg-type]
        tuning=tuning,
    )

    # 1. Canonical weight-stream route -> bulk (128 KiB).
    bulk_route = service_route("run-cls", "node-1")
    with transport.open_stream("node-1", bulk_route, run_id="run-cls") as s_bulk:
        assert s_bulk.channel_class == CHANNEL_CLASS_BULK
        assert s_bulk.notsent_lowat == BULK_TCP_NOTSENT_LOWAT == 128 * 1024
    assert mock_client.calls[-1]["service"] == "yeto.weight-stream.v1"
    assert mock_client.calls[-1]["channel_class"] == "bulk"
    assert mock_client.calls[-1]["metadata"]["tcp_notsent_lowat"] == str(128 * 1024)
    assert mock_client.calls[-1]["metadata"]["weight_stream_service"] == bulk_route

    # 2. Control/metadata service name -> control (64 KiB).
    with transport.open_stream("node-1", "yeto.weight-stream.v1.control/run-cls/node-1", run_id="run-cls") as s_ctrl:
        assert s_ctrl.channel_class == CHANNEL_CLASS_CONTROL
        assert s_ctrl.notsent_lowat == CONTROL_TCP_NOTSENT_LOWAT == 64 * 1024
    assert mock_client.calls[-1]["service"] == "yeto.weight-stream.v1.control"
    assert mock_client.calls[-1]["channel_class"] == "control"
    assert mock_client.calls[-1]["metadata"]["tcp_notsent_lowat"] == str(64 * 1024)

    # 3. Explicitly mapped service -> control (64 KiB).
    with transport.open_stream("node-1", "custom-meta-svc", run_id="run-cls") as s_custom:
        assert s_custom.channel_class == CHANNEL_CLASS_CONTROL
        assert s_custom.notsent_lowat == 64 * 1024

    # 4. Explicit override helper open_control_stream / open_bulk_stream.
    with transport.open_control_stream("node-1", "weight-stream", run_id="run-cls") as s_ov:
        assert s_ov.channel_class == CHANNEL_CLASS_CONTROL
        assert s_ov.notsent_lowat == 64 * 1024

    # 5. Verify _tune_tcp_socket passes exact lowat to set_tcp_notsent_lowat on TCP sockets.
    recorded_lowat: list[int] = []

    def _fake_set_lowat(sock: socket.socket, lowat_bytes: int | None = None) -> bool:
        assert lowat_bytes is not None
        recorded_lowat.append(lowat_bytes)
        return True

    monkeypatch.setattr(wsf, "set_tcp_notsent_lowat", _fake_set_lowat)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tcp_sock:
        assert wsf._tune_tcp_socket(tcp_sock, lowat_bytes=CONTROL_TCP_NOTSENT_LOWAT) is True
        assert wsf._tune_tcp_socket(tcp_sock, lowat_bytes=BULK_TCP_NOTSENT_LOWAT) is True
    assert recorded_lowat == [64 * 1024, 128 * 1024]

    # Service route helper rejects invalid characters after normalization.
    with pytest.raises(ValueError, match="invalid characters"):
        resolve_fabric_service("bad service!", expected_run_id="run-cls")


def test_mock_fabric_byte_stream_roundtrip_and_unix_listener() -> None:
    mock_client = _MockFabricClient(rx_data=b"hello-world")
    transport = FabricWeightStreamTransport(
        run_id="run-io",
        local_identity=PeerIdentity(cluster_id="c", node_id="t0", run_id="run-io", role="trainer"),
        client=mock_client,  # type: ignore[arg-type]
    )
    with transport.open_stream("n0", "weight-stream", run_id="run-io", timeout_s=12.5) as bs:
        assert isinstance(bs, FabricByteStream)
        bs.set_timeout(7.5)
        bs.write_all(b"ping")
        bs.flush()
        buf = bytearray(5)
        assert bs.readinto_exact(buf) == 5
        assert bytes(buf) == b"hello"
        assert bs.read_exact(6) == b"-world"
        assert bs.bytes_sent == 4
        assert bs.bytes_received == 11
        bs.close_write()
    raw = mock_client.opened_streams[0]
    assert raw.tx == b"ping"
    assert raw.flushed == 1
    assert raw.write_shutdown is True
    assert raw.closed is True
    assert raw.timeout_s == 7.5

    # Local 0600 Unix Domain Socket listener roundtrip.
    unix_sock = Path(f"/tmp/yf-ws-u-{os.getpid()}-{secrets.token_hex(4)}.sock")
    rx_transport = FabricWeightStreamTransport(
        run_id="run-io",
        local_identity=PeerIdentity(cluster_id="c", node_id="n0", run_id="run-io", role="seed"),
    )

    def _echo_handler(stream: ByteStream) -> None:
        data = stream.read_exact(4)
        stream.write_all(data[::-1])
        stream.close_write()

    listener = rx_transport.listen("weight-stream", _echo_handler, listen_unix_path=unix_sock)
    try:
        assert listener.address == f"unix://{unix_sock}"
        assert stat.S_IMODE(os.stat(unix_sock).st_mode) == 0o600
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
            cli.settimeout(3.0)
            cli.connect(str(unix_sock))
            cli.sendall(b"YWS1")
            assert cli.recv(4) == b"1SWY"
    finally:
        rx_transport.close()
    assert not unix_sock.exists()


# ------------------------------------------------------------------ real yeto-fabric e2e helpers


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_until(predicate, *, timeout_s: float = 10.0, interval_s: float = 0.05) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except Exception as exc:  # pragma: no cover - retry loop
            last_err = exc
        time.sleep(interval_s)
    raise AssertionError(f"condition not met within {timeout_s}s (last_err={last_err!r})")


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


@pytest.fixture(scope="module")
def fabric_binary() -> Path:
    res = resolve_fabric_binary(repo_root=REPO_ROOT, allow_local_build=True, build_jobs=2)
    assert res.path is not None and res.path.is_file(), f"failed to resolve yeto-fabric: {res}"
    return res.path


class _DisconnectingStreamWrapper(ByteStream):
    """Test wrapper that severs a real ``FabricByteStream`` before the Nth ``CHUNK_DATA``."""

    def __init__(self, inner: ByteStream, *, disconnect_after_chunks: int) -> None:
        self._inner = inner
        self._limit = disconnect_after_chunks
        self._chunks_seen = 0

    def read_exact(self, n: int) -> bytes:
        return self._inner.read_exact(n)

    def readinto_exact(self, buf: bytearray | memoryview) -> int:
        return self._inner.readinto_exact(buf)

    def write_all(self, data: bytes | bytearray | memoryview) -> None:
        if len(data) >= FRAME_HEADER_SIZE and bytes(memoryview(data)[:4]) == FRAME_MAGIC:
            _magic, raw_type, _flags, _hlen, _plen = struct.unpack_from(FRAME_HEADER_FMT, data, 0)
            if raw_type == int(FrameType.CHUNK_DATA):
                if self._chunks_seen >= self._limit:
                    self._inner.close()
                    raise FabricStreamTransportError("simulated mid-stream fabric disconnect")
                self._chunks_seen += 1
        self._inner.write_all(data)

    def flush(self) -> None:
        self._inner.flush()

    def close_write(self) -> None:
        self._inner.close_write()

    def close(self) -> None:
        self._inner.close()

    def peer_identity(self) -> PeerIdentity:
        return self._inner.peer_identity()

    def set_timeout(self, timeout_s: float | None) -> None:
        self._inner.set_timeout(timeout_s)


class _OneShotDisconnectTransport(FabricWeightStreamTransport):
    """Real ``FabricWeightStreamTransport`` that drops the first outbound stream mid-transfer."""

    def __init__(self, *, disconnect_after_chunks: int, **kwargs: Any) -> None:
        kwargs.setdefault("max_parallel_streams", 1)
        super().__init__(**kwargs)
        self._disconnect_after_chunks = disconnect_after_chunks
        self.disconnects_injected = 0

    def open_stream(self, peer_id: str, service: str, *, run_id: str, timeout_s: float = 30.0, **kwargs: Any):  # type: ignore[override]
        stream = super().open_stream(peer_id, service, run_id=run_id, timeout_s=timeout_s, **kwargs)
        if self.disconnects_injected == 0:
            self.disconnects_injected += 1
            return _DisconnectingStreamWrapper(
                stream, disconnect_after_chunks=self._disconnect_after_chunks
            )
        return stream


# ------------------------------------------------------------------ real yeto-fabric e2e test


def test_e2e_real_fabric_multifile_weight_stream_with_resume_and_sha256(
    fabric_binary: Path, tmp_path: Path
) -> None:
    run_id = "c5b-fabric-e2e"
    receiver_node_id = "sampler-0"
    chunk_bytes = 64 * 1024

    # 1. Issue real per-run mTLS CA and leaf certificates via yeto.tls_pki.
    ca = RunCa.create(run_id)
    gw_files = ca.issue_leaf("fabric-gateway", "gw-0").write_files(tmp_path / "gw-tls")
    agent_files = ca.issue_leaf("fabric-node", receiver_node_id).write_files(tmp_path / "ag-tls")

    # 2. Build a multi-file release on the trainer staging directory.
    src_dir = tmp_path / "trainer-staged"
    src_dir.mkdir()
    files_payloads = {
        "model-00001.safetensors": bytes((i * 41 + 7) % 256 for i in range(512 * 1024)),
        "model-00002.safetensors": bytes((i * 73 + 19) % 256 for i in range(384 * 1024)),
        "model.safetensors.index.json": json.dumps(
            {
                "metadata": {"total_size": 896 * 1024},
                "weight_map": {
                    "layers.0.weight": "model-00001.safetensors",
                    "layers.1.weight": "model-00002.safetensors",
                },
            },
            sort_keys=True,
        ).encode("utf-8"),
    }
    send_specs: list[SendFileSpec] = []
    manifest_files: dict[str, int] = {}
    manifest_sha256: dict[str, str] = {}
    for rel_name, content in files_payloads.items():
        path = src_dir / rel_name
        path.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        send_specs.append(SendFileSpec(file_name=rel_name, local_path=path, wire_sha256=digest, target_sha256=digest))
        manifest_files[rel_name] = len(content)
        manifest_sha256[rel_name] = digest

    policy_hash = hashlib.sha256(
        json.dumps(manifest_sha256, sort_keys=True).encode("utf-8")
    ).hexdigest()
    release_key = ReleaseKey(seq=1, version=7, path="r1-v7", policy_hash=policy_hash)
    manifest_record = asdict(
        PolicyRelease(
            seq=release_key.seq,
            version=release_key.version,
            policy_hash=release_key.policy_hash,
            path=release_key.path,
            files=manifest_files,
            file_sha256=manifest_sha256,
            schema=SCHEMA,
        )
    )

    # 3. Start receiver-side FabricWeightStreamTransport (strictly 127.0.0.1, 0 external inbound ports)
    #    and DirectStreamReceiverServer + a control-channel ping listener.
    cache_dir = tmp_path / "sampler-cache"
    bulk_route = service_route(run_id, receiver_node_id)
    control_service = "yeto.weight-stream.v1.control"

    receiver_transport = FabricWeightStreamTransport(
        run_id=run_id,
        local_identity=TlsPeerIdentity(run_id=run_id, role="fabric-node", member_id=receiver_node_id),
        listen_host="127.0.0.1",
        listen_port=0,
        inbound_peer_role="trainer",
    )
    receiver_server = DirectStreamReceiverServer(
        receiver_transport,
        cache_dir=cache_dir,
        run_id=run_id,
        service=bulk_route,
    )
    bulk_listener = receiver_server.start()
    assert isinstance(bulk_listener, wsf.FabricStreamListener)
    assert bulk_listener.channel_class == CHANNEL_CLASS_BULK
    assert bulk_listener.notsent_lowat == BULK_TCP_NOTSENT_LOWAT

    def _control_ping_handler(stream: ByteStream) -> None:
        ping = stream.read_exact(4)
        stream.write_all(b"PONG:" + ping)
        stream.close_write()

    ctrl_listener = receiver_transport.listen(control_service, _control_ping_handler)
    assert ctrl_listener.channel_class == CHANNEL_CLASS_CONTROL
    assert ctrl_listener.notsent_lowat == CONTROL_TCP_NOTSENT_LOWAT

    # 4. Launch real yeto-fabric gateway + yeto-fabric agent (outbound-only from receiver node).
    gw_listen_port = _free_tcp_port()
    gw_admin_port = _free_tcp_port()
    unix_sock = Path(f"/tmp/yf-ws-e2e-{os.getpid()}-{secrets.token_hex(4)}.sock")

    gw_proc: subprocess.Popen | None = None
    ag_proc: subprocess.Popen | None = None
    try:
        gw_cmd = build_gateway_cmd(
            fabric_binary,
            listen=f"127.0.0.1:{gw_listen_port}",
            tls_ca=gw_files.ca_path,
            tls_cert=gw_files.cert_path,
            tls_key=gw_files.key_path,
            run_id=run_id,
            bridge_unix=unix_sock,
            admin_listen=f"127.0.0.1:{gw_admin_port}",
            drain_timeout_s=10,
        )
        gw_proc = subprocess.Popen(gw_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        ag_cmd = build_agent_cmd(
            fabric_binary,
            gateway=f"127.0.0.1:{gw_listen_port}",
            tls_ca=agent_files.ca_path,
            tls_cert=agent_files.cert_path,
            tls_key=agent_files.key_path,
            run_id=run_id,
            node_id=receiver_node_id,
            services=[
                bulk_listener.agent_service_spec(),
                ctrl_listener.agent_service_spec(),
            ],
            control_conns=1,
            bulk_conns=2,
            drain_timeout_s=10,
        )
        ag_proc = subprocess.Popen(ag_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        fabric_client = FabricClient(
            bridge_unix_path=unix_sock,
            admin_url=f"http://127.0.0.1:{gw_admin_port}",
        )

        def _fabric_ready() -> bool:
            if not unix_sock.exists():
                return False
            nodes = fabric_client.list_nodes()
            return any(
                n.node_id == receiver_node_id
                and n.control_healthy_conns >= 1
                and n.bulk_healthy_conns >= 2
                for n in nodes
            )

        _wait_until(_fabric_ready, timeout_s=10.0)

        # 5. Phase 1: Stream multi-file release and inject a deterministic mid-stream disconnect
        #    after 8 ACKed chunks (512 KiB of ~897 KiB, >55% transferred).
        sender_transport = _OneShotDisconnectTransport(
            disconnect_after_chunks=8,
            run_id=run_id,
            local_identity=TlsPeerIdentity(run_id=run_id, role="learner", member_id="0"),
            client=fabric_client,
            peer_identities={
                receiver_node_id: TlsPeerIdentity(
                    run_id=run_id, role="fabric-node", member_id=receiver_node_id
                )
            },
        )
        sender = DirectStreamSender(
            sender_transport,
            sender_node_id="0",
            sender_role="trainer",
            chunk_bytes=chunk_bytes,
            ack_window=2,
        )

        with pytest.raises(FabricStreamTransportError, match="simulated mid-stream fabric disconnect"):
            sender.push_release(
                peer_id=receiver_node_id,
                service=bulk_route,
                run_id=run_id,
                release_key=release_key,
                files=send_specs,
                manifest_record=manifest_record,
                timeout_s=15.0,
            )

        # Wait until receiver session records the paused partial state + persisted bitmap.
        def _paused_with_bitmap() -> bool:
            sess = receiver_server.get_session(release_key)
            return (
                sess is not None
                and sess.state == SessionState.PAUSED
                and sess.bitmap_path.is_file()
                and sess.stats.chunks_received == 8
            )

        _wait_until(_paused_with_bitmap, timeout_s=5.0)
        assert not (cache_dir / release_key.path).exists()

        # 6. Phase 2: Reconnect over real yeto-fabric -> RESUME skips all 8 verified chunks,
        #    streams only remaining chunks + RELEASE_MANIFEST, commits atomically to READY.
        stats = sender.push_release(
            peer_id=receiver_node_id,
            service=bulk_route,
            run_id=run_id,
            release_key=release_key,
            files=send_specs,
            manifest_record=manifest_record,
            timeout_s=15.0,
        )
        assert stats.chunks_total == 15  # 8 + 6 + 1 chunks
        assert stats.chunks_skipped_resume == 8
        assert stats.chunks_sent == 7

        session = receiver_server.get_session(release_key)
        assert session is not None
        assert session.state == SessionState.READY
        assert session.stats.resumes >= 1
        assert session.ready_dir == cache_dir / release_key.path
        assert not session.partial_dir.exists()
        assert (session.ready_dir / RECORD).is_file()

        # Byte-for-byte SHA-256 verification of every streamed weight and metadata file.
        for rel_name, expected_bytes in files_payloads.items():
            dest_file = session.ready_dir / rel_name
            assert dest_file.is_file()
            assert dest_file.read_bytes() == expected_bytes
            assert compute_file_sha256(dest_file) == manifest_sha256[rel_name]

        # 7. Phase 3: Dual-tier control channel traffic + gateway metrics + real error paths.
        with sender_transport.open_control_stream(
            receiver_node_id, control_service, run_id=run_id, timeout_s=5.0
        ) as ctrl_stream:
            assert ctrl_stream.channel_class == CHANNEL_CLASS_CONTROL
            ctrl_stream.write_all(b"PING")
            ctrl_stream.close_write()
            assert ctrl_stream.read_exact(9) == b"PONG:PING"

        # Wait briefly for gateway stream accounting drop to flush counters.
        _wait_until(
            lambda: sender_transport.fabric_metrics().get("control_bytes_tx", 0) >= 4
            and sender_transport.fabric_metrics().get("bulk_bytes_tx", 0) >= sum(manifest_files.values()),
            timeout_s=5.0,
        )
        metrics = sender_transport.fabric_metrics()
        assert metrics["nodes_online"] == 1
        assert metrics["bulk_bytes_tx"] >= sum(manifest_files.values())
        assert metrics["control_bytes_tx"] >= 4
        assert sender_transport.node_status(receiver_node_id) is not None

        # Pre-dispatch NonDelivery on offline node -> recoverable FabricStreamNonDeliveryError.
        with pytest.raises(FabricStreamNonDeliveryError) as nd_exc:
            sender_transport.open_stream("missing-node", "yeto.weight-stream.v1", run_id=run_id)
        assert nd_exc.value.recoverable is True
        assert nd_exc.value.fallback_reason == "channel_down"

        # Non-allowlisted service on real agent -> fatal AuthenticationError.
        with pytest.raises(AuthenticationError, match="fabric authorization rejected"):
            sender_transport.open_stream(receiver_node_id, "forbidden-service", run_id=run_id)

        # Spoofed sender_role inside HELLO frame over real fabric -> receiver aborts with auth_rejected.
        bad_role_sender = DirectStreamSender(
            sender_transport,
            sender_node_id="0",
            sender_role="relay",  # does not match receiver listener's attested inbound_peer_role="trainer"
            chunk_bytes=chunk_bytes,
        )
        rk_bad = ReleaseKey(seq=2, version=8, path="r2-v8", policy_hash=policy_hash)
        with pytest.raises(StreamAbortedError) as abort_exc:
            bad_role_sender.push_release(
                peer_id=receiver_node_id,
                service=bulk_route,
                run_id=run_id,
                release_key=rk_bad,
                files=send_specs[:1],
                manifest_record=None,
                timeout_s=10.0,
            )
        assert abort_exc.value.reason == "auth_rejected"
        assert receiver_server.security_rejections
        assert not (cache_dir / rk_bad.path).exists()
    finally:
        _stop_proc(ag_proc)
        _stop_proc(gw_proc)
        receiver_server.close()
        receiver_transport.close()
        try:
            unix_sock.unlink(missing_ok=True)
        except OSError:
            pass


def test_bulk_stream_pool_bounds_warm_reuse_control_isolation_and_identity() -> None:
    """Unit test for bounded bulk stream pool (default 4, max 16), warm reuse,
    control isolation (64 KiB vs 128 KiB), and strict run_id/role enforcement."""
    mock_client = _MockFabricClient(rx_data=b"")
    trainer_ident = TlsPeerIdentity(run_id="run-pool", role="learner", member_id="0")

    # Default max_parallel_streams is 4; invalid values rejected.
    default_t = FabricWeightStreamTransport(
        run_id="run-pool",
        local_identity=trainer_ident,
        client=mock_client,  # type: ignore[arg-type]
    )
    assert default_t.max_parallel_streams == wsf.DEFAULT_MAX_PARALLEL_STREAMS == 4
    assert default_t.tuning.max_parallel_streams == 4
    default_t.close()

    for bad_streams in (0, -1, 17, True):
        with pytest.raises(ValueError, match="max_parallel_streams"):
            FabricWeightStreamTransport(
                run_id="run-pool",
                local_identity=trainer_ident,
                client=mock_client,  # type: ignore[arg-type]
                max_parallel_streams=bad_streams,  # type: ignore[arg-type]
            )

    transport = FabricWeightStreamTransport(
        run_id="run-pool",
        local_identity=trainer_ident,
        client=mock_client,  # type: ignore[arg-type]
        max_parallel_streams=3,
        peer_identities={
            "seed-0": TlsPeerIdentity(run_id="run-pool", role="fabric-node", member_id="seed-0"),
            "bad-run": TlsPeerIdentity(run_id="run-other", role="fabric-node", member_id="bad-run"),
        },
    )
    try:
        route = service_route("run-pool", "seed-0")
        # Pre-warm 3 bulk streams -> opens 3 bulk streams (128 KiB lowat).
        assert transport.warm_bulk_streams("seed-0", route, run_id="run-pool") == 3
        st0 = transport.bulk_pool_stats()
        assert st0.streams_opened == 3
        assert st0.idle_streams == 3
        assert st0.active_streams == 0
        assert all(c["channel_class"] == "bulk" for c in mock_client.calls)
        assert all(c["metadata"]["tcp_notsent_lowat"] == str(BULK_TCP_NOTSENT_LOWAT) for c in mock_client.calls)

        # Acquire all 3 warm streams -> zero new dials!
        held = [
            transport.acquire_bulk_stream("seed-0", route, run_id="run-pool", timeout_s=1.0)
            for _ in range(3)
        ]
        assert len(mock_client.calls) == 3
        assert all(s.reused_from_pool for s in held)
        assert all(s.channel_class == CHANNEL_CLASS_BULK for s in held)
        assert all(s.notsent_lowat == BULK_TCP_NOTSENT_LOWAT for s in held)
        st1 = transport.bulk_pool_stats()
        assert st1.active_streams == 3
        assert st1.peak_active_streams == 3
        assert st1.streams_reused == 3

        # 4th concurrent acquire hits bound and raises FabricStreamTimeoutError.
        with pytest.raises(FabricStreamTimeoutError, match="bulk stream pool exhausted"):
            transport.acquire_bulk_stream("seed-0", route, run_id="run-pool", timeout_s=0.05)

        # Control channel stays strictly isolated from exhausted bulk pool (64 KiB lowat).
        with transport.open_control_stream("seed-0", route, run_id="run-pool") as ctrl:
            assert ctrl.channel_class == CHANNEL_CLASS_CONTROL
            assert ctrl.notsent_lowat == CONTROL_TCP_NOTSENT_LOWAT
        assert mock_client.calls[-1]["channel_class"] == "control"
        assert mock_client.calls[-1]["metadata"]["tcp_notsent_lowat"] == str(CONTROL_TCP_NOTSENT_LOWAT)

        # Release streams back to warm pool; verify wrong run_id is STILL rejected before pool hit!
        for s in held:
            transport.release_bulk_stream(s, reusable=True)
        assert transport.bulk_pool_stats().idle_streams == 3

        with pytest.raises(AuthenticationError, match="requested run_id"):
            transport.acquire_bulk_stream("seed-0", route, run_id="run-wrong")
        with pytest.raises(AuthenticationError, match="peer run_id"):
            transport.acquire_bulk_stream("bad-run", service_route("run-pool", "bad-run"), run_id="run-pool")

        # Unusable stream is closed & discarded rather than returned to warm pool.
        with pytest.raises(RuntimeError):
            with transport.bulk_stream_lease("seed-0", route, run_id="run-pool") as leased:
                assert leased.reused_from_pool is True
                raise RuntimeError("boom")
        st_after = transport.bulk_pool_stats()
        assert st_after.streams_discarded == 1
        assert st_after.idle_streams == 2
    finally:
        transport.close()
    assert transport.bulk_pool_stats().idle_streams == 0


def test_e2e_real_fabric_multistream_parallel_striping_warm_reuse_and_control_isolation(
    fabric_binary: Path, tmp_path: Path
) -> None:
    """Real yeto-fabric E2E: stripe 2 releases across 4 concurrent bulk streams
    with warm connection reuse while isolating RELEASE_MANIFEST on control (64 KiB)."""
    run_id = "c2-multistream-e2e"
    receiver_node_id = "seed-0"
    chunk_bytes = 32 * 1024

    ca = RunCa.create(run_id)
    gw_files = ca.issue_leaf("fabric-gateway", "gw-0").write_files(tmp_path / "gw-tls")
    agent_files = ca.issue_leaf("fabric-node", receiver_node_id).write_files(tmp_path / "ag-tls")

    def _build_release(seq: int, version: int, seed_byte: int):
        src = tmp_path / f"staged-r{seq}"
        src.mkdir()
        payloads = {
            "model-00001.safetensors": bytes((i * 29 + seed_byte) % 256 for i in range(chunk_bytes * 8)),
            "model-00002.safetensors": bytes((i * 53 + seed_byte) % 256 for i in range(chunk_bytes * 8)),
        }
        specs: list[SendFileSpec] = []
        files_map: dict[str, int] = {}
        sha_map: dict[str, str] = {}
        for rel_name, content in payloads.items():
            p = src / rel_name
            p.write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            specs.append(SendFileSpec(file_name=rel_name, local_path=p, wire_sha256=digest, target_sha256=digest))
            files_map[rel_name] = len(content)
            sha_map[rel_name] = digest
        ph = hashlib.sha256(json.dumps(sha_map, sort_keys=True).encode("utf-8")).hexdigest()
        rk = ReleaseKey(seq=seq, version=version, path=f"r{seq}-v{version}", policy_hash=ph)
        rec = asdict(
            PolicyRelease(
                seq=rk.seq,
                version=rk.version,
                policy_hash=rk.policy_hash,
                path=rk.path,
                files=files_map,
                file_sha256=sha_map,
                schema=SCHEMA,
            )
        )
        return rk, specs, rec, payloads, sha_map

    rk1, specs1, rec1, payloads1, sha1 = _build_release(1, 10, 7)
    rk2, specs2, rec2, payloads2, sha2 = _build_release(2, 11, 31)

    cache_dir = tmp_path / "seed-cache"
    bulk_route = service_route(run_id, receiver_node_id)
    receiver_transport = FabricWeightStreamTransport(
        run_id=run_id,
        local_identity=TlsPeerIdentity(run_id=run_id, role="fabric-node", member_id=receiver_node_id),
        listen_host="127.0.0.1",
        listen_port=0,
        inbound_peer_role="trainer",
    )
    receiver_server = DirectStreamReceiverServer(
        receiver_transport,
        cache_dir=cache_dir,
        run_id=run_id,
        service=bulk_route,
    )
    bulk_listener = receiver_server.start()
    assert isinstance(bulk_listener, wsf.FabricStreamListener)

    gw_listen_port = _free_tcp_port()
    gw_admin_port = _free_tcp_port()
    unix_sock = Path(f"/tmp/yf-ms-e2e-{os.getpid()}-{secrets.token_hex(4)}.sock")
    gw_proc: subprocess.Popen | None = None
    ag_proc: subprocess.Popen | None = None
    sender_transport: FabricWeightStreamTransport | None = None
    try:
        gw_proc = subprocess.Popen(
            build_gateway_cmd(
                fabric_binary,
                listen=f"127.0.0.1:{gw_listen_port}",
                tls_ca=gw_files.ca_path,
                tls_cert=gw_files.cert_path,
                tls_key=gw_files.key_path,
                run_id=run_id,
                bridge_unix=unix_sock,
                admin_listen=f"127.0.0.1:{gw_admin_port}",
                drain_timeout_s=10,
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        ag_proc = subprocess.Popen(
            build_agent_cmd(
                fabric_binary,
                gateway=f"127.0.0.1:{gw_listen_port}",
                tls_ca=agent_files.ca_path,
                tls_cert=agent_files.cert_path,
                tls_key=agent_files.key_path,
                run_id=run_id,
                node_id=receiver_node_id,
                services=[bulk_listener.agent_service_spec()],
                control_conns=1,
                bulk_conns=4,
                drain_timeout_s=10,
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        fabric_client = FabricClient(
            bridge_unix_path=unix_sock,
            admin_url=f"http://127.0.0.1:{gw_admin_port}",
        )
        _wait_until(
            lambda: unix_sock.exists()
            and any(
                n.node_id == receiver_node_id
                and n.control_healthy_conns >= 1
                and n.bulk_healthy_conns >= 4
                for n in fabric_client.list_nodes()
            ),
            timeout_s=10.0,
        )

        sender_transport = FabricWeightStreamTransport(
            run_id=run_id,
            local_identity=TlsPeerIdentity(run_id=run_id, role="learner", member_id="0"),
            client=fabric_client,
            max_parallel_streams=4,
            peer_identities={
                receiver_node_id: TlsPeerIdentity(
                    run_id=run_id, role="fabric-node", member_id=receiver_node_id
                )
            },
        )
        sender = DirectStreamSender(
            sender_transport,
            sender_node_id="0",
            sender_role="trainer",
            chunk_bytes=chunk_bytes,
            ack_window=2,
        )
        assert sender.max_parallel_streams == 4

        # Release 1: stripes 16 chunks across 4 concurrent bulk streams + control manifest commit.
        stats1 = sender.push_release(
            peer_id=receiver_node_id,
            service=bulk_route,
            run_id=run_id,
            release_key=rk1,
            files=specs1,
            manifest_record=rec1,
            timeout_s=15.0,
        )
        assert stats1.parallel_streams_used == 4
        assert stats1.chunks_sent == 16
        pool_st1 = sender_transport.bulk_pool_stats()
        assert pool_st1.streams_opened == 4
        assert pool_st1.idle_streams == 4
        assert pool_st1.peak_active_streams <= 4

        sess1 = receiver_server.get_session(rk1)
        assert sess1 is not None and sess1.state == SessionState.READY
        assert sess1.verify_metrics()["verify_bytes"] >= sum(len(v) for v in payloads1.values())
        for name, expected in payloads1.items():
            assert (cache_dir / rk1.path / name).read_bytes() == expected
            assert compute_file_sha256(cache_dir / rk1.path / name) == sha1[name]

        # Release 2: reuses the 4 warm bulk streams without opening new bulk connections!
        stats2 = sender.push_release(
            peer_id=receiver_node_id,
            service=bulk_route,
            run_id=run_id,
            release_key=rk2,
            files=specs2,
            manifest_record=rec2,
            timeout_s=15.0,
        )
        assert stats2.parallel_streams_used == 4
        assert stats2.streams_reused == 4
        assert stats2.chunks_sent == 16
        pool_st2 = sender_transport.bulk_pool_stats()
        assert pool_st2.streams_opened == 4  # zero new bulk dials!
        assert pool_st2.streams_reused >= 4

        sess2 = receiver_server.get_session(rk2)
        assert sess2 is not None and sess2.state == SessionState.READY
        for name, expected in payloads2.items():
            assert (cache_dir / rk2.path / name).read_bytes() == expected
            assert compute_file_sha256(cache_dir / rk2.path / name) == sha2[name]

        # Gateway metrics prove both isolated control (manifest commits) and bulk traffic flowed.
        _wait_until(
            lambda: sender_transport.fabric_metrics().get("control_bytes_tx", 0) > 0
            and sender_transport.fabric_metrics().get("bulk_bytes_tx", 0)
            >= sum(len(v) for v in payloads1.values()) + sum(len(v) for v in payloads2.values()),
            timeout_s=5.0,
        )
    finally:
        if sender_transport is not None:
            sender_transport.close()
        _stop_proc(ag_proc)
        _stop_proc(gw_proc)
        receiver_server.close()
        receiver_transport.close()
        try:
            unix_sock.unlink(missing_ok=True)
        except OSError:
            pass
