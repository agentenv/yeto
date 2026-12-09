"""Tests for ``YETO_RL_STORE_OSS_RELAY_MODE=ossutil|fabric`` and ``YETO_FABRIC_BACKEND``.

Verifies:
- Default ``ossutil`` mode preserves ``RelayOssObjectStore`` (``atomic_create=False``)
  and exact SSH/``ossutil`` invocation with zero regression.
- Opt-in ``fabric`` mode constructs ``FabricOssObjectStore`` (``atomic_create=True``)
  using atomic ``If-None-Match`` conditional writes without spawning ``ssh`` or
  ``ossutil`` subprocesses, providing strict mutual exclusion under concurrent
  ``create`` races.
- ``FabricOssTunnel`` forwards persistent connections over ``yeto-fabric`` streams.
- ``YETO_FABRIC_BACKEND=legacy`` forces all Phase 1-3 routes back to legacy
  implementations immediately with explicit mode logs.
"""

from __future__ import annotations

import io
import logging
import socket
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from yeto.cloud import oss_relay
from yeto.fabric_backend import (
    BACKEND_LEGACY,
    BACKEND_RUST,
    FABRIC_BACKEND_ENV,
    global_fabric_backend,
    is_forced_legacy,
    resolve_component_backend,
)
from yeto.fabric_client import FabricStream
from yeto.rl.engine.object_store import ObjectStoreError, atomic_create


class _ClientError(Exception):
    """Minimal botocore-compatible ClientError stand-in."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"{code}: {message}")
        self.response = {"Error": {"Code": code, "Message": message}}


class _NoSuchKey(_ClientError):
    pass


class _AtomicFakeS3Client:
    """Thread-safe in-memory S3/OSS client enforcing ``IfNoneMatch='*'`` atomically."""

    class exceptions:  # noqa: N801
        NoSuchKey = _NoSuchKey

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.objects: dict[tuple[str, str], bytes] = {}
        self.put_calls: list[dict] = []

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kwargs) -> dict:  # noqa: N803
        with self._lock:
            self.put_calls.append({"Bucket": Bucket, "Key": Key, **kwargs})
            if kwargs.get("IfNoneMatch") == "*" and (Bucket, Key) in self.objects:
                raise _ClientError("PreconditionFailed", "At least one precondition failed")
            if kwargs.get("ForbidOverwrite") and (Bucket, Key) in self.objects:
                raise _ClientError("FileAlreadyExists", "Object already exists")
            self.objects[(Bucket, Key)] = bytes(Body)
            return {"ETag": '"fake-etag"'}

    def get_object(self, *, Bucket: str, Key: str) -> dict:  # noqa: N803
        with self._lock:
            if (Bucket, Key) not in self.objects:
                raise _NoSuchKey("NoSuchKey", "Not found")
            return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def head_object(self, *, Bucket: str, Key: str) -> dict:  # noqa: N803
        with self._lock:
            if (Bucket, Key) not in self.objects:
                raise _ClientError("404", "Not found")
            return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def delete_object(self, *, Bucket: str, Key: str) -> dict:  # noqa: N803
        with self._lock:
            self.objects.pop((Bucket, Key), None)
            return {}

    def list_objects_v2(self, *, Bucket: str, Prefix: str = "", StartAfter: str = "", **kwargs) -> dict:  # noqa: N803
        with self._lock:
            keys = sorted(
                k for (b, k) in self.objects if b == Bucket and k.startswith(Prefix) and (not StartAfter or k > StartAfter)
            )
            return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

    def get_paginator(self, op: str):
        assert op == "list_objects_v2"
        client = self

        class _Paginator:
            def paginate(self, **kwargs):
                yield client.list_objects_v2(**kwargs)

        return _Paginator()


def test_default_ossutil_mode_has_zero_regression():
    res = oss_relay.relay_mode_from_env({})
    assert res.effective == oss_relay.RELAY_MODE_OSSUTIL
    assert not res.forced_legacy
    assert oss_relay.RelayOssObjectStore.atomic_create is False
    assert not atomic_create(oss_relay.RelayOssObjectStore)

    calls: list[list[str]] = []

    def fake_runner(argv, data):
        calls.append(list(argv))
        cmd = argv[-1]
        if "stat" in cmd:
            return 1, b"", b"Error: NoSuchKey"
        if "cp -f" in cmd:
            return 0, b"", b""
        if "cat" in cmd:
            return 0, b"payload", b""
        return 0, b"", b""

    env = {oss_relay.RELAY_ENV: "relay-box"}
    store = oss_relay.relay_store_from_env("oss://my-bucket/run1", env, runner=fake_runner)
    assert isinstance(store, oss_relay.RelayOssObjectStore)
    assert store.atomic_create is False
    assert store.create("a/b.json", b"payload") is True
    assert store.read("a/b.json") == b"payload"
    assert len(calls) == 3  # stat + cp + cat via ssh ossutil
    assert all(argv[0] == "ssh" and "ossutil" in argv[-1] for argv in calls)


def test_fabric_mode_concurrent_create_is_strictly_atomic_without_ssh():
    client = _AtomicFakeS3Client()
    env = {oss_relay.RELAY_MODE_ENV: "fabric"}
    store = oss_relay.relay_store_from_env("oss://intranet-bucket/exp42", env, client=client)

    assert isinstance(store, oss_relay.FabricOssObjectStore)
    assert store.atomic_create is True
    assert atomic_create(store) is True

    # 16 threads race to create the same key simultaneously.
    n_threads = 16
    barrier = threading.Barrier(n_threads)
    outcomes: list[tuple[int, bool]] = []
    out_lock = threading.Lock()

    def worker(idx: int) -> None:
        barrier.wait()
        won = store.create("locks/run-leader.json", f"worker-{idx}".encode("utf-8"))
        with out_lock:
            outcomes.append((idx, won))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    winners = [idx for idx, won in outcomes if won]
    assert len(winners) == 1
    assert sum(1 for _, won in outcomes if not won) == n_threads - 1
    assert store.read("locks/run-leader.json") == f"worker-{winners[0]}".encode("utf-8")
    # Every create attempt sent atomic IfNoneMatch="*".
    assert len(client.put_calls) == n_threads
    assert all(call.get("IfNoneMatch") == "*" for call in client.put_calls)

    # Full CRUD works cleanly over the native client.
    assert store.exists("locks/run-leader.json") is True
    assert store.list("locks/") == ["locks/run-leader.json"]
    store.write("cuts/c1.json", b'{"step":1}')
    assert store.read("cuts/c1.json") == b'{"step":1}'
    store.delete("cuts/c1.json")
    assert store.read("cuts/c1.json") is None


def test_fabric_oss_tunnel_forwards_http_over_fabric_streams():
    seen: list[str] = []

    class FakeIntranetOssHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):  # noqa: N802
            seen.append(self.path)
            body = b"intranet-oss-ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

    backend = ThreadingHTTPServer(("127.0.0.1", 0), FakeIntranetOssHandler)
    backend_port = backend.server_address[1]
    thread = threading.Thread(target=backend.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()

    opened_meta: list[dict] = []

    class FakeFabricClient:
        def open_stream(self, node_id, service, *, channel_class="bulk", metadata=None, timeout_s=30.0):
            opened_meta.append({
                "node_id": node_id,
                "service": service,
                "channel_class": channel_class,
                "metadata": dict(metadata or {}),
            })
            sock = socket.create_connection(("127.0.0.1", backend_port), timeout=timeout_s)
            return FabricStream(sock, node_id=node_id, service=service, channel_class=channel_class, metadata=metadata)

    try:
        with oss_relay.FabricOssTunnel(
            FakeFabricClient(),
            node_id="intranet-relay-0",
            service="oss-intranet",
            intranet_endpoint_url="https://oss-cn-hangzhou-internal.aliyuncs.com",
        ) as tunnel:
            url = f"{tunnel.endpoint_url(scheme='http')}/bucket/key-1"
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                assert resp.status == 200
                assert resp.read() == b"intranet-oss-ok"
            assert tunnel.connections_opened == 1
    finally:
        backend.shutdown()
        backend.server_close()
        thread.join(timeout=5.0)

    assert seen == ["/bucket/key-1"]
    assert opened_meta == [{
        "node_id": "intranet-relay-0",
        "service": "oss-intranet",
        "channel_class": "bulk",
        "metadata": {
            "protocol": "oss-https",
            "intranet_endpoint": "https://oss-cn-hangzhou-internal.aliyuncs.com",
        },
    }]


def test_oss_fabric_command_helpers_and_validation():
    svc = oss_relay.oss_fabric_agent_service("https://oss-cn-hangzhou-internal.aliyuncs.com")
    assert svc == "oss-intranet=oss-cn-hangzhou-internal.aliyuncs.com:443:bulk"

    argv = oss_relay.build_oss_fabric_proxy_cmd(
        "/usr/local/bin/yeto-fabric",
        listen="127.0.0.1:18443",
        node_id="relay-0",
        bridge_unix="/tmp/gw.sock",
    )
    assert argv[:4] == ["/usr/local/bin/yeto-fabric", "proxy", "--node-id", "relay-0"]
    assert "--bridge-unix" in argv and "/tmp/gw.sock" in argv

    with pytest.raises(ObjectStoreError, match="requires YETO_RL_STORE_OSS_FABRIC_ENDPOINT_URL"):
        oss_relay.relay_store_from_env("oss://b/p", {oss_relay.RELAY_MODE_ENV: "fabric"})


def test_global_fallback_switch_reverts_oss_relay_and_all_phase1_to_3_routes(caplog):
    # Setting YETO_FABRIC_BACKEND=legacy overrides YETO_RL_STORE_OSS_RELAY_MODE=fabric immediately.
    env = {
        FABRIC_BACKEND_ENV: BACKEND_LEGACY,
        oss_relay.RELAY_MODE_ENV: "fabric",
        oss_relay.RELAY_ENV: "relay-box",
    }
    assert global_fabric_backend(env) == BACKEND_LEGACY
    assert is_forced_legacy(env) is True

    with caplog.at_level(logging.WARNING, logger="yeto.fabric_backend"):
        store = oss_relay.relay_store_from_env("oss://b/p", env)
    assert isinstance(store, oss_relay.RelayOssObjectStore)
    assert store.atomic_create is False
    assert any("component=oss_relay backend=ossutil" in r.message for r in caplog.records)
    assert any("forced fallback by YETO_FABRIC_BACKEND=legacy" in r.message for r in caplog.records)

    # Verify every Phase 1-3 component falls back cleanly under YETO_FABRIC_BACKEND=legacy.
    caplog.clear()
    phase_components = [
        ("nc_relay", "legacy"),
        ("site_relay", "legacy"),
        ("engine_tunnel", "ssh"),
        ("records_relay", "ssh"),
        ("agentic_tunnel", "ssh"),
        ("oss_relay", "ossutil"),
    ]
    with caplog.at_level(logging.WARNING, logger="yeto.fabric_backend"):
        for comp, legacy_name in phase_components:
            res = resolve_component_backend(
                comp,
                "fabric",
                legacy_name=legacy_name,
                fabric_name="fabric",
                environ={FABRIC_BACKEND_ENV: BACKEND_LEGACY},
            )
            assert res.effective == legacy_name
            assert res.forced_legacy is True
            assert f"component={comp} backend={legacy_name}" in res.log_line()
    assert len(caplog.records) == len(phase_components)

    # YETO_FABRIC_BACKEND=rust enables fabric when component is unset, while honoring explicit opt-out.
    rust_env = {FABRIC_BACKEND_ENV: BACKEND_RUST}
    assert oss_relay.relay_mode_from_env(rust_env).effective == oss_relay.RELAY_MODE_FABRIC
    assert oss_relay.relay_mode_from_env({**rust_env, oss_relay.RELAY_MODE_ENV: "ossutil"}).effective == "ossutil"

    with pytest.raises(ValueError, match=FABRIC_BACKEND_ENV):
        global_fabric_backend({FABRIC_BACKEND_ENV: "invalid"})
    with pytest.raises(ValueError, match="oss_relay"):
        oss_relay.relay_mode_from_env({oss_relay.RELAY_MODE_ENV: "bad-mode"})
