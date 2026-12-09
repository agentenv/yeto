"""Cross-language mTLS interoperability tests: all 5 Python syncer clients vs real Rust yeto-syncer.

Covers:
1. ``SyncerClient`` (control + striped ``DATA_HELLO`` streams, INIT/PULL/PUSH/BCAST/FINAL)
2. ``SubscriberClient`` (receive-only bf16 subscriber + ``DATA_HELLO`` streams)
3. ``DispenseConnection`` / ``TaskSource`` and ``retire_member``
4. ``RelayConnection`` / ``RelayProducer`` / ``RelayConsumer`` / ``RelayBoard``
5. ``wan_probe.probe_link`` / ``_one_stream``
6. Disconnect/reconnect recovery over TLS 1.3 mTLS
7. Rejection of plaintext, cross-run CA, wrong SNI, wrong role, and cross-member DATA_HELLO hijack
8. 1000-iteration multi-threaded concurrent push/pull stress test with zero deadlocks
9. Default plain mode byte-for-byte compatibility and env/redaction behavior
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
import socket
import ssl
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from syncer_build import build_syncer
from syncer_port import bound_port
from yeto.fragments import FragmentLayout, build_layout
from yeto.protocol import (
    DTYPE_F32,
    MSG_DATA_HELLO,
    MSG_ERROR,
    MSG_HELLO,
    SUBSCRIBER_ID_BIT,
    SyncerClient,
    SyncerTlsConfig,
    _close_socket,
    connect_syncer_socket,
    encode_data_hello,
    encode_hello,
    read_frame,
    seal_hello,
    write_frame,
)
from yeto.rl.engine import task_dispense as td
from yeto.rl.spot_rollout.relay import (
    ROLE_CONSUMER,
    ROLE_PRODUCER,
    RelayBoard,
    RelayConnection,
    RelayConsumer,
    RelayProducer,
    RelayRefused,
)
from yeto.rl.spot_rollout.subscriber import SubscriberClient, WeightFollower
from yeto.tls_pki import RunCa, default_syncer_server_name
from yeto.wan_probe import probe_link


def _cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.cargo/bin'}:{env.get('PATH', '')}"
    env.setdefault("TOKIO_WORKER_THREADS", "4")
    return env


@pytest.fixture(scope="module")
def syncer_binary() -> Path:
    return build_syncer()


def _small_layout(num_fragments: int = 2, params_per_frag: int = 256) -> FragmentLayout:
    specs = [(f"layer.{i}.weight", params_per_frag) for i in range(num_fragments)]
    return build_layout(specs, num_fragments)


class MtlsSyncerProcess:
    """Real Rust ``yeto-syncer --tls-mode mtls`` helper process."""

    def __init__(
        self,
        binary: Path,
        tmp_path: Path,
        run_ca: RunCa,
        *extra_args: str,
        learners: int = 1,
        quorum: int = 1,
        total_steps: int = 10,
        hmac_key: bytes | None = None,
        name: str = "mtls-syncer",
    ) -> None:
        self.run_ca = run_ca
        self.run_id = run_ca.run_id
        self.server_name = default_syncer_server_name(run_ca.run_id)
        self.tls_dir = tmp_path / f"{name}-tls"
        server_material = run_ca.issue_leaf("syncer", "actor")
        self.server_files = server_material.write_files(
            self.tls_dir,
            ca_filename="ca.crt",
            cert_filename="syncer.crt",
            key_filename="syncer.key",
        )
        cmd = [
            str(binary),
            "--port",
            "0",
            "--learners",
            str(learners),
            "--quorum",
            str(quorum),
            "--grace-ms",
            "50",
            "--min-round-interval-ms",
            "0",
            "--sync-interval-steps",
            "0",
            "--total-steps",
            str(total_steps),
            "--tls-mode",
            "mtls",
            "--tls-ca",
            str(self.server_files.ca_path),
            "--tls-cert",
            str(self.server_files.cert_path),
            "--tls-key",
            str(self.server_files.key_path),
            "--tls-run-id",
            self.run_id,
            *extra_args,
        ]
        if hmac_key is not None:
            cmd += ["--island-hmac-key", hmac_key.decode("ascii")]
        else:
            cmd += ["--tls-auth-only"]
        self.log_path = tmp_path / f"{name}.log"
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=_cargo_env(),
        )
        self.port = bound_port(self.proc, log_file=self.log_path)

    @property
    def addr(self) -> tuple[str, int]:
        return ("127.0.0.1", self.port)

    def tls_config(
        self,
        role: str,
        member_id: str | int,
        *,
        server_name: str | None = None,
        via_files: bool = False,
        tmp_path: Path | None = None,
    ) -> SyncerTlsConfig:
        mat = self.run_ca.issue_leaf(role, member_id)
        sni = self.server_name if server_name is None else server_name
        if via_files:
            assert tmp_path is not None
            written = mat.write_files(tmp_path / f"client-{role}-{member_id}")
            return SyncerTlsConfig.from_material(written, server_name=sni)
        return SyncerTlsConfig.from_material(mat, server_name=sni)

    def wait_exit(self, timeout: float = 15.0) -> int:
        return self.proc.wait(timeout=timeout)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        self._log_file.close()


def _wait_initial_cut(client: SyncerClient, num_fragments: int, timeout: float = 10.0) -> dict[int, int]:
    versions: dict[int, int] = {}
    deadline = time.monotonic() + timeout
    while len(versions) < num_fragments:
        client.check_health()
        for bcast in client.drain_updates():
            versions[bcast.fragment_id] = bcast.version
        if len(versions) >= num_fragments:
            break
        assert time.monotonic() < deadline, f"timed out waiting for initial cut: got {versions}"
        time.sleep(0.01)
    client.mark_initial_cut_received()
    return versions


def test_syncer_tls_config_defaults_env_and_redaction(tmp_path, monkeypatch):
    for var in (
        "YETO_SYNCER_TLS_CA",
        "YETO_SYNCER_TLS_CERT",
        "YETO_SYNCER_TLS_KEY",
        "YETO_SYNCER_TLS_SERVER_NAME",
        "YETO_SYNCER_TLS_CA_PEM_B64",
        "YETO_SYNCER_TLS_CERT_PEM_B64",
        "YETO_SYNCER_TLS_KEY_PEM_B64",
    ):
        monkeypatch.delenv(var, raising=False)

    assert SyncerTlsConfig.from_env() is None

    # Default plain mode returns the exact raw socket from socket.create_connection.
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        sock = connect_syncer_socket(("127.0.0.1", port), timeout=5.0)
        assert type(sock) is socket.socket
        peer, _ = srv.accept()
        sock.sendall(b"plain-bytes")
        assert peer.recv(16) == b"plain-bytes"
        peer.close()
        _close_socket(sock)
    finally:
        srv.close()

    ca = RunCa.create("env-test")
    mat = ca.issue_leaf("learner", 0)
    written = mat.write_files(tmp_path / "tls")

    # File-based env resolution + redaction.
    env_files = {
        "YETO_SYNCER_TLS_CA": str(written.ca_path),
        "YETO_SYNCER_TLS_CERT": str(written.cert_path),
        "YETO_SYNCER_TLS_KEY": str(written.key_path),
        "YETO_SYNCER_TLS_SERVER_NAME": default_syncer_server_name("env-test"),
    }
    cfg_files = SyncerTlsConfig.from_env(env_files)
    assert cfg_files is not None
    assert cfg_files.server_name == default_syncer_server_name("env-test")
    assert "key_redacted=True" in repr(cfg_files)
    assert mat.key_pem.decode("ascii") not in repr(cfg_files)

    # Base64 secret-env resolution + redaction.
    env_b64 = {
        "YETO_SYNCER_TLS_CA_PEM_B64": base64.b64encode(mat.ca_cert_pem).decode("ascii"),
        "YETO_SYNCER_TLS_CERT_PEM_B64": base64.b64encode(mat.cert_pem).decode("ascii"),
        "YETO_SYNCER_TLS_KEY_PEM_B64": base64.b64encode(mat.key_pem).decode("ascii"),
        "YETO_SYNCER_TLS_SERVER_NAME": default_syncer_server_name("env-test"),
    }
    cfg_b64 = SyncerTlsConfig.from_env(env_b64)
    assert cfg_b64 is not None
    assert cfg_b64.ca_cert_pem == mat.ca_cert_pem
    assert mat.key_pem.decode("ascii") not in repr(cfg_b64)

    # Incomplete env raises ValueError instead of silently falling back to plaintext.
    with pytest.raises(ValueError, match="incomplete syncer mTLS"):
        SyncerTlsConfig.from_env({"YETO_SYNCER_TLS_CA": str(written.ca_path)})


def test_all_five_python_clients_mtls_interop(syncer_binary, tmp_path):
    run_ca = RunCa.create("interop-all5")
    hmac_key = f"interop-hmac-{secrets.token_hex(8)}".encode("ascii")
    dispense_log = tmp_path / "dispense.jsonl"
    syncer = MtlsSyncerProcess(
        syncer_binary,
        tmp_path,
        run_ca,
        "--dispense",
        "--dispense-passes",
        "1",
        "--dispense-lease-s",
        "30",
        "--dispense-log",
        str(dispense_log),
        "--max-subscribers",
        "2",
        "--sample-relay",
        learners=1,
        quorum=1,
        total_steps=4,
        hmac_key=hmac_key,
    )
    layout = _small_layout(num_fragments=2, params_per_frag=256)
    learner_tls = syncer.tls_config("learner", 0, via_files=True, tmp_path=tmp_path)
    sub_wire_id = SUBSCRIBER_ID_BIT | 7
    sub_tls = syncer.tls_config("subscriber", 7)
    ctrl_tls = syncer.tls_config("controller", "ops")

    learner = None
    subscriber = None
    producer = None
    consumer = None
    board = None
    disp_conn = None
    try:
        # 1. SyncerClient (learner) with striped DATA_HELLO over TLS 1.3 mTLS.
        learner = SyncerClient(
            syncer.addr,
            learner_id=0,
            layout=layout,
            dtype=DTYPE_F32,
            num_streams=4,
            connect_timeout=15.0,
            hmac_key=hmac_key,
            tls_config=learner_tls,
        )
        learner.start()
        assert all(s.version() == "TLSv1.3" for s in learner._socks)
        for fid in range(layout.num_fragments):
            init_arr = np.full(layout.fragments[fid].numel, float(fid + 1), dtype=np.float32)
            learner.send_init(fid, init_arr.tobytes())
        versions = _wait_initial_cut(learner, layout.num_fragments)

        # 2. SubscriberClient (receive-only bf16 subscriber + striped DATA_HELLO).
        subscriber = SubscriberClient(
            syncer.addr,
            subscriber_id=sub_wire_id,
            layout=layout,
            num_streams=2,
            connect_timeout=15.0,
            hmac_key=hmac_key,
            incarnation=42,
            heartbeat_s=None,
            tls_config=sub_tls,
        )
        subscriber.start()
        follower = WeightFollower(subscriber, layout.num_fragments)

        # 3. TaskDispenser (DispenseConnection) over TLS 1.3 mTLS.
        fp = hashlib.sha256(b"mtls-dispense-prompts").digest()
        disp_conn = td.DispenseConnection(
            syncer.addr,
            learner_id=sub_wire_id,
            incarnation=42,
            rows=16,
            fingerprint=fp,
            key=hmac_key,
            timeout_s=10.0,
            tls_config=sub_tls,
        )
        grant = disp_conn.claim(1, 4)
        assert grant.ranges == ((0, 4),)
        assert disp_conn.holds([0, 1, 2, 3]) == [True, True, True, True]
        disp_conn.heartbeat()

        # 4. Sample relay (RelayProducer, RelayConsumer, RelayBoard) over TLS 1.3 mTLS.
        producer = RelayProducer(
            syncer.addr,
            channel=0,
            producer=sub_wire_id,
            key=hmac_key,
            incarnation=42,
            timeout=10.0,
            tls_config=sub_tls,
        )
        consumer = RelayConsumer(
            syncer.addr,
            channel=0,
            consumer=0,
            key=hmac_key,
            timeout=10.0,
            tls_config=learner_tls,
        )
        board = RelayBoard(
            syncer.addr,
            board=1,
            client=0,
            key=hmac_key,
            timeout=10.0,
            tls_config=learner_tls,
        )
        ack = producer.put(b"rollout-sample-mtls-payload")
        assert ack.status == 0
        items = consumer.take(max_items=4, wait_s=1.0)
        assert [it.data for it in items] == [b"rollout-sample-mtls-payload"]
        consumer.ack(items[-1].item_id)
        board.set(b"layout-digest-v1")
        got_board = board.get()
        assert got_board is not None and got_board.data == b"layout-digest-v1"

        # 5. WAN bandwidth probe (wan_probe.probe_link / _one_stream) over TLS 1.3 mTLS.
        probe_res = probe_link(
            syncer.addr,
            streams=2,
            bytes_per_direction=2 << 20,
            key=hmac_key,
            timeout=15.0,
            tls_config=learner_tls,
        )
        assert probe_res.error is None, probe_res
        assert probe_res.upload_bytes == 2 << 20
        assert probe_res.download_bytes == 2 << 20
        assert probe_res.upload_mbps > 0.0 and probe_res.download_mbps > 0.0

        # Complete 2 merges so the subscriber receives updated weights over mTLS.
        completed_steps = 0
        deadline = time.monotonic() + 20.0
        while completed_steps < 2:
            learner.check_health()
            for req in learner.drain_pulls():
                delta = np.full(layout.fragments[req.fragment_id].numel, 0.01, dtype=np.float32)
                learner.push_fragment(
                    req.fragment_id,
                    req.global_step,
                    req.round_attempt,
                    versions[req.fragment_id],
                    completed_steps + 1,
                    1,
                    64,
                    delta.tobytes(),
                )
            for bcast in learner.drain_updates():
                versions[bcast.fragment_id] = bcast.version
                completed_steps += 1
            follower.drain()
            assert time.monotonic() < deadline, "timed out waiting for mTLS merges"
            time.sleep(0.01)

        cut_deadline = time.monotonic() + 10.0
        while follower.cut() is None:
            follower.drain()
            assert time.monotonic() < cut_deadline, "subscriber did not receive mTLS weight cut"
            time.sleep(0.01)

        # 3b. retire_member over TLS 1.3 mTLS with controller cert retires subscriber cleanly.
        ret = td.retire_member(
            syncer.addr,
            sub_wire_id,
            42,
            reason="mtls_test_retire",
            key=hmac_key,
            timeout_s=10.0,
            tls_config=ctrl_tls,
        )
        assert ret["status"] == "retired"
        assert ret["reclaimed"] == 4

        # Finish remaining 2 steps and verify finalization over mTLS.
        while not learner.finalized.is_set() and not learner.shutdown.is_set():
            learner.check_health()
            for req in learner.drain_pulls():
                delta = np.full(layout.fragments[req.fragment_id].numel, 0.01, dtype=np.float32)
                learner.push_fragment(
                    req.fragment_id,
                    req.global_step,
                    req.round_attempt,
                    versions[req.fragment_id],
                    10,
                    1,
                    64,
                    delta.tobytes(),
                )
            for bcast in learner.drain_updates():
                versions[bcast.fragment_id] = bcast.version
            if learner.finalizing.is_set():
                manifest, final_frags = learner.wait_for_final_fragments(timeout=10.0)
                assert len(final_frags) == layout.num_fragments
                learner.acknowledge_finalization(manifest, timeout=10.0)
                break
            assert time.monotonic() < deadline + 15.0, "timed out waiting for mTLS final cut"
            time.sleep(0.01)

        assert syncer.wait_exit(timeout=15.0) == 0
    finally:
        for obj in (disp_conn, producer, consumer, board, subscriber, learner):
            if obj is not None:
                obj.close()
        syncer.stop()


def test_mtls_rejects_plaintext_wrong_ca_wrong_sni_wrong_role_and_data_hijack(
    syncer_binary, tmp_path
):
    run_ca = RunCa.create("run-alpha")
    other_ca = RunCa.create("run-beta")
    hmac_key = f"sec-hmac-{secrets.token_hex(8)}".encode("ascii")
    syncer = MtlsSyncerProcess(
        syncer_binary,
        tmp_path,
        run_ca,
        "--dispense",
        "--max-subscribers",
        "2",
        "--sample-relay",
        learners=1,
        quorum=1,
        total_steps=4,
        hmac_key=hmac_key,
    )
    layout = _small_layout(num_fragments=1, params_per_frag=128)
    try:
        # 1. Plaintext client sending protocol magic to mTLS syncer is closed immediately.
        with socket.create_connection(syncer.addr, timeout=5.0) as plain:
            plain.settimeout(5.0)
            write_frame(
                plain,
                MSG_HELLO,
                seal_hello(
                    encode_hello(0, DTYPE_F32, layout, 0, 1, None, None, None),
                    hmac_key,
                ),
            )
            try:
                data = plain.recv(64)
            except OSError:
                data = b""
            # TLS server rejects plaintext handshake (either EOF or TLS alert bytes, never syncer MAGIC).
            assert not data.startswith(struct.pack("<I", 0xD170C0DE))

        # 2. Wrong CA (other run) rejected on TLS verification.
        wrong_ca_tls = SyncerTlsConfig.from_material(
            other_ca.issue_leaf("learner", 0),
            server_name=syncer.server_name,
        )
        with pytest.raises(ssl.SSLCertVerificationError):
            connect_syncer_socket(syncer.addr, timeout=5.0, tls_config=wrong_ca_tls, resolve_env=False)

        # 3. Wrong SNI hostname rejected fast by client hostname verification.
        wrong_sni_tls = syncer.tls_config("learner", 0, server_name="wrong-host.internal")
        with pytest.raises(ssl.SSLCertVerificationError):
            connect_syncer_socket(syncer.addr, timeout=5.0, tls_config=wrong_sni_tls, resolve_env=False)
        with pytest.raises(RelayRefused, match="TLS verification failed"):
            RelayConnection(
                syncer.addr,
                ROLE_PRODUCER,
                channel=0,
                client=0,
                key=hmac_key,
                timeout=5.0,
                tls_config=wrong_sni_tls,
            ).connect()

        # 4. Wrong role: learner cert cannot call MEMBER_RETIRE (controller required).
        learner0_tls = syncer.tls_config("learner", 0)
        with pytest.raises(td.DispenseError, match="mTLS authorization failed"):
            td.retire_member(
                syncer.addr,
                0,
                key=hmac_key,
                timeout_s=5.0,
                tls_config=learner0_tls,
            )

        # 5. Wrong role: subscriber cert cannot register a learner via HELLO.
        sub_tls = syncer.tls_config("subscriber", 3)
        with connect_syncer_socket(
            syncer.addr, timeout=5.0, tls_config=sub_tls, resolve_env=False
        ) as bad_hello:
            write_frame(
                bad_hello,
                MSG_HELLO,
                seal_hello(
                    encode_hello(0, DTYPE_F32, layout, 0, 77, None, None, None),
                    hmac_key,
                ),
            )
            msg_type, payload = read_frame(bad_hello, 4096)
            assert msg_type == MSG_ERROR
            assert "mTLS authorization failed" in payload.decode("utf-8", errors="replace")

        # 6. Cross-member DATA_HELLO hijack: learner 1 cert cannot attach DATA_HELLO for learner 0.
        learner = SyncerClient(
            syncer.addr,
            learner_id=0,
            layout=layout,
            dtype=DTYPE_F32,
            num_streams=1,
            connect_timeout=10.0,
            hmac_key=hmac_key,
            tls_config=learner0_tls,
        )
        try:
            learner.start()
            gen = learner.connection_generation
            assert gen != 0
            learner1_tls = syncer.tls_config("learner", 1)
            with connect_syncer_socket(
                syncer.addr, timeout=5.0, tls_config=learner1_tls, resolve_env=False
            ) as hijack:
                write_frame(hijack, MSG_DATA_HELLO, encode_data_hello(0, gen, 0))
                msg_type, payload = read_frame(hijack, 4096)
                assert msg_type == MSG_ERROR
                assert "mTLS authorization failed" in payload.decode("utf-8", errors="replace")
            # Legitimate learner 0 session stays completely healthy.
            learner.check_health()
        finally:
            learner.close()
    finally:
        syncer.stop()


def test_mtls_disconnect_reconnect_recovers_session(syncer_binary, tmp_path):
    run_ca = RunCa.create("reconnect-mtls")
    syncer = MtlsSyncerProcess(
        syncer_binary,
        tmp_path,
        run_ca,
        learners=1,
        quorum=1,
        total_steps=6,
    )
    layout = _small_layout(num_fragments=2, params_per_frag=256)
    learner_tls = syncer.tls_config("learner", 0)
    learner = SyncerClient(
        syncer.addr,
        learner_id=0,
        layout=layout,
        dtype=DTYPE_F32,
        num_streams=4,
        connect_timeout=10.0,
        max_reconnects=10,
        tls_config=learner_tls,
    )
    try:
        learner.start()
        for fid in range(layout.num_fragments):
            learner.send_init(fid, np.ones(layout.fragments[fid].numel, dtype=np.float32).tobytes())
        versions = _wait_initial_cut(learner, layout.num_fragments)

        # Force-close every active TLS socket mid-session from another thread;
        # _DuplexTlsSocket must unblock sender/receiver threads with no deadlock
        # and the supervisor must redial over TLS 1.3 mTLS.
        with learner._lock:
            old_gen = learner.connection_generation
            old_socks = list(learner._socks)
        for s in old_socks:
            _close_socket(s)

        reconn_deadline = time.monotonic() + 15.0
        while True:
            learner.check_health()
            if learner.send_progress().reconnects >= 1 and learner.connection_generation != old_gen:
                break
            assert time.monotonic() < reconn_deadline, "client did not reconnect over mTLS"
            time.sleep(0.02)

        # Complete all 6 outer steps and final cut after the forced disconnect.
        deadline = time.monotonic() + 30.0
        while True:
            learner.check_health()
            for req in learner.drain_pulls():
                delta = np.full(layout.fragments[req.fragment_id].numel, 0.05, dtype=np.float32)
                learner.push_fragment(
                    req.fragment_id,
                    req.global_step,
                    req.round_attempt,
                    versions[req.fragment_id],
                    req.global_step,
                    1,
                    32,
                    delta.tobytes(),
                )
            for bcast in learner.drain_updates():
                versions[bcast.fragment_id] = bcast.version
            if learner.finalizing.is_set():
                manifest, final_frags = learner.wait_for_final_fragments(timeout=10.0)
                assert len(final_frags) == layout.num_fragments
                learner.acknowledge_finalization(manifest, timeout=10.0)
                break
            assert time.monotonic() < deadline, "timed out finishing steps after mTLS reconnect"
            time.sleep(0.01)

        assert syncer.wait_exit(timeout=15.0) == 0
    finally:
        learner.close()
        syncer.stop()


def test_mtls_1000_concurrent_multithreaded_push_pull_no_deadlock(syncer_binary, tmp_path):
    """1000 outer steps across 4 striped mTLS data streams + control stream (10 I/O threads)."""
    total_steps = 1000
    run_ca = RunCa.create("stress-1000")
    syncer = MtlsSyncerProcess(
        syncer_binary,
        tmp_path,
        run_ca,
        "--pipeline",
        "2",
        learners=1,
        quorum=1,
        total_steps=total_steps,
    )
    layout = _small_layout(num_fragments=2, params_per_frag=256)
    learner_tls = syncer.tls_config("learner", 0)
    learner = SyncerClient(
        syncer.addr,
        learner_id=0,
        layout=layout,
        dtype=DTYPE_F32,
        num_streams=4,
        connect_timeout=15.0,
        max_reconnects=0,
        tls_config=learner_tls,
    )
    delta_bytes = np.full(256, 0.001, dtype=np.float32).tobytes()
    try:
        learner.start()
        for fid in range(layout.num_fragments):
            learner.send_init(fid, np.zeros(layout.fragments[fid].numel, dtype=np.float32).tobytes())
        versions = _wait_initial_cut(learner, layout.num_fragments)

        pushes = 0
        bcasts = 0
        deadline = time.monotonic() + 90.0
        while True:
            learner.check_health()
            progressed = False
            for req in learner.drain_pulls():
                learner.push_fragment(
                    req.fragment_id,
                    req.global_step,
                    req.round_attempt,
                    versions[req.fragment_id],
                    pushes + 1,
                    1,
                    16,
                    delta_bytes,
                )
                pushes += 1
                if pushes % 50 == 0:
                    learner.heartbeat(pushes)
                progressed = True
            for bcast in learner.drain_updates():
                versions[bcast.fragment_id] = bcast.version
                bcasts += 1
                progressed = True
            if learner.finalizing.is_set():
                manifest, final_frags = learner.wait_for_final_fragments(timeout=15.0)
                assert len(final_frags) == layout.num_fragments
                assert manifest.global_step == total_steps
                learner.acknowledge_finalization(manifest, timeout=15.0)
                break
            assert time.monotonic() < deadline, (
                f"deadlock or stall in 1000-step mTLS stress test: pushes={pushes}, bcasts={bcasts}"
            )
            if not progressed:
                time.sleep(0.001)

        bcasts += len(learner.drain_updates())
        assert pushes == total_steps
        assert bcasts >= total_steps - layout.num_fragments
        assert syncer.wait_exit(timeout=15.0) == 0
    finally:
        # Closing must tear down all 10 sender/receiver TLS threads promptly without hanging.
        t0 = time.monotonic()
        learner.close()
        assert time.monotonic() - t0 < 5.0
        syncer.stop()
