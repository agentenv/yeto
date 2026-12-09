"""Unit tests for per-run ephemeral PKI and mTLS identity helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import socket
import stat
import threading
import pytest

from yeto import tls_pki
from yeto.tls_pki import (
    PeerIdentity,
    ReloadableTlsFiles,
    RunCa,
    TlsIdentityError,
    TlsPkiError,
    TlsVerificationError,
    build_ssl_context,
    default_syncer_server_name,
    format_identity_uri,
    parse_identity_uri,
    redact_pem_secrets,
    verify_cert_matches_key,
    verify_leaf_certificate,
    write_secret_file,
)


def _priv_marker() -> str:
    return "-----BEGIN " + "PRIVATE KEY-----"


def test_identity_uri_roundtrip_and_validation():
    cases = [
        ("run-001", "syncer", "actor"),
        ("run_002", "learner", "0"),
        ("run.003", "subscriber", "42"),
        ("run-004", "controller", "head-1"),
        ("run-005", "fabric-gateway", "gw-us-west"),
        ("run-006", "fabric-node", "node-b300-07"),
    ]
    for run_id, role, member_id in cases:
        uri = format_identity_uri(run_id, role, member_id)
        assert uri == f"urn:yeto:run:{run_id}:role:{role}:id:{member_id}"
        parsed = parse_identity_uri(uri)
        assert parsed == PeerIdentity(run_id=run_id, role=role, member_id=member_id)
        assert parsed.uri == uri

    with pytest.raises(TlsIdentityError):
        format_identity_uri("bad:run", "learner", "0")
    with pytest.raises(TlsIdentityError):
        format_identity_uri("run-1", "unknown-role", "0")
    with pytest.raises(TlsIdentityError):
        format_identity_uri("run-1", "learner", "not-an-int")
    with pytest.raises(TlsIdentityError):
        format_identity_uri("run-1", "learner", str(0x8000_0001))
    with pytest.raises(TlsIdentityError):
        parse_identity_uri("https://example.com/not-yeto")
    with pytest.raises(TlsIdentityError):
        parse_identity_uri("urn:yeto:run:r1:role:learner:id:0:extra")


def test_run_ca_ed25519_default_and_ecdsa_fallback(monkeypatch):
    ca = RunCa.create("run-alpha")
    assert ca.algorithm == "ed25519"
    leaf = ca.issue_leaf("learner", 2)
    assert leaf.algorithm == "ed25519"
    ident = verify_leaf_certificate(
        leaf.cert_pem,
        ca.ca_cert_pem,
        expected_run_id="run-alpha",
        expected_role="learner",
        expected_member_id=2,
    )
    assert ident == PeerIdentity(run_id="run-alpha", role="learner", member_id="2")
    verify_cert_matches_key(leaf.cert_pem, leaf.key_pem)

    # Explicit ECDSA P-256 works.
    ec_ca = RunCa.create("run-ec", algorithm="ecdsa-p256")
    assert ec_ca.algorithm == "ecdsa-p256"
    ec_leaf = ec_ca.issue_leaf("syncer", "actor", algorithm="ecdsa-p256")
    assert ec_leaf.algorithm == "ecdsa-p256"
    assert verify_leaf_certificate(ec_leaf.cert_pem, ec_ca.ca_cert_pem).role == "syncer"

    # Auto mode falls back to ECDSA P-256 when Ed25519 generation raises.
    def _no_ed25519():
        raise RuntimeError("ed25519 disabled")

    monkeypatch.setattr(tls_pki.ed25519.Ed25519PrivateKey, "generate", staticmethod(_no_ed25519))
    fallback_ca = RunCa.create("run-fallback")
    assert fallback_ca.algorithm == "ecdsa-p256"
    fallback_leaf = fallback_ca.issue_leaf("controller", "ctrl-0")
    assert fallback_leaf.algorithm == "ecdsa-p256"
    assert verify_leaf_certificate(fallback_leaf.cert_pem, fallback_ca.ca_cert_pem).role == "controller"


def test_cross_run_rejection_and_claim_checks():
    ca_a = RunCa.create("run-a")
    ca_b = RunCa.create("run-b")
    leaf_a = ca_a.issue_leaf("learner", 0)
    leaf_b = ca_b.issue_leaf("learner", 0)

    # Cross-run CA verification must fail immediately.
    with pytest.raises(TlsVerificationError):
        verify_leaf_certificate(leaf_b.cert_pem, ca_a.ca_cert_pem)
    with pytest.raises(TlsVerificationError):
        verify_leaf_certificate(leaf_a.cert_pem, ca_b.ca_cert_pem)

    # Wrong expected run_id / role / member_id must fail.
    with pytest.raises(TlsVerificationError):
        verify_leaf_certificate(leaf_a.cert_pem, ca_a.ca_cert_pem, expected_run_id="run-b")
    with pytest.raises(TlsVerificationError):
        verify_leaf_certificate(leaf_a.cert_pem, ca_a.ca_cert_pem, expected_role="subscriber")
    with pytest.raises(TlsVerificationError):
        verify_leaf_certificate(leaf_a.cert_pem, ca_a.ca_cert_pem, expected_member_id=1)

    # Mismatched key pair fails.
    other_leaf = ca_a.issue_leaf("learner", 1)
    with pytest.raises(TlsVerificationError):
        verify_cert_matches_key(leaf_a.cert_pem, other_leaf.key_pem)

    # Expired leaf fails.
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    short_ca = RunCa.create("run-short", ttl_seconds=3600, now=now)
    short_leaf = short_ca.issue_leaf("learner", 0, ttl_seconds=120, now=now)
    verify_leaf_certificate(short_leaf.cert_pem, short_ca.ca_cert_pem, now=now + timedelta(seconds=60))
    with pytest.raises(TlsVerificationError):
        verify_leaf_certificate(short_leaf.cert_pem, short_ca.ca_cert_pem, now=now + timedelta(seconds=180))


def test_atomic_0600_permissions_and_secret_redaction(tmp_path):
    ca = RunCa.create("run-sec")
    syncer_leaf = ca.issue_leaf("syncer", "actor", ip_addresses=("127.0.0.1",))
    learner_leaf = ca.issue_leaf("learner", 3)

    ca_dir = tmp_path / "ca-store"
    ca_cert_path, ca_key_path = ca.write_ca_files(ca_dir)
    assert ca_key_path is not None
    assert stat.S_IMODE(ca_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(ca_cert_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(ca_key_path.stat().st_mode) == 0o600

    leaf_dir = tmp_path / "node-tls"
    written = learner_leaf.write_files(leaf_dir)
    assert stat.S_IMODE(leaf_dir.stat().st_mode) == 0o700
    for path in (written.ca_path, written.cert_path, written.key_path):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    # Reload CA from PEM works and rejects mismatched key.
    reloaded = RunCa.from_pem("run-sec", ca_cert_path.read_bytes(), ca_key_path.read_bytes())
    assert reloaded.ca_sha256 == ca.ca_sha256
    with pytest.raises(TlsVerificationError):
        RunCa.from_pem("run-sec", ca_cert_path.read_bytes(), learner_leaf.key_pem)

    # Representations and redacted dicts must never leak private key material.
    marker = _priv_marker()
    key_body_snippet = learner_leaf.key_pem.decode("ascii").splitlines()[1][:20]
    ca_key_snippet = ca_key_path.read_text(encoding="ascii").splitlines()[1][:20]
    for rendered in (
        repr(ca),
        repr(syncer_leaf),
        repr(learner_leaf),
        json.dumps(ca.to_redacted_dict()),
        json.dumps(learner_leaf.to_redacted_dict()),
        json.dumps(written.to_redacted_dict()),
    ):
        assert marker not in rendered
        assert key_body_snippet not in rendered
        assert ca_key_snippet not in rendered

    # Redaction helper scrubs PEM private keys while keeping surrounding text.
    raw_log = "before\n" + learner_leaf.key_pem.decode("ascii") + "\nafter"
    redacted = redact_pem_secrets(raw_log)
    assert marker not in redacted
    assert key_body_snippet not in redacted
    assert "before" in redacted and "after" in redacted and "<REDACTED_PRIVATE_KEY>" in redacted


def test_reloadable_tls_files_hot_reload_and_atomic_rollback(tmp_path):
    ca = RunCa.create("run-rot")
    leaf_v1 = ca.issue_leaf("syncer", "actor")
    written = leaf_v1.write_files(tmp_path / "tls", prefix="syncer")

    loader = ReloadableTlsFiles(
        ca_path=written.ca_path,
        cert_path=written.cert_path,
        key_path=written.key_path,
        expected_run_id="run-rot",
        expected_role="syncer",
        expected_member_id="actor",
        server_side=True,
    )
    assert loader.generation == 1
    assert loader.cert_sha256 == leaf_v1.cert_sha256
    assert loader.reload_if_changed() is False

    # Rotate to a fresh leaf cert signed by the same CA.
    leaf_v2 = ca.issue_leaf("syncer", "actor")
    leaf_v2.write_files(tmp_path / "tls", prefix="syncer")
    assert loader.reload_if_changed() is True
    assert loader.generation == 2
    assert loader.cert_sha256 == leaf_v2.cert_sha256
    assert loader.cert_sha256 != leaf_v1.cert_sha256
    assert "key_redacted" in loader.to_redacted_dict()

    # Corrupt key write must fail validation and keep the active v2 snapshot intact.
    prev_ctx = loader.ssl_context
    write_secret_file(written.key_path, leaf_v1.key_pem, mode=0o600)
    with pytest.raises(TlsVerificationError):
        loader.reload_if_changed()
    assert loader.generation == 2
    assert loader.cert_sha256 == leaf_v2.cert_sha256
    assert loader.ssl_context is prev_ctx


def test_real_tls13_mtls_handshake_same_run_vs_cross_run(tmp_path):
    ca_a = RunCa.create("run-live-a")
    ca_b = RunCa.create("run-live-b")
    server_leaf = ca_a.issue_leaf("syncer", "actor")
    client_ok = ca_a.issue_leaf("learner", 0)
    client_other_run = ca_b.issue_leaf("learner", 0)

    srv_files = server_leaf.write_files(tmp_path / "srv", prefix="syncer")
    cli_ok_files = client_ok.write_files(tmp_path / "cli-ok", prefix="learner-0")
    cli_bad_files = client_other_run.write_files(tmp_path / "cli-bad", prefix="learner-0")

    srv_ctx = build_ssl_context(
        ca_path=srv_files.ca_path,
        cert_path=srv_files.cert_path,
        key_path=srv_files.key_path,
        server_side=True,
    )
    cli_ok_ctx = build_ssl_context(
        ca_path=cli_ok_files.ca_path,
        cert_path=cli_ok_files.cert_path,
        key_path=cli_ok_files.key_path,
        server_side=False,
    )
    cli_bad_ctx = build_ssl_context(
        ca_path=cli_ok_files.ca_path,
        cert_path=cli_bad_files.cert_path,
        key_path=cli_bad_files.key_path,
        server_side=False,
    )

    server_name = default_syncer_server_name("run-live-a")
    assert server_name in server_leaf.dns_names

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    errors: list[Exception] = []

    def _serve_two():
        for _ in range(2):
            conn, _ = listener.accept()
            try:
                with srv_ctx.wrap_socket(conn, server_side=True) as tls_conn:
                    assert tls_conn.version() == "TLSv1.3"
                    data = tls_conn.recv(16)
                    tls_conn.sendall(b"ok:" + data)
            except Exception as exc:
                errors.append(exc)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    thread = threading.Thread(target=_serve_two, daemon=True)
    thread.start()
    try:
        # Same-run client succeeds over TLS 1.3.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
            with cli_ok_ctx.wrap_socket(raw, server_hostname=server_name) as tls_sock:
                assert tls_sock.version() == "TLSv1.3"
                tls_sock.sendall(b"ping")
                assert tls_sock.recv(16) == b"ok:ping"

        # Different-run client is rejected during the TLS handshake.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
            with pytest.raises(OSError):
                with cli_bad_ctx.wrap_socket(raw, server_hostname=server_name) as tls_sock:
                    tls_sock.sendall(b"ping")
                    tls_sock.recv(16)
    finally:
        thread.join(timeout=5)
        listener.close()

    assert len(errors) == 1


def test_invalid_ttl_and_algorithm_rejected():
    with pytest.raises(TlsPkiError):
        RunCa.create("run-x", ttl_seconds=0)
    with pytest.raises(TlsPkiError):
        RunCa.create("run-x", algorithm="rsa-1024")
    ca = RunCa.create("run-x")
    with pytest.raises(TlsPkiError):
        ca.issue_leaf("learner", 0, ttl_seconds=0)
    with pytest.raises(TlsPkiError):
        ca.issue_leaf("learner", 0, server_auth=False, client_auth=False)
