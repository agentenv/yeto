//! Integration tests for `yeto-fabric` `--outer-transport ws` and `ws-relay`:
//! - Strict <= 64 KiB binary frame chunking
//! - RFC 6455 Ping/Pong keepalive (both periodic client Ping and server-initiated Ping)
//! - HTTP 401 (Bearer token / Cookie) and 403 (allow-file) rejection
//! - Dynamic allow-file hot-reload without restarting the relay
//! - End-to-end `gateway --outer-transport ws` + `agent --outer-transport ws` with inner TLS 1.3 mTLS + Yamux

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use futures::{SinkExt, StreamExt};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::{TlsAcceptor, TlsConnector};
use tokio_tungstenite::tungstenite::Message;

use yeto_net_common::identity::{format_identity_uri, PeerRole};
use yeto_net_common::tls::{
    build_mtls_client_config, build_mtls_server_config, TlsMaterialPaths,
};

use yeto_fabric::agent::{AgentConfig, RunningAgent};
use yeto_fabric::channel::{ChannelClass, FabricChannel, StreamRequest};
use yeto_fabric::gateway::{GatewayConfig, RunningGateway};
use yeto_fabric::protocol::ServiceSpec;
use yeto_fabric::ws::{
    connect_ws_stream, OuterTransport, RunningWsRelay, WsClientConfig, WsHandshakeRefusedError,
    WsRelayConfig, WsServerAuthConfig, DEFAULT_WS_FRAME_BYTES,
};

fn unique_temp_path(label: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "yeto-fabric-ws-{label}-{}-{nanos}-{n}",
        std::process::id()
    ))
}

async fn start_echo_service() -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let _ = sock.set_nodelay(true);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 64 * 1024];
                loop {
                    match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if sock.write_all(&buf[..n]).await.is_err() {
                                break;
                            }
                        }
                    }
                }
            });
        }
    });
    (addr, handle)
}

#[tokio::test]
async fn ws_stream_enforces_64kib_binary_framing() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server_task = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
        let mut frame_sizes = Vec::new();
        let mut collected = Vec::new();
        while let Some(msg) = ws.next().await {
            match msg.unwrap() {
                Message::Binary(data) => {
                    frame_sizes.push(data.len());
                    collected.extend_from_slice(&data);
                }
                Message::Close(_) => break,
                _ => {}
            }
        }
        (frame_sizes, collected)
    });

    let mut cfg = WsClientConfig::new(format!("ws://{addr}/"));
    cfg.max_frame_bytes = DEFAULT_WS_FRAME_BYTES;
    cfg.ping_interval = None;
    let mut client = connect_ws_stream(&cfg).await.unwrap();
    let stats = client.stats();

    let payload: Vec<u8> = (0..(512 * 1024 + 1234))
        .map(|i| ((i * 31) % 251) as u8)
        .collect();
    let expected_sha = Sha256::digest(&payload);

    client.write_all(&payload).await.unwrap();
    client.shutdown().await.unwrap();

    let (frame_sizes, received) = tokio::time::timeout(Duration::from_secs(10), server_task)
        .await
        .unwrap()
        .unwrap();

    assert!(
        frame_sizes.len() >= 9,
        "expected >= 9 frames for 512 KiB + 1234 B, got {}",
        frame_sizes.len()
    );
    for &sz in &frame_sizes {
        assert!(
            sz > 0 && sz <= DEFAULT_WS_FRAME_BYTES,
            "frame size {sz} exceeded 64 KiB cap"
        );
    }
    assert!(stats.max_frame_tx_seen.load(Ordering::Relaxed) <= DEFAULT_WS_FRAME_BYTES);
    assert_eq!(received.len(), payload.len());
    assert_eq!(Sha256::digest(&received), expected_sha);
}

#[tokio::test]
async fn ws_stream_handles_rfc6455_ping_pong_keepalive() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server_task = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();

        // 1. Server sends an explicit Ping and verifies client replies with matching Pong.
        let probe = Bytes::from_static(b"keepalive-probe-42");
        ws.send(Message::Ping(probe.clone())).await.unwrap();

        let mut got_expected_pong = false;
        let mut client_pings_seen = 0usize;

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_millis(500), ws.next()).await {
                Ok(Some(Ok(Message::Pong(p)))) => {
                    if p == probe {
                        got_expected_pong = true;
                    }
                }
                Ok(Some(Ok(Message::Ping(p)))) => {
                    client_pings_seen += 1;
                    ws.send(Message::Pong(p)).await.unwrap();
                    if got_expected_pong && client_pings_seen >= 2 {
                        break;
                    }
                }
                Ok(Some(Ok(Message::Close(_)))) | Ok(None) => break,
                _ => {}
            }
        }
        (got_expected_pong, client_pings_seen)
    });

    let mut cfg = WsClientConfig::new(format!("ws://{addr}/"));
    cfg.ping_interval = Some(Duration::from_millis(60));
    let mut client = connect_ws_stream(&cfg).await.unwrap();
    let stats = client.stats();

    let (got_expected_pong, client_pings_seen) = server_task.await.unwrap();
    assert!(got_expected_pong, "client failed to echo server Ping as Pong");
    assert!(
        client_pings_seen >= 2,
        "expected >= 2 periodic client Pings, got {client_pings_seen}"
    );

    // Wait briefly for the final Pong to be observed by client reader task.
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(stats.pings_received.load(Ordering::Relaxed) >= 1);
    assert!(stats.pings_sent.load(Ordering::Relaxed) >= 2);
    assert!(stats.pongs_received.load(Ordering::Relaxed) >= 2);

    let _ = client.shutdown().await;
}

#[tokio::test]
async fn ws_relay_enforces_401_403_and_allow_file_hot_reload() {
    let (echo_addr, echo_task) = start_echo_service().await;
    let allow_file = unique_temp_path("allow");
    std::fs::write(&allow_file, "# empty initially\n").unwrap();

    let mut relay_cfg = WsRelayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        allow_file.clone(),
    );
    relay_cfg.auth_token = Some("super-secret-token".to_string());
    relay_cfg.required_cookie = Some("gardengate_port=cookie-val-1".to_string());
    relay_cfg.ping_interval = Some(Duration::from_secs(15));

    let relay = RunningWsRelay::start(relay_cfg).await.unwrap();
    let base_url = format!("ws://{}/relay", relay.listen_addr);

    // 0. Plain HTTP GET returns 200 OK health response.
    {
        let mut raw = TcpStream::connect(relay.listen_addr).await.unwrap();
        raw.write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut resp = String::new();
        raw.read_to_string(&mut resp).await.unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "unexpected response: {resp}");
        assert!(resp.contains("yeto-fabric-ws-relay"));
    }

    // 1. Missing bearer token -> 401 Unauthorized.
    {
        let mut cfg = WsClientConfig::new(base_url.clone());
        cfg.target = Some(echo_addr.to_string());
        cfg.cookie = Some("gardengate_port=cookie-val-1".to_string());
        let err = connect_ws_stream(&cfg).await.err().expect("expected 401");
        let refused = err
            .downcast_ref::<WsHandshakeRefusedError>()
            .expect("expected WsHandshakeRefusedError");
        assert_eq!(refused.status, 401);
    }

    // 2. Wrong cookie -> 401 Unauthorized.
    {
        let mut cfg = WsClientConfig::new(base_url.clone());
        cfg.target = Some(echo_addr.to_string());
        cfg.auth_token = Some("super-secret-token".to_string());
        cfg.cookie = Some("gardengate_port=wrong-cookie".to_string());
        let err = connect_ws_stream(&cfg).await.err().expect("expected 401");
        let refused = err
            .downcast_ref::<WsHandshakeRefusedError>()
            .expect("expected WsHandshakeRefusedError");
        assert_eq!(refused.status, 401);
    }

    // 3. Valid auth, but target not in allow-file -> 403 Forbidden.
    {
        let mut cfg = WsClientConfig::new(base_url.clone());
        cfg.target = Some(echo_addr.to_string());
        cfg.auth_token = Some("super-secret-token".to_string());
        cfg.cookie = Some("gardengate_port=cookie-val-1".to_string());
        let err = connect_ws_stream(&cfg).await.err().expect("expected 403");
        let refused = err
            .downcast_ref::<WsHandshakeRefusedError>()
            .expect("expected WsHandshakeRefusedError");
        assert_eq!(refused.status, 403);
    }

    // 4. Hot-reload allow-file (add echo_addr without restarting relay) -> succeeds!
    std::fs::write(&allow_file, format!("{echo_addr}\n")).unwrap();
    {
        let mut cfg = WsClientConfig::new(base_url.clone());
        cfg.target = Some(echo_addr.to_string());
        cfg.auth_token = Some("super-secret-token".to_string());
        cfg.cookie = Some("extra=1; gardengate_port=cookie-val-1".to_string());
        let mut stream = connect_ws_stream(&cfg).await.unwrap();
        let payload = vec![0x5Au8; 192 * 1024];
        stream.write_all(&payload).await.unwrap();
        let mut echoed = vec![0u8; payload.len()];
        stream.read_exact(&mut echoed).await.unwrap();
        assert_eq!(echoed, payload);
        stream.shutdown().await.unwrap();
    }

    // 5. Hot-reload allow-file (remove echo_addr) -> immediately returns 403 again!
    std::fs::write(&allow_file, "127.0.0.1:1\n").unwrap();
    {
        let mut cfg = WsClientConfig::new(base_url.clone());
        cfg.target = Some(echo_addr.to_string());
        cfg.auth_token = Some("super-secret-token".to_string());
        cfg.cookie = Some("gardengate_port=cookie-val-1".to_string());
        let err = connect_ws_stream(&cfg).await.err().expect("expected 403 after removal");
        let refused = err
            .downcast_ref::<WsHandshakeRefusedError>()
            .expect("expected WsHandshakeRefusedError");
        assert_eq!(refused.status, 403);
    }

    // 6. Allowed target with unreachable port -> 502 Bad Gateway.
    {
        let closed_listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let dead_addr = closed_listener.local_addr().unwrap();
        drop(closed_listener);
        std::fs::write(&allow_file, format!("{dead_addr}\n")).unwrap();

        let mut cfg = WsClientConfig::new(base_url);
        cfg.target = Some(dead_addr.to_string());
        cfg.auth_token = Some("super-secret-token".to_string());
        cfg.cookie = Some("gardengate_port=cookie-val-1".to_string());
        let err = connect_ws_stream(&cfg).await.err().expect("expected 502");
        let refused = err
            .downcast_ref::<WsHandshakeRefusedError>()
            .expect("expected WsHandshakeRefusedError");
        assert_eq!(refused.status, 502);
    }

    relay.shutdown().await;
    echo_task.abort();
    let _ = std::fs::remove_file(&allow_file);
}

struct TestPki {
    run_id: String,
    ca_cert: rcgen::Certificate,
    ca_key: rcgen::KeyPair,
    ca_pem: Vec<u8>,
}

impl TestPki {
    fn new(run_id: &str) -> Self {
        let mut params = rcgen::CertificateParams::default();
        params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Constrained(0));
        params.key_usages = vec![
            rcgen::KeyUsagePurpose::KeyCertSign,
            rcgen::KeyUsagePurpose::CrlSign,
        ];
        params
            .distinguished_name
            .push(rcgen::DnType::CommonName, format!("yeto-run-ca-{run_id}"));
        let ca_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
        let ca_cert = params.self_signed(&ca_key).unwrap();
        let ca_pem = ca_cert.pem().into_bytes();
        Self {
            run_id: run_id.to_string(),
            ca_cert,
            ca_key,
            ca_pem,
        }
    }

    fn issue(&self, role: &PeerRole, dns: &[&str]) -> (Vec<u8>, Vec<u8>) {
        let uri = format_identity_uri(&self.run_id, role).unwrap();
        let mut params = rcgen::CertificateParams::default();
        params.is_ca = rcgen::IsCa::NoCa;
        params.extended_key_usages = vec![
            rcgen::ExtendedKeyUsagePurpose::ServerAuth,
            rcgen::ExtendedKeyUsagePurpose::ClientAuth,
        ];
        params.subject_alt_names = vec![rcgen::SanType::URI(uri.try_into().unwrap())];
        for name in dns {
            params
                .subject_alt_names
                .push(rcgen::SanType::DnsName((*name).try_into().unwrap()));
        }
        let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
        let cert = params
            .signed_by(&key, &self.ca_cert, &self.ca_key)
            .unwrap();
        (cert.pem().into_bytes(), key.serialize_pem().into_bytes())
    }

    fn gateway_acceptor(&self, gw_id: &str) -> TlsAcceptor {
        let (cert, key) = self.issue(&PeerRole::FabricGateway(gw_id.into()), &["localhost"]);
        TlsAcceptor::from(build_mtls_server_config(&self.ca_pem, &cert, &key).unwrap())
    }

    fn client_connector(&self, role: &PeerRole) -> TlsConnector {
        let (cert, key) = self.issue(role, &[]);
        TlsConnector::from(build_mtls_client_config(&self.ca_pem, &cert, &key).unwrap())
    }
}

#[tokio::test]
async fn gateway_and_agent_outer_transport_ws_with_inner_mtls_yamux() {
    let pki = TestPki::new("run-ws-outer");
    let (echo_addr, echo_task) = start_echo_service().await;
    let allow_file = unique_temp_path("gw-allow");
    std::fs::write(&allow_file, "node-ws-1\n").unwrap();

    let dummy_tls = TlsMaterialPaths {
        ca_path: PathBuf::new(),
        cert_path: PathBuf::new(),
        key_path: PathBuf::new(),
        expected_run_id: Some("run-ws-outer".to_string()),
    };

    let mut gw_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls.clone(),
    );
    gw_cfg.outer_transport = OuterTransport::Ws;
    gw_cfg.drain_timeout = Duration::from_secs(5);
    gw_cfg.ws_auth = WsServerAuthConfig {
        allow_file: Some(allow_file.clone()),
        auth_token: Some("gw-bearer-123".to_string()),
        auth_token_file: None,
        required_cookie: Some("gardengate_port=ws-outer-cookie".to_string()),
        require_host_port_target: false,
    };

    let gw = RunningGateway::start_with_tls(
        gw_cfg,
        pki.gateway_acceptor("gw-ws"),
        Some("run-ws-outer".to_string()),
    )
    .await
    .unwrap();

    // Unauthorized WS probe against gateway returns 401.
    {
        let mut bad = WsClientConfig::new(format!("ws://{}/", gw.listen_addr));
        bad.target = Some("node-ws-1".to_string());
        let err = connect_ws_stream(&bad).await.err().expect("expected 401");
        assert_eq!(
            err.downcast_ref::<WsHandshakeRefusedError>().unwrap().status,
            401
        );
    }

    // Start agent over `--outer-transport ws` with Bearer + Cookie + allowed target.
    let mut ws_client = WsClientConfig::new(format!("ws://{}/", gw.listen_addr));
    ws_client.target = Some("node-ws-1".to_string());
    ws_client.auth_token = Some("gw-bearer-123".to_string());
    ws_client.cookie = Some("gardengate_port=ws-outer-cookie".to_string());

    let mut agent_cfg = AgentConfig::with_defaults(
        gw.listen_addr.to_string(),
        "localhost".to_string(),
        dummy_tls,
        "node-ws-1".to_string(),
        "run-ws-outer".to_string(),
        vec![ServiceSpec {
            name: "echo".to_string(),
            local_addr: echo_addr.to_string(),
            class: ChannelClass::Bulk,
        }],
    );
    agent_cfg.outer_transport = OuterTransport::Ws;
    agent_cfg.drain_timeout = Duration::from_secs(5);
    agent_cfg.ws_client = Some(ws_client);
    agent_cfg.control_conns = 1;
    agent_cfg.bulk_conns = 2;

    let agent = RunningAgent::start_with_connector(
        agent_cfg,
        pki.client_connector(&PeerRole::FabricNode("node-ws-1".to_string())),
    )
    .await
    .unwrap();

    assert!(
        agent.wait_until_connected(1, 2, Duration::from_secs(10)).await,
        "agent failed to connect over WS outer transport + inner mTLS"
    );

    let stream = gw
        .core
        .open_stream(StreamRequest {
            node_id: "node-ws-1".to_string(),
            service: "echo".to_string(),
            class: ChannelClass::Bulk,
            metadata: BTreeMap::new(),
        })
        .await
        .unwrap();

    // Transfer 2 MiB through WS outer (64 KiB frames) + inner TLS 1.3 mTLS + Yamux.
    let payload: Vec<u8> = (0..(2 * 1024 * 1024))
        .map(|i| ((i * 17 + 5) & 0xFF) as u8)
        .collect();
    let expected_sha = Sha256::digest(&payload);

    let write_payload = payload.clone();
    let (mut r, mut w) = tokio::io::split(stream);
    let writer = tokio::spawn(async move {
        w.write_all(&write_payload).await.unwrap();
        w.shutdown().await.unwrap();
    });

    let mut received = vec![0u8; payload.len()];
    r.read_exact(&mut received).await.unwrap();
    writer.await.unwrap();
    drop(r);

    assert_eq!(Sha256::digest(&received), expected_sha);

    agent.graceful_shutdown().await;
    gw.graceful_shutdown().await;
    echo_task.abort();
    let _ = std::fs::remove_file(&allow_file);
}

#[tokio::test]
async fn ws_over_https_wss_with_custom_ca_and_bearer_auth() {
    use rustls::ServerConfig;
    use std::sync::Arc;
    use yeto_net_common::tls::{load_certs_from_pem, load_private_key_from_pem};

    let pki = TestPki::new("run-wss");
    let (cert_pem, key_pem) = pki.issue(&PeerRole::FabricGateway("wss-gw".into()), &["localhost"]);
    let ca_file = unique_temp_path("wss-ca.pem");
    std::fs::write(&ca_file, &pki.ca_pem).unwrap();

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let server_tls = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            load_certs_from_pem(&cert_pem).unwrap(),
            load_private_key_from_pem(&key_pem).unwrap(),
        )
        .unwrap();
    let acceptor = TlsAcceptor::from(Arc::new(server_tls));

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();

    let server_task = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let tls_stream = acceptor.accept(tcp).await.unwrap();
        let mut seen_auth = None;
        let ws = tokio_tungstenite::accept_hdr_async(
            tls_stream,
            |req: &tokio_tungstenite::tungstenite::handshake::server::Request,
             resp: tokio_tungstenite::tungstenite::handshake::server::Response| {
                seen_auth = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                Ok(resp)
            },
        )
        .await
        .unwrap();
        let mut ws_stream = yeto_fabric::ws::WsByteStream::from_ws(ws, DEFAULT_WS_FRAME_BYTES, None);
        let mut buf = vec![0u8; 64 * 1024];
        let n = ws_stream.read(&mut buf).await.unwrap();
        ws_stream.write_all(&buf[..n]).await.unwrap();
        ws_stream.shutdown().await.unwrap();
        seen_auth
    });

    let mut cfg = WsClientConfig::new(format!("https://localhost:{port}/yeto"));
    cfg.target = Some("192.0.2.7:22".to_string());
    cfg.auth_token = Some("wss-bearer-tok".to_string());
    cfg.ca_path = Some(ca_file.clone());
    cfg.ping_interval = None;

    let mut client = connect_ws_stream(&cfg).await.unwrap();
    client.write_all(b"hello-over-wss").await.unwrap();
    let mut reply = vec![0u8; 14];
    client.read_exact(&mut reply).await.unwrap();
    assert_eq!(&reply, b"hello-over-wss");
    client.shutdown().await.unwrap();

    let seen_auth = server_task.await.unwrap();
    assert_eq!(seen_auth.as_deref(), Some("Bearer wss-bearer-tok"));
    let _ = std::fs::remove_file(&ca_file);
}
