//! Integration tests for `yeto-fabric` covering:
//! - mTLS registration authentication & cross-node_id impersonation rejection
//! - Physically isolated `control` vs `bulk` pools without head-of-line blocking
//! - Per-stream slow-consumer backpressure without starving sibling streams
//! - Explicit Pre-Dispatch `NonDelivery` (API + HTTP `X-Yeto-Non-Delivery: 1`)
//! - Zero-interruption graceful drain, rolling upgrade, and `/healthz` `503 Draining`
//! - Disconnect -> immediate `NonDelivery` -> automatic jittered-backoff reconnect
//! - `0600` Unix bridge socket permissions and full-duplex SHA-256 verification

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream, UnixStream};
use tokio::sync::Notify;
use tokio_rustls::{TlsAcceptor, TlsConnector};

use yeto_net_common::identity::{format_identity_uri, PeerRole};
use yeto_net_common::tls::{
    build_mtls_client_config, build_mtls_server_config, TlsMaterialPaths,
};

use yeto_fabric::agent::{AgentConfig, RunningAgent};
use yeto_fabric::channel::{ChannelClass, FabricChannel, OpenStreamError, StreamRequest};
use yeto_fabric::gateway::{GatewayConfig, RunningGateway};
use yeto_fabric::protocol::{
    read_json_frame, write_json_frame, BridgeOpenRequest, BridgeOpenResponse, RegisterAck,
    RegisterRequest, ServiceSpec, FABRIC_PROTO_VERSION, MAX_CONTROL_FRAME_BYTES,
    MAX_REGISTER_FRAME_BYTES,
};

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

fn dummy_tls(run_id: &str) -> TlsMaterialPaths {
    TlsMaterialPaths {
        ca_path: PathBuf::new(),
        cert_path: PathBuf::new(),
        key_path: PathBuf::new(),
        expected_run_id: Some(run_id.to_string()),
    }
}

async fn http_request(addr: SocketAddr, raw_req: &str) -> String {
    let mut sock = TcpStream::connect(addr).await.unwrap();
    sock.write_all(raw_req.as_bytes()).await.unwrap();
    let mut resp = Vec::new();
    sock.read_to_end(&mut resp).await.unwrap();
    String::from_utf8_lossy(&resp).into_owned()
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
                let _ = sock.shutdown().await;
            });
        }
    });
    (addr, handle)
}

#[tokio::test]
async fn registration_auth_rejects_impersonation_wrong_role_and_foreign_ca() {
    let pki_a = TestPki::new("run-auth");
    let pki_b = TestPki::new("run-other");

    let gw_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls("run-auth"),
    );
    let gw = RunningGateway::start_with_tls(
        gw_cfg,
        pki_a.gateway_acceptor("gw-1"),
        Some("run-auth".into()),
    )
    .await
    .unwrap();

    // 1. Node A certificate attempting to register as "node-b" is rejected.
    {
        let connector = pki_a.client_connector(&PeerRole::FabricNode("node-a".into()));
        let tcp = TcpStream::connect(gw.listen_addr).await.unwrap();
        let mut tls = connector
            .connect("localhost".try_into().unwrap(), tcp)
            .await
            .unwrap();
        let spoof = RegisterRequest {
            proto: FABRIC_PROTO_VERSION,
            run_id: "run-auth".into(),
            node_id: "node-b".into(),
            pool_class: ChannelClass::Control,
            conn_id: "spoof-1".into(),
            services: vec![ServiceSpec {
                name: "echo".into(),
                local_addr: "127.0.0.1:9999".into(),
                class: ChannelClass::Control,
            }],
            drain_capable: true,
        };
        write_json_frame(&mut tls, &spoof, MAX_REGISTER_FRAME_BYTES)
            .await
            .unwrap();
        let ack: RegisterAck = read_json_frame(&mut tls, MAX_REGISTER_FRAME_BYTES)
            .await
            .unwrap();
        assert!(!ack.ok);
        assert!(
            ack.error
                .as_deref()
                .unwrap_or("")
                .contains("impersonation"),
            "expected impersonation rejection, got {:?}",
            ack.error
        );
        assert!(gw.core.node_health("node-b").is_none());
    }

    // 2. Learner role certificate cannot register as a fabric node.
    {
        let connector = pki_a.client_connector(&PeerRole::Learner(7));
        let tcp = TcpStream::connect(gw.listen_addr).await.unwrap();
        let mut tls = connector
            .connect("localhost".try_into().unwrap(), tcp)
            .await
            .unwrap();
        let req = RegisterRequest {
            proto: FABRIC_PROTO_VERSION,
            run_id: "run-auth".into(),
            node_id: "7".into(),
            pool_class: ChannelClass::Bulk,
            conn_id: "learner-1".into(),
            services: vec![],
            drain_capable: true,
        };
        write_json_frame(&mut tls, &req, MAX_REGISTER_FRAME_BYTES)
            .await
            .unwrap();
        let ack: RegisterAck = read_json_frame(&mut tls, MAX_REGISTER_FRAME_BYTES)
            .await
            .unwrap();
        assert!(!ack.ok);
        assert!(ack
            .error
            .as_deref()
            .unwrap_or("")
            .contains("not permitted"));
    }

    // 3. Certificate signed by another run's CA is rejected at TLS handshake.
    {
        let foreign_cert_connector = {
            let (cert, key) = pki_b.issue(&PeerRole::FabricNode("node-a".into()), &[]);
            TlsConnector::from(build_mtls_client_config(&pki_a.ca_pem, &cert, &key).unwrap())
        };
        let tcp = TcpStream::connect(gw.listen_addr).await.unwrap();
        let res = foreign_cert_connector
            .connect("localhost".try_into().unwrap(), tcp)
            .await;
        if let Ok(mut stream) = res {
            let mut b = [0u8; 1];
            let read_res = stream.read(&mut b).await;
            assert!(read_res.is_err() || read_res.unwrap() == 0);
        }
    }

    // 4. Plaintext connection is rejected cleanly (TLS fatal alert + close).
    {
        let mut raw = TcpStream::connect(gw.listen_addr).await.unwrap();
        let _ = raw.write_all(b"GET / HTTP/1.1\r\n\r\n").await;
        let mut buf = Vec::new();
        let res = tokio::time::timeout(Duration::from_secs(2), raw.read_to_end(&mut buf)).await;
        assert!(res.is_ok(), "gateway must close plaintext connection promptly");
        // Either closed immediately or returned a TLS Alert record (content type 0x15) then closed.
        assert!(
            buf.is_empty() || buf[0] == 0x15,
            "unexpected non-TLS response bytes to plaintext client: {buf:?}"
        );
        assert_eq!(gw.core.metrics_snapshot().nodes_online, 0);
    }

    gw.graceful_shutdown().await;
}

#[tokio::test]
async fn dual_pool_isolation_keeps_control_low_latency_under_bulk_saturation() {
    let pki = TestPki::new("run-dual");
    let (echo_addr, echo_task) = start_echo_service().await;

    // Sink service for bulk load.
    let sink_listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let sink_addr = sink_listener.local_addr().unwrap();
    let sink_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = sink_listener.accept().await {
            let _ = sock.set_nodelay(true);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 256 * 1024];
                let mut total = 0u64;
                loop {
                    match sock.read(&mut buf).await {
                        Ok(0) => break,
                        Ok(n) => total += n as u64,
                        Err(_) => return,
                    }
                }
                let _ = sock.write_all(&total.to_be_bytes()).await;
            });
        }
    });

    let gw_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls("run-dual"),
    );
    let gw = RunningGateway::start_with_tls(
        gw_cfg,
        pki.gateway_acceptor("gw-dual"),
        Some("run-dual".into()),
    )
    .await
    .unwrap();

    let mut ag_cfg = AgentConfig::with_defaults(
        gw.listen_addr.to_string(),
        "localhost".into(),
        dummy_tls("run-dual"),
        "node-dual".into(),
        "run-dual".into(),
        vec![
            ServiceSpec {
                name: "bulk-sink".into(),
                local_addr: sink_addr.to_string(),
                class: ChannelClass::Bulk,
            },
            ServiceSpec {
                name: "ctrl-echo".into(),
                local_addr: echo_addr.to_string(),
                class: ChannelClass::Control,
            },
        ],
    );
    ag_cfg.control_conns = 1;
    ag_cfg.bulk_conns = 2;

    let agent = RunningAgent::start_with_connector(
        ag_cfg,
        pki.client_connector(&PeerRole::FabricNode("node-dual".into())),
    )
    .await
    .unwrap();
    assert!(
        agent
            .wait_until_connected(1, 2, Duration::from_secs(5))
            .await
    );

    // Launch heavy 64 MiB bulk transfer concurrently with control probes.
    let bulk_bytes: u64 = 64 * 1024 * 1024;
    let core_bulk = Arc::clone(&gw.core);
    let bulk_task = tokio::spawn(async move {
        let mut s = core_bulk
            .open_stream(StreamRequest {
                node_id: "node-dual".into(),
                service: "bulk-sink".into(),
                class: ChannelClass::Bulk,
                metadata: BTreeMap::new(),
            })
            .await
            .unwrap();
        let chunk = vec![0x5Au8; 256 * 1024];
        let mut rem = bulk_bytes;
        while rem > 0 {
            let n = (rem as usize).min(chunk.len());
            s.write_all(&chunk[..n]).await.unwrap();
            rem -= n as u64;
        }
        s.shutdown().await.unwrap();
        let mut ack = [0u8; 8];
        s.read_exact(&mut ack).await.unwrap();
        assert_eq!(u64::from_be_bytes(ack), bulk_bytes);
    });

    let mut ctrl_stream = gw
        .core
        .open_stream(StreamRequest {
            node_id: "node-dual".into(),
            service: "ctrl-echo".into(),
            class: ChannelClass::Control,
            metadata: BTreeMap::new(),
        })
        .await
        .unwrap();

    let mut rtts_ms = Vec::new();
    for seq in 0u64..20 {
        let t0 = Instant::now();
        ctrl_stream.write_all(&seq.to_be_bytes()).await.unwrap();
        let mut resp = [0u8; 8];
        ctrl_stream.read_exact(&mut resp).await.unwrap();
        assert_eq!(u64::from_be_bytes(resp), seq);
        rtts_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    drop(ctrl_stream);
    bulk_task.await.unwrap();

    rtts_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50_ms = rtts_ms[rtts_ms.len() / 2];
    assert!(
        p50_ms < 50.0,
        "control pool p50 RTT ({p50_ms:.2} ms) should stay low during bulk saturation"
    );

    let snap = gw.core.metrics_snapshot();
    assert!(snap.bulk_bytes_tx >= bulk_bytes);
    assert!(snap.control_bytes_tx >= 20 * 8);
    assert!(snap.control_bytes_rx >= 20 * 8);

    agent.graceful_shutdown().await;
    gw.graceful_shutdown().await;
    echo_task.abort();
    sink_task.abort();
}

#[tokio::test]
async fn slow_consumer_triggers_per_stream_backpressure_without_blocking_sibling() {
    let pki = TestPki::new("run-bp");
    let (echo_addr, echo_task) = start_echo_service().await;

    // Paused consumer: accepts TCP connection and refuses to read until `release` fires.
    let release = Arc::new(Notify::new());
    let released_flag = Arc::new(AtomicBool::new(false));
    let paused_listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let paused_addr = paused_listener.local_addr().unwrap();
    let rel_c = Arc::clone(&release);
    let rel_flag_c = Arc::clone(&released_flag);
    let paused_task = tokio::spawn(async move {
        if let Ok((mut sock, _)) = paused_listener.accept().await {
            if !rel_flag_c.load(Ordering::Acquire) {
                rel_c.notified().await;
            }
            let mut buf = vec![0u8; 64 * 1024];
            let mut total = 0u64;
            while let Ok(n) = sock.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                total += n as u64;
            }
            let _ = sock.write_all(&total.to_be_bytes()).await;
        }
    });

    let mut gw_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls("run-bp"),
    );
    // Tight connection receive window so per-stream window caps quickly.
    gw_cfg.max_streams_per_conn = 16;
    gw_cfg.max_conn_receive_window = 16 * 256 * 1024;
    let gw = RunningGateway::start_with_tls(
        gw_cfg,
        pki.gateway_acceptor("gw-bp"),
        Some("run-bp".into()),
    )
    .await
    .unwrap();

    // Single bulk connection forces both slow Stream A and fast Stream B onto the
    // exact same underlying Yamux TCP connection.
    let mut ag_cfg = AgentConfig::with_defaults(
        gw.listen_addr.to_string(),
        "localhost".into(),
        dummy_tls("run-bp"),
        "node-bp".into(),
        "run-bp".into(),
        vec![
            ServiceSpec {
                name: "paused".into(),
                local_addr: paused_addr.to_string(),
                class: ChannelClass::Bulk,
            },
            ServiceSpec {
                name: "echo".into(),
                local_addr: echo_addr.to_string(),
                class: ChannelClass::Bulk,
            },
        ],
    );
    ag_cfg.control_conns = 1;
    ag_cfg.bulk_conns = 1;
    ag_cfg.max_streams_per_conn = 16;
    ag_cfg.max_conn_receive_window = 16 * 256 * 1024;

    let agent = RunningAgent::start_with_connector(
        ag_cfg,
        pki.client_connector(&PeerRole::FabricNode("node-bp".into())),
    )
    .await
    .unwrap();
    assert!(
        agent
            .wait_until_connected(1, 1, Duration::from_secs(5))
            .await
    );

    // Open slow Stream A and write until per-stream flow-control window stalls it.
    let mut slow_stream = gw
        .core
        .open_stream(StreamRequest {
            node_id: "node-bp".into(),
            service: "paused".into(),
            class: ChannelClass::Bulk,
            metadata: BTreeMap::new(),
        })
        .await
        .unwrap();

    let stalled = Arc::new(AtomicBool::new(false));
    let stalled_c = Arc::clone(&stalled);
    let slow_writer = tokio::spawn(async move {
        let block = vec![0xCCu8; 64 * 1024];
        let mut written: u64 = 0;
        let mut hit_backpressure = false;
        // Write up to 16 MiB; per-stream credit + kernel socket buffer should stall well before that.
        for _ in 0..256 {
            match tokio::time::timeout(Duration::from_millis(150), slow_stream.write_all(&block))
                .await
            {
                Ok(Ok(())) => written += block.len() as u64,
                Ok(Err(e)) => panic!("unexpected slow stream error: {e}"),
                Err(_) => {
                    hit_backpressure = true;
                    stalled_c.store(true, Ordering::Release);
                    break;
                }
            }
        }
        assert!(
            hit_backpressure,
            "expected slow consumer to engage per-stream backpressure"
        );
        // Finish writing once consumer resumes (Wait until timeout ends by doing final flush/shutdown).
        slow_stream.shutdown().await.unwrap();
        let mut ack = [0u8; 8];
        slow_stream.read_exact(&mut ack).await.unwrap();
        let remote_seen = u64::from_be_bytes(ack);
        assert!(remote_seen >= written);
    });

    // Wait until Stream A is genuinely stalled under backpressure.
    let wait_start = Instant::now();
    while !stalled.load(Ordering::Acquire) {
        assert!(
            wait_start.elapsed() < Duration::from_secs(10),
            "slow stream did not stall in time"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // While Stream A is stalled on the SAME single Yamux connection, open sibling
    // Stream B and verify 1 MiB round-trips cleanly without head-of-line deadlock.
    let mut fast_stream = gw
        .core
        .open_stream(StreamRequest {
            node_id: "node-bp".into(),
            service: "echo".into(),
            class: ChannelClass::Bulk,
            metadata: BTreeMap::new(),
        })
        .await
        .unwrap();

    let payload: Vec<u8> = (0..(1024 * 1024)).map(|i| (i % 251) as u8).collect();
    let expected_hash = Sha256::digest(&payload);
    let (mut fr, mut fw) = tokio::io::split(&mut fast_stream);
    let payload_send = payload.clone();
    let send_fut = async move {
        fw.write_all(&payload_send).await.unwrap();
        fw.shutdown().await.unwrap();
    };
    let recv_fut = async move {
        let mut out = Vec::with_capacity(payload.len());
        fr.read_to_end(&mut out).await.unwrap();
        out
    };
    let (_, received) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(send_fut, recv_fut)
    })
    .await
    .expect("sibling stream must not deadlock while slow stream is stalled");
    assert_eq!(Sha256::digest(&received), expected_hash);
    drop(fast_stream);

    // Release slow consumer and verify Stream A drains cleanly.
    released_flag.store(true, Ordering::Release);
    release.notify_waiters();
    tokio::time::timeout(Duration::from_secs(10), slow_writer)
        .await
        .expect("slow stream should finish once consumer resumes")
        .unwrap();

    let snap = gw.core.metrics_snapshot();
    assert!(
        snap.backpressure_events_total > 0,
        "expected backpressure_events_total > 0, got {}",
        snap.backpressure_events_total
    );

    agent.graceful_shutdown().await;
    gw.graceful_shutdown().await;
    echo_task.abort();
    paused_task.abort();
}

#[tokio::test]
async fn pre_dispatch_non_delivery_http_header_and_unauthorized_semantics() {
    let pki = TestPki::new("run-nd");

    // Simple HTTP 200 backend service on agent side.
    let http_backend = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let backend_addr = http_backend.local_addr().unwrap();
    let backend_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = http_backend.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });

    // Grab a closed port to verify local-dial failure returns Pre-Dispatch NonDelivery.
    let dead_port = {
        let l = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        l.local_addr().unwrap()
    };

    let mut gw_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls("run-nd"),
    );
    gw_cfg.http_forward_addr = Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
    let gw = RunningGateway::start_with_tls(
        gw_cfg,
        pki.gateway_acceptor("gw-nd"),
        Some("run-nd".into()),
    )
    .await
    .unwrap();
    let http_addr = gw.http_forward_addr.unwrap();

    // 1. Offline node -> FabricChannel returns NonDelivery, HTTP returns 503 + X-Yeto-Non-Delivery: 1.
    let err = gw
        .core
        .open_stream(StreamRequest {
            node_id: "offline-node".into(),
            service: "vllm".into(),
            class: ChannelClass::Bulk,
            metadata: BTreeMap::new(),
        })
        .await
        .err()
        .unwrap();
    assert!(matches!(err, OpenStreamError::NonDelivery { .. }));

    let http_resp = http_request(
        http_addr,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Yeto-Node: offline-node\r\nX-Yeto-Service: vllm\r\n\r\n",
    )
    .await;
    assert!(http_resp.starts_with("HTTP/1.1 503"), "resp={http_resp}");
    assert!(
        http_resp.contains("X-Yeto-Non-Delivery: 1"),
        "expected X-Yeto-Non-Delivery: 1 header, got: {http_resp}"
    );

    // 2. Register agent with one healthy service and one dead-port service.
    let ag_cfg = AgentConfig::with_defaults(
        gw.listen_addr.to_string(),
        "localhost".into(),
        dummy_tls("run-nd"),
        "node-nd".into(),
        "run-nd".into(),
        vec![
            ServiceSpec {
                name: "vllm".into(),
                local_addr: backend_addr.to_string(),
                class: ChannelClass::Bulk,
            },
            ServiceSpec {
                name: "dead-svc".into(),
                local_addr: dead_port.to_string(),
                class: ChannelClass::Bulk,
            },
        ],
    );
    let agent = RunningAgent::start_with_connector(
        ag_cfg,
        pki.client_connector(&PeerRole::FabricNode("node-nd".into())),
    )
    .await
    .unwrap();
    assert!(
        agent
            .wait_until_connected(1, 1, Duration::from_secs(5))
            .await
    );

    // 3. Healthy HTTP request succeeds with 200 OK.
    let ok_resp = http_request(
        http_addr,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Yeto-Node: node-nd\r\nX-Yeto-Service: vllm\r\n\r\n",
    )
    .await;
    assert!(ok_resp.starts_with("HTTP/1.1 200 OK"), "resp={ok_resp}");
    assert!(ok_resp.ends_with("\r\n\r\nok"));

    // 4. Non-allowlisted service returns Unauthorized (HTTP 403, NOT non-delivery).
    let unauth_err = gw
        .core
        .open_stream(StreamRequest {
            node_id: "node-nd".into(),
            service: "secret-admin".into(),
            class: ChannelClass::Bulk,
            metadata: BTreeMap::new(),
        })
        .await
        .err()
        .unwrap();
    assert!(matches!(unauth_err, OpenStreamError::Unauthorized { .. }));

    let unauth_http = http_request(
        http_addr,
        "GET / HTTP/1.1\r\nHost: localhost\r\nX-Yeto-Node: node-nd\r\nX-Yeto-Service: secret-admin\r\n\r\n",
    )
    .await;
    assert!(unauth_http.starts_with("HTTP/1.1 403"));
    assert!(!unauth_http.contains("X-Yeto-Non-Delivery: 1"));

    // 5. Dead local backend returns Pre-Dispatch NonDelivery (HTTP 503 + X-Yeto-Non-Delivery: 1).
    let dead_http = http_request(
        http_addr,
        "GET / HTTP/1.1\r\nHost: localhost\r\nX-Yeto-Node: node-nd\r\nX-Yeto-Service: dead-svc\r\n\r\n",
    )
    .await;
    assert!(dead_http.starts_with("HTTP/1.1 503"), "resp={dead_http}");
    assert!(dead_http.contains("X-Yeto-Non-Delivery: 1"));

    agent.graceful_shutdown().await;
    gw.graceful_shutdown().await;
    backend_task.abort();
}

#[tokio::test]
async fn rolling_graceful_drain_preserves_inflight_long_stream_and_routes_new_to_replacement() {
    let pki = TestPki::new("run-drain");

    // Backend 1 (for Agent v1) echoes with tag "v1:" and counts connections.
    let v1_conns = Arc::new(AtomicUsize::new(0));
    let v1_listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let v1_addr = v1_listener.local_addr().unwrap();
    let v1_c = Arc::clone(&v1_conns);
    let v1_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = v1_listener.accept().await {
            v1_c.fetch_add(1, Ordering::Relaxed);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                loop {
                    match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            let mut out = Vec::with_capacity(n + 3);
                            out.extend_from_slice(b"v1:");
                            out.extend_from_slice(&buf[..n]);
                            if sock.write_all(&out).await.is_err() {
                                break;
                            }
                        }
                    }
                }
            });
        }
    });

    // Backend 2 (for Agent v2) echoes with tag "v2:".
    let v2_listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let v2_addr = v2_listener.local_addr().unwrap();
    let v2_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = v2_listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                loop {
                    match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            let mut out = Vec::with_capacity(n + 3);
                            out.extend_from_slice(b"v2:");
                            out.extend_from_slice(&buf[..n]);
                            if sock.write_all(&out).await.is_err() {
                                break;
                            }
                        }
                    }
                }
            });
        }
    });

    let mut gw_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls("run-drain"),
    );
    gw_cfg.admin_addr = Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
    let gw = RunningGateway::start_with_tls(
        gw_cfg,
        pki.gateway_acceptor("gw-drain"),
        Some("run-drain".into()),
    )
    .await
    .unwrap();
    let gw_admin = gw.admin_addr.unwrap();

    // Start Agent v1 with admin endpoint.
    let mut ag1_cfg = AgentConfig::with_defaults(
        gw.listen_addr.to_string(),
        "localhost".into(),
        dummy_tls("run-drain"),
        "node-roll".into(),
        "run-drain".into(),
        vec![ServiceSpec {
            name: "svc".into(),
            local_addr: v1_addr.to_string(),
            class: ChannelClass::Bulk,
        }],
    );
    ag1_cfg.control_conns = 1;
    ag1_cfg.bulk_conns = 1;
    ag1_cfg.admin_addr = Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
    ag1_cfg.drain_timeout = Duration::from_secs(10);
    let ag1 = RunningAgent::start_with_connector(
        ag1_cfg,
        pki.client_connector(&PeerRole::FabricNode("node-roll".into())),
    )
    .await
    .unwrap();
    let ag1_admin = ag1.admin_addr.unwrap();
    assert!(ag1.wait_until_connected(1, 1, Duration::from_secs(5)).await);

    // Healthz is 200 OK before drain.
    let h_ok = http_request(ag1_admin, "GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(h_ok.starts_with("HTTP/1.1 200 OK"), "h_ok={h_ok}");

    // Open an in-flight long stream on Agent v1.
    let mut long_stream = gw
        .core
        .open_stream(StreamRequest {
            node_id: "node-roll".into(),
            service: "svc".into(),
            class: ChannelClass::Bulk,
            metadata: BTreeMap::new(),
        })
        .await
        .unwrap();
    long_stream.write_all(b"part1").await.unwrap();
    let mut r1 = [0u8; 8];
    long_stream.read_exact(&mut r1).await.unwrap();
    assert_eq!(&r1, b"v1:part1");

    // Start replacement Agent v2 for the same node_id.
    let mut ag2_cfg = AgentConfig::with_defaults(
        gw.listen_addr.to_string(),
        "localhost".into(),
        dummy_tls("run-drain"),
        "node-roll".into(),
        "run-drain".into(),
        vec![ServiceSpec {
            name: "svc".into(),
            local_addr: v2_addr.to_string(),
            class: ChannelClass::Bulk,
        }],
    );
    ag2_cfg.control_conns = 1;
    ag2_cfg.bulk_conns = 1;
    let ag2 = RunningAgent::start_with_connector(
        ag2_cfg,
        pki.client_connector(&PeerRole::FabricNode("node-roll".into())),
    )
    .await
    .unwrap();
    assert!(ag2.wait_until_connected(1, 1, Duration::from_secs(5)).await);

    // Trigger POST /drain on Agent v1 while `long_stream` is still active!
    let drain_resp = http_request(ag1_admin, "POST /drain HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(
        drain_resp.starts_with("HTTP/1.1 202"),
        "drain_resp={drain_resp}"
    );

    // Agent v1 /healthz must immediately return 503 Draining.
    let h_drain = http_request(ag1_admin, "GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(
        h_drain.starts_with("HTTP/1.1 503 Draining"),
        "h_drain={h_drain}"
    );

    // Wait briefly for DrainNotice to reach gateway and remove ag1 from active scheduling.
    tokio::time::sleep(Duration::from_millis(100)).await;

    // Every new stream opened during ag1's drain MUST route to Agent v2!
    for idx in 0..5 {
        let mut s = gw
            .core
            .open_stream(StreamRequest {
                node_id: "node-roll".into(),
                service: "svc".into(),
                class: ChannelClass::Bulk,
                metadata: BTreeMap::new(),
            })
            .await
            .unwrap();
        let msg = format!("new-{idx}");
        s.write_all(msg.as_bytes()).await.unwrap();
        let mut resp = vec![0u8; msg.len() + 3];
        s.read_exact(&mut resp).await.unwrap();
        assert_eq!(
            String::from_utf8_lossy(&resp),
            format!("v2:{msg}"),
            "new stream must route to replacement agent v2"
        );
    }

    // Meanwhile, the pre-existing in-flight long stream on Agent v1 continues
    // with ZERO interruption!
    for step in 2..=5 {
        let msg = format!("part{step}");
        long_stream.write_all(msg.as_bytes()).await.unwrap();
        let mut resp = vec![0u8; msg.len() + 3];
        long_stream.read_exact(&mut resp).await.unwrap();
        assert_eq!(String::from_utf8_lossy(&resp), format!("v1:{msg}"));
    }
    long_stream.shutdown().await.unwrap();
    drop(long_stream);

    // Once the in-flight long stream completes, Agent v1 exits gracefully.
    tokio::time::timeout(Duration::from_secs(5), ag1.graceful_shutdown())
        .await
        .expect("agent v1 should complete drain once in-flight stream finishes");

    // Verify gateway /metrics & /nodes endpoints return valid JSON.
    let metrics_resp =
        http_request(gw_admin, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(metrics_resp.starts_with("HTTP/1.1 200 OK"));
    let body = metrics_resp.split("\r\n\r\n").nth(1).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(parsed["role"], "gateway");
    assert_eq!(parsed["draining"], false);

    // Trigger gateway drain: /healthz -> 503 Draining, new open_stream -> immediate NonDelivery.
    let gw_drain =
        http_request(gw_admin, "POST /drain HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(gw_drain.starts_with("HTTP/1.1 202"));
    let gw_h = http_request(gw_admin, "GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(gw_h.starts_with("HTTP/1.1 503 Draining"));
    let nd = gw
        .core
        .open_stream(StreamRequest {
            node_id: "node-roll".into(),
            service: "svc".into(),
            class: ChannelClass::Bulk,
            metadata: BTreeMap::new(),
        })
        .await
        .err()
        .unwrap();
    assert!(matches!(nd, OpenStreamError::NonDelivery { .. }));

    ag2.graceful_shutdown().await;
    gw.graceful_shutdown().await;
    v1_task.abort();
    v2_task.abort();
}

#[tokio::test]
async fn disconnect_returns_immediate_non_delivery_and_agent_reconnects_automatically() {
    let pki = TestPki::new("run-reconn");
    let (echo_addr, echo_task) = start_echo_service().await;

    let gw1_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls("run-reconn"),
    );
    let gw1 = RunningGateway::start_with_tls(
        gw1_cfg,
        pki.gateway_acceptor("gw-r"),
        Some("run-reconn".into()),
    )
    .await
    .unwrap();
    let gw_addr = gw1.listen_addr;

    let mut ag_cfg = AgentConfig::with_defaults(
        gw_addr.to_string(),
        "localhost".into(),
        dummy_tls("run-reconn"),
        "node-reconn".into(),
        "run-reconn".into(),
        vec![ServiceSpec {
            name: "echo".into(),
            local_addr: echo_addr.to_string(),
            class: ChannelClass::Control,
        }],
    );
    ag_cfg.control_conns = 1;
    ag_cfg.bulk_conns = 1;
    ag_cfg.reconnect_base_delay = Duration::from_millis(40);
    ag_cfg.reconnect_max_delay = Duration::from_millis(120);

    let agent = RunningAgent::start_with_connector(
        ag_cfg,
        pki.client_connector(&PeerRole::FabricNode("node-reconn".into())),
    )
    .await
    .unwrap();
    assert!(
        agent
            .wait_until_connected(1, 1, Duration::from_secs(5))
            .await
    );

    // Tear down gateway 1 to simulate network drop.
    gw1.graceful_shutdown().await;
    tokio::time::sleep(Duration::from_millis(180)).await;
    let snap = agent.metrics_snapshot();
    assert!(
        snap.reconnect_total >= 1,
        "expected agent to record reconnect attempts, got {}",
        snap.reconnect_total
    );
    assert!(snap.last_reconnect_reason.is_some());

    // Start gateway 2 on the same address: agent automatically reconnects!
    let gw2_cfg = GatewayConfig::with_defaults(gw_addr, dummy_tls("run-reconn"));
    let gw2 = RunningGateway::start_with_tls(
        gw2_cfg,
        pki.gateway_acceptor("gw-r"),
        Some("run-reconn".into()),
    )
    .await
    .unwrap();

    // Immediately before agent reconnects, verify NonDelivery if not yet registered,
    // then wait for automatic reconnect and verify full stream succeeds.
    assert!(
        agent
            .wait_until_connected(1, 1, Duration::from_secs(5))
            .await,
        "agent did not automatically reconnect to restarted gateway"
    );
    let mut s = gw2
        .core
        .open_stream(StreamRequest {
            node_id: "node-reconn".into(),
            service: "echo".into(),
            class: ChannelClass::Control,
            metadata: BTreeMap::new(),
        })
        .await
        .unwrap();
    s.write_all(b"reconnected!").await.unwrap();
    let mut resp = [0u8; 12];
    s.read_exact(&mut resp).await.unwrap();
    assert_eq!(&resp, b"reconnected!");
    drop(s);

    // Now drop agent and verify gw2 immediately returns NonDelivery.
    agent.graceful_shutdown().await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let err = gw2
        .core
        .open_stream(StreamRequest {
            node_id: "node-reconn".into(),
            service: "echo".into(),
            class: ChannelClass::Control,
            metadata: BTreeMap::new(),
        })
        .await
        .err()
        .unwrap();
    assert!(matches!(err, OpenStreamError::NonDelivery { .. }));

    gw2.graceful_shutdown().await;
    echo_task.abort();
}

#[tokio::test]
async fn unix_bridge_socket_is_0600_and_transfers_verified_binary_stream() {
    let pki = TestPki::new("run-unix");
    let (echo_addr, echo_task) = start_echo_service().await;

    let sock_path = std::env::temp_dir().join(format!(
        "yeto-fabric-bridge-test-{}.sock",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&sock_path);

    let mut gw_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls("run-unix"),
    );
    gw_cfg.bridge_unix_path = Some(sock_path.clone());
    let gw = RunningGateway::start_with_tls(
        gw_cfg,
        pki.gateway_acceptor("gw-unix"),
        Some("run-unix".into()),
    )
    .await
    .unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "Unix bridge socket must be 0600, got {:o}", mode);
    }

    let ag_cfg = AgentConfig::with_defaults(
        gw.listen_addr.to_string(),
        "localhost".into(),
        dummy_tls("run-unix"),
        "node-unix".into(),
        "run-unix".into(),
        vec![ServiceSpec {
            name: "echo".into(),
            local_addr: echo_addr.to_string(),
            class: ChannelClass::Bulk,
        }],
    );
    let agent = RunningAgent::start_with_connector(
        ag_cfg,
        pki.client_connector(&PeerRole::FabricNode("node-unix".into())),
    )
    .await
    .unwrap();
    assert!(
        agent
            .wait_until_connected(1, 1, Duration::from_secs(5))
            .await
    );

    let mut client = UnixStream::connect(&sock_path).await.unwrap();
    write_json_frame(
        &mut client,
        &BridgeOpenRequest {
            node_id: "node-unix".into(),
            service: "echo".into(),
            channel_class: ChannelClass::Bulk,
            metadata: BTreeMap::from([("release_id".into(), "rel-42".into())]),
        },
        MAX_CONTROL_FRAME_BYTES,
    )
    .await
    .unwrap();
    let resp: BridgeOpenResponse = read_json_frame(&mut client, MAX_CONTROL_FRAME_BYTES)
        .await
        .unwrap();
    assert!(resp.ok);

    let payload: Vec<u8> = (0..(2 * 1024 * 1024)).map(|i| ((i * 31) % 256) as u8).collect();
    let expected = Sha256::digest(&payload);
    let (mut r, mut w) = client.into_split();
    let send_data = payload.clone();
    let send_h = tokio::spawn(async move {
        w.write_all(&send_data).await.unwrap();
        w.shutdown().await.unwrap();
    });
    let mut got = Vec::with_capacity(payload.len());
    r.read_to_end(&mut got).await.unwrap();
    send_h.await.unwrap();
    assert_eq!(Sha256::digest(&got), expected);

    agent.graceful_shutdown().await;
    gw.graceful_shutdown().await;
    echo_task.abort();
    assert!(!sock_path.exists(), "Unix bridge socket should be removed on shutdown");
}
