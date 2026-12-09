//! End-to-end integration tests for `yeto-syncer` outbound reverse-registration
//! mode (`--outbound-gateway`, `--outbound-service`, `--no-inbound-listener`,
//! `--inbound-bind`):
//! - Zero-inbound-port `yeto-syncer` registering via TLS 1.3 mTLS + Yamux to a
//!   real `yeto-fabric` `RunningGateway` and completing a full two-island
//!   `HELLO` -> `DATA_HELLO` -> `INIT_PARAMS` -> `PULL_REQ` -> `PUSH_FRAGMENT`
//!   -> `BCAST_FRAGMENT` -> `FINAL_MANIFEST` -> `FINAL_ACK` flow;
//! - Unauthorized service rejection without disturbing legitimate sessions;
//! - Gateway disconnect/restart recovery via jittered exponential backoff
//!   reconnect and learner rejoin with a higher connection generation;
//! - Coexistence of a local `127.0.0.1` inbound listener with an outbound
//!   `yeto-fabric` reverse pool (one local island + one remote fabric island);
//! - Zero regression on the default `plain` + `direct` mode.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc as std_mpsc;
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::TlsAcceptor;

use yeto_fabric::channel::{ChannelClass, FabricChannel, OpenStreamError, StreamRequest};
use yeto_fabric::gateway::{GatewayConfig, RunningGateway, StaticForward};
use yeto_net_common::identity::{format_identity_uri, PeerRole};
use yeto_net_common::tls::{build_mtls_server_config, TlsMaterialPaths};

const MAGIC: u32 = 0xD170_C0DE;
const PROTOCOL_VERSION: u16 = 4;
const DTYPE_F32: u8 = 1;
const MERGE_AVG: u8 = 0;

const MSG_HELLO: u8 = 1;
const MSG_INIT_PARAMS: u8 = 2;
const MSG_PULL_REQ: u8 = 3;
const MSG_PUSH_FRAGMENT: u8 = 4;
const MSG_BCAST_FRAGMENT: u8 = 5;
const MSG_SHUTDOWN: u8 = 7;
const MSG_DATA_HELLO: u8 = 8;
const MSG_CHUNK: u8 = 9;
const MSG_FINAL_MANIFEST: u8 = 11;
const MSG_FINAL_ACK: u8 = 12;
const MSG_FINAL_FRAGMENT: u8 = 13;

struct TestCa {
    run_id: String,
    ca_cert: rcgen::Certificate,
    ca_key: rcgen::KeyPair,
    ca_pem: Vec<u8>,
}

impl TestCa {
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

    fn issue(&self, role: &PeerRole, dns_names: &[&str]) -> (Vec<u8>, Vec<u8>) {
        let uri = format_identity_uri(&self.run_id, role).unwrap();
        let mut params = rcgen::CertificateParams::default();
        params.is_ca = rcgen::IsCa::NoCa;
        params.extended_key_usages = vec![
            rcgen::ExtendedKeyUsagePurpose::ServerAuth,
            rcgen::ExtendedKeyUsagePurpose::ClientAuth,
        ];
        params.subject_alt_names = vec![rcgen::SanType::URI(uri.try_into().unwrap())];
        for dns in dns_names {
            params
                .subject_alt_names
                .push(rcgen::SanType::DnsName((*dns).try_into().unwrap()));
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

    fn write_syncer_bundle(&self, dir: &Path, syncer_id: &str) -> (PathBuf, PathBuf, PathBuf) {
        let (cert, key) = self.issue(&PeerRole::Syncer(syncer_id.into()), &["localhost"]);
        let ca_path = dir.join("ca.crt");
        let cert_path = dir.join(format!("syncer-{syncer_id}.crt"));
        let key_path = dir.join(format!("syncer-{syncer_id}.key"));
        std::fs::write(&ca_path, &self.ca_pem).unwrap();
        std::fs::write(&cert_path, &cert).unwrap();
        std::fs::write(&key_path, &key).unwrap();
        (ca_path, cert_path, key_path)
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

struct SyncerChild {
    child: Child,
    log_rx: std_mpsc::Receiver<String>,
    seen_logs: Vec<String>,
}

impl SyncerChild {
    fn spawn(args: &[String]) -> Self {
        let bin = env!("CARGO_BIN_EXE_yeto-syncer");
        let mut child = Command::new(bin)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn yeto-syncer");

        let (tx, rx) = std_mpsc::channel::<String>();
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        for pipe in [
            Box::new(stdout) as Box<dyn std::io::Read + Send>,
            Box::new(stderr) as Box<dyn std::io::Read + Send>,
        ] {
            let tx = tx.clone();
            std::thread::spawn(move || {
                let reader = BufReader::new(pipe);
                for line in reader.lines().map_while(Result::ok) {
                    let _ = tx.send(line);
                }
            });
        }
        drop(tx);

        Self {
            child,
            log_rx: rx,
            seen_logs: Vec::new(),
        }
    }

    fn wait_for_log(&mut self, needle: &str, timeout: Duration) -> Option<String> {
        if let Some(found) = self.seen_logs.iter().find(|line| line.contains(needle)) {
            return Some(found.clone());
        }
        let deadline = std::time::Instant::now() + timeout;
        while std::time::Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            match self
                .log_rx
                .recv_timeout(remaining.min(Duration::from_millis(100)))
            {
                Ok(line) => {
                    self.seen_logs.push(line.clone());
                    if line.contains(needle) {
                        return Some(line);
                    }
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std_mpsc::RecvTimeoutError::Disconnected) => return None,
            }
        }
        None
    }

    fn wait_for_listening_port(&mut self, timeout: Duration) -> u16 {
        let line = self
            .wait_for_log("syncer listening", timeout)
            .unwrap_or_else(|| {
                panic!(
                    "yeto-syncer did not log listening port in time; logs:\n{}",
                    self.seen_logs.join("\n")
                )
            });
        let at = line
            .find("port=")
            .unwrap_or_else(|| panic!("missing port= in line: {line}"));
        let digits: String = line[at + 5..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        digits
            .parse::<u16>()
            .unwrap_or_else(|e| panic!("invalid port in line {line:?}: {e}"))
    }

    fn drain_logs(&mut self) {
        while let Ok(line) = self.log_rx.try_recv() {
            self.seen_logs.push(line);
        }
    }

    async fn wait_success(mut self) {
        let status = tokio::time::timeout(
            Duration::from_secs(15),
            tokio::task::spawn_blocking(move || {
                let st = self.child.wait().expect("wait yeto-syncer");
                self.drain_logs();
                (st, self.seen_logs.clone())
            }),
        )
        .await
        .expect("yeto-syncer exit timed out")
        .expect("join wait task");
        assert!(
            status.0.success(),
            "yeto-syncer exited with {}; logs:\n{}",
            status.0,
            status.1.join("\n")
        );
    }
}

impl Drop for SyncerChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

async fn write_frame<W: AsyncWrite + Unpin>(
    wr: &mut W,
    msg_type: u8,
    payload: &[u8],
) -> std::io::Result<()> {
    let mut header = [0u8; 13];
    header[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    header[4] = msg_type;
    header[5..13].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    wr.write_all(&header).await?;
    wr.write_all(payload).await?;
    wr.flush().await
}

async fn read_frame<R: AsyncRead + Unpin>(rd: &mut R) -> std::io::Result<(u8, Vec<u8>)> {
    let mut header = [0u8; 13];
    rd.read_exact(&mut header).await?;
    let magic = u32::from_le_bytes(header[0..4].try_into().unwrap());
    assert_eq!(magic, MAGIC, "unexpected magic 0x{magic:08x}");
    let msg_type = header[4];
    let len = u64::from_le_bytes(header[5..13].try_into().unwrap()) as usize;
    let mut payload = vec![0u8; len];
    rd.read_exact(&mut payload).await?;
    Ok((msg_type, payload))
}

fn encode_hello(learner_id: u32, generation: u64, num_streams: u16) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    out.extend_from_slice(&learner_id.to_le_bytes());
    out.extend_from_slice(&generation.to_le_bytes());
    out.push(DTYPE_F32);
    // 1 fragment, MERGE_AVG, 1 tensor of 4 f32s.
    out.extend_from_slice(&1u32.to_le_bytes());
    out.push(MERGE_AVG);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&4u64.to_le_bytes());
    // layout_fingerprint (32B) + session_contract_hash (32B)
    out.extend_from_slice(&[0x11; 32]);
    out.extend_from_slice(&[0x22; 32]);
    out.extend_from_slice(&num_streams.to_le_bytes());
    out
}

fn encode_data_hello(learner_id: u32, generation: u64, stream_idx: u16) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    out.extend_from_slice(&learner_id.to_le_bytes());
    out.extend_from_slice(&generation.to_le_bytes());
    out.extend_from_slice(&stream_idx.to_le_bytes());
    out
}

fn encode_init_params(fragment_id: u32, values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + values.len() * 4);
    out.extend_from_slice(&fragment_id.to_le_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_push_fragment(
    learner_id: u32,
    fragment_id: u32,
    global_step: u64,
    round_attempt: u32,
    base_version: u64,
    delta: &[f32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(48 + delta.len() * 4);
    out.extend_from_slice(&learner_id.to_le_bytes());
    out.extend_from_slice(&fragment_id.to_le_bytes());
    out.extend_from_slice(&global_step.to_le_bytes());
    out.extend_from_slice(&round_attempt.to_le_bytes());
    out.extend_from_slice(&base_version.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes()); // local_step
    out.extend_from_slice(&1u32.to_le_bytes()); // c_steps
    out.extend_from_slice(&16u64.to_le_bytes()); // c_tokens
    for &v in delta {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_final_ack(global_step: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(10);
    out.extend_from_slice(&1u16.to_le_bytes()); // FINALIZATION_REVISION
    out.extend_from_slice(&global_step.to_le_bytes());
    out
}

fn decode_bcast_version(payload: &[u8]) -> u64 {
    assert!(
        payload.len() >= 12,
        "BCAST_FRAGMENT payload too short: {}",
        payload.len()
    );
    u64::from_le_bytes(payload[4..12].try_into().unwrap())
}

/// Unwrap a single-chunk `MSG_CHUNK` envelope into `(inner_msg_type, inner_payload)`.
fn unwrap_single_chunk(payload: &[u8]) -> (u8, &[u8]) {
    assert!(payload.len() >= 24 + 13, "MSG_CHUNK too short: {}", payload.len());
    let total = u64::from_le_bytes(payload[8..16].try_into().unwrap()) as usize;
    let offset = u64::from_le_bytes(payload[16..24].try_into().unwrap()) as usize;
    assert_eq!(offset, 0, "expected single-chunk frame starting at offset 0");
    let inner = &payload[24..];
    assert_eq!(inner.len(), total, "incomplete chunk payload");
    let magic = u32::from_le_bytes(inner[0..4].try_into().unwrap());
    assert_eq!(magic, MAGIC, "unexpected inner chunk magic 0x{magic:08x}");
    let inner_msg = inner[4];
    let inner_len = u64::from_le_bytes(inner[5..13].try_into().unwrap()) as usize;
    assert_eq!(inner.len(), 13 + inner_len);
    (inner_msg, &inner[13..])
}

async fn wait_for_node_registered(
    gw: &RunningGateway,
    node_id: &str,
    service: &str,
    min_ctrl: usize,
    min_bulk: usize,
    timeout: Duration,
) {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Some(snap) = gw.core.node_health(node_id) {
            if snap.control_healthy_conns >= min_ctrl
                && snap.bulk_healthy_conns >= min_bulk
                && snap.services.iter().any(|s| s == service)
            {
                return;
            }
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for outbound syncer node={node_id:?} service={service:?} on gateway"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

async fn wait_for_node_offline(gw: &RunningGateway, node_id: &str, timeout: Duration) {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        match gw.core.node_health(node_id) {
            None => return,
            Some(snap) if snap.control_healthy_conns == 0 && snap.bulk_healthy_conns == 0 => return,
            Some(_) => {}
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for outbound syncer node={node_id:?} to drain offline"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

async fn open_fabric_stream(
    gw: &RunningGateway,
    node_id: &str,
    service: &str,
    class: ChannelClass,
) -> yeto_fabric::channel::FabricStream {
    gw.core
        .open_stream(StreamRequest {
            node_id: node_id.to_string(),
            service: service.to_string(),
            class,
            metadata: BTreeMap::new(),
        })
        .await
        .expect("open fabric stream to outbound syncer")
}

async fn drive_learner_to_completion<C, D>(
    id: u32,
    ctrl: C,
    data: D,
    expected_steps: usize,
) -> (usize, u64)
where
    C: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    D: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (mut ctrl_rd, mut ctrl_wr) = tokio::io::split(ctrl);
    let (mut data_rd, mut data_wr) = tokio::io::split(data);
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(u8, Vec<u8>)>();

    let tx_c = tx.clone();
    let ctrl_reader = tokio::spawn(async move {
        while let Ok(frame) = read_frame(&mut ctrl_rd).await {
            if tx_c.send(frame).is_err() {
                break;
            }
        }
    });
    let tx_d = tx;
    let data_reader = tokio::spawn(async move {
        while let Ok(frame) = read_frame(&mut data_rd).await {
            if tx_d.send(frame).is_err() {
                break;
            }
        }
    });

    let mut pulls_answered = 0usize;
    let mut latest_version = 0u64;
    let mut final_manifest_step: Option<u64> = None;
    loop {
        let (msg, payload) = tokio::time::timeout(Duration::from_secs(15), rx.recv())
            .await
            .unwrap_or_else(|_| panic!("learner {id} timed out waiting for frame"))
            .unwrap_or_else(|| panic!("learner {id} frame channel closed unexpectedly"));
        match msg {
            MSG_BCAST_FRAGMENT | MSG_FINAL_FRAGMENT => {
                latest_version = latest_version.max(decode_bcast_version(&payload));
            }
            MSG_CHUNK => {
                let (inner_msg, inner_payload) = unwrap_single_chunk(&payload);
                if inner_msg == MSG_BCAST_FRAGMENT || inner_msg == MSG_FINAL_FRAGMENT {
                    latest_version = latest_version.max(decode_bcast_version(inner_payload));
                }
            }
            MSG_PULL_REQ => {
                let frag = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                let step = u64::from_le_bytes(payload[4..12].try_into().unwrap());
                let attempt = u32::from_le_bytes(payload[12..16].try_into().unwrap());
                let push = encode_push_fragment(
                    id,
                    frag,
                    step,
                    attempt,
                    latest_version,
                    &[0.1, 0.2, 0.3, 0.4],
                );
                write_frame(&mut data_wr, MSG_PUSH_FRAGMENT, &push)
                    .await
                    .unwrap();
                pulls_answered += 1;
            }
            MSG_FINAL_MANIFEST => {
                let step = u64::from_le_bytes(payload[2..10].try_into().unwrap());
                final_manifest_step = Some(step);
            }
            MSG_SHUTDOWN => break,
            other => panic!(
                "learner {id} got unexpected msg {other}: {:?}",
                String::from_utf8_lossy(&payload)
            ),
        }
        if let Some(step) = final_manifest_step {
            if latest_version >= expected_steps as u64 {
                write_frame(&mut ctrl_wr, MSG_FINAL_ACK, &encode_final_ack(step))
                    .await
                    .unwrap();
                break;
            }
        }
    }
    ctrl_reader.abort();
    data_reader.abort();
    assert!(
        pulls_answered >= expected_steps,
        "learner {id} answered {pulls_answered} pulls, expected at least {expected_steps}"
    );
    (pulls_answered, latest_version)
}

#[tokio::test]
async fn outbound_zero_inbound_syncer_completes_full_two_island_protocol_over_fabric() {
    let root = std::env::temp_dir().join(format!(
        "yeto-syncer-outbound-e2e-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let ca = TestCa::new("run-out-e2e");
    let (ca_path, cert_path, key_path) = ca.write_syncer_bundle(&root, "actor");
    let final_state_path = root.join("final_params.bin");

    // Start a real `yeto-fabric` gateway with a static TCP forward for learner 1
    // while learner 0 opens direct `FabricChannel` control + bulk streams.
    let mut gw_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls("run-out-e2e"),
    );
    gw_cfg.static_forwards.push(StaticForward {
        listen_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        node_id: "actor".into(),
        service: "syncer-actor".into(),
        class: ChannelClass::Bulk,
        http_mode: false,
    });
    let gw = RunningGateway::start_with_tls(
        gw_cfg,
        ca.gateway_acceptor("gw-1"),
        Some("run-out-e2e".into()),
    )
    .await
    .unwrap();
    let static_fwd_addr = gw.static_forward_addrs[0];

    let args = vec![
        "--no-inbound-listener".into(),
        "--outbound-gateway".into(),
        gw.listen_addr.to_string(),
        "--outbound-service".into(),
        "syncer-actor".into(),
        "--outbound-pool-size".into(),
        "2".into(),
        "--outbound-control-pool-size".into(),
        "1".into(),
        "--learners".into(),
        "2".into(),
        "--quorum".into(),
        "2".into(),
        "--total-steps".into(),
        "2".into(),
        "--pipeline".into(),
        "1".into(),
        "--grace-ms".into(),
        "0".into(),
        "--min-round-interval-ms".into(),
        "0".into(),
        "--sync-interval-steps".into(),
        "0".into(),
        "--quorum-timeout-s".into(),
        "20".into(),
        "--final-ack-timeout-s".into(),
        "20".into(),
        "--first-frame-timeout-s".into(),
        "5".into(),
        "--final-state".into(),
        final_state_path.to_str().unwrap().into(),
        "--tls-mode".into(),
        "mtls".into(),
        "--tls-ca".into(),
        ca_path.to_str().unwrap().into(),
        "--tls-cert".into(),
        cert_path.to_str().unwrap().into(),
        "--tls-key".into(),
        key_path.to_str().unwrap().into(),
        "--tls-run-id".into(),
        "run-out-e2e".into(),
        "--tls-auth-only".into(),
    ];
    let mut proc = SyncerChild::spawn(&args);

    assert!(
        proc.wait_for_log(
            "syncer outbound-only mode started (no inbound listener)",
            Duration::from_secs(10)
        )
        .is_some(),
        "expected zero-inbound startup marker; logs:\n{}",
        proc.seen_logs.join("\n")
    );
    assert!(
        !proc
            .seen_logs
            .iter()
            .any(|line| line.contains("syncer listening")),
        "outbound-only syncer must not bind an inbound listener"
    );

    wait_for_node_registered(&gw, "actor", "syncer-actor", 1, 2, Duration::from_secs(10)).await;

    // Unauthorized service name is rejected before any syncer bytes are exchanged.
    let unauth = gw
        .core
        .open_stream(StreamRequest {
            node_id: "actor".into(),
            service: "wrong-service".into(),
            class: ChannelClass::Bulk,
            metadata: BTreeMap::new(),
        })
        .await;
    assert!(
        matches!(unauth, Err(OpenStreamError::Unauthorized { .. })),
        "expected Unauthorized for unregistered service"
    );

    // Learner 0 connects over `FabricChannel` (control stream on Control pool,
    // parallel data stream on Bulk pool).
    let mut c0 = open_fabric_stream(&gw, "actor", "syncer-actor", ChannelClass::Control).await;
    write_frame(&mut c0, MSG_HELLO, &encode_hello(0, 100, 1))
        .await
        .unwrap();
    let mut d0 = open_fabric_stream(&gw, "actor", "syncer-actor", ChannelClass::Bulk).await;
    write_frame(&mut d0, MSG_DATA_HELLO, &encode_data_hello(0, 100, 0))
        .await
        .unwrap();

    // Learner 1 connects via gateway static TCP forward (exercises end-to-end
    // TCP client -> gateway -> mTLS+Yamux -> SyncStream::Mux).
    let mut c1 = TcpStream::connect(static_fwd_addr).await.unwrap();
    write_frame(&mut c1, MSG_HELLO, &encode_hello(1, 200, 1))
        .await
        .unwrap();
    let mut d1 = TcpStream::connect(static_fwd_addr).await.unwrap();
    write_frame(&mut d1, MSG_DATA_HELLO, &encode_data_hello(1, 200, 0))
        .await
        .unwrap();

    // Learner 0 initializes fragment 0 parameters.
    let init_vals = [1.0f32, 2.0, 3.0, 4.0];
    write_frame(&mut d0, MSG_INIT_PARAMS, &encode_init_params(0, &init_vals))
        .await
        .unwrap();

    let ((pulls0, ver0), (pulls1, ver1)) = tokio::join!(
        drive_learner_to_completion(0, c0, d0, 2),
        drive_learner_to_completion(1, c1, d1, 2),
    );
    assert_eq!(pulls0, 2);
    assert_eq!(pulls1, 2);
    assert!(ver0 >= 2, "expected learner 0 to observe >=2 versions, got {ver0}");
    assert!(ver1 >= 2, "expected learner 1 to observe >=2 versions, got {ver1}");

    proc.wait_success().await;

    // Verify merged final parameters were persisted (4B frag count + 8B numel + 4*f32)
    // and advanced past init_vals.
    let raw_final = std::fs::read(&final_state_path).unwrap();
    assert_eq!(raw_final.len(), 4 + 8 + 16);
    assert_eq!(u32::from_le_bytes(raw_final[0..4].try_into().unwrap()), 1);
    assert_eq!(u64::from_le_bytes(raw_final[4..12].try_into().unwrap()), 4);
    let final_vals: Vec<f32> = raw_final[12..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_ne!(
        final_vals.as_slice(),
        &init_vals,
        "final parameters must reflect completed merges"
    );

    // Confirm outbound sessions drained cleanly from the gateway pool.
    wait_for_node_offline(&gw, "actor", Duration::from_secs(5)).await;
    gw.graceful_shutdown().await;
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn outbound_syncer_reconnects_with_backoff_and_resumes_session_after_gateway_restart() {
    let root = std::env::temp_dir().join(format!(
        "yeto-syncer-outbound-reconn-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let ca = TestCa::new("run-reconn");
    let (ca_path, cert_path, key_path) = ca.write_syncer_bundle(&root, "actor");

    // Start gateway #1 on an ephemeral localhost port; save the port so gateway #2
    // can rebind the same address after disconnect.
    let gw1 = RunningGateway::start_with_tls(
        GatewayConfig::with_defaults(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            dummy_tls("run-reconn"),
        ),
        ca.gateway_acceptor("gw-1"),
        Some("run-reconn".into()),
    )
    .await
    .unwrap();
    let gw_addr = gw1.listen_addr;

    let args = vec![
        "--no-inbound-listener".into(),
        "--outbound-gateway".into(),
        gw_addr.to_string(),
        "--outbound-service".into(),
        "syncer-reconn".into(),
        "--outbound-pool-size".into(),
        "2".into(),
        "--outbound-control-pool-size".into(),
        "1".into(),
        "--outbound-reconnect-base-ms".into(),
        "50".into(),
        "--outbound-reconnect-max-ms".into(),
        "200".into(),
        "--learners".into(),
        "2".into(),
        "--quorum".into(),
        "2".into(),
        "--total-steps".into(),
        "2".into(),
        "--pipeline".into(),
        "1".into(),
        "--grace-ms".into(),
        "0".into(),
        "--min-round-interval-ms".into(),
        "0".into(),
        "--sync-interval-steps".into(),
        "0".into(),
        "--quorum-timeout-s".into(),
        "30".into(),
        "--final-ack-timeout-s".into(),
        "30".into(),
        "--first-frame-timeout-s".into(),
        "5".into(),
        "--tls-mode".into(),
        "mtls".into(),
        "--tls-ca".into(),
        ca_path.to_str().unwrap().into(),
        "--tls-cert".into(),
        cert_path.to_str().unwrap().into(),
        "--tls-key".into(),
        key_path.to_str().unwrap().into(),
        "--tls-run-id".into(),
        "run-reconn".into(),
        "--tls-auth-only".into(),
    ];
    let mut proc = SyncerChild::spawn(&args);

    wait_for_node_registered(&gw1, "actor", "syncer-reconn", 1, 2, Duration::from_secs(10)).await;

    // Phase 1: both learners connect via gateway #1 and complete step 1.
    let mut c0 = open_fabric_stream(&gw1, "actor", "syncer-reconn", ChannelClass::Control).await;
    write_frame(&mut c0, MSG_HELLO, &encode_hello(0, 100, 0))
        .await
        .unwrap();
    let mut c1 = open_fabric_stream(&gw1, "actor", "syncer-reconn", ChannelClass::Control).await;
    write_frame(&mut c1, MSG_HELLO, &encode_hello(1, 200, 0))
        .await
        .unwrap();
    write_frame(&mut c0, MSG_INIT_PARAMS, &encode_init_params(0, &[1.0, 2.0, 3.0, 4.0]))
        .await
        .unwrap();

    let run_step_1 = async |id: u32, ctrl: &mut yeto_fabric::channel::FabricStream| {
        let mut pushed = false;
        loop {
            let (msg, payload) = tokio::time::timeout(Duration::from_secs(15), read_frame(ctrl))
                .await
                .unwrap()
                .unwrap();
            match msg {
                MSG_BCAST_FRAGMENT => {
                    let ver = decode_bcast_version(&payload);
                    if pushed && ver >= 1 {
                        break;
                    }
                }
                MSG_CHUNK => {
                    let (inner_msg, inner_payload) = unwrap_single_chunk(&payload);
                    if inner_msg == MSG_BCAST_FRAGMENT {
                        let ver = decode_bcast_version(inner_payload);
                        if pushed && ver >= 1 {
                            break;
                        }
                    }
                }
                MSG_PULL_REQ => {
                    if !pushed {
                        let frag = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                        let step = u64::from_le_bytes(payload[4..12].try_into().unwrap());
                        let attempt = u32::from_le_bytes(payload[12..16].try_into().unwrap());
                        let push = encode_push_fragment(
                            id,
                            frag,
                            step,
                            attempt,
                            0,
                            &[0.2, 0.2, 0.2, 0.2],
                        );
                        write_frame(ctrl, MSG_PUSH_FRAGMENT, &push).await.unwrap();
                        pushed = true;
                    }
                }
                other => panic!("learner {id} unexpected msg {other} during step 1"),
            }
        }
    };
    tokio::join!(run_step_1(0, &mut c0), run_step_1(1, &mut c1));

    // Simulate a rendezvous gateway outage: drop learner streams and shut down gateway #1.
    drop((c0, c1));
    gw1.graceful_shutdown().await;

    // Brief outage window so the syncer observes disconnect and backs off.
    tokio::time::sleep(Duration::from_millis(150)).await;

    // Bring gateway #2 back on the same address; outbound syncer must auto-reconnect.
    let gw2 = RunningGateway::start_with_tls(
        GatewayConfig::with_defaults(gw_addr, dummy_tls("run-reconn")),
        ca.gateway_acceptor("gw-2"),
        Some("run-reconn".into()),
    )
    .await
    .unwrap();
    wait_for_node_registered(&gw2, "actor", "syncer-reconn", 1, 2, Duration::from_secs(10)).await;

    assert!(
        proc.wait_for_log("disconnected; reconnecting", Duration::from_secs(5))
            .is_some(),
        "expected reconnect log after gateway outage"
    );

    // Phase 2: learners reconnect with incremented generations and finish step 2 + FINAL_ACK.
    let mut c0_new =
        open_fabric_stream(&gw2, "actor", "syncer-reconn", ChannelClass::Control).await;
    write_frame(&mut c0_new, MSG_HELLO, &encode_hello(0, 101, 0))
        .await
        .unwrap();
    let mut c1_new =
        open_fabric_stream(&gw2, "actor", "syncer-reconn", ChannelClass::Control).await;
    write_frame(&mut c1_new, MSG_HELLO, &encode_hello(1, 201, 0))
        .await
        .unwrap();

    let finish_remaining = async |id: u32, ctrl: &mut yeto_fabric::channel::FabricStream| {
        let mut latest_ver = 1u64;
        let mut pulls = 0usize;
        loop {
            let (msg, payload) = tokio::time::timeout(Duration::from_secs(15), read_frame(ctrl))
                .await
                .unwrap()
                .unwrap();
            match msg {
                MSG_BCAST_FRAGMENT => {
                    latest_ver = latest_ver.max(decode_bcast_version(&payload));
                }
                MSG_CHUNK => {
                    let (inner_msg, inner_payload) = unwrap_single_chunk(&payload);
                    if inner_msg == MSG_BCAST_FRAGMENT {
                        latest_ver = latest_ver.max(decode_bcast_version(inner_payload));
                    }
                }
                MSG_FINAL_FRAGMENT => {}
                MSG_PULL_REQ => {
                    let frag = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                    let step = u64::from_le_bytes(payload[4..12].try_into().unwrap());
                    let attempt = u32::from_le_bytes(payload[12..16].try_into().unwrap());
                    let push = encode_push_fragment(
                        id,
                        frag,
                        step,
                        attempt,
                        latest_ver,
                        &[0.3, 0.3, 0.3, 0.3],
                    );
                    write_frame(ctrl, MSG_PUSH_FRAGMENT, &push).await.unwrap();
                    pulls += 1;
                }
                MSG_FINAL_MANIFEST => {
                    let step = u64::from_le_bytes(payload[2..10].try_into().unwrap());
                    write_frame(ctrl, MSG_FINAL_ACK, &encode_final_ack(step))
                        .await
                        .unwrap();
                    break;
                }
                MSG_SHUTDOWN => break,
                other => panic!("learner {id} unexpected msg {other} after reconnect"),
            }
        }
        assert!(pulls >= 1, "learner {id} expected step-2 PULL_REQ after reconnect");
    };

    tokio::join!(
        finish_remaining(0, &mut c0_new),
        finish_remaining(1, &mut c1_new),
    );

    drop((c0_new, c1_new));
    proc.wait_success().await;
    gw2.graceful_shutdown().await;
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn outbound_syncer_coexists_with_local_127_0_0_1_inbound_listener() {
    let root = std::env::temp_dir().join(format!(
        "yeto-syncer-outbound-hybrid-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let ca = TestCa::new("run-hybrid");
    let (ca_path, cert_path, key_path) = ca.write_syncer_bundle(&root, "actor");

    let gw = RunningGateway::start_with_tls(
        GatewayConfig::with_defaults(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            dummy_tls("run-hybrid"),
        ),
        ca.gateway_acceptor("gw-1"),
        Some("run-hybrid".into()),
    )
    .await
    .unwrap();

    // Plain inbound listener on 127.0.0.1 coexisting with mTLS outbound fabric pool.
    let args = vec![
        "--inbound-bind".into(),
        "127.0.0.1".into(),
        "--port".into(),
        "0".into(),
        "--outbound-gateway".into(),
        gw.listen_addr.to_string(),
        "--outbound-service".into(),
        "syncer-hybrid".into(),
        "--outbound-pool-size".into(),
        "2".into(),
        "--outbound-control-pool-size".into(),
        "1".into(),
        "--outbound-tls-ca".into(),
        ca_path.to_str().unwrap().into(),
        "--outbound-tls-cert".into(),
        cert_path.to_str().unwrap().into(),
        "--outbound-tls-key".into(),
        key_path.to_str().unwrap().into(),
        "--outbound-tls-run-id".into(),
        "run-hybrid".into(),
        "--learners".into(),
        "2".into(),
        "--quorum".into(),
        "2".into(),
        "--total-steps".into(),
        "1".into(),
        "--pipeline".into(),
        "1".into(),
        "--grace-ms".into(),
        "0".into(),
        "--min-round-interval-ms".into(),
        "0".into(),
        "--sync-interval-steps".into(),
        "0".into(),
        "--quorum-timeout-s".into(),
        "15".into(),
        "--final-ack-timeout-s".into(),
        "15".into(),
        "--allow-unauthenticated-islands".into(),
    ];
    let mut proc = SyncerChild::spawn(&args);
    let local_port = proc.wait_for_listening_port(Duration::from_secs(10));
    wait_for_node_registered(&gw, "actor", "syncer-hybrid", 1, 2, Duration::from_secs(10)).await;

    // Learner 0 dials local 127.0.0.1 inbound listener directly.
    let mut c0 = TcpStream::connect(("127.0.0.1", local_port)).await.unwrap();
    write_frame(&mut c0, MSG_HELLO, &encode_hello(0, 10, 1))
        .await
        .unwrap();
    let mut d0 = TcpStream::connect(("127.0.0.1", local_port)).await.unwrap();
    write_frame(&mut d0, MSG_DATA_HELLO, &encode_data_hello(0, 10, 0))
        .await
        .unwrap();

    // Learner 1 dials through the outbound `yeto-fabric` gateway.
    let mut c1 = open_fabric_stream(&gw, "actor", "syncer-hybrid", ChannelClass::Control).await;
    write_frame(&mut c1, MSG_HELLO, &encode_hello(1, 20, 1))
        .await
        .unwrap();
    let mut d1 = open_fabric_stream(&gw, "actor", "syncer-hybrid", ChannelClass::Bulk).await;
    write_frame(&mut d1, MSG_DATA_HELLO, &encode_data_hello(1, 20, 0))
        .await
        .unwrap();

    write_frame(&mut d0, MSG_INIT_PARAMS, &encode_init_params(0, &[1.0, 2.0, 3.0, 4.0]))
        .await
        .unwrap();

    tokio::join!(
        drive_learner_to_completion(0, c0, d0, 1),
        drive_learner_to_completion(1, c1, d1, 1),
    );

    proc.wait_success().await;
    gw.graceful_shutdown().await;
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn default_plain_direct_mode_has_zero_regression() {
    let args = vec![
        "--port".into(),
        "0".into(),
        "--learners".into(),
        "2".into(),
        "--quorum".into(),
        "2".into(),
        "--total-steps".into(),
        "1".into(),
        "--pipeline".into(),
        "1".into(),
        "--grace-ms".into(),
        "0".into(),
        "--min-round-interval-ms".into(),
        "0".into(),
        "--sync-interval-steps".into(),
        "0".into(),
        "--quorum-timeout-s".into(),
        "15".into(),
        "--final-ack-timeout-s".into(),
        "15".into(),
        "--allow-unauthenticated-islands".into(),
    ];
    let mut proc = SyncerChild::spawn(&args);
    let port = proc.wait_for_listening_port(Duration::from_secs(10));

    let mut c0 = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    write_frame(&mut c0, MSG_HELLO, &encode_hello(0, 1, 1))
        .await
        .unwrap();
    let mut d0 = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    write_frame(&mut d0, MSG_DATA_HELLO, &encode_data_hello(0, 1, 0))
        .await
        .unwrap();

    let mut c1 = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    write_frame(&mut c1, MSG_HELLO, &encode_hello(1, 2, 1))
        .await
        .unwrap();
    let mut d1 = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    write_frame(&mut d1, MSG_DATA_HELLO, &encode_data_hello(1, 2, 0))
        .await
        .unwrap();

    write_frame(&mut d0, MSG_INIT_PARAMS, &encode_init_params(0, &[1.0, 2.0, 3.0, 4.0]))
        .await
        .unwrap();

    tokio::join!(
        drive_learner_to_completion(0, c0, d0, 1),
        drive_learner_to_completion(1, c1, d1, 1),
    );

    proc.wait_success().await;
}
