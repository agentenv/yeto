//! End-to-end integration tests for `yeto-syncer --tls-mode mtls`:
//! - plaintext client rejection at TLS handshake;
//! - cross-run CA certificate rejection at TLS handshake;
//! - role mismatch rejection (subscriber attempting HELLO or MEMBER_RETIRE);
//! - cross-learner HELLO and DATA_HELLO identity spoofing rejection without
//!   disrupting the victim's active session;
//! - full mTLS training round with parallel DATA_HELLO streams;
//! - live `SIGHUP` certificate hot-reload without dropping an active stream.

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc as std_mpsc;
use std::time::Duration;

use rustls::pki_types::ServerName;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::TlsConnector;
use yeto_net_common::identity::{format_identity_uri, PeerRole};
use yeto_net_common::tls::build_mtls_client_config;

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
const MSG_ERROR: u8 = 10;
const MSG_FINAL_MANIFEST: u8 = 11;
const MSG_FINAL_ACK: u8 = 12;
const MSG_FINAL_FRAGMENT: u8 = 13;
const MSG_MEMBER_RETIRE: u8 = 57;
const MSG_MEMBER_RETIRED: u8 = 58;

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

    fn issue(&self, role: &PeerRole, dns_names: &[&str]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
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
        (
            cert.pem().into_bytes(),
            cert.der().to_vec(),
            key.serialize_pem().into_bytes(),
        )
    }

    fn connector(&self, role: &PeerRole) -> TlsConnector {
        let (cert, _der, key) = self.issue(role, &[]);
        TlsConnector::from(build_mtls_client_config(&self.ca_pem, &cert, &key).unwrap())
    }
}

struct SyncerProc {
    child: Child,
    port: u16,
    log_rx: std_mpsc::Receiver<String>,
}

impl SyncerProc {
    fn spawn(
        ca_path: &Path,
        cert_path: &Path,
        key_path: &Path,
        run_id: &str,
        learners: u32,
        quorum: u32,
        total_steps: u64,
    ) -> Self {
        let bin = env!("CARGO_BIN_EXE_yeto-syncer");
        let mut child = Command::new(bin)
            .args([
                "--port",
                "0",
                "--learners",
                &learners.to_string(),
                "--quorum",
                &quorum.to_string(),
                "--total-steps",
                &total_steps.to_string(),
                "--grace-ms",
                "0",
                "--min-round-interval-ms",
                "0",
                "--sync-interval-steps",
                "0",
                "--quorum-timeout-s",
                "15",
                "--final-ack-timeout-s",
                "15",
                "--first-frame-timeout-s",
                "5",
                "--tls-mode",
                "mtls",
                "--tls-ca",
                ca_path.to_str().unwrap(),
                "--tls-cert",
                cert_path.to_str().unwrap(),
                "--tls-key",
                key_path.to_str().unwrap(),
                "--tls-run-id",
                run_id,
                "--tls-auth-only",
            ])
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

        let mut port = None;
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(line) => {
                    if line.contains("syncer listening") {
                        if let Some(at) = line.find("port=") {
                            let rest = &line[at + 5..];
                            let digits: String =
                                rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                            if let Ok(p) = digits.parse::<u16>() {
                                port = Some(p);
                                break;
                            }
                        }
                    }
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        let port = port.expect("yeto-syncer did not log listening port in time");
        Self {
            child,
            port,
            log_rx: rx,
        }
    }

    fn wait_for_log(&self, needle: &str, timeout: Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while std::time::Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            match self
                .log_rx
                .recv_timeout(remaining.min(Duration::from_millis(200)))
            {
                Ok(line) if line.contains(needle) => return true,
                Ok(_) => continue,
                Err(std_mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std_mpsc::RecvTimeoutError::Disconnected) => return false,
            }
        }
        false
    }
}

impl Drop for SyncerProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

async fn write_frame<W: AsyncWriteExt + Unpin>(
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

async fn read_frame<R: AsyncReadExt + Unpin>(rd: &mut R) -> std::io::Result<(u8, Vec<u8>)> {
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

fn encode_member_retire(learner_id: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&1u16.to_le_bytes()); // MEMBER_RETIRE_VERSION
    out.extend_from_slice(&learner_id.to_le_bytes());
    out.push(0); // MODE_RETIRE
    out.push(0); // has_incarnation = false
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(b"test");
    out
}

async fn dial_mtls(port: u16, connector: &TlsConnector) -> TlsStream<TcpStream> {
    let tcp = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    connector
        .connect(ServerName::try_from("localhost").unwrap(), tcp)
        .await
        .unwrap()
}

#[tokio::test]
async fn mtls_syncer_enforces_handshake_roles_and_data_hello_binding() {
    let root = std::env::temp_dir().join(format!(
        "yeto-syncer-mtls-e2e-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let ca_a = TestCa::new("run-a");
    let ca_b = TestCa::new("run-b");
    let (srv_cert, _srv_der, srv_key) =
        ca_a.issue(&PeerRole::Syncer("actor".into()), &["localhost"]);

    let ca_path = root.join("ca.crt");
    let cert_path = root.join("syncer.crt");
    let key_path = root.join("syncer.key");
    std::fs::write(&ca_path, &ca_a.ca_pem).unwrap();
    std::fs::write(&cert_path, &srv_cert).unwrap();
    std::fs::write(&key_path, &srv_key).unwrap();

    let mut proc = SyncerProc::spawn(&ca_path, &cert_path, &key_path, "run-a", 2, 2, 1);
    let port = proc.port;

    // 1. Plaintext client sending protocol magic is rejected at TLS handshake.
    {
        let mut raw = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let _ = write_frame(&mut raw, MSG_HELLO, &encode_hello(0, 1, 0)).await;
        let mut buf = [0u8; 64];
        let read = tokio::time::timeout(Duration::from_secs(3), raw.read(&mut buf))
            .await
            .unwrap();
        // Either EOF/reset or a TLS alert record (content type 21 = 0x15), never a YETO frame.
        if let Ok(n) = read {
            if n >= 4 {
                assert_ne!(&buf[0..4], &MAGIC.to_le_bytes());
            }
        }
    }

    // 2. Client with certificate from run B's CA fails TLS handshake.
    {
        let (bad_cert, _, bad_key) = ca_b.issue(&PeerRole::Learner(0), &[]);
        // Trust run-a CA on client side so the failure is strictly client-cert verification on server.
        let bad_conn = TlsConnector::from(
            build_mtls_client_config(&ca_a.ca_pem, &bad_cert, &bad_key).unwrap(),
        );
        let tcp = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        match bad_conn
            .connect(ServerName::try_from("localhost").unwrap(), tcp)
            .await
        {
            Err(_) => {}
            Ok(mut tls) => {
                let _ = write_frame(&mut tls, MSG_HELLO, &encode_hello(0, 1, 0)).await;
                let mut b = [0u8; 16];
                let res = tokio::time::timeout(Duration::from_secs(3), tls.read(&mut b))
                    .await
                    .unwrap();
                assert!(res.is_err() || res.unwrap() == 0, "cross-CA client must be rejected");
            }
        }
    }

    let sub_conn = ca_a.connector(&PeerRole::Subscriber(7));
    let ctrl_conn = ca_a.connector(&PeerRole::Controller("head".into()));
    let l0_conn = ca_a.connector(&PeerRole::Learner(0));
    let l1_conn = ca_a.connector(&PeerRole::Learner(1));

    // 3. Subscriber role attempting HELLO is refused with explicit MSG_ERROR.
    {
        let mut tls = dial_mtls(port, &sub_conn).await;
        write_frame(&mut tls, MSG_HELLO, &encode_hello(0, 1, 0))
            .await
            .unwrap();
        let (msg, payload) = read_frame(&mut tls).await.unwrap();
        assert_eq!(msg, MSG_ERROR);
        let text = String::from_utf8_lossy(&payload);
        assert!(text.contains("HELLO authorization failed"), "{text}");
    }

    // 4. Subscriber role attempting MEMBER_RETIRE is refused with explicit MSG_ERROR.
    {
        let mut tls = dial_mtls(port, &sub_conn).await;
        write_frame(&mut tls, MSG_MEMBER_RETIRE, &encode_member_retire(0x8000_0007))
            .await
            .unwrap();
        let (msg, payload) = read_frame(&mut tls).await.unwrap();
        assert_eq!(msg, MSG_ERROR);
        let text = String::from_utf8_lossy(&payload);
        assert!(text.contains("controller required"), "{text}");
    }

    // 5. Controller role sending MEMBER_RETIRE is accepted.
    {
        let mut tls = dial_mtls(port, &ctrl_conn).await;
        write_frame(&mut tls, MSG_MEMBER_RETIRE, &encode_member_retire(0x8000_0007))
            .await
            .unwrap();
        let (msg, _payload) = read_frame(&mut tls).await.unwrap();
        assert_eq!(msg, MSG_MEMBER_RETIRED);
    }

    // 6. Learner 0 spoofing learner 1 on HELLO is refused.
    {
        let mut tls = dial_mtls(port, &l0_conn).await;
        write_frame(&mut tls, MSG_HELLO, &encode_hello(1, 1, 0))
            .await
            .unwrap();
        let (msg, payload) = read_frame(&mut tls).await.unwrap();
        assert_eq!(msg, MSG_ERROR);
        let text = String::from_utf8_lossy(&payload);
        assert!(text.contains("HELLO authorization failed"), "{text}");
    }

    // 7. Legitimate learners 0 and 1 connect with num_streams = 1.
    let mut c0 = dial_mtls(port, &l0_conn).await;
    write_frame(&mut c0, MSG_HELLO, &encode_hello(0, 100, 1))
        .await
        .unwrap();
    let mut c1 = dial_mtls(port, &l1_conn).await;
    write_frame(&mut c1, MSG_HELLO, &encode_hello(1, 200, 1))
        .await
        .unwrap();

    // Legitimate DATA_HELLO for learner 0 (stream 0).
    let mut d0 = dial_mtls(port, &l0_conn).await;
    write_frame(&mut d0, MSG_DATA_HELLO, &encode_data_hello(0, 100, 0))
        .await
        .unwrap();

    // 8. Learner 0 attempting to hijack learner 1's DATA_HELLO with learner 1's
    // real generation (200) is immediately rejected without harming learner 1.
    {
        let mut spoof = dial_mtls(port, &l0_conn).await;
        write_frame(&mut spoof, MSG_DATA_HELLO, &encode_data_hello(1, 200, 0))
            .await
            .unwrap();
        let (msg, payload) = read_frame(&mut spoof).await.unwrap();
        assert_eq!(msg, MSG_ERROR);
        let text = String::from_utf8_lossy(&payload);
        assert!(text.contains("DATA_HELLO authorization failed"), "{text}");
    }

    // Legitimate DATA_HELLO for learner 1 still attaches cleanly to stream 0.
    let mut d1 = dial_mtls(port, &l1_conn).await;
    write_frame(&mut d1, MSG_DATA_HELLO, &encode_data_hello(1, 200, 0))
        .await
        .unwrap();

    // 9. Complete a full encrypted training step across both learners.
    write_frame(&mut d0, MSG_INIT_PARAMS, &encode_init_params(0, &[1.0, 2.0, 3.0, 4.0]))
        .await
        .unwrap();

    // Both learners receive the initial BCAST_FRAGMENT (on control or data stream)
    // and then PULL_REQ on control. Helper reads next control frame.
    let drive_learner = async |id: u32,
                               ctrl: &mut TlsStream<TcpStream>,
                               data: &mut TlsStream<TcpStream>| {
        // Expect initial cut BCAST_FRAGMENT (or chunked BCAST) on either stream, then PULL_REQ on ctrl.
        let mut saw_pull = None;
        let mut saw_final_manifest = false;
        let mut push_sent = false;
        while !saw_final_manifest {
            let (msg, payload) = tokio::select! {
                res = read_frame(ctrl) => res.unwrap(),
                res = read_frame(data) => res.unwrap(),
            };
            match msg {
                MSG_BCAST_FRAGMENT | MSG_FINAL_FRAGMENT | MSG_CHUNK => {}
                MSG_PULL_REQ => {
                    let frag = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                    let step = u64::from_le_bytes(payload[4..12].try_into().unwrap());
                    let attempt = u32::from_le_bytes(payload[12..16].try_into().unwrap());
                    saw_pull = Some((frag, step, attempt));
                    if !push_sent {
                        let push = encode_push_fragment(
                            id,
                            frag,
                            step,
                            attempt,
                            0,
                            &[0.1, 0.2, 0.3, 0.4],
                        );
                        write_frame(data, MSG_PUSH_FRAGMENT, &push).await.unwrap();
                        push_sent = true;
                    }
                }
                MSG_FINAL_MANIFEST => {
                    let step = u64::from_le_bytes(payload[2..10].try_into().unwrap());
                    write_frame(ctrl, MSG_FINAL_ACK, &encode_final_ack(step))
                        .await
                        .unwrap();
                    saw_final_manifest = true;
                }
                MSG_SHUTDOWN => break,
                other => panic!("learner {id} got unexpected msg {other}: {:?}", String::from_utf8_lossy(&payload)),
            }
        }
        assert!(saw_pull.is_some(), "learner {id} never received PULL_REQ");
    };

    tokio::join!(
        drive_learner(0, &mut c0, &mut d0),
        drive_learner(1, &mut c1, &mut d1),
    );

    let status = tokio::task::spawn_blocking(move || proc.child.wait().unwrap())
        .await
        .unwrap();
    assert!(status.success(), "yeto-syncer exited with {status}");
    std::fs::remove_dir_all(&root).unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn mtls_syncer_sighup_hot_reloads_certificates_without_dropping_active_stream() {
    let root = std::env::temp_dir().join(format!(
        "yeto-syncer-mtls-sighup-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let ca = TestCa::new("run-hup");
    let (srv_cert1, srv_der1, srv_key1) =
        ca.issue(&PeerRole::Syncer("actor".into()), &["localhost"]);
    let (srv_cert2, srv_der2, srv_key2) =
        ca.issue(&PeerRole::Syncer("actor".into()), &["localhost"]);
    assert_ne!(srv_der1, srv_der2);

    let ca_path = root.join("ca.crt");
    let cert_path = root.join("syncer.crt");
    let key_path = root.join("syncer.key");
    std::fs::write(&ca_path, &ca.ca_pem).unwrap();
    std::fs::write(&cert_path, &srv_cert1).unwrap();
    std::fs::write(&key_path, &srv_key1).unwrap();

    let mut proc = SyncerProc::spawn(&ca_path, &cert_path, &key_path, "run-hup", 2, 2, 1);
    let port = proc.port;

    let l0_conn = ca.connector(&PeerRole::Learner(0));
    let l1_conn = ca.connector(&PeerRole::Learner(1));

    // Learner 0 connects before SIGHUP and observes cert1.
    let mut c0 = dial_mtls(port, &l0_conn).await;
    assert_eq!(
        c0.get_ref().1.peer_certificates().unwrap()[0].as_ref(),
        srv_der1.as_slice()
    );
    write_frame(&mut c0, MSG_HELLO, &encode_hello(0, 10, 0))
        .await
        .unwrap();

    // Replace server certificate/key on disk and send SIGHUP to yeto-syncer.
    std::fs::write(&cert_path, &srv_cert2).unwrap();
    std::fs::write(&key_path, &srv_key2).unwrap();
    let pid = proc.child.id() as libc::pid_t;
    let rc = unsafe { libc::kill(pid, libc::SIGHUP) };
    assert_eq!(rc, 0, "sending SIGHUP to yeto-syncer failed");
    assert!(
        proc.wait_for_log("reloaded syncer mTLS certificates on SIGHUP", Duration::from_secs(5)),
        "yeto-syncer did not confirm SIGHUP mTLS reload"
    );

    // Learner 1 connects after SIGHUP and observes cert2.
    let mut c1 = dial_mtls(port, &l1_conn).await;
    assert_eq!(
        c1.get_ref().1.peer_certificates().unwrap()[0].as_ref(),
        srv_der2.as_slice()
    );
    write_frame(&mut c1, MSG_HELLO, &encode_hello(1, 20, 0))
        .await
        .unwrap();

    // Both learners (pre-SIGHUP c0 and post-SIGHUP c1) complete a full step together.
    write_frame(&mut c0, MSG_INIT_PARAMS, &encode_init_params(0, &[1.0, 2.0, 3.0, 4.0]))
        .await
        .unwrap();

    let drive = async |id: u32, ctrl: &mut TlsStream<TcpStream>| {
        loop {
            let (msg, payload) = read_frame(ctrl).await.unwrap();
            match msg {
                MSG_BCAST_FRAGMENT | MSG_FINAL_FRAGMENT | MSG_CHUNK => {}
                MSG_PULL_REQ => {
                    let frag = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                    let step = u64::from_le_bytes(payload[4..12].try_into().unwrap());
                    let attempt = u32::from_le_bytes(payload[12..16].try_into().unwrap());
                    let push = encode_push_fragment(id, frag, step, attempt, 0, &[0.5, 0.5, 0.5, 0.5]);
                    write_frame(ctrl, MSG_PUSH_FRAGMENT, &push).await.unwrap();
                }
                MSG_FINAL_MANIFEST => {
                    let step = u64::from_le_bytes(payload[2..10].try_into().unwrap());
                    write_frame(ctrl, MSG_FINAL_ACK, &encode_final_ack(step))
                        .await
                        .unwrap();
                    break;
                }
                MSG_SHUTDOWN => break,
                other => panic!("learner {id} unexpected msg {other}"),
            }
        }
    };

    tokio::join!(drive(0, &mut c0), drive(1, &mut c1));

    let status = tokio::task::spawn_blocking(move || proc.child.wait().unwrap())
        .await
        .unwrap();
    assert!(status.success(), "yeto-syncer exited with {status}");
    std::fs::remove_dir_all(&root).unwrap();
}
