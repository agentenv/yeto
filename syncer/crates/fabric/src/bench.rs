//! Self-contained loopback throughput and control-isolation benchmark
//! (`yeto-fabric bench`).

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_rustls::{TlsAcceptor, TlsConnector};

use yeto_net_common::identity::{format_identity_uri, PeerRole};
use yeto_net_common::tls::{
    build_mtls_client_config, build_mtls_server_config, TlsMaterialPaths,
};

use crate::agent::{AgentConfig, RunningAgent};
use crate::channel::{ChannelClass, FabricChannel, StreamRequest};
use crate::gateway::{GatewayConfig, RunningGateway};
use crate::protocol::ServiceSpec;

#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub total_bytes: u64,
    pub streams: usize,
    pub bulk_conns: usize,
    pub control_conns: usize,
    pub chunk_bytes: usize,
    pub check_control_rtt: bool,
    pub min_mb_s: Option<f64>,
    pub json_output: bool,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            total_bytes: 256 * 1024 * 1024,
            streams: 4,
            bulk_conns: 4,
            control_conns: 2,
            chunk_bytes: 256 * 1024,
            check_control_rtt: true,
            min_mb_s: None,
            json_output: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchReport {
    pub total_bytes: u64,
    pub streams: usize,
    pub bulk_conns: usize,
    pub control_conns: usize,
    pub chunk_bytes: usize,
    pub elapsed_s: f64,
    pub throughput_mb_s: f64,
    pub throughput_mib_s: f64,
    pub control_probes: usize,
    pub control_rtt_p50_ms: Option<f64>,
    pub control_rtt_max_ms: Option<f64>,
}

fn generate_ephemeral_bench_pki(
    run_id: &str,
    node_id: &str,
) -> Result<(TlsAcceptor, TlsConnector)> {
    let mut ca_params = rcgen::CertificateParams::default();
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Constrained(0));
    ca_params.key_usages = vec![
        rcgen::KeyUsagePurpose::KeyCertSign,
        rcgen::KeyUsagePurpose::CrlSign,
    ];
    ca_params
        .distinguished_name
        .push(rcgen::DnType::CommonName, format!("yeto-run-ca-{run_id}"));
    let ca_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519)?;
    let ca_cert = ca_params.self_signed(&ca_key)?;
    let ca_pem = ca_cert.pem().into_bytes();

    let issue = |role: &PeerRole, dns: &[&str]| -> Result<(Vec<u8>, Vec<u8>)> {
        let uri = format_identity_uri(run_id, role)?;
        let mut params = rcgen::CertificateParams::default();
        params.is_ca = rcgen::IsCa::NoCa;
        params.extended_key_usages = vec![
            rcgen::ExtendedKeyUsagePurpose::ServerAuth,
            rcgen::ExtendedKeyUsagePurpose::ClientAuth,
        ];
        params.subject_alt_names = vec![rcgen::SanType::URI(uri.try_into()?)];
        for name in dns {
            params
                .subject_alt_names
                .push(rcgen::SanType::DnsName((*name).try_into()?));
        }
        let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519)?;
        let cert = params.signed_by(&key, &ca_cert, &ca_key)?;
        Ok((cert.pem().into_bytes(), key.serialize_pem().into_bytes()))
    };

    let (gw_cert, gw_key) = issue(&PeerRole::FabricGateway("bench-gw".into()), &["localhost"])?;
    let (ag_cert, ag_key) = issue(&PeerRole::FabricNode(node_id.into()), &[])?;

    let srv_cfg = build_mtls_server_config(&ca_pem, &gw_cert, &gw_key)?;
    let cli_cfg = build_mtls_client_config(&ca_pem, &ag_cert, &ag_key)?;
    Ok((TlsAcceptor::from(srv_cfg), TlsConnector::from(cli_cfg)))
}

/// Execute the self-contained loopback mTLS + Yamux throughput benchmark.
pub async fn run_bench(cfg: BenchConfig) -> Result<BenchReport> {
    ensure!(cfg.total_bytes > 0, "--bytes must be > 0");
    ensure!(cfg.streams > 0, "--streams must be > 0");
    ensure!(cfg.bulk_conns > 0, "--bulk-conns must be > 0");
    ensure!(cfg.chunk_bytes > 0, "--chunk-bytes must be > 0");

    let run_id = "fabric-bench";
    let node_id = "bench-node-0";
    let (acceptor, connector) = generate_ephemeral_bench_pki(run_id, node_id)?;

    // 1. Local TCP sink (reads until EOF, replies with u64 BE byte count).
    let sink_listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let sink_addr = sink_listener.local_addr()?;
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
                let _ = sock.shutdown().await;
            });
        }
    });

    // 2. Local TCP control ping-echo service (echoes 8-byte ping frames).
    let ping_listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let ping_addr = ping_listener.local_addr()?;
    let ping_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = ping_listener.accept().await {
            let _ = sock.set_nodelay(true);
            tokio::spawn(async move {
                let mut buf = [0u8; 8];
                while sock.read_exact(&mut buf).await.is_ok() {
                    if sock.write_all(&buf).await.is_err() {
                        break;
                    }
                }
            });
        }
    });

    let dummy_tls = TlsMaterialPaths {
        ca_path: PathBuf::new(),
        cert_path: PathBuf::new(),
        key_path: PathBuf::new(),
        expected_run_id: Some(run_id.to_string()),
    };

    let gw_cfg = GatewayConfig::with_defaults(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        dummy_tls.clone(),
    );
    let gw = RunningGateway::start_with_tls(gw_cfg, acceptor, Some(run_id.to_string())).await?;

    let mut ag_cfg = AgentConfig::with_defaults(
        gw.listen_addr.to_string(),
        "localhost".to_string(),
        dummy_tls,
        node_id.to_string(),
        run_id.to_string(),
        vec![
            ServiceSpec {
                name: "bench-sink".to_string(),
                local_addr: sink_addr.to_string(),
                class: ChannelClass::Bulk,
            },
            ServiceSpec {
                name: "bench-ping".to_string(),
                local_addr: ping_addr.to_string(),
                class: ChannelClass::Control,
            },
        ],
    );
    ag_cfg.control_conns = cfg.control_conns.max(1);
    ag_cfg.bulk_conns = cfg.bulk_conns;
    let agent = RunningAgent::start_with_connector(ag_cfg, connector).await?;
    ensure!(
        agent
            .wait_until_connected(cfg.control_conns.max(1), cfg.bulk_conns, Duration::from_secs(10))
            .await,
        "timed out waiting for bench agent pools to register"
    );

    // Pre-allocate reusable payload chunk.
    let chunk = Arc::new(vec![0xA5u8; cfg.chunk_bytes]);
    let base_per_stream = cfg.total_bytes / cfg.streams as u64;
    let rem = cfg.total_bytes % cfg.streams as u64;

    // Optional concurrent control-pool RTT probe while bulk transfer saturates the bulk pool.
    let bench_done = Arc::new(AtomicBool::new(false));
    let ctrl_handle = if cfg.check_control_rtt {
        let core_c = Arc::clone(&gw.core);
        let done_c = Arc::clone(&bench_done);
        Some(tokio::spawn(async move {
            let mut rtts_ms = Vec::new();
            if let Ok(mut ctrl_stream) = core_c
                .open_stream(StreamRequest {
                    node_id: node_id.to_string(),
                    service: "bench-ping".to_string(),
                    class: ChannelClass::Control,
                    metadata: BTreeMap::new(),
                })
                .await
            {
                let mut seq = 0u64;
                let mut resp = [0u8; 8];
                while !done_c.load(Ordering::Acquire) {
                    seq += 1;
                    let t0 = Instant::now();
                    if ctrl_stream.write_all(&seq.to_be_bytes()).await.is_err() {
                        break;
                    }
                    if ctrl_stream.read_exact(&mut resp).await.is_err() {
                        break;
                    }
                    rtts_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
            rtts_ms
        }))
    } else {
        None
    };

    let start = Instant::now();
    let mut handles = Vec::with_capacity(cfg.streams);
    for idx in 0..cfg.streams {
        let target = base_per_stream + if (idx as u64) < rem { 1 } else { 0 };
        let core_c = Arc::clone(&gw.core);
        let chunk_c = Arc::clone(&chunk);
        handles.push(tokio::spawn(async move {
            let mut stream = core_c
                .open_stream(StreamRequest {
                    node_id: node_id.to_string(),
                    service: "bench-sink".to_string(),
                    class: ChannelClass::Bulk,
                    metadata: BTreeMap::new(),
                })
                .await
                .context("open bulk bench stream")?;

            let mut remaining = target;
            while remaining > 0 {
                let n = (remaining as usize).min(chunk_c.len());
                stream.write_all(&chunk_c[..n]).await?;
                remaining -= n as u64;
            }
            stream.shutdown().await?;

            let mut ack = [0u8; 8];
            stream.read_exact(&mut ack).await?;
            let received = u64::from_be_bytes(ack);
            ensure!(
                received == target,
                "sink byte count mismatch: sent {target}, received {received}"
            );
            Ok::<u64, anyhow::Error>(received)
        }));
    }

    let mut verified_total = 0u64;
    for h in handles {
        verified_total += h.await.context("bench stream join")??;
    }
    let elapsed_s = start.elapsed().as_secs_f64().max(1e-9);
    bench_done.store(true, Ordering::Release);

    let mut rtts_ms = match ctrl_handle {
        Some(h) => h.await.unwrap_or_default(),
        None => Vec::new(),
    };
    rtts_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let control_rtt_p50_ms = if rtts_ms.is_empty() {
        None
    } else {
        Some(rtts_ms[rtts_ms.len() / 2])
    };
    let control_rtt_max_ms = rtts_ms.last().copied();

    agent.graceful_shutdown().await;
    gw.graceful_shutdown().await;
    sink_task.abort();
    ping_task.abort();

    ensure!(
        verified_total == cfg.total_bytes,
        "total bytes mismatch: expected {}, verified {verified_total}",
        cfg.total_bytes
    );

    let throughput_mb_s = (verified_total as f64) / 1_000_000.0 / elapsed_s;
    let throughput_mib_s = (verified_total as f64) / (1024.0 * 1024.0) / elapsed_s;
    let report = BenchReport {
        total_bytes: verified_total,
        streams: cfg.streams,
        bulk_conns: cfg.bulk_conns,
        control_conns: cfg.control_conns,
        chunk_bytes: cfg.chunk_bytes,
        elapsed_s,
        throughput_mb_s,
        throughput_mib_s,
        control_probes: rtts_ms.len(),
        control_rtt_p50_ms,
        control_rtt_max_ms,
    };

    if let Some(min_mb_s) = cfg.min_mb_s {
        ensure!(
            report.throughput_mb_s >= min_mb_s,
            "throughput {:.2} MB/s is below required --min-mb-s {:.2} MB/s",
            report.throughput_mb_s,
            min_mb_s
        );
    }

    Ok(report)
}
