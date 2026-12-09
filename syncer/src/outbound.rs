//! Outbound reverse-registration mode for zero-inbound-port `yeto-syncer`
//! deployments.
//!
//! When `--outbound-gateway <host:port>` is enabled, the syncer proactively
//! dials a `yeto-fabric gateway` over TLS 1.3 mTLS, maintains physically
//! isolated `control` and `bulk` Yamux reverse pools, verifies the gateway's
//! `fabric-gateway` X.509 URI SAN, and hands every accepted logical stream
//! directly into `server::handle_connection(SyncStream::Mux(...))`.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, oneshot, watch};
use tokio_rustls::TlsConnector;
use tokio_util::compat::{FuturesAsyncReadCompatExt, TokioAsyncReadCompatExt};
use tracing::{debug, info, warn};

use yeto_fabric::channel::ChannelClass;
use yeto_fabric::protocol::{
    read_json_frame, write_json_frame, ControlNotice, RegisterAck, RegisterRequest, ServiceSpec,
    StreamAck, StreamOpenHeader, FABRIC_PROTO_VERSION, MAX_CONTROL_FRAME_BYTES,
    MAX_REGISTER_FRAME_BYTES,
};
use yeto_fabric::transport::{
    build_yamux_config, compute_backoff_delay, drive_yamux_connection, OpenOutboundCmd,
    TcpMtlsDialer, TransportDialer, DEFAULT_MAX_CONN_RECEIVE_WINDOW, DEFAULT_MAX_STREAMS_PER_CONN,
};
use yeto_net_common::identity::PeerRole;
use yeto_net_common::socket::{BULK_TCP_NOTSENT_LOWAT, CONTROL_TCP_NOTSENT_LOWAT};
use yeto_net_common::tls::{load_client_config_from_paths, TlsMaterialPaths};

use crate::tls::SyncStream;

/// Default service name registered on the `yeto-fabric` gateway.
pub const DEFAULT_OUTBOUND_SERVICE: &str = "syncer";
/// Default TLS SNI server name used when dialing the `yeto-fabric` gateway.
pub const DEFAULT_OUTBOUND_SERVER_NAME: &str = "localhost";
/// Default number of outbound `bulk` reverse-pool TCP connections.
pub const DEFAULT_OUTBOUND_POOL_SIZE: usize = 4;
/// Default number of outbound `control` reverse-pool TCP connections.
pub const DEFAULT_OUTBOUND_CONTROL_POOL_SIZE: usize = 2;
/// Default initial reconnect backoff delay (ms).
pub const DEFAULT_OUTBOUND_RECONNECT_BASE_MS: u64 = 200;
/// Default maximum reconnect backoff delay (ms).
pub const DEFAULT_OUTBOUND_RECONNECT_MAX_MS: u64 = 15_000;
/// Default connect / TLS handshake timeout when dialing the gateway (s).
pub const DEFAULT_OUTBOUND_CONNECT_TIMEOUT_S: u64 = 10;

/// Configuration for the syncer's outbound `yeto-fabric` reverse pool.
///
/// Transport-only: deliberately excluded from `server::Config::semantic_profile_hash`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OutboundConfig {
    pub gateway_addr: String,
    pub service_name: String,
    /// Optional explicit node identifier; derived from the client certificate
    /// URI SAN (`syncer` or `fabric-node` role) when omitted.
    pub node_id: Option<String>,
    pub server_name: String,
    pub tls: TlsMaterialPaths,
    pub control_pool_size: usize,
    pub bulk_pool_size: usize,
    pub control_notsent_lowat: u32,
    pub bulk_notsent_lowat: u32,
    pub reconnect_base_delay: Duration,
    pub reconnect_max_delay: Duration,
    pub connect_timeout: Duration,
    pub max_streams_per_conn: usize,
    pub max_conn_receive_window: usize,
}

impl OutboundConfig {
    pub fn with_defaults(
        gateway_addr: String,
        service_name: String,
        tls: TlsMaterialPaths,
    ) -> Self {
        Self {
            gateway_addr,
            service_name,
            node_id: None,
            server_name: DEFAULT_OUTBOUND_SERVER_NAME.to_string(),
            tls,
            control_pool_size: DEFAULT_OUTBOUND_CONTROL_POOL_SIZE,
            bulk_pool_size: DEFAULT_OUTBOUND_POOL_SIZE,
            control_notsent_lowat: CONTROL_TCP_NOTSENT_LOWAT,
            bulk_notsent_lowat: BULK_TCP_NOTSENT_LOWAT,
            reconnect_base_delay: Duration::from_millis(DEFAULT_OUTBOUND_RECONNECT_BASE_MS),
            reconnect_max_delay: Duration::from_millis(DEFAULT_OUTBOUND_RECONNECT_MAX_MS),
            connect_timeout: Duration::from_secs(DEFAULT_OUTBOUND_CONNECT_TIMEOUT_S),
            max_streams_per_conn: DEFAULT_MAX_STREAMS_PER_CONN,
            max_conn_receive_window: DEFAULT_MAX_CONN_RECEIVE_WINDOW,
        }
    }

    /// Validate static configuration fields before loading certificate files.
    pub fn validate_fields(&self) -> Result<()> {
        let addr = self.gateway_addr.trim();
        ensure!(
            !addr.is_empty() && addr.contains(':'),
            "--outbound-gateway must be host:port, got {:?}",
            self.gateway_addr
        );
        validate_service_name(&self.service_name)?;
        ensure!(
            !self.server_name.trim().is_empty(),
            "--outbound-server-name must not be empty"
        );
        if let Some(node_id) = &self.node_id {
            validate_segment("--outbound-node-id", node_id)?;
        }
        ensure!(
            self.control_pool_size + self.bulk_pool_size > 0,
            "outbound reverse pool requires at least one control or bulk connection"
        );
        ensure!(
            !self.reconnect_base_delay.is_zero() && !self.reconnect_max_delay.is_zero(),
            "outbound reconnect backoff delays must be positive"
        );
        ensure!(
            self.reconnect_base_delay <= self.reconnect_max_delay,
            "--outbound-reconnect-base-ms ({:?}) must not exceed --outbound-reconnect-max-ms ({:?})",
            self.reconnect_base_delay,
            self.reconnect_max_delay
        );
        ensure!(
            !self.connect_timeout.is_zero(),
            "outbound connect timeout must be positive"
        );
        ensure!(
            self.max_streams_per_conn > 0,
            "outbound max_streams_per_conn must be positive"
        );
        Ok(())
    }

    fn load_validated(&self) -> Result<LoadedOutbound> {
        self.validate_fields()?;
        let (client_cfg, client_ident) = load_client_config_from_paths(&self.tls)
            .context("load outbound syncer TLS 1.3 mTLS client configuration")?;
        let ident = client_ident.ok_or_else(|| {
            anyhow::anyhow!(
                "outbound client certificate {} must contain a canonical yeto URI SAN \
                 (urn:yeto:run:<run_id>:role:syncer|fabric-node:id:<id>)",
                self.tls.cert_path.display()
            )
        })?;
        let cert_node_id = match &ident.role {
            PeerRole::Syncer(id) | PeerRole::FabricNode(id) => id.clone(),
            other => bail!(
                "outbound certificate role {:?} is not permitted for fabric registration \
                 (expected 'syncer' or 'fabric-node')",
                other.role_name()
            ),
        };
        let node_id = match &self.node_id {
            Some(explicit) => {
                ensure!(
                    explicit == &cert_node_id,
                    "--outbound-node-id {:?} does not match certificate id {:?}",
                    explicit,
                    cert_node_id
                );
                explicit.clone()
            }
            None => cert_node_id,
        };
        let run_id = self
            .tls
            .expected_run_id
            .clone()
            .unwrap_or_else(|| ident.run_id.clone());
        ensure!(
            run_id == ident.run_id,
            "outbound run_id {:?} does not match certificate run_id {:?}",
            run_id,
            ident.run_id
        );
        Ok(LoadedOutbound {
            connector: TlsConnector::from(client_cfg),
            run_id,
            node_id,
        })
    }
}

struct LoadedOutbound {
    connector: TlsConnector,
    run_id: String,
    node_id: String,
}

fn validate_segment(flag: &str, value: &str) -> Result<()> {
    ensure!(
        !value.is_empty() && value.len() <= 128,
        "{flag} must be 1..=128 ASCII characters, got {value:?}"
    );
    ensure!(
        value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')),
        "{flag} {value:?} contains invalid characters (only [A-Za-z0-9._-] are permitted)"
    );
    Ok(())
}

pub fn validate_service_name(name: &str) -> Result<()> {
    validate_segment("--outbound-service", name)
}

/// An accepted logical Yamux stream ready for `server::handle_connection`.
pub struct AcceptedMuxStream {
    pub stream: SyncStream,
    pub peer_addr: Option<SocketAddr>,
    pub request_id: String,
    pub service: String,
    pub class: ChannelClass,
}

/// Live handle managing outbound `control` + `bulk` reverse-pool workers.
pub struct OutboundRuntime {
    node_id: String,
    run_id: String,
    service_name: String,
    gateway_addr: String,
    drain_tx: watch::Sender<bool>,
    draining: Arc<AtomicBool>,
    workers: Vec<tokio::task::JoinHandle<()>>,
}

impl OutboundRuntime {
    /// Validate TLS credentials and start outbound reverse-registration workers.
    pub fn start(
        cfg: OutboundConfig,
    ) -> Result<(Self, mpsc::UnboundedReceiver<AcceptedMuxStream>)> {
        let loaded = cfg.load_validated()?;
        let (stream_tx, stream_rx) = mpsc::unbounded_channel::<AcceptedMuxStream>();
        let (drain_tx, drain_rx) = watch::channel(false);
        let draining = Arc::new(AtomicBool::new(false));

        let dialer = Arc::new(TcpMtlsDialer {
            gateway_addr: cfg.gateway_addr.clone(),
            server_name: cfg.server_name.clone(),
            connector: loaded.connector,
            expected_run_id: Some(loaded.run_id.clone()),
            control_notsent_lowat: cfg.control_notsent_lowat,
            bulk_notsent_lowat: cfg.bulk_notsent_lowat,
            connect_timeout: cfg.connect_timeout,
            outer_transport: yeto_fabric::ws::OuterTransport::Tcp,
            ws_client: None,
        });

        static INSTANCE_SEQ: AtomicU64 = AtomicU64::new(1);
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let instance_id = format!(
            "{:x}-{}",
            now_ms,
            INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed)
        );

        let mut workers = Vec::with_capacity(cfg.control_pool_size + cfg.bulk_pool_size);
        let mut salt = 0u64;
        for (class, count) in [
            (ChannelClass::Control, cfg.control_pool_size),
            (ChannelClass::Bulk, cfg.bulk_pool_size),
        ] {
            for slot in 0..count {
                salt += 1;
                let conn_prefix = format!(
                    "syncer-{}-{}-{instance_id}-{slot}",
                    loaded.node_id,
                    class.as_str()
                );
                let worker_ctx = WorkerContext {
                    dialer: Arc::clone(&dialer),
                    run_id: loaded.run_id.clone(),
                    node_id: loaded.node_id.clone(),
                    service_name: cfg.service_name.clone(),
                    class,
                    conn_prefix,
                    salt,
                    reconnect_base_delay: cfg.reconnect_base_delay,
                    reconnect_max_delay: cfg.reconnect_max_delay,
                    max_streams_per_conn: cfg.max_streams_per_conn,
                    max_conn_receive_window: cfg.max_conn_receive_window,
                    draining: Arc::clone(&draining),
                    stream_tx: stream_tx.clone(),
                };
                let worker_drain_rx = drain_rx.clone();
                workers.push(tokio::spawn(async move {
                    run_outbound_worker(worker_ctx, worker_drain_rx).await;
                }));
            }
        }

        info!(
            gateway = %cfg.gateway_addr,
            node_id = %loaded.node_id,
            service = %cfg.service_name,
            run_id = %loaded.run_id,
            control_pool = cfg.control_pool_size,
            bulk_pool = cfg.bulk_pool_size,
            "syncer outbound reverse-registration pool started"
        );

        Ok((
            Self {
                node_id: loaded.node_id,
                run_id: loaded.run_id,
                service_name: cfg.service_name,
                gateway_addr: cfg.gateway_addr,
                drain_tx,
                draining,
                workers,
            },
            stream_rx,
        ))
    }

    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    #[allow(dead_code)]
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    #[allow(dead_code)]
    pub fn service_name(&self) -> &str {
        &self.service_name
    }

    #[allow(dead_code)]
    pub fn gateway_addr(&self) -> &str {
        &self.gateway_addr
    }

    /// Gracefully notify the gateway of drain, send Yamux `GoAway`, and stop
    /// all reconnect loops without blocking process exit indefinitely.
    pub async fn shutdown(mut self) {
        self.draining.store(true, Ordering::Release);
        let _ = self.drain_tx.send(true);
        for worker in self.workers.drain(..) {
            let _ = tokio::time::timeout(Duration::from_secs(3), worker).await;
        }
    }
}

struct WorkerContext {
    dialer: Arc<TcpMtlsDialer>,
    run_id: String,
    node_id: String,
    service_name: String,
    class: ChannelClass,
    conn_prefix: String,
    salt: u64,
    reconnect_base_delay: Duration,
    reconnect_max_delay: Duration,
    max_streams_per_conn: usize,
    max_conn_receive_window: usize,
    draining: Arc<AtomicBool>,
    stream_tx: mpsc::UnboundedSender<AcceptedMuxStream>,
}

async fn wait_backoff_or_drain(
    delay: Duration,
    drain_rx: &mut watch::Receiver<bool>,
) -> bool {
    if *drain_rx.borrow() {
        return true;
    }
    tokio::select! {
        _ = drain_rx.changed() => *drain_rx.borrow(),
        _ = tokio::time::sleep(delay) => *drain_rx.borrow(),
    }
}

async fn run_outbound_worker(ctx: WorkerContext, mut drain_rx: watch::Receiver<bool>) {
    let mut attempt: u32 = 0;
    let mut epoch: u64 = 0;

    loop {
        if *drain_rx.borrow() || ctx.draining.load(Ordering::Acquire) {
            break;
        }
        epoch += 1;
        let conn_id = format!("{}-e{epoch}", ctx.conn_prefix);

        let dial_res = tokio::select! {
            _ = drain_rx.changed() => {
                if *drain_rx.borrow() {
                    break;
                }
                continue;
            }
            res = ctx.dialer.dial(ctx.class) => res,
        };

        let (mut tls, gw_ident) = match dial_res {
            Ok(pair) => pair,
            Err(err) => {
                let delay = compute_backoff_delay(
                    ctx.reconnect_base_delay,
                    ctx.reconnect_max_delay,
                    attempt,
                    ctx.salt.wrapping_add(epoch),
                );
                warn!(
                    gateway = %ctx.dialer.gateway_addr,
                    pool = %ctx.class,
                    conn_id = %conn_id,
                    attempt,
                    retry_in_ms = delay.as_millis() as u64,
                    "syncer outbound dial failed; retrying with backoff: {err:#}"
                );
                attempt = attempt.saturating_add(1);
                if wait_backoff_or_drain(delay, &mut drain_rx).await {
                    break;
                }
                continue;
            }
        };

        if !matches!(gw_ident.role, Some(PeerRole::FabricGateway(_))) {
            let delay = compute_backoff_delay(
                ctx.reconnect_base_delay,
                ctx.reconnect_max_delay,
                attempt,
                ctx.salt.wrapping_add(epoch),
            );
            warn!(
                gateway = %ctx.dialer.gateway_addr,
                pool = %ctx.class,
                conn_id = %conn_id,
                peer_role = ?gw_ident.role,
                retry_in_ms = delay.as_millis() as u64,
                "gateway certificate role is not fabric-gateway; refusing tunnel"
            );
            attempt = attempt.saturating_add(1);
            if wait_backoff_or_drain(delay, &mut drain_rx).await {
                break;
            }
            continue;
        }

        let reg_req = RegisterRequest {
            proto: FABRIC_PROTO_VERSION,
            run_id: ctx.run_id.clone(),
            node_id: ctx.node_id.clone(),
            pool_class: ctx.class,
            conn_id: conn_id.clone(),
            services: vec![ServiceSpec {
                name: ctx.service_name.clone(),
                local_addr: "inproc:syncer".to_string(),
                class: ctx.class,
            }],
            drain_capable: true,
        };
        let reg_res: Result<()> = async {
            write_json_frame(&mut tls, &reg_req, MAX_REGISTER_FRAME_BYTES).await?;
            let ack: RegisterAck = tokio::time::timeout(
                Duration::from_secs(10),
                read_json_frame(&mut tls, MAX_REGISTER_FRAME_BYTES),
            )
            .await
            .context("registration ack timeout")?
            .context("read registration ack")?;
            if !ack.ok {
                bail!(
                    "gateway rejected syncer registration: {}",
                    ack.error.unwrap_or_else(|| "unknown error".to_string())
                );
            }
            Ok(())
        }
        .await;

        if let Err(err) = reg_res {
            let delay = compute_backoff_delay(
                ctx.reconnect_base_delay,
                ctx.reconnect_max_delay,
                attempt,
                ctx.salt.wrapping_add(epoch),
            );
            warn!(
                gateway = %ctx.dialer.gateway_addr,
                pool = %ctx.class,
                conn_id = %conn_id,
                attempt,
                retry_in_ms = delay.as_millis() as u64,
                "syncer outbound registration failed; retrying with backoff: {err:#}"
            );
            attempt = attempt.saturating_add(1);
            if wait_backoff_or_drain(delay, &mut drain_rx).await {
                break;
            }
            continue;
        }

        // Registered cleanly — reset reconnect backoff.
        attempt = 0;
        info!(
            gateway = %ctx.dialer.gateway_addr,
            node_id = %ctx.node_id,
            service = %ctx.service_name,
            pool = %ctx.class,
            conn_id = %conn_id,
            "syncer outbound reverse session registered"
        );

        let yamux_cfg = build_yamux_config(
            ctx.class,
            ctx.max_streams_per_conn,
            ctx.max_conn_receive_window,
        );
        let yamux_conn = yamux::Connection::new(tls.compat(), yamux_cfg, yamux::Mode::Server);

        let (open_tx, open_rx) = mpsc::channel(8);
        let (inbound_tx, mut inbound_rx) = mpsc::unbounded_channel::<yamux::Stream>();
        let (close_tx, close_rx) = oneshot::channel();
        let closed_flag = Arc::new(AtomicBool::new(false));

        let driver_handle = tokio::spawn(drive_yamux_connection(
            yamux_conn,
            open_rx,
            inbound_tx,
            close_rx,
            Arc::clone(&closed_flag),
        ));

        let expected_service = ctx.service_name.clone();
        let class = ctx.class;
        let peer_addr = gw_ident.peer_addr;
        let draining = Arc::clone(&ctx.draining);
        let stream_tx = ctx.stream_tx.clone();
        let inbound_handle = tokio::spawn(async move {
            while let Some(raw_stream) = inbound_rx.recv().await {
                let expected = expected_service.clone();
                let dr = Arc::clone(&draining);
                let tx = stream_tx.clone();
                tokio::spawn(async move {
                    accept_inbound_mux_stream(raw_stream, &expected, class, peer_addr, dr, tx).await;
                });
            }
        });

        let mut close_tx_opt = Some(close_tx);
        let mut driver_handle_opt = Some(driver_handle);
        let drained = loop {
            if *drain_rx.borrow() || ctx.draining.load(Ordering::Acquire) {
                break true;
            }
            if closed_flag.load(Ordering::Acquire) {
                break false;
            }
            tokio::select! {
                _ = drain_rx.changed() => {
                    if *drain_rx.borrow() {
                        break true;
                    }
                }
                res = driver_handle_opt.as_mut().unwrap() => {
                    let _ = res;
                    driver_handle_opt = None;
                    break false;
                }
            }
        };

        if drained {
            // Inform gateway immediately so new streams are not scheduled onto
            // this closing session.
            let (rep_tx, rep_rx) = oneshot::channel();
            if open_tx.send(OpenOutboundCmd { reply: rep_tx }).await.is_ok() {
                if let Ok(Ok(Ok(ctrl_stream))) =
                    tokio::time::timeout(Duration::from_secs(1), rep_rx).await
                {
                    let mut compat = ctrl_stream.compat();
                    let notice = ControlNotice::Drain {
                        conn_id: conn_id.clone(),
                        reason: "syncer_shutdown".to_string(),
                    };
                    let _ =
                        write_json_frame(&mut compat, &notice, MAX_CONTROL_FRAME_BYTES).await;
                    let _ = compat.shutdown().await;
                }
            }
            if let Some(tx) = close_tx_opt.take() {
                let _ = tx.send(());
            }
            if let Some(dh) = driver_handle_opt.take() {
                let _ = tokio::time::timeout(Duration::from_secs(2), dh).await;
            }
            inbound_handle.abort();
            debug!(conn_id = %conn_id, pool = %ctx.class, "syncer outbound session drained");
            break;
        }

        // Unexpected disconnect: clean up and reconnect with jittered backoff.
        if let Some(dh) = driver_handle_opt.take() {
            let _ = dh.await;
        }
        inbound_handle.abort();
        let delay = compute_backoff_delay(
            ctx.reconnect_base_delay,
            ctx.reconnect_max_delay,
            attempt,
            ctx.salt.wrapping_add(epoch),
        );
        warn!(
            gateway = %ctx.dialer.gateway_addr,
            pool = %ctx.class,
            conn_id = %conn_id,
            attempt,
            retry_in_ms = delay.as_millis() as u64,
            "syncer outbound reverse session disconnected; reconnecting"
        );
        attempt = attempt.saturating_add(1);
        if wait_backoff_or_drain(delay, &mut drain_rx).await {
            break;
        }
    }
}

async fn accept_inbound_mux_stream(
    raw_stream: yamux::Stream,
    expected_service: &str,
    class: ChannelClass,
    peer_addr: Option<SocketAddr>,
    draining: Arc<AtomicBool>,
    stream_tx: mpsc::UnboundedSender<AcceptedMuxStream>,
) {
    let mut stream = raw_stream.compat();
    let header: StreamOpenHeader = match tokio::time::timeout(
        Duration::from_secs(10),
        read_json_frame(&mut stream, MAX_CONTROL_FRAME_BYTES),
    )
    .await
    {
        Ok(Ok(h)) => h,
        Ok(Err(err)) => {
            debug!("failed reading outbound StreamOpenHeader: {err:#}");
            return;
        }
        Err(_) => {
            debug!("timed out reading outbound StreamOpenHeader");
            return;
        }
    };

    if draining.load(Ordering::Acquire) {
        let _ = write_json_frame(
            &mut stream,
            &StreamAck::refused("syncer is draining"),
            MAX_CONTROL_FRAME_BYTES,
        )
        .await;
        let _ = stream.shutdown().await;
        return;
    }

    if header.service != expected_service {
        warn!(
            requested = %header.service,
            expected = %expected_service,
            request_id = %header.request_id,
            "rejecting unauthorized outbound fabric service request"
        );
        let _ = write_json_frame(
            &mut stream,
            &StreamAck::unauthorized(format!(
                "service {:?} is not allowed on this syncer (expected {:?})",
                header.service, expected_service
            )),
            MAX_CONTROL_FRAME_BYTES,
        )
        .await;
        let _ = stream.shutdown().await;
        return;
    }

    if let Err(err) = write_json_frame(&mut stream, &StreamAck::ok(), MAX_CONTROL_FRAME_BYTES).await
    {
        debug!(request_id = %header.request_id, "failed sending StreamAck::ok: {err:#}");
        return;
    }

    let accepted = AcceptedMuxStream {
        stream: SyncStream::from_mux_compat(stream),
        peer_addr,
        request_id: header.request_id,
        service: header.service,
        class,
    };
    if stream_tx.send(accepted).is_err() {
        debug!("syncer outbound stream receiver closed; dropping accepted mux stream");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use yeto_net_common::identity::format_identity_uri;

    fn write_test_certs(
        dir: &std::path::Path,
        run_id: &str,
        role: &PeerRole,
    ) -> TlsMaterialPaths {
        let mut ca_params = rcgen::CertificateParams::default();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Constrained(0));
        ca_params.key_usages = vec![
            rcgen::KeyUsagePurpose::KeyCertSign,
            rcgen::KeyUsagePurpose::CrlSign,
        ];
        let ca_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
        let ca_cert = ca_params.self_signed(&ca_key).unwrap();

        let uri = format_identity_uri(run_id, role).unwrap();
        let mut leaf_params = rcgen::CertificateParams::default();
        leaf_params.is_ca = rcgen::IsCa::NoCa;
        leaf_params.extended_key_usages = vec![
            rcgen::ExtendedKeyUsagePurpose::ServerAuth,
            rcgen::ExtendedKeyUsagePurpose::ClientAuth,
        ];
        leaf_params.subject_alt_names = vec![rcgen::SanType::URI(uri.try_into().unwrap())];
        let leaf_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
        let leaf_cert = leaf_params.signed_by(&leaf_key, &ca_cert, &ca_key).unwrap();

        let ca_path = dir.join("ca.crt");
        let cert_path = dir.join("client.crt");
        let key_path = dir.join("client.key");
        std::fs::write(&ca_path, ca_cert.pem()).unwrap();
        std::fs::write(&cert_path, leaf_cert.pem()).unwrap();
        std::fs::write(&key_path, leaf_key.serialize_pem()).unwrap();

        TlsMaterialPaths {
            ca_path,
            cert_path,
            key_path,
            expected_run_id: Some(run_id.to_string()),
        }
    }

    #[test]
    fn outbound_config_field_validation_rejects_bad_inputs() {
        let dummy_tls = TlsMaterialPaths {
            ca_path: PathBuf::from("/tmp/ca.crt"),
            cert_path: PathBuf::from("/tmp/syncer.crt"),
            key_path: PathBuf::from("/tmp/syncer.key"),
            expected_run_id: None,
        };
        let valid = OutboundConfig::with_defaults(
            "127.0.0.1:8443".into(),
            "syncer-actor".into(),
            dummy_tls.clone(),
        );
        assert!(valid.validate_fields().is_ok());

        let mut bad_addr = valid.clone();
        bad_addr.gateway_addr = "missing-port".into();
        assert!(bad_addr.validate_fields().is_err());

        let mut bad_svc = valid.clone();
        bad_svc.service_name = "bad service/name".into();
        assert!(bad_svc.validate_fields().is_err());

        let mut zero_pools = valid.clone();
        zero_pools.control_pool_size = 0;
        zero_pools.bulk_pool_size = 0;
        assert!(zero_pools.validate_fields().is_err());

        let mut inverted_backoff = valid.clone();
        inverted_backoff.reconnect_base_delay = Duration::from_secs(5);
        inverted_backoff.reconnect_max_delay = Duration::from_secs(1);
        assert!(inverted_backoff.validate_fields().is_err());
    }

    #[test]
    fn outbound_load_validated_derives_node_id_and_enforces_role_and_match() {
        let root = std::env::temp_dir().join(format!(
            "yeto-syncer-outbound-unit-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // Syncer certificate derives node_id automatically.
        let tls = write_test_certs(&root, "run-out", &PeerRole::Syncer("actor".into()));
        let cfg = OutboundConfig::with_defaults(
            "127.0.0.1:8443".into(),
            "syncer-actor".into(),
            tls.clone(),
        );
        let loaded = cfg.load_validated().unwrap();
        assert_eq!(loaded.node_id, "actor");
        assert_eq!(loaded.run_id, "run-out");

        // Mismatched --outbound-node-id is rejected.
        let mut mismatch = cfg.clone();
        mismatch.node_id = Some("critic".into());
        assert!(mismatch.load_validated().is_err());

        // Non-syncer/fabric-node role (e.g. learner) is rejected.
        let learner_dir = root.join("learner");
        std::fs::create_dir_all(&learner_dir).unwrap();
        let learner_tls = write_test_certs(&learner_dir, "run-out", &PeerRole::Learner(0));
        let bad_role_cfg = OutboundConfig::with_defaults(
            "127.0.0.1:8443".into(),
            "syncer-actor".into(),
            learner_tls,
        );
        assert!(bad_role_cfg.load_validated().is_err());

        std::fs::remove_dir_all(&root).unwrap();
    }
}
