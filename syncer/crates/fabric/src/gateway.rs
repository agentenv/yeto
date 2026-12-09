//! Stateless rendezvous gateway (`yeto-fabric gateway`).
//!
//! Accepts outbound mTLS connections from remote `yeto-fabric agent` processes,
//! enforces X.509 URI SAN `run_id` and `node_id` matching, maintains physically
//! isolated `control` and `bulk` Yamux pools, implements [`FabricChannel`], and
//! exposes local Unix/TCP bridge, HTTP reverse-forwarding (with explicit
//! `X-Yeto-Non-Delivery: 1` headers), and `/healthz` + `/metrics` + `/drain`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use async_trait::async_trait;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream, UnixListener};
use tokio::sync::{mpsc, oneshot, watch, Notify};
use tokio_rustls::TlsAcceptor;
use tokio_util::compat::{FuturesAsyncReadCompatExt, TokioAsyncReadCompatExt};
use tracing::{debug, info, warn};

use yeto_net_common::identity::{PeerIdentity, PeerRole};
use yeto_net_common::socket::{BULK_TCP_NOTSENT_LOWAT, CONTROL_TCP_NOTSENT_LOWAT};
use yeto_net_common::tls::{load_server_config_from_paths, TlsMaterialPaths};

use crate::admin::{spawn_admin_server, AdminProvider};
use crate::channel::{
    ChannelClass, FabricChannel, FabricMetricsSnapshot, FabricStream, NodePoolSnapshot,
    OpenStreamError, StreamAccounting, StreamRequest,
};
use crate::metrics::{unix_now_ms, FabricMetrics};
use crate::protocol::{
    read_json_frame, write_json_frame, BridgeOpenRequest, BridgeOpenResponse, ControlNotice,
    RegisterAck, RegisterRequest, StreamAck, StreamAckStatus, StreamOpenHeader,
    FABRIC_PROTO_VERSION, MAX_CONTROL_FRAME_BYTES, MAX_REGISTER_FRAME_BYTES,
};
use crate::transport::{
    build_yamux_config, drive_yamux_connection, tune_tls_server_lowat, OpenOutboundCmd,
    TcpMtlsListener, DEFAULT_COPY_BUF_BYTES, DEFAULT_MAX_CONN_RECEIVE_WINDOW,
    DEFAULT_MAX_STREAMS_PER_CONN,
};
use crate::ws::{
    OuterTransport, WsServerAuthConfig, DEFAULT_WS_FRAME_BYTES, DEFAULT_WS_PING_INTERVAL,
};

/// Optional static local port forward bound by the gateway.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StaticForward {
    pub listen_addr: SocketAddr,
    pub node_id: String,
    pub service: String,
    pub class: ChannelClass,
    pub http_mode: bool,
}

impl StaticForward {
    /// Parse CLI form `127.0.0.1:PORT=node_id/service[:control|bulk][:http]`.
    pub fn parse_cli(raw: &str) -> Result<Self> {
        let (addr_str, target) = raw.split_once('=').ok_or_else(|| {
            anyhow::anyhow!(
                "invalid static forward {raw:?}: expected listen_addr=node_id/service[:class][:http]"
            )
        })?;
        let listen_addr: SocketAddr = addr_str
            .trim()
            .parse()
            .with_context(|| format!("invalid static forward listen address {addr_str:?}"))?;
        let mut parts = target.trim().split(':');
        let node_svc = parts.next().unwrap_or("");
        let (node_id, service) = node_svc.split_once('/').ok_or_else(|| {
            anyhow::anyhow!("invalid static forward target {target:?}: expected node_id/service")
        })?;
        ensure!(!node_id.is_empty() && !service.is_empty(), "empty node_id or service in {raw:?}");

        let mut class = ChannelClass::Bulk;
        let mut http_mode = false;
        for opt in parts {
            match opt.to_ascii_lowercase().as_str() {
                "control" | "ctrl" => class = ChannelClass::Control,
                "bulk" | "data" => class = ChannelClass::Bulk,
                "http" => http_mode = true,
                other => bail!("unknown static forward option {other:?} in {raw:?}"),
            }
        }
        Ok(Self {
            listen_addr,
            node_id: node_id.to_string(),
            service: service.to_string(),
            class,
            http_mode,
        })
    }
}

/// Configuration for `yeto-fabric gateway`.
#[derive(Clone, Debug)]
pub struct GatewayConfig {
    pub listen_addr: SocketAddr,
    pub tls: TlsMaterialPaths,
    pub outer_transport: OuterTransport,
    pub ws_auth: WsServerAuthConfig,
    pub ws_max_frame_bytes: usize,
    pub ws_ping_interval: Option<Duration>,
    pub bridge_unix_path: Option<PathBuf>,
    pub bridge_tcp_addr: Option<SocketAddr>,
    pub http_forward_addr: Option<SocketAddr>,
    pub static_forwards: Vec<StaticForward>,
    pub admin_addr: Option<SocketAddr>,
    pub control_notsent_lowat: u32,
    pub bulk_notsent_lowat: u32,
    pub drain_timeout: Duration,
    pub max_streams_per_conn: usize,
    pub max_conn_receive_window: usize,
}

impl GatewayConfig {
    pub fn with_defaults(listen_addr: SocketAddr, tls: TlsMaterialPaths) -> Self {
        Self {
            listen_addr,
            tls,
            outer_transport: OuterTransport::Tcp,
            ws_auth: WsServerAuthConfig::default(),
            ws_max_frame_bytes: DEFAULT_WS_FRAME_BYTES,
            ws_ping_interval: Some(DEFAULT_WS_PING_INTERVAL),
            bridge_unix_path: None,
            bridge_tcp_addr: None,
            http_forward_addr: None,
            static_forwards: Vec::new(),
            admin_addr: None,
            control_notsent_lowat: CONTROL_TCP_NOTSENT_LOWAT,
            bulk_notsent_lowat: BULK_TCP_NOTSENT_LOWAT,
            drain_timeout: Duration::from_secs(300),
            max_streams_per_conn: DEFAULT_MAX_STREAMS_PER_CONN,
            max_conn_receive_window: DEFAULT_MAX_CONN_RECEIVE_WINDOW,
        }
    }
}

struct PooledSession {
    conn_id: String,
    node_id: String,
    pool_class: ChannelClass,
    services: HashSet<String>,
    draining: AtomicBool,
    closed: Arc<AtomicBool>,
    active_streams: Arc<AtomicU64>,
    open_tx: mpsc::Sender<OpenOutboundCmd>,
    close_tx: Mutex<Option<oneshot::Sender<()>>>,
    last_seen_ms: AtomicU64,
}

impl PooledSession {
    fn is_schedulable(&self) -> bool {
        !self.closed.load(Ordering::Acquire) && !self.draining.load(Ordering::Acquire)
    }

    fn is_alive(&self) -> bool {
        !self.closed.load(Ordering::Acquire)
    }

    fn mark_draining(&self) {
        self.draining.store(true, Ordering::Release);
    }

    fn send_goaway(&self) {
        if let Ok(mut guard) = self.close_tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(());
            }
        }
    }
}

struct NodeCounters {
    bytes_tx: Arc<AtomicU64>,
    bytes_rx: Arc<AtomicU64>,
}

impl NodeCounters {
    fn new() -> Self {
        Self {
            bytes_tx: Arc::new(AtomicU64::new(0)),
            bytes_rx: Arc::new(AtomicU64::new(0)),
        }
    }
}

/// Core gateway state implementing [`FabricChannel`] and [`AdminProvider`].
pub struct GatewayCore {
    pools: RwLock<HashMap<(String, ChannelClass), Vec<Arc<PooledSession>>>>,
    node_counters: RwLock<HashMap<String, Arc<NodeCounters>>>,
    metrics: Arc<FabricMetrics>,
    drain_notify: Arc<Notify>,
    drain_tx: watch::Sender<bool>,
    rr_cursor: AtomicUsize,
    request_seq: AtomicU64,
    stream_open_timeout: Duration,
}

impl GatewayCore {
    fn new(drain_tx: watch::Sender<bool>) -> Self {
        Self {
            pools: RwLock::new(HashMap::new()),
            node_counters: RwLock::new(HashMap::new()),
            metrics: Arc::new(FabricMetrics::new("gateway")),
            drain_notify: Arc::new(Notify::new()),
            drain_tx,
            rr_cursor: AtomicUsize::new(0),
            request_seq: AtomicU64::new(1),
            stream_open_timeout: Duration::from_secs(15),
        }
    }

    fn get_or_create_node_counters(&self, node_id: &str) -> Arc<NodeCounters> {
        if let Some(existing) = self.node_counters.read().unwrap().get(node_id) {
            return Arc::clone(existing);
        }
        let mut guard = self.node_counters.write().unwrap();
        Arc::clone(
            guard
                .entry(node_id.to_string())
                .or_insert_with(|| Arc::new(NodeCounters::new())),
        )
    }

    fn register_session(&self, session: Arc<PooledSession>) {
        let key = (session.node_id.clone(), session.pool_class);
        let mut pools = self.pools.write().unwrap();
        let list = pools.entry(key).or_default();
        list.retain(|s| s.is_alive());
        list.push(session);
    }

    fn prune_closed_session(&self, session: &Arc<PooledSession>) {
        let mut pools = self.pools.write().unwrap();
        if let Some(list) = pools.get_mut(&(session.node_id.clone(), session.pool_class)) {
            list.retain(|s| s.is_alive() && !Arc::ptr_eq(s, session));
        }
    }

    fn close_all_sessions(&self) {
        let pools = self.pools.read().unwrap();
        for list in pools.values() {
            for s in list {
                s.mark_draining();
                s.send_goaway();
            }
        }
    }

    fn select_candidates(
        &self,
        node_id: &str,
        class: ChannelClass,
        service: &str,
    ) -> Result<Vec<Arc<PooledSession>>, OpenStreamError> {
        let pools = self.pools.read().unwrap();
        let sessions = match pools.get(&(node_id.to_string(), class)) {
            Some(list) => list,
            None => {
                return Err(OpenStreamError::NonDelivery {
                    reason: format!(
                        "no active {class} reverse pool registered for node {node_id:?}"
                    ),
                });
            }
        };

        let schedulable: Vec<Arc<PooledSession>> = sessions
            .iter()
            .filter(|s| s.is_schedulable())
            .cloned()
            .collect();
        if schedulable.is_empty() {
            return Err(OpenStreamError::NonDelivery {
                reason: format!(
                    "all {class} reverse connections for node {node_id:?} are offline or draining"
                ),
            });
        }

        let mut matching: Vec<Arc<PooledSession>> = schedulable
            .into_iter()
            .filter(|s| s.services.contains(service))
            .collect();
        if matching.is_empty() {
            return Err(OpenStreamError::Unauthorized {
                reason: format!("service {service:?} is not allowlisted on node {node_id:?}"),
            });
        }

        // Rotate starting index for tie-breaking, then sort by fewest active streams.
        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % matching.len();
        matching.rotate_left(start);
        matching.sort_by_key(|s| s.active_streams.load(Ordering::Relaxed));
        Ok(matching)
    }

    fn build_node_snapshots(&self) -> (usize, usize, usize, Vec<NodePoolSnapshot>) {
        let pools = self.pools.read().unwrap();
        let counters = self.node_counters.read().unwrap();

        let mut node_ids: BTreeSet<String> = BTreeSet::new();
        let mut total_ctrl = 0usize;
        let mut total_bulk = 0usize;
        let mut idle_sessions = 0usize;

        for ((node_id, class), list) in pools.iter() {
            let alive: Vec<&Arc<PooledSession>> = list.iter().filter(|s| s.is_alive()).collect();
            if alive.is_empty() {
                continue;
            }
            node_ids.insert(node_id.clone());
            match class {
                ChannelClass::Control => total_ctrl += alive.len(),
                ChannelClass::Bulk => total_bulk += alive.len(),
            }
            for s in alive {
                if s.is_schedulable() && s.active_streams.load(Ordering::Relaxed) == 0 {
                    idle_sessions += 1;
                }
            }
        }

        let mut snapshots = Vec::with_capacity(node_ids.len());
        for node_id in node_ids {
            let mut control_conns = 0usize;
            let mut control_healthy_conns = 0usize;
            let mut bulk_conns = 0usize;
            let mut bulk_healthy_conns = 0usize;
            let mut draining_conns = 0usize;
            let mut active_streams = 0u64;
            let mut services: BTreeSet<String> = BTreeSet::new();
            let mut last_seen_unix_ms = 0u64;

            for class in [ChannelClass::Control, ChannelClass::Bulk] {
                if let Some(list) = pools.get(&(node_id.clone(), class)) {
                    for s in list.iter().filter(|s| s.is_alive()) {
                        let is_draining = s.draining.load(Ordering::Acquire);
                        if is_draining {
                            draining_conns += 1;
                        }
                        match class {
                            ChannelClass::Control => {
                                control_conns += 1;
                                if !is_draining {
                                    control_healthy_conns += 1;
                                }
                            }
                            ChannelClass::Bulk => {
                                bulk_conns += 1;
                                if !is_draining {
                                    bulk_healthy_conns += 1;
                                }
                            }
                        }
                        active_streams += s.active_streams.load(Ordering::Relaxed);
                        for svc in &s.services {
                            services.insert(svc.clone());
                        }
                        last_seen_unix_ms =
                            last_seen_unix_ms.max(s.last_seen_ms.load(Ordering::Relaxed));
                    }
                }
            }

            let (bytes_tx, bytes_rx) = counters
                .get(&node_id)
                .map(|c| {
                    (
                        c.bytes_tx.load(Ordering::Relaxed),
                        c.bytes_rx.load(Ordering::Relaxed),
                    )
                })
                .unwrap_or((0, 0));

            snapshots.push(NodePoolSnapshot {
                node_id,
                control_conns,
                control_healthy_conns,
                bulk_conns,
                bulk_healthy_conns,
                draining_conns,
                active_streams,
                services: services.into_iter().collect(),
                last_seen_unix_ms,
                bytes_tx,
                bytes_rx,
            });
        }

        (total_ctrl, total_bulk, idle_sessions, snapshots)
    }

    pub fn trigger_drain(&self) {
        self.metrics.set_draining();
        let _ = self.drain_tx.send(true);
        self.drain_notify.notify_waiters();
    }

    pub fn is_draining(&self) -> bool {
        self.metrics.is_draining()
    }

    pub fn active_streams(&self) -> u64 {
        self.metrics.active_streams()
    }

    pub async fn wait_for_zero_active_streams(&self, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if self.metrics.active_streams() == 0 {
                return true;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline - now;
            let notified = self.drain_notify.notified();
            if self.metrics.active_streams() == 0 {
                return true;
            }
            let _ = tokio::time::timeout(remaining.min(Duration::from_millis(100)), notified).await;
        }
    }
}

impl AdminProvider for GatewayCore {
    fn metrics_snapshot(&self) -> FabricMetricsSnapshot {
        <Self as FabricChannel>::metrics_snapshot(self)
    }

    fn trigger_drain(&self) {
        GatewayCore::trigger_drain(self);
    }
}

#[async_trait]
impl FabricChannel for GatewayCore {
    async fn open_stream(&self, req: StreamRequest) -> Result<FabricStream, OpenStreamError> {
        if self.metrics.is_draining() {
            self.metrics
                .non_delivery_total
                .fetch_add(1, Ordering::Relaxed);
            return Err(OpenStreamError::NonDelivery {
                reason: "gateway is draining".to_string(),
            });
        }

        let candidates = match self.select_candidates(&req.node_id, req.class, &req.service) {
            Ok(c) => c,
            Err(err) => {
                match &err {
                    OpenStreamError::NonDelivery { .. } => {
                        self.metrics
                            .non_delivery_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    OpenStreamError::Unauthorized { .. } => {
                        self.metrics
                            .unauthorized_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    OpenStreamError::TransportReset { .. } => {}
                }
                return Err(err);
            }
        };

        let mut last_non_delivery = String::from("no healthy reverse session available");
        for session in candidates {
            if !session.is_schedulable() {
                continue;
            }
            let (reply_tx, reply_rx) = oneshot::channel();
            if session
                .open_tx
                .send(OpenOutboundCmd { reply: reply_tx })
                .await
                .is_err()
            {
                session.closed.store(true, Ordering::Release);
                last_non_delivery = format!("session {} closed before dispatch", session.conn_id);
                continue;
            }

            let raw_stream = match tokio::time::timeout(self.stream_open_timeout, reply_rx).await {
                Ok(Ok(Ok(s))) => s,
                Ok(Ok(Err(e))) => {
                    session.closed.store(true, Ordering::Release);
                    last_non_delivery = format!("yamux open failed on {}: {e}", session.conn_id);
                    continue;
                }
                Ok(Err(_)) => {
                    session.closed.store(true, Ordering::Release);
                    last_non_delivery = format!("session {} driver exited", session.conn_id);
                    continue;
                }
                Err(_) => {
                    last_non_delivery = format!("timed out opening stream on {}", session.conn_id);
                    continue;
                }
            };

            let mut compat = raw_stream.compat();
            let req_id = format!(
                "req-{}",
                self.request_seq.fetch_add(1, Ordering::Relaxed)
            );
            let header = StreamOpenHeader {
                service: req.service.clone(),
                class: req.class,
                request_id: req_id,
                metadata: req.metadata.clone(),
            };
            if let Err(e) = write_json_frame(&mut compat, &header, MAX_CONTROL_FRAME_BYTES).await {
                last_non_delivery = format!("failed to send stream open header: {e}");
                continue;
            }

            let ack: StreamAck = match tokio::time::timeout(
                self.stream_open_timeout,
                read_json_frame(&mut compat, MAX_CONTROL_FRAME_BYTES),
            )
            .await
            {
                Ok(Ok(ack)) => ack,
                Ok(Err(e)) => {
                    last_non_delivery = format!("failed reading stream ack before dispatch: {e}");
                    continue;
                }
                Err(_) => {
                    last_non_delivery = "timed out waiting for agent stream ack".to_string();
                    continue;
                }
            };

            match ack.status {
                StreamAckStatus::Ok => {
                    session.last_seen_ms.store(unix_now_ms(), Ordering::Relaxed);
                    self.metrics
                        .streams_opened_total
                        .fetch_add(1, Ordering::Relaxed);
                    let node_cnt = self.get_or_create_node_counters(&req.node_id);
                    let accounting = StreamAccounting::new(
                        Arc::clone(&self.metrics.active_streams),
                        Arc::clone(&session.active_streams),
                        Arc::clone(&self.drain_notify),
                        self.metrics.class_tx_counter(req.class),
                        self.metrics.class_rx_counter(req.class),
                        Arc::clone(&node_cnt.bytes_tx),
                        Arc::clone(&node_cnt.bytes_rx),
                        Arc::clone(&self.metrics.backpressure_events_total),
                    );
                    return Ok(FabricStream::new(compat, req.class, Some(accounting)));
                }
                StreamAckStatus::Unauthorized => {
                    self.metrics
                        .unauthorized_total
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(OpenStreamError::Unauthorized {
                        reason: ack
                            .reason
                            .unwrap_or_else(|| "service rejected by agent allowlist".to_string()),
                    });
                }
                StreamAckStatus::Refused => {
                    let reason = ack
                        .reason
                        .unwrap_or_else(|| "stream refused before dispatch".to_string());
                    if reason.contains("draining") {
                        session.mark_draining();
                        last_non_delivery = reason;
                        continue;
                    }
                    self.metrics
                        .non_delivery_total
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(OpenStreamError::NonDelivery { reason });
                }
            }
        }

        self.metrics
            .non_delivery_total
            .fetch_add(1, Ordering::Relaxed);
        Err(OpenStreamError::NonDelivery {
            reason: last_non_delivery,
        })
    }

    fn node_health(&self, node_id: &str) -> Option<NodePoolSnapshot> {
        let (_, _, _, nodes) = self.build_node_snapshots();
        nodes.into_iter().find(|n| n.node_id == node_id)
    }

    fn metrics_snapshot(&self) -> FabricMetricsSnapshot {
        let (ctrl, bulk, idle, nodes) = self.build_node_snapshots();
        self.metrics.snapshot(ctrl, bulk, idle, nodes)
    }
}

/// Running gateway handle used both by CLI (`yeto-fabric gateway`) and tests/bench.
pub struct RunningGateway {
    pub core: Arc<GatewayCore>,
    pub listen_addr: SocketAddr,
    pub admin_addr: Option<SocketAddr>,
    pub bridge_unix_path: Option<PathBuf>,
    pub bridge_tcp_addr: Option<SocketAddr>,
    pub http_forward_addr: Option<SocketAddr>,
    pub static_forward_addrs: Vec<SocketAddr>,
    drain_timeout: Duration,
    shutdown_tx: watch::Sender<bool>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl RunningGateway {
    /// Start a gateway from [`GatewayConfig`], validating TLS files and binding all sockets.
    pub async fn start(cfg: GatewayConfig) -> Result<Self> {
        let (tls_cfg, resolved_run_id) = load_server_config_from_paths(&cfg.tls)
            .context("load gateway TLS 1.3 mTLS configuration")?;
        Self::start_with_tls(cfg, TlsAcceptor::from(tls_cfg), resolved_run_id).await
    }

    /// Start a gateway with a pre-built `TlsAcceptor` (used by `bench` and tests).
    pub async fn start_with_tls(
        cfg: GatewayConfig,
        acceptor: TlsAcceptor,
        expected_run_id: Option<String>,
    ) -> Result<Self> {
        let (drain_tx, drain_rx) = watch::channel(false);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let core = Arc::new(GatewayCore::new(drain_tx));

        let mtls_listener = Arc::new(
            TcpMtlsListener::bind_with_outer(
                cfg.listen_addr,
                acceptor,
                expected_run_id,
                cfg.bulk_notsent_lowat,
                cfg.outer_transport,
                cfg.ws_auth.clone(),
                cfg.ws_max_frame_bytes,
                cfg.ws_ping_interval,
            )
            .await?,
        );
        let listen_addr = mtls_listener.local_addr()?;
        info!(
            addr = %listen_addr,
            outer_transport = %cfg.outer_transport,
            "yeto-fabric gateway mTLS listener ready"
        );

        let mut tasks = Vec::new();

        // 1. Main mTLS agent accept loop.
        {
            let core_c = Arc::clone(&core);
            let listener_c = Arc::clone(&mtls_listener);
            let mut sd_rx = shutdown_rx.clone();
            let ctrl_lowat = cfg.control_notsent_lowat;
            let bulk_lowat = cfg.bulk_notsent_lowat;
            let max_streams = cfg.max_streams_per_conn;
            let max_win = cfg.max_conn_receive_window;
            tasks.push(tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = sd_rx.changed() => {
                            if *sd_rx.borrow() {
                                break;
                            }
                        }
                        accepted = listener_c.accept_raw() => {
                            let (tcp, peer_addr) = match accepted {
                                Ok(pair) => pair,
                                Err(e) => {
                                    warn!("gateway accept error: {e}");
                                    continue;
                                }
                            };
                            let l = Arc::clone(&listener_c);
                            let c = Arc::clone(&core_c);
                            tokio::spawn(async move {
                                if let Err(e) = handle_agent_connection(
                                    l,
                                    tcp,
                                    peer_addr,
                                    c,
                                    ctrl_lowat,
                                    bulk_lowat,
                                    max_streams,
                                    max_win,
                                )
                                .await
                                {
                                    debug!(peer = %peer_addr, "agent connection rejected/closed: {e:#}");
                                }
                            });
                        }
                    }
                }
            }));
        }

        // 2. Local admin HTTP server (/healthz, /metrics, /nodes, /drain).
        let admin_addr = if let Some(addr) = cfg.admin_addr {
            let (bound, handle) = spawn_admin_server(
                addr,
                Arc::clone(&core) as Arc<dyn AdminProvider>,
                shutdown_rx.clone(),
            )
            .await?;
            tasks.push(handle);
            Some(bound)
        } else {
            None
        };

        // 3. Local 0600 Unix Domain Socket bridge (for Python FabricClient & proxy).
        let bridge_unix_path = if let Some(path) = cfg.bridge_unix_path.clone() {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).with_context(|| {
                        format!("create bridge socket parent dir {}", parent.display())
                    })?;
                }
            }
            if path.exists() {
                let _ = std::fs::remove_file(&path);
            }
            let listener = UnixListener::bind(&path)
                .with_context(|| format!("bind Unix bridge socket {}", path.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
                    .with_context(|| format!("chmod 0600 {}", path.display()))?;
            }
            info!(path = %path.display(), "yeto-fabric Unix bridge listening (0600)");
            let core_c = Arc::clone(&core);
            let mut sd_rx = shutdown_rx.clone();
            let mut dr_rx = drain_rx.clone();
            tasks.push(tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = sd_rx.changed() => {
                            if *sd_rx.borrow() {
                                break;
                            }
                        }
                        _ = dr_rx.changed() => {
                            if *dr_rx.borrow() {
                                // Keep accepting briefly so callers receive explicit NonDelivery.
                            }
                        }
                        accepted = listener.accept() => {
                            let (stream, _) = match accepted {
                                Ok(pair) => pair,
                                Err(e) => {
                                    debug!("unix bridge accept error: {e}");
                                    continue;
                                }
                            };
                            let c = Arc::clone(&core_c);
                            tokio::spawn(async move {
                                let _ = handle_bridge_client(stream, c).await;
                            });
                        }
                    }
                }
            }));
            Some(path)
        } else {
            None
        };

        // 4. Local loopback TCP bridge (optional).
        let bridge_tcp_addr = if let Some(addr) = cfg.bridge_tcp_addr {
            let listener = TcpListener::bind(addr)
                .await
                .with_context(|| format!("bind TCP bridge on {addr}"))?;
            let bound = listener.local_addr()?;
            info!(addr = %bound, "yeto-fabric TCP bridge listening");
            let core_c = Arc::clone(&core);
            let mut sd_rx = shutdown_rx.clone();
            tasks.push(tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = sd_rx.changed() => {
                            if *sd_rx.borrow() {
                                break;
                            }
                        }
                        accepted = listener.accept() => {
                            let (stream, _) = match accepted {
                                Ok(pair) => pair,
                                Err(e) => {
                                    debug!("tcp bridge accept error: {e}");
                                    continue;
                                }
                            };
                            let _ = stream.set_nodelay(true);
                            let c = Arc::clone(&core_c);
                            tokio::spawn(async move {
                                let _ = handle_bridge_client(stream, c).await;
                            });
                        }
                    }
                }
            }));
            Some(bound)
        } else {
            None
        };

        // 5. Optional HTTP reverse forwarder (routes by X-Yeto-Node / X-Yeto-Service,
        //    returning HTTP 503 + X-Yeto-Non-Delivery: 1 on Pre-Dispatch NonDelivery).
        let http_forward_addr = if let Some(addr) = cfg.http_forward_addr {
            let listener = TcpListener::bind(addr)
                .await
                .with_context(|| format!("bind HTTP forwarder on {addr}"))?;
            let bound = listener.local_addr()?;
            info!(addr = %bound, "yeto-fabric HTTP forwarder listening");
            let core_c = Arc::clone(&core);
            let mut sd_rx = shutdown_rx.clone();
            tasks.push(tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = sd_rx.changed() => {
                            if *sd_rx.borrow() {
                                break;
                            }
                        }
                        accepted = listener.accept() => {
                            let (stream, _) = match accepted {
                                Ok(pair) => pair,
                                Err(e) => {
                                    debug!("http forward accept error: {e}");
                                    continue;
                                }
                            };
                            let _ = stream.set_nodelay(true);
                            let c = Arc::clone(&core_c);
                            tokio::spawn(async move {
                                let _ = handle_http_forward(stream, c, None).await;
                            });
                        }
                    }
                }
            }));
            Some(bound)
        } else {
            None
        };

        // 6. Optional static local port forwards.
        let mut static_forward_addrs = Vec::new();
        for fwd in cfg.static_forwards {
            let listener = TcpListener::bind(fwd.listen_addr)
                .await
                .with_context(|| format!("bind static forward on {}", fwd.listen_addr))?;
            let bound = listener.local_addr()?;
            static_forward_addrs.push(bound);
            let core_c = Arc::clone(&core);
            let mut sd_rx = shutdown_rx.clone();
            tasks.push(tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = sd_rx.changed() => {
                            if *sd_rx.borrow() {
                                break;
                            }
                        }
                        accepted = listener.accept() => {
                            let (stream, _) = match accepted {
                                Ok(pair) => pair,
                                Err(e) => {
                                    debug!("static forward accept error: {e}");
                                    continue;
                                }
                            };
                            let _ = stream.set_nodelay(true);
                            let c = Arc::clone(&core_c);
                            let f = fwd.clone();
                            tokio::spawn(async move {
                                if f.http_mode {
                                    let _ = handle_http_forward(stream, c, Some(f)).await;
                                } else {
                                    let _ = handle_raw_static_forward(stream, c, f).await;
                                }
                            });
                        }
                    }
                }
            }));
        }

        let _ = drain_rx; // watched via core.drain_tx.subscribe() when needed
        Ok(Self {
            core,
            listen_addr,
            admin_addr,
            bridge_unix_path,
            bridge_tcp_addr,
            http_forward_addr,
            static_forward_addrs,
            drain_timeout: cfg.drain_timeout,
            shutdown_tx,
            tasks,
        })
    }

    pub fn subscribe_drain(&self) -> watch::Receiver<bool> {
        self.core.drain_tx.subscribe()
    }

    /// Gracefully drain: mark draining (`/healthz` -> 503 Draining), refuse new
    /// streams with Pre-Dispatch NonDelivery, wait for all in-flight streams up
    /// to `drain_timeout`, send Yamux `GoAway` on all pooled sessions, and clean up.
    pub async fn graceful_shutdown(mut self) -> bool {
        self.core.trigger_drain();
        let drained_cleanly = self
            .core
            .wait_for_zero_active_streams(self.drain_timeout)
            .await;
        self.core.close_all_sessions();
        let _ = self.shutdown_tx.send(true);
        for task in self.tasks.drain(..) {
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }
        if let Some(path) = self.bridge_unix_path.take() {
            let _ = std::fs::remove_file(path);
        }
        drained_cleanly
    }
}

fn authorize_agent_identity(ident: &PeerIdentity, req: &RegisterRequest) -> Result<()> {
    ensure!(ident.mtls_verified, "agent connection is not mTLS verified");
    ensure!(
        req.proto == FABRIC_PROTO_VERSION,
        "unsupported fabric protocol version {}",
        req.proto
    );
    let cert_run_id = ident
        .run_id
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("missing run_id in agent certificate"))?;
    ensure!(
        req.run_id == cert_run_id,
        "registration run_id {:?} does not match certificate run_id {:?}",
        req.run_id,
        cert_run_id
    );
    let cert_node_id = match ident.role.as_ref() {
        Some(PeerRole::FabricNode(id)) | Some(PeerRole::Syncer(id)) => id.as_str(),
        Some(other) => bail!(
            "peer certificate role {:?} is not permitted to register as a fabric node",
            other.role_name()
        ),
        None => bail!("missing role in agent certificate"),
    };
    ensure!(
        req.node_id == cert_node_id,
        "node_id impersonation rejected: registration claimed {:?} but certificate binds {:?}",
        req.node_id,
        cert_node_id
    );
    ensure!(
        !req.conn_id.is_empty() && req.conn_id.len() <= 128,
        "invalid conn_id {:?}",
        req.conn_id
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn handle_agent_connection(
    listener: Arc<TcpMtlsListener>,
    tcp: TcpStream,
    peer_addr: SocketAddr,
    core: Arc<GatewayCore>,
    control_lowat: u32,
    bulk_lowat: u32,
    max_streams: usize,
    max_conn_receive_window: usize,
) -> Result<()> {
    let (mut tls, ident) = listener.finish_tls(tcp, peer_addr).await?;
    let req: RegisterRequest = tokio::time::timeout(
        Duration::from_secs(10),
        read_json_frame(&mut tls, MAX_REGISTER_FRAME_BYTES),
    )
    .await
    .context("registration frame read timeout")?
    .context("read registration frame")?;

    if let Err(err) = authorize_agent_identity(&ident, &req) {
        let _ = write_json_frame(
            &mut tls,
            &RegisterAck {
                ok: false,
                error: Some(err.to_string()),
            },
            MAX_REGISTER_FRAME_BYTES,
        )
        .await;
        let _ = tls.shutdown().await;
        return Err(err);
    }

    let lowat = match req.pool_class {
        ChannelClass::Control => control_lowat,
        ChannelClass::Bulk => bulk_lowat,
    };
    tune_tls_server_lowat(&tls, lowat);

    write_json_frame(
        &mut tls,
        &RegisterAck {
            ok: true,
            error: None,
        },
        MAX_REGISTER_FRAME_BYTES,
    )
    .await?;

    let services: HashSet<String> = req.services.iter().map(|s| s.name.clone()).collect();
    let yamux_cfg = build_yamux_config(req.pool_class, max_streams, max_conn_receive_window);
    let yamux_conn = yamux::Connection::new(tls.compat(), yamux_cfg, yamux::Mode::Client);

    let (open_tx, open_rx) = mpsc::channel(64);
    let (inbound_tx, mut inbound_rx) = mpsc::unbounded_channel::<yamux::Stream>();
    let (close_tx, close_rx) = oneshot::channel();
    let closed_flag = Arc::new(AtomicBool::new(false));

    let session = Arc::new(PooledSession {
        conn_id: req.conn_id.clone(),
        node_id: req.node_id.clone(),
        pool_class: req.pool_class,
        services,
        draining: AtomicBool::new(false),
        closed: Arc::clone(&closed_flag),
        active_streams: Arc::new(AtomicU64::new(0)),
        open_tx,
        close_tx: Mutex::new(Some(close_tx)),
        last_seen_ms: AtomicU64::new(unix_now_ms()),
    });

    core.register_session(Arc::clone(&session));
    info!(
        node_id = %req.node_id,
        pool = %req.pool_class,
        conn_id = %req.conn_id,
        "registered reverse agent session"
    );

    // Handle agent-initiated control streams (such as graceful Drain notices).
    let session_in = Arc::clone(&session);
    let node_id_in = req.node_id.clone();
    let class_in = req.pool_class;
    let inbound_task = tokio::spawn(async move {
        while let Some(stream) = inbound_rx.recv().await {
            let sess_c = Arc::clone(&session_in);
            let node_id_c = node_id_in.clone();
            tokio::spawn(async move {
                let mut compat = stream.compat();
                if let Ok(notice) =
                    read_json_frame::<_, ControlNotice>(&mut compat, MAX_CONTROL_FRAME_BYTES).await
                {
                    match notice {
                        ControlNotice::Drain { conn_id, reason } => {
                            info!(
                                node_id = %node_id_c,
                                pool = %class_in,
                                conn_id = %conn_id,
                                reason = %reason,
                                "agent session signaled draining; removing from new-stream pool"
                            );
                            sess_c.mark_draining();
                        }
                    }
                }
            });
        }
    });

    drive_yamux_connection(yamux_conn, open_rx, inbound_tx, close_rx, closed_flag).await;
    inbound_task.abort();
    core.prune_closed_session(&session);
    debug!(
        node_id = %req.node_id,
        pool = %req.pool_class,
        conn_id = %req.conn_id,
        "reverse agent session removed"
    );
    Ok(())
}

async fn handle_bridge_client<S>(mut client: S, core: Arc<GatewayCore>) -> Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin + Send,
{
    let req: BridgeOpenRequest = tokio::time::timeout(
        Duration::from_secs(15),
        read_json_frame(&mut client, MAX_CONTROL_FRAME_BYTES),
    )
    .await
    .context("bridge request read timeout")?
    .context("read bridge open request")?;

    let stream_req = StreamRequest {
        node_id: req.node_id,
        service: req.service,
        class: req.channel_class,
        metadata: req.metadata,
    };

    match core.open_stream(stream_req).await {
        Ok(mut fabric_stream) => {
            write_json_frame(
                &mut client,
                &BridgeOpenResponse::ok(),
                MAX_CONTROL_FRAME_BYTES,
            )
            .await?;
            let _ = tokio::io::copy_bidirectional_with_sizes(
                &mut client,
                &mut fabric_stream,
                DEFAULT_COPY_BUF_BYTES,
                DEFAULT_COPY_BUF_BYTES,
            )
            .await;
            Ok(())
        }
        Err(err) => {
            let resp = BridgeOpenResponse::err(err.error_kind(), err.reason());
            let _ = write_json_frame(&mut client, &resp, MAX_CONTROL_FRAME_BYTES).await;
            let _ = client.shutdown().await;
            Ok(())
        }
    }
}

async fn handle_raw_static_forward(
    mut client: TcpStream,
    core: Arc<GatewayCore>,
    fwd: StaticForward,
) -> Result<()> {
    let req = StreamRequest {
        node_id: fwd.node_id,
        service: fwd.service,
        class: fwd.class,
        metadata: BTreeMap::new(),
    };
    let mut fabric_stream = core.open_stream(req).await?;
    let _ = tokio::io::copy_bidirectional_with_sizes(
        &mut client,
        &mut fabric_stream,
        DEFAULT_COPY_BUF_BYTES,
        DEFAULT_COPY_BUF_BYTES,
    )
    .await;
    Ok(())
}

async fn write_http_error(
    client: &mut TcpStream,
    status: &str,
    non_delivery: bool,
    error_kind: &str,
    reason: &str,
) -> Result<()> {
    let body = serde_json::json!({
        "error": error_kind,
        "non_delivery": non_delivery,
        "reason": reason,
    })
    .to_string();
    let nd_header = if non_delivery {
        "X-Yeto-Non-Delivery: 1\r\n"
    } else {
        ""
    };
    let resp = format!(
        "HTTP/1.1 {status}\r\n{nd_header}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    client.write_all(resp.as_bytes()).await?;
    let _ = client.shutdown().await;
    Ok(())
}

/// Forward an HTTP/1.1 request over the fabric, emitting explicit HTTP `503` +
/// `X-Yeto-Non-Delivery: 1` when Pre-Dispatch `NonDelivery` occurs.
async fn handle_http_forward(
    mut client: TcpStream,
    core: Arc<GatewayCore>,
    static_target: Option<StaticForward>,
) -> Result<()> {
    let mut head_buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if head_buf.len() > 64 * 1024 {
            write_http_error(
                &mut client,
                "431 Request Header Fields Too Large",
                false,
                "header_too_large",
                "HTTP request header exceeded 64 KiB",
            )
            .await?;
            return Ok(());
        }
        let n = tokio::time::timeout(Duration::from_secs(10), client.read(&mut tmp))
            .await
            .context("HTTP header read timeout")?
            .context("HTTP header read failed")?;
        if n == 0 {
            return Ok(());
        }
        head_buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = head_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let (node_id, service, class) = if let Some(target) = static_target {
        (target.node_id, target.service, target.class)
    } else {
        let header_str = String::from_utf8_lossy(&head_buf[..header_end]);
        let mut node_hdr: Option<String> = None;
        let mut svc_hdr: Option<String> = None;
        let mut class_hdr: Option<ChannelClass> = None;
        for line in header_str.lines().skip(1) {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "x-yeto-node" => node_hdr = Some(val.to_string()),
                    "x-yeto-service" => svc_hdr = Some(val.to_string()),
                    "x-yeto-channel-class" => {
                        if let Ok(c) = ChannelClass::parse(val) {
                            class_hdr = Some(c);
                        }
                    }
                    _ => {}
                }
            }
        }
        match (node_hdr, svc_hdr) {
            (Some(n), Some(s)) => (n, s, class_hdr.unwrap_or(ChannelClass::Bulk)),
            _ => {
                write_http_error(
                    &mut client,
                    "400 Bad Request",
                    false,
                    "missing_route_headers",
                    "X-Yeto-Node and X-Yeto-Service headers are required",
                )
                .await?;
                return Ok(());
            }
        }
    };

    let req = StreamRequest {
        node_id,
        service,
        class,
        metadata: BTreeMap::new(),
    };

    match core.open_stream(req).await {
        Ok(mut fabric_stream) => {
            fabric_stream.write_all(&head_buf).await?;
            let _ = tokio::io::copy_bidirectional_with_sizes(
                &mut client,
                &mut fabric_stream,
                DEFAULT_COPY_BUF_BYTES,
                DEFAULT_COPY_BUF_BYTES,
            )
            .await;
            Ok(())
        }
        Err(OpenStreamError::NonDelivery { reason }) => {
            write_http_error(
                &mut client,
                "503 Service Unavailable",
                true,
                "non_delivery",
                &reason,
            )
            .await
        }
        Err(OpenStreamError::Unauthorized { reason }) => {
            write_http_error(&mut client, "403 Forbidden", false, "unauthorized", &reason).await
        }
        Err(OpenStreamError::TransportReset { reason }) => {
            write_http_error(
                &mut client,
                "502 Bad Gateway",
                false,
                "transport_reset",
                &reason,
            )
            .await
        }
    }
}
