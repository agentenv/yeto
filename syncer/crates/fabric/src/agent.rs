//! Outbound-only node agent (`yeto-fabric agent`).
//!
//! Dials out to `yeto-fabric gateway` over TLS 1.3 mTLS (0 inbound ports on
//! compute nodes), maintaining physically isolated `control` and `bulk` TCP +
//! Yamux pools, forwarding allowlisted local services, reconnecting with
//! jittered exponential backoff, and supporting zero-interruption graceful drain.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot, watch, Notify};
use tokio_rustls::TlsConnector;
use tokio_util::compat::{FuturesAsyncReadCompatExt, TokioAsyncReadCompatExt};
use tracing::{debug, info, warn};

use yeto_net_common::identity::PeerRole;
use yeto_net_common::socket::{BULK_TCP_NOTSENT_LOWAT, CONTROL_TCP_NOTSENT_LOWAT};
use yeto_net_common::tls::{load_client_config_from_paths, TlsMaterialPaths};

use crate::admin::{spawn_admin_server, AdminProvider};
use crate::channel::{ChannelClass, FabricMetricsSnapshot, NodePoolSnapshot};
use crate::metrics::{unix_now_ms, FabricMetrics};
use crate::protocol::{
    read_json_frame, write_json_frame, ControlNotice, RegisterAck, RegisterRequest, ServiceSpec,
    StreamAck, StreamOpenHeader, FABRIC_PROTO_VERSION, MAX_CONTROL_FRAME_BYTES,
    MAX_REGISTER_FRAME_BYTES,
};
use crate::transport::{
    build_yamux_config, compute_backoff_delay, drive_yamux_connection, OpenOutboundCmd,
    TcpMtlsDialer, TransportDialer, DEFAULT_COPY_BUF_BYTES, DEFAULT_MAX_CONN_RECEIVE_WINDOW,
    DEFAULT_MAX_STREAMS_PER_CONN,
};
use crate::ws::{OuterTransport, WsClientConfig};

/// Configuration for `yeto-fabric agent`.
#[derive(Clone, Debug)]
pub struct AgentConfig {
    pub gateway_addr: String,
    pub server_name: String,
    pub tls: TlsMaterialPaths,
    pub outer_transport: OuterTransport,
    pub ws_client: Option<WsClientConfig>,
    pub node_id: String,
    pub run_id: String,
    pub services: Vec<ServiceSpec>,
    pub control_conns: usize,
    pub bulk_conns: usize,
    pub control_notsent_lowat: u32,
    pub bulk_notsent_lowat: u32,
    pub admin_addr: Option<SocketAddr>,
    pub drain_timeout: Duration,
    pub reconnect_base_delay: Duration,
    pub reconnect_max_delay: Duration,
    pub max_streams_per_conn: usize,
    pub max_conn_receive_window: usize,
}

impl AgentConfig {
    pub fn with_defaults(
        gateway_addr: String,
        server_name: String,
        tls: TlsMaterialPaths,
        node_id: String,
        run_id: String,
        services: Vec<ServiceSpec>,
    ) -> Self {
        Self {
            gateway_addr,
            server_name,
            tls,
            outer_transport: OuterTransport::Tcp,
            ws_client: None,
            node_id,
            run_id,
            services,
            control_conns: 2,
            bulk_conns: 4,
            control_notsent_lowat: CONTROL_TCP_NOTSENT_LOWAT,
            bulk_notsent_lowat: BULK_TCP_NOTSENT_LOWAT,
            admin_addr: None,
            drain_timeout: Duration::from_secs(300),
            reconnect_base_delay: Duration::from_millis(200),
            reconnect_max_delay: Duration::from_secs(15),
            max_streams_per_conn: DEFAULT_MAX_STREAMS_PER_CONN,
            max_conn_receive_window: DEFAULT_MAX_CONN_RECEIVE_WINDOW,
        }
    }
}

struct AgentState {
    node_id: String,
    services: Vec<ServiceSpec>,
    service_map: HashMap<String, ServiceSpec>,
    metrics: Arc<FabricMetrics>,
    control_connected: AtomicU64,
    bulk_connected: AtomicU64,
    drain_tx: watch::Sender<bool>,
    drain_notify: Arc<Notify>,
    ready_notify: Arc<Notify>,
}

impl AgentState {
    fn trigger_drain(&self) {
        self.metrics.set_draining();
        let _ = self.drain_tx.send(true);
        self.drain_notify.notify_waiters();
    }

    fn connected_counts(&self) -> (usize, usize) {
        (
            self.control_connected.load(Ordering::Acquire) as usize,
            self.bulk_connected.load(Ordering::Acquire) as usize,
        )
    }
}

impl AdminProvider for AgentState {
    fn metrics_snapshot(&self) -> FabricMetricsSnapshot {
        let (ctrl, bulk) = self.connected_counts();
        let draining = self.metrics.is_draining();
        let node = NodePoolSnapshot {
            node_id: self.node_id.clone(),
            control_conns: ctrl,
            control_healthy_conns: if draining { 0 } else { ctrl },
            bulk_conns: bulk,
            bulk_healthy_conns: if draining { 0 } else { bulk },
            draining_conns: if draining { ctrl + bulk } else { 0 },
            active_streams: self.metrics.active_streams(),
            services: self.services.iter().map(|s| s.name.clone()).collect(),
            last_seen_unix_ms: unix_now_ms(),
            bytes_tx: self.metrics.control_bytes_tx.load(Ordering::Relaxed)
                + self.metrics.bulk_bytes_tx.load(Ordering::Relaxed),
            bytes_rx: self.metrics.control_bytes_rx.load(Ordering::Relaxed)
                + self.metrics.bulk_bytes_rx.load(Ordering::Relaxed),
        };
        let idle = if !draining && self.metrics.active_streams() == 0 {
            ctrl + bulk
        } else {
            0
        };
        self.metrics.snapshot(ctrl, bulk, idle, vec![node])
    }

    fn trigger_drain(&self) {
        AgentState::trigger_drain(self);
    }
}

/// Running handle for a `yeto-fabric agent` instance.
pub struct RunningAgent {
    state: Arc<AgentState>,
    pub admin_addr: Option<SocketAddr>,
    shutdown_tx: watch::Sender<bool>,
    worker_tasks: Vec<tokio::task::JoinHandle<()>>,
    admin_task: Option<tokio::task::JoinHandle<()>>,
}

impl RunningAgent {
    /// Validate config + TLS files and launch outbound `control` + `bulk` pools.
    pub async fn start(cfg: AgentConfig) -> Result<Self> {
        ensure!(
            !cfg.services.is_empty(),
            "agent requires at least one allowlisted --service name=host:port[:class]"
        );
        ensure!(
            cfg.control_conns + cfg.bulk_conns > 0,
            "agent requires at least one control or bulk connection"
        );
        let (tls_cfg, client_ident) = load_client_config_from_paths(&cfg.tls)
            .context("load agent TLS 1.3 mTLS configuration")?;
        if let Some(ident) = client_ident {
            ensure!(
                ident.run_id == cfg.run_id,
                "agent --run-id {:?} does not match certificate run_id {:?}",
                cfg.run_id,
                ident.run_id
            );
            match &ident.role {
                PeerRole::FabricNode(id) | PeerRole::Syncer(id) => {
                    ensure!(
                        id == &cfg.node_id,
                        "agent --node-id {:?} does not match certificate id {:?}",
                        cfg.node_id,
                        id
                    );
                }
                other => {
                    bail!(
                        "agent certificate role {:?} is not fabric-node/syncer",
                        other.role_name()
                    );
                }
            }
        }
        Self::start_with_connector(cfg, TlsConnector::from(tls_cfg)).await
    }

    /// Launch an agent with a pre-built `TlsConnector` (used by `bench` and tests).
    pub async fn start_with_connector(cfg: AgentConfig, connector: TlsConnector) -> Result<Self> {
        ensure!(
            !cfg.services.is_empty(),
            "agent requires at least one allowlisted service"
        );
        let mut service_map = HashMap::new();
        for svc in &cfg.services {
            service_map.insert(svc.name.clone(), svc.clone());
        }

        let (drain_tx, drain_rx) = watch::channel(false);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let state = Arc::new(AgentState {
            node_id: cfg.node_id.clone(),
            services: cfg.services.clone(),
            service_map,
            metrics: Arc::new(FabricMetrics::new("agent")),
            control_connected: AtomicU64::new(0),
            bulk_connected: AtomicU64::new(0),
            drain_tx,
            drain_notify: Arc::new(Notify::new()),
            ready_notify: Arc::new(Notify::new()),
        });

        let dialer = Arc::new(TcpMtlsDialer {
            gateway_addr: cfg.gateway_addr.clone(),
            server_name: cfg.server_name.clone(),
            connector,
            expected_run_id: Some(cfg.run_id.clone()),
            control_notsent_lowat: cfg.control_notsent_lowat,
            bulk_notsent_lowat: cfg.bulk_notsent_lowat,
            connect_timeout: Duration::from_secs(10),
            outer_transport: cfg.outer_transport,
            ws_client: cfg.ws_client.clone(),
        });

        let (admin_addr, admin_task) = if let Some(addr) = cfg.admin_addr {
            let (bound, handle) = spawn_admin_server(
                addr,
                Arc::clone(&state) as Arc<dyn AdminProvider>,
                shutdown_rx.clone(),
            )
            .await?;
            (Some(bound), Some(handle))
        } else {
            (None, None)
        };

        let mut worker_tasks = Vec::with_capacity(cfg.control_conns + cfg.bulk_conns);
        static INSTANCE_SEQ: AtomicU64 = AtomicU64::new(1);
        let instance_id = format!(
            "{:x}-{}",
            unix_now_ms(),
            INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let mut worker_idx = 0u64;
        for (class, count) in [
            (ChannelClass::Control, cfg.control_conns),
            (ChannelClass::Bulk, cfg.bulk_conns),
        ] {
            for slot in 0..count {
                worker_idx += 1;
                let st = Arc::clone(&state);
                let dl = Arc::clone(&dialer);
                let dr = drain_rx.clone();
                let cfg_c = cfg.clone();
                let conn_prefix = format!("{}-{}-{instance_id}-{slot}", cfg.node_id, class.as_str());
                worker_tasks.push(tokio::spawn(async move {
                    run_pool_worker(st, dl, cfg_c, class, conn_prefix, worker_idx, dr).await;
                }));
            }
        }

        Ok(Self {
            state,
            admin_addr,
            shutdown_tx,
            worker_tasks,
            admin_task,
        })
    }

    /// Wait until at least `min_control` control connections and `min_bulk` bulk
    /// connections have registered with the gateway.
    pub async fn wait_until_connected(
        &self,
        min_control: usize,
        min_bulk: usize,
        timeout: Duration,
    ) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let (ctrl, bulk) = self.state.connected_counts();
            if ctrl >= min_control && bulk >= min_bulk {
                return true;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return false;
            }
            let notified = self.state.ready_notify.notified();
            let (ctrl, bulk) = self.state.connected_counts();
            if ctrl >= min_control && bulk >= min_bulk {
                return true;
            }
            let _ = tokio::time::timeout(
                (deadline - now).min(Duration::from_millis(50)),
                notified,
            )
            .await;
        }
    }

    pub fn metrics_snapshot(&self) -> FabricMetricsSnapshot {
        self.state.metrics_snapshot()
    }

    pub fn trigger_drain(&self) {
        self.state.trigger_drain();
    }

    pub fn subscribe_drain(&self) -> watch::Receiver<bool> {
        self.state.drain_tx.subscribe()
    }

    /// Trigger graceful drain, wait for every pool worker to drain in-flight
    /// streams and send Yamux `GoAway`, then shut down the admin server.
    pub async fn graceful_shutdown(mut self) {
        self.state.trigger_drain();
        for task in self.worker_tasks.drain(..) {
            let _ = task.await;
        }
        let _ = self.shutdown_tx.send(true);
        if let Some(task) = self.admin_task.take() {
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }
    }
}

async fn run_pool_worker(
    state: Arc<AgentState>,
    dialer: Arc<TcpMtlsDialer>,
    cfg: AgentConfig,
    class: ChannelClass,
    conn_prefix: String,
    salt: u64,
    mut drain_rx: watch::Receiver<bool>,
) {
    let mut attempt: u32 = 0;
    let mut epoch: u64 = 0;

    loop {
        if *drain_rx.borrow() || state.metrics.is_draining() {
            break;
        }
        epoch += 1;
        let conn_id = format!("{conn_prefix}-e{epoch}");

        let dial_res = tokio::select! {
            _ = drain_rx.changed() => {
                if *drain_rx.borrow() {
                    break;
                }
                continue;
            }
            res = dialer.dial(class) => res,
        };

        let (mut tls, gw_ident) = match dial_res {
            Ok(pair) => pair,
            Err(err) => {
                let reason = format!("dial {class} failed: {err:#}");
                debug!(conn_id = %conn_id, "{reason}");
                state.metrics.record_reconnect(reason);
                let delay = compute_backoff_delay(
                    cfg.reconnect_base_delay,
                    cfg.reconnect_max_delay,
                    attempt,
                    salt.wrapping_add(epoch),
                );
                attempt = attempt.saturating_add(1);
                tokio::select! {
                    _ = drain_rx.changed() => {
                        if *drain_rx.borrow() {
                            break;
                        }
                    }
                    _ = tokio::time::sleep(delay) => {}
                }
                continue;
            }
        };

        // Ensure remote peer is an authorized fabric-gateway for this run.
        let gw_ok = matches!(gw_ident.role, Some(PeerRole::FabricGateway(_)));
        if !gw_ok {
            let reason = format!(
                "gateway certificate role {:?} is not fabric-gateway",
                gw_ident.role
            );
            warn!(conn_id = %conn_id, "{reason}");
            state.metrics.record_reconnect(reason);
            let delay = compute_backoff_delay(
                cfg.reconnect_base_delay,
                cfg.reconnect_max_delay,
                attempt,
                salt.wrapping_add(epoch),
            );
            attempt = attempt.saturating_add(1);
            tokio::select! {
                _ = drain_rx.changed() => {
                    if *drain_rx.borrow() {
                        break;
                    }
                }
                _ = tokio::time::sleep(delay) => {}
            }
            continue;
        }

        let reg_req = RegisterRequest {
            proto: FABRIC_PROTO_VERSION,
            run_id: cfg.run_id.clone(),
            node_id: cfg.node_id.clone(),
            pool_class: class,
            conn_id: conn_id.clone(),
            services: cfg.services.clone(),
            drain_capable: true,
        };
        let reg_result: Result<()> = async {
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
                    "gateway rejected registration: {}",
                    ack.error.unwrap_or_else(|| "unknown error".to_string())
                );
            }
            Ok(())
        }
        .await;

        if let Err(err) = reg_result {
            let reason = format!("registration failed: {err:#}");
            warn!(conn_id = %conn_id, "{reason}");
            state.metrics.record_reconnect(reason);
            let delay = compute_backoff_delay(
                cfg.reconnect_base_delay,
                cfg.reconnect_max_delay,
                attempt,
                salt.wrapping_add(epoch),
            );
            attempt = attempt.saturating_add(1);
            tokio::select! {
                _ = drain_rx.changed() => {
                    if *drain_rx.borrow() {
                        break;
                    }
                }
                _ = tokio::time::sleep(delay) => {}
            }
            continue;
        }

        // Connected and registered cleanly — reset backoff.
        attempt = 0;
        let pool_counter = match class {
            ChannelClass::Control => &state.control_connected,
            ChannelClass::Bulk => &state.bulk_connected,
        };
        pool_counter.fetch_add(1, Ordering::AcqRel);
        state.ready_notify.notify_waiters();
        info!(conn_id = %conn_id, pool = %class, "agent reverse session active");

        let yamux_cfg =
            build_yamux_config(class, cfg.max_streams_per_conn, cfg.max_conn_receive_window);
        let yamux_conn = yamux::Connection::new(tls.compat(), yamux_cfg, yamux::Mode::Server);

        let (open_tx, open_rx) = mpsc::channel(8);
        let (inbound_tx, mut inbound_rx) = mpsc::unbounded_channel::<yamux::Stream>();
        let (close_tx, close_rx) = oneshot::channel();
        let closed_flag = Arc::new(AtomicBool::new(false));
        let conn_active_streams = Arc::new(AtomicU64::new(0));
        let conn_drain_notify = Arc::new(Notify::new());

        let driver_handle = tokio::spawn(drive_yamux_connection(
            yamux_conn,
            open_rx,
            inbound_tx,
            close_rx,
            Arc::clone(&closed_flag),
        ));

        // Spawn inbound stream dispatcher for this Yamux session.
        let st_in = Arc::clone(&state);
        let conn_active_in = Arc::clone(&conn_active_streams);
        let conn_drain_in = Arc::clone(&conn_drain_notify);
        let inbound_handle = tokio::spawn(async move {
            while let Some(stream) = inbound_rx.recv().await {
                let st_c = Arc::clone(&st_in);
                let ca_c = Arc::clone(&conn_active_in);
                let cd_c = Arc::clone(&conn_drain_in);
                tokio::spawn(async move {
                    handle_inbound_stream(stream, class, st_c, ca_c, cd_c).await;
                });
            }
        });

        // Wait either for unexpected disconnect OR graceful drain signal.
        let mut close_tx_opt = Some(close_tx);
        let mut driver_handle_opt = Some(driver_handle);
        let drained = loop {
            if *drain_rx.borrow() || state.metrics.is_draining() {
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
            // 1. Notify gateway via agent-initiated Yamux stream so gateway removes
            //    this connection from new-stream scheduling immediately.
            let (rep_tx, rep_rx) = oneshot::channel();
            if open_tx.send(OpenOutboundCmd { reply: rep_tx }).await.is_ok() {
                if let Ok(Ok(Ok(ctrl_stream))) =
                    tokio::time::timeout(Duration::from_secs(2), rep_rx).await
                {
                    let mut compat = ctrl_stream.compat();
                    let notice = ControlNotice::Drain {
                        conn_id: conn_id.clone(),
                        reason: "agent_graceful_drain".to_string(),
                    };
                    let _ =
                        write_json_frame(&mut compat, &notice, MAX_CONTROL_FRAME_BYTES).await;
                    let _ = compat.shutdown().await;
                }
            }

            // 2. Wait until all in-flight streams on this session finish (or drain_timeout).
            let deadline = tokio::time::Instant::now() + cfg.drain_timeout;
            loop {
                if conn_active_streams.load(Ordering::Acquire) == 0
                    || closed_flag.load(Ordering::Acquire)
                {
                    break;
                }
                let now = tokio::time::Instant::now();
                if now >= deadline {
                    warn!(
                        conn_id = %conn_id,
                        remaining = conn_active_streams.load(Ordering::Acquire),
                        "drain timeout reached before all in-flight streams finished"
                    );
                    break;
                }
                let notified = conn_drain_notify.notified();
                if conn_active_streams.load(Ordering::Acquire) == 0
                    || closed_flag.load(Ordering::Acquire)
                {
                    break;
                }
                let _ = tokio::time::timeout(
                    (deadline - now).min(Duration::from_millis(50)),
                    notified,
                )
                .await;
            }

            // 3. Trigger Yamux GoAway (`poll_close`) cleanly.
            if let Some(tx) = close_tx_opt.take() {
                let _ = tx.send(());
            }
            if let Some(dh) = driver_handle_opt.take() {
                let _ = tokio::time::timeout(Duration::from_secs(5), dh).await;
            }
            inbound_handle.abort();
            pool_counter.fetch_sub(1, Ordering::AcqRel);
            info!(conn_id = %conn_id, "agent session drained and closed cleanly");
            break;
        } else {
            // Unexpected disconnect: clean up and reconnect with jittered backoff.
            if let Some(dh) = driver_handle_opt.take() {
                let _ = dh.await;
            }
            inbound_handle.abort();
            pool_counter.fetch_sub(1, Ordering::AcqRel);
            state
                .metrics
                .record_reconnect(format!("session {conn_id} disconnected"));
            let delay = compute_backoff_delay(
                cfg.reconnect_base_delay,
                cfg.reconnect_max_delay,
                attempt,
                salt.wrapping_add(epoch),
            );
            attempt = attempt.saturating_add(1);
            tokio::select! {
                _ = drain_rx.changed() => {
                    if *drain_rx.borrow() {
                        break;
                    }
                }
                _ = tokio::time::sleep(delay) => {}
            }
        }
    }
}

struct AgentStreamGuard {
    global_active: Arc<AtomicU64>,
    conn_active: Arc<AtomicU64>,
    global_notify: Arc<Notify>,
    conn_notify: Arc<Notify>,
}

impl Drop for AgentStreamGuard {
    fn drop(&mut self) {
        let prev_conn = self.conn_active.fetch_sub(1, Ordering::AcqRel);
        let prev_global = self.global_active.fetch_sub(1, Ordering::AcqRel);
        if prev_conn == 1 {
            self.conn_notify.notify_waiters();
        }
        if prev_global == 1 {
            self.global_notify.notify_waiters();
        }
    }
}

async fn handle_inbound_stream(
    raw_stream: yamux::Stream,
    class: ChannelClass,
    state: Arc<AgentState>,
    conn_active: Arc<AtomicU64>,
    conn_drain_notify: Arc<Notify>,
) {
    let mut stream = raw_stream.compat();
    let header: StreamOpenHeader = match tokio::time::timeout(
        Duration::from_secs(10),
        read_json_frame(&mut stream, MAX_CONTROL_FRAME_BYTES),
    )
    .await
    {
        Ok(Ok(h)) => h,
        _ => return,
    };

    if state.metrics.is_draining() {
        state
            .metrics
            .non_delivery_total
            .fetch_add(1, Ordering::Relaxed);
        let _ = write_json_frame(
            &mut stream,
            &StreamAck::refused("agent is draining"),
            MAX_CONTROL_FRAME_BYTES,
        )
        .await;
        let _ = stream.shutdown().await;
        return;
    }

    let svc = match state.service_map.get(&header.service) {
        Some(s) => s,
        None => {
            state
                .metrics
                .unauthorized_total
                .fetch_add(1, Ordering::Relaxed);
            let _ = write_json_frame(
                &mut stream,
                &StreamAck::unauthorized(format!(
                    "service {:?} is not in agent allowlist",
                    header.service
                )),
                MAX_CONTROL_FRAME_BYTES,
            )
            .await;
            let _ = stream.shutdown().await;
            return;
        }
    };

    let mut local = match tokio::time::timeout(
        Duration::from_secs(10),
        TcpStream::connect(&svc.local_addr),
    )
    .await
    {
        Ok(Ok(s)) => {
            let _ = s.set_nodelay(true);
            s
        }
        Ok(Err(e)) => {
            state
                .metrics
                .non_delivery_total
                .fetch_add(1, Ordering::Relaxed);
            let _ = write_json_frame(
                &mut stream,
                &StreamAck::refused(format!(
                    "local dial to {} ({}) failed: {e}",
                    svc.name, svc.local_addr
                )),
                MAX_CONTROL_FRAME_BYTES,
            )
            .await;
            let _ = stream.shutdown().await;
            return;
        }
        Err(_) => {
            state
                .metrics
                .non_delivery_total
                .fetch_add(1, Ordering::Relaxed);
            let _ = write_json_frame(
                &mut stream,
                &StreamAck::refused(format!(
                    "local dial timeout to {} ({})",
                    svc.name, svc.local_addr
                )),
                MAX_CONTROL_FRAME_BYTES,
            )
            .await;
            let _ = stream.shutdown().await;
            return;
        }
    };

    if write_json_frame(&mut stream, &StreamAck::ok(), MAX_CONTROL_FRAME_BYTES)
        .await
        .is_err()
    {
        return;
    }

    state.metrics.active_streams.fetch_add(1, Ordering::AcqRel);
    conn_active.fetch_add(1, Ordering::AcqRel);
    state
        .metrics
        .streams_opened_total
        .fetch_add(1, Ordering::Relaxed);
    let _guard = AgentStreamGuard {
        global_active: Arc::clone(&state.metrics.active_streams),
        conn_active,
        global_notify: Arc::clone(&state.drain_notify),
        conn_notify: conn_drain_notify,
    };

    if let Ok((from_gw, from_local)) = tokio::io::copy_bidirectional_with_sizes(
        &mut stream,
        &mut local,
        DEFAULT_COPY_BUF_BYTES,
        DEFAULT_COPY_BUF_BYTES,
    )
    .await
    {
        state
            .metrics
            .class_rx_counter(class)
            .fetch_add(from_gw, Ordering::Relaxed);
        state
            .metrics
            .class_tx_counter(class)
            .fetch_add(from_local, Ordering::Relaxed);
    }
}
