//! Frozen stream channel contract exposed by `yeto-fabric` to downstream
//! consumers (including direct weight streaming).

use std::collections::BTreeMap;
use std::fmt;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::sync::Notify;
use tokio_util::compat::Compat;

/// Traffic isolation class mapped to physically separate TCP + Yamux pools.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChannelClass {
    /// Latency-sensitive control traffic (heartbeats, pause/resume, SSH control).
    Control,
    /// High-throughput bulk payload streams (inference, weight transfer, syncer data).
    Bulk,
}

impl ChannelClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Bulk => "bulk",
        }
    }

    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "control" | "ctrl" => Ok(Self::Control),
            "bulk" | "data" => Ok(Self::Bulk),
            other => anyhow::bail!("invalid channel class {other:?}: expected 'control' or 'bulk'"),
        }
    }
}

impl fmt::Display for ChannelClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Request to open an authenticated bidirectional byte stream to a target node.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StreamRequest {
    pub node_id: String,
    pub service: String,
    pub class: ChannelClass,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Typed failure classification returned by [`FabricChannel::open_stream`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OpenStreamError {
    /// Pre-Dispatch: the request never reached the target service. Callers may
    /// safely retry or fail over to another healthy peer.
    NonDelivery { reason: String },
    /// Authorization or service allowlist rejection (non-retryable).
    Unauthorized { reason: String },
    /// Post-Dispatch transport failure after stream delivery started.
    TransportReset { reason: String },
}

impl OpenStreamError {
    pub fn is_non_delivery(&self) -> bool {
        matches!(self, Self::NonDelivery { .. })
    }

    pub fn error_kind(&self) -> &'static str {
        match self {
            Self::NonDelivery { .. } => "non_delivery",
            Self::Unauthorized { .. } => "unauthorized",
            Self::TransportReset { .. } => "transport_reset",
        }
    }

    pub fn reason(&self) -> &str {
        match self {
            Self::NonDelivery { reason }
            | Self::Unauthorized { reason }
            | Self::TransportReset { reason } => reason,
        }
    }
}

impl fmt::Display for OpenStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonDelivery { reason } => write!(f, "non_delivery: {reason}"),
            Self::Unauthorized { reason } => write!(f, "unauthorized: {reason}"),
            Self::TransportReset { reason } => write!(f, "transport_reset: {reason}"),
        }
    }
}

impl std::error::Error for OpenStreamError {}

/// Live health snapshot of a registered remote node's reverse pools.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NodePoolSnapshot {
    pub node_id: String,
    pub control_conns: usize,
    pub control_healthy_conns: usize,
    pub bulk_conns: usize,
    pub bulk_healthy_conns: usize,
    pub draining_conns: usize,
    pub active_streams: u64,
    pub services: Vec<String>,
    pub last_seen_unix_ms: u64,
    pub bytes_tx: u64,
    pub bytes_rx: u64,
}

/// Structured observability snapshot exposed by `/metrics` and [`FabricChannel::metrics_snapshot`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FabricMetricsSnapshot {
    pub role: String,
    pub draining: bool,
    pub uptime_s: u64,
    pub nodes_online: usize,
    pub control_pool_conns: usize,
    pub bulk_pool_conns: usize,
    pub idle_sessions: usize,
    pub active_streams: u64,
    pub streams_opened_total: u64,
    pub non_delivery_total: u64,
    pub unauthorized_total: u64,
    pub backpressure_events_total: u64,
    pub reconnect_total: u64,
    pub last_reconnect_reason: Option<String>,
    pub control_bytes_tx: u64,
    pub control_bytes_rx: u64,
    pub bulk_bytes_tx: u64,
    pub bulk_bytes_rx: u64,
    pub nodes: Vec<NodePoolSnapshot>,
}

/// RAII accounting guard shared by a live [`FabricStream`].
pub struct StreamAccounting {
    global_active: Arc<AtomicU64>,
    session_active: Arc<AtomicU64>,
    drain_notify: Arc<Notify>,
    class_tx: Arc<AtomicU64>,
    class_rx: Arc<AtomicU64>,
    node_tx: Arc<AtomicU64>,
    node_rx: Arc<AtomicU64>,
    backpressure_events: Arc<AtomicU64>,
}

impl StreamAccounting {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        global_active: Arc<AtomicU64>,
        session_active: Arc<AtomicU64>,
        drain_notify: Arc<Notify>,
        class_tx: Arc<AtomicU64>,
        class_rx: Arc<AtomicU64>,
        node_tx: Arc<AtomicU64>,
        node_rx: Arc<AtomicU64>,
        backpressure_events: Arc<AtomicU64>,
    ) -> Self {
        global_active.fetch_add(1, Ordering::Relaxed);
        session_active.fetch_add(1, Ordering::Relaxed);
        Self {
            global_active,
            session_active,
            drain_notify,
            class_tx,
            class_rx,
            node_tx,
            node_rx,
            backpressure_events,
        }
    }

    pub fn record_tx(&self, n: u64) {
        self.class_tx.fetch_add(n, Ordering::Relaxed);
        self.node_tx.fetch_add(n, Ordering::Relaxed);
    }

    pub fn record_rx(&self, n: u64) {
        self.class_rx.fetch_add(n, Ordering::Relaxed);
        self.node_rx.fetch_add(n, Ordering::Relaxed);
    }

    pub fn record_backpressure(&self) {
        self.backpressure_events.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for StreamAccounting {
    fn drop(&mut self) {
        let prev_session = self.session_active.fetch_sub(1, Ordering::AcqRel);
        let prev_global = self.global_active.fetch_sub(1, Ordering::AcqRel);
        if prev_session == 1 || prev_global == 1 {
            self.drain_notify.notify_waiters();
        }
    }
}

/// Authenticated bidirectional byte stream carrying per-stream Yamux flow control
/// and live byte accounting.
pub struct FabricStream {
    inner: Compat<yamux::Stream>,
    class: ChannelClass,
    bytes_sent: AtomicU64,
    bytes_received: AtomicU64,
    backpressure_counted: bool,
    accounting: Option<StreamAccounting>,
}

impl FabricStream {
    pub fn new(
        inner: Compat<yamux::Stream>,
        class: ChannelClass,
        accounting: Option<StreamAccounting>,
    ) -> Self {
        Self {
            inner,
            class,
            bytes_sent: AtomicU64::new(0),
            bytes_received: AtomicU64::new(0),
            backpressure_counted: false,
            accounting,
        }
    }

    pub fn channel_class(&self) -> ChannelClass {
        self.class
    }

    pub fn bytes_sent(&self) -> u64 {
        self.bytes_sent.load(Ordering::Relaxed)
    }

    pub fn bytes_received(&self) -> u64 {
        self.bytes_received.load(Ordering::Relaxed)
    }
}

impl AsyncRead for FabricStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let before = buf.filled().len();
        match Pin::new(&mut this.inner).poll_read(cx, buf) {
            Poll::Ready(Ok(())) => {
                let n = (buf.filled().len() - before) as u64;
                if n > 0 {
                    this.bytes_received.fetch_add(n, Ordering::Relaxed);
                    if let Some(acct) = &this.accounting {
                        acct.record_rx(n);
                    }
                }
                Poll::Ready(Ok(()))
            }
            other => other,
        }
    }
}

impl AsyncWrite for FabricStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        match Pin::new(&mut this.inner).poll_write(cx, buf) {
            Poll::Ready(Ok(n)) => {
                this.backpressure_counted = false;
                if n > 0 {
                    this.bytes_sent.fetch_add(n as u64, Ordering::Relaxed);
                    if let Some(acct) = &this.accounting {
                        acct.record_tx(n as u64);
                    }
                }
                Poll::Ready(Ok(n))
            }
            Poll::Pending => {
                if !this.backpressure_counted {
                    this.backpressure_counted = true;
                    if let Some(acct) = &this.accounting {
                        acct.record_backpressure();
                    }
                }
                Poll::Pending
            }
            other => other,
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_shutdown(cx)
    }
}

/// Stable stream-channel trait exposed to downstream streaming modules.
#[async_trait]
pub trait FabricChannel: Send + Sync {
    async fn open_stream(&self, req: StreamRequest) -> Result<FabricStream, OpenStreamError>;
    fn node_health(&self, node_id: &str) -> Option<NodePoolSnapshot>;
    fn metrics_snapshot(&self) -> FabricMetricsSnapshot;
}
