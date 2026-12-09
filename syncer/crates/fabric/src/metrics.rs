//! Lock-free atomic metrics and health state shared across gateway and agent tasks.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::channel::{ChannelClass, FabricMetricsSnapshot, NodePoolSnapshot};

pub fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Shared runtime metrics for a `yeto-fabric` process (`gateway` or `agent`).
pub struct FabricMetrics {
    pub role: String,
    pub started_at: Instant,
    pub draining: AtomicBool,
    pub active_streams: Arc<AtomicU64>,
    pub streams_opened_total: AtomicU64,
    pub non_delivery_total: AtomicU64,
    pub unauthorized_total: AtomicU64,
    pub backpressure_events_total: Arc<AtomicU64>,
    pub reconnect_total: AtomicU64,
    pub last_reconnect_reason: RwLock<Option<String>>,
    pub control_bytes_tx: Arc<AtomicU64>,
    pub control_bytes_rx: Arc<AtomicU64>,
    pub bulk_bytes_tx: Arc<AtomicU64>,
    pub bulk_bytes_rx: Arc<AtomicU64>,
}

impl FabricMetrics {
    pub fn new(role: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            started_at: Instant::now(),
            draining: AtomicBool::new(false),
            active_streams: Arc::new(AtomicU64::new(0)),
            streams_opened_total: AtomicU64::new(0),
            non_delivery_total: AtomicU64::new(0),
            unauthorized_total: AtomicU64::new(0),
            backpressure_events_total: Arc::new(AtomicU64::new(0)),
            reconnect_total: AtomicU64::new(0),
            last_reconnect_reason: RwLock::new(None),
            control_bytes_tx: Arc::new(AtomicU64::new(0)),
            control_bytes_rx: Arc::new(AtomicU64::new(0)),
            bulk_bytes_tx: Arc::new(AtomicU64::new(0)),
            bulk_bytes_rx: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub fn set_draining(&self) {
        self.draining.store(true, Ordering::Release);
    }

    pub fn active_streams(&self) -> u64 {
        self.active_streams.load(Ordering::Acquire)
    }

    pub fn class_tx_counter(&self, class: ChannelClass) -> Arc<AtomicU64> {
        match class {
            ChannelClass::Control => Arc::clone(&self.control_bytes_tx),
            ChannelClass::Bulk => Arc::clone(&self.bulk_bytes_tx),
        }
    }

    pub fn class_rx_counter(&self, class: ChannelClass) -> Arc<AtomicU64> {
        match class {
            ChannelClass::Control => Arc::clone(&self.control_bytes_rx),
            ChannelClass::Bulk => Arc::clone(&self.bulk_bytes_rx),
        }
    }

    pub fn record_reconnect(&self, reason: impl Into<String>) {
        self.reconnect_total.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut guard) = self.last_reconnect_reason.write() {
            *guard = Some(reason.into());
        }
    }

    pub fn snapshot(
        &self,
        control_pool_conns: usize,
        bulk_pool_conns: usize,
        idle_sessions: usize,
        nodes: Vec<NodePoolSnapshot>,
    ) -> FabricMetricsSnapshot {
        let nodes_online = nodes
            .iter()
            .filter(|n| n.control_healthy_conns > 0 || n.bulk_healthy_conns > 0)
            .count();
        FabricMetricsSnapshot {
            role: self.role.clone(),
            draining: self.is_draining(),
            uptime_s: self.started_at.elapsed().as_secs(),
            nodes_online,
            control_pool_conns,
            bulk_pool_conns,
            idle_sessions,
            active_streams: self.active_streams(),
            streams_opened_total: self.streams_opened_total.load(Ordering::Relaxed),
            non_delivery_total: self.non_delivery_total.load(Ordering::Relaxed),
            unauthorized_total: self.unauthorized_total.load(Ordering::Relaxed),
            backpressure_events_total: self.backpressure_events_total.load(Ordering::Relaxed),
            reconnect_total: self.reconnect_total.load(Ordering::Relaxed),
            last_reconnect_reason: self
                .last_reconnect_reason
                .read()
                .ok()
                .and_then(|g| g.clone()),
            control_bytes_tx: self.control_bytes_tx.load(Ordering::Relaxed),
            control_bytes_rx: self.control_bytes_rx.load(Ordering::Relaxed),
            bulk_bytes_tx: self.bulk_bytes_tx.load(Ordering::Relaxed),
            bulk_bytes_rx: self.bulk_bytes_rx.load(Ordering::Relaxed),
            nodes,
        }
    }
}
