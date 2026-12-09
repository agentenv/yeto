//! Local read-only observability (`/healthz`, `/metrics`, `/nodes`) and
//! graceful drain (`POST /drain`) HTTP/1.1 endpoint.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tracing::{debug, info};

use crate::channel::FabricMetricsSnapshot;

/// Interface implemented by both `gateway` and `agent` to serve admin endpoints.
pub trait AdminProvider: Send + Sync + 'static {
    fn metrics_snapshot(&self) -> FabricMetricsSnapshot;
    fn trigger_drain(&self);
}

/// Bind and spawn the local admin HTTP/1.1 server. Returns its bound `SocketAddr`.
pub async fn spawn_admin_server(
    addr: SocketAddr,
    provider: Arc<dyn AdminProvider>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind admin HTTP server on {addr}"))?;
    let bound = listener.local_addr().context("admin server local_addr")?;
    info!(addr = %bound, "yeto-fabric admin HTTP server listening");

    let handle = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                accept_res = listener.accept() => {
                    let (stream, _) = match accept_res {
                        Ok(pair) => pair,
                        Err(e) => {
                            debug!("admin accept error: {e}");
                            continue;
                        }
                    };
                    let prov = Arc::clone(&provider);
                    tokio::spawn(async move {
                        let _ = handle_admin_conn(stream, prov).await;
                    });
                }
            }
        }
    });

    Ok((bound, handle))
}

async fn handle_admin_conn(
    mut stream: TcpStream,
    provider: Arc<dyn AdminProvider>,
) -> Result<()> {
    let mut buf = vec![0u8; 8192];
    let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf))
        .await
        .context("admin read timeout")?
        .context("admin read error")?;
    if n == 0 {
        return Ok(());
    }
    let req_text = String::from_utf8_lossy(&buf[..n]);
    let first_line = req_text.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/");

    let (status_line, body_json) = match (method, path) {
        ("GET", "/healthz") => {
            let snap = provider.metrics_snapshot();
            if snap.draining {
                let body = serde_json::json!({
                    "status": "draining",
                    "role": snap.role,
                    "draining": true,
                    "active_streams": snap.active_streams,
                    "nodes_online": snap.nodes_online,
                });
                ("503 Draining", body.to_string())
            } else {
                let body = serde_json::json!({
                    "status": "ok",
                    "role": snap.role,
                    "draining": false,
                    "active_streams": snap.active_streams,
                    "nodes_online": snap.nodes_online,
                    "control_pool_conns": snap.control_pool_conns,
                    "bulk_pool_conns": snap.bulk_pool_conns,
                });
                ("200 OK", body.to_string())
            }
        }
        ("GET", "/metrics") => {
            let snap = provider.metrics_snapshot();
            let body = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
            ("200 OK", body)
        }
        ("GET", "/nodes") => {
            let snap = provider.metrics_snapshot();
            let body = serde_json::json!({ "nodes": snap.nodes }).to_string();
            ("200 OK", body)
        }
        ("POST", "/drain") => {
            provider.trigger_drain();
            let snap = provider.metrics_snapshot();
            let body = serde_json::json!({
                "status": "draining",
                "draining": true,
                "active_streams": snap.active_streams,
            })
            .to_string();
            ("202 Accepted", body)
        }
        (_, "/healthz" | "/metrics" | "/nodes" | "/drain") => {
            let body = serde_json::json!({"error": "method_not_allowed"}).to_string();
            ("405 Method Not Allowed", body)
        }
        _ => {
            let body = serde_json::json!({"error": "not_found"}).to_string();
            ("404 Not Found", body)
        }
    };

    let response = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_json}",
        body_json.len()
    );
    stream.write_all(response.as_bytes()).await?;
    let _ = stream.shutdown().await;
    Ok(())
}
