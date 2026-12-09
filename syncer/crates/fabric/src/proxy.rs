//! Local proxy subcommand (`yeto-fabric proxy`) supporting both SSH
//! `ProxyCommand` (`--stdio`) and local TCP/HTTP port forwarding (`--listen`).

use std::collections::BTreeMap;
use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader, ReadBuf};
use tokio::net::{TcpListener, TcpStream, UnixStream};
use tracing::{debug, info};

use crate::channel::ChannelClass;
use crate::protocol::{
    read_json_frame, write_json_frame, BridgeOpenRequest, BridgeOpenResponse,
    MAX_CONTROL_FRAME_BYTES,
};
use crate::transport::DEFAULT_COPY_BUF_BYTES;
use crate::ws::{connect_ws_stream, OuterTransport, WsClientConfig, DEFAULT_WS_FRAME_BYTES};

#[derive(Clone, Debug)]
pub enum BridgeEndpoint {
    Unix(PathBuf),
    Tcp(SocketAddr),
}

#[derive(Clone, Debug)]
pub struct ProxyConfig {
    pub outer_transport: OuterTransport,
    pub bridge: Option<BridgeEndpoint>,
    pub node_id: String,
    pub service: String,
    pub class: ChannelClass,
    pub metadata: BTreeMap<String, String>,
    pub ws_client: Option<WsClientConfig>,
    pub stdio: bool,
    pub listen_addr: Option<SocketAddr>,
    pub http_mode: bool,
    pub connect_timeout: Duration,
}

enum BridgeStream {
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl AsyncRead for BridgeStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Unix(s) => Pin::new(s).poll_read(cx, buf),
            Self::Tcp(s) => Pin::new(s).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for BridgeStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Unix(s) => Pin::new(s).poll_write(cx, buf),
            Self::Tcp(s) => Pin::new(s).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Unix(s) => Pin::new(s).poll_flush(cx),
            Self::Tcp(s) => Pin::new(s).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Unix(s) => Pin::new(s).poll_shutdown(cx),
            Self::Tcp(s) => Pin::new(s).poll_shutdown(cx),
        }
    }
}

#[derive(Debug)]
enum BridgeConnectError {
    NonDelivery(String),
    Unauthorized(String),
    Other(String),
}

async fn open_bridge_stream(cfg: &ProxyConfig) -> Result<BridgeStream, BridgeConnectError> {
    let bridge = cfg.bridge.as_ref().ok_or_else(|| {
        BridgeConnectError::Other(
            "proxy --outer-transport tcp requires --bridge-unix or --bridge-tcp".into(),
        )
    })?;
    let mut stream = match bridge {
        BridgeEndpoint::Unix(path) => {
            let s = tokio::time::timeout(cfg.connect_timeout, UnixStream::connect(path))
                .await
                .map_err(|_| BridgeConnectError::NonDelivery("bridge Unix connect timeout".into()))?
                .map_err(|e| {
                    BridgeConnectError::NonDelivery(format!(
                        "connect Unix bridge {}: {e}",
                        path.display()
                    ))
                })?;
            BridgeStream::Unix(s)
        }
        BridgeEndpoint::Tcp(addr) => {
            let s = tokio::time::timeout(cfg.connect_timeout, TcpStream::connect(addr))
                .await
                .map_err(|_| BridgeConnectError::NonDelivery("bridge TCP connect timeout".into()))?
                .map_err(|e| {
                    BridgeConnectError::NonDelivery(format!("connect TCP bridge {addr}: {e}"))
                })?;
            let _ = s.set_nodelay(true);
            BridgeStream::Tcp(s)
        }
    };

    let req = BridgeOpenRequest {
        node_id: cfg.node_id.clone(),
        service: cfg.service.clone(),
        channel_class: cfg.class,
        metadata: cfg.metadata.clone(),
    };
    write_json_frame(&mut stream, &req, MAX_CONTROL_FRAME_BYTES)
        .await
        .map_err(|e| BridgeConnectError::NonDelivery(format!("send bridge request: {e}")))?;

    let resp: BridgeOpenResponse = tokio::time::timeout(
        cfg.connect_timeout,
        read_json_frame(&mut stream, MAX_CONTROL_FRAME_BYTES),
    )
    .await
    .map_err(|_| BridgeConnectError::NonDelivery("bridge response timeout".into()))?
    .map_err(|e| BridgeConnectError::NonDelivery(format!("read bridge response: {e}")))?;

    if resp.ok {
        return Ok(stream);
    }

    let reason = resp.reason.unwrap_or_else(|| "bridge rejected stream".into());
    match resp.error_kind.as_deref() {
        Some("non_delivery") => Err(BridgeConnectError::NonDelivery(reason)),
        Some("unauthorized") => Err(BridgeConnectError::Unauthorized(reason)),
        _ => Err(BridgeConnectError::Other(reason)),
    }
}

/// Run `yeto-fabric proxy` in either `--stdio` or `--listen` mode, supporting both
/// gateway bridge (`--outer-transport tcp`) and direct WS-over-HTTPS (`--outer-transport ws`).
pub async fn run_proxy(cfg: ProxyConfig) -> Result<()> {
    ensure!(
        cfg.stdio ^ cfg.listen_addr.is_some(),
        "proxy requires exactly one of --stdio or --listen"
    );

    if cfg.outer_transport == OuterTransport::Ws {
        return run_ws_proxy(&cfg).await;
    }

    if cfg.stdio {
        return run_stdio_proxy(&cfg).await;
    }

    let listen_addr = cfg.listen_addr.unwrap();
    let listener = TcpListener::bind(listen_addr)
        .await
        .with_context(|| format!("bind proxy listener on {listen_addr}"))?;
    let bound = listener.local_addr()?;
    info!(
        listen = %bound,
        node_id = %cfg.node_id,
        service = %cfg.service,
        class = %cfg.class,
        "yeto-fabric local proxy listening"
    );

    loop {
        let (mut client, peer) = listener.accept().await.context("proxy accept failed")?;
        let _ = client.set_nodelay(true);
        let cfg_c = cfg.clone();
        tokio::spawn(async move {
            if let Err(e) = handle_proxy_tcp_client(&mut client, &cfg_c).await {
                debug!(peer = %peer, "proxy client finished with error: {e:#}");
            }
        });
    }
}

async fn run_ws_proxy(cfg: &ProxyConfig) -> Result<()> {
    let ws_cfg = cfg.ws_client.as_ref().ok_or_else(|| {
        anyhow::anyhow!("proxy --outer-transport ws requires --ws-url (or --ws-cookie-file)")
    })?;

    if cfg.stdio {
        // Complete the HTTP/WS Upgrade handshake BEFORE reading any bytes from stdin so a
        // 401/403/302/502 rejection allows the caller (e.g. NC cookie refresh) to retry cleanly.
        let mut ws = connect_ws_stream(ws_cfg).await?;
        let (mut ws_read, mut ws_write) = tokio::io::split(&mut ws);
        let mut stdin = BufReader::with_capacity(DEFAULT_WS_FRAME_BYTES, tokio::io::stdin());
        let mut stdout = tokio::io::stdout();

        // RFC 6455 WebSocket has no half-close: sending a Close frame immediately on stdin
        // EOF would abort any in-flight response frames from the remote peer. Flush all
        // stdin bytes without sending Close, and keep reading stdout until the remote closes.
        let copy_res: Result<()> = {
            let c2s = async {
                let res = tokio::io::copy_buf(&mut stdin, &mut ws_write).await;
                let _ = ws_write.flush().await;
                res
            };
            let s2c = async {
                let mut buf = vec![0u8; DEFAULT_WS_FRAME_BYTES];
                loop {
                    let n = ws_read.read(&mut buf).await?;
                    if n == 0 {
                        break;
                    }
                    stdout.write_all(&buf[..n]).await?;
                    stdout.flush().await?;
                }
                Ok::<_, io::Error>(())
            };

            tokio::pin!(c2s);
            tokio::pin!(s2c);

            tokio::select! {
                r2 = &mut s2c => {
                    r2.context("ws proxy ws -> stdout copy failed")
                }
                r1 = &mut c2s => {
                    r1.context("ws proxy stdin -> ws copy failed")?;
                    s2c.await.context("ws proxy ws -> stdout copy failed")
                }
            }
        };
        let _ = ws_write.shutdown().await;
        copy_res?;
        return Ok(());
    }

    let listen_addr = cfg.listen_addr.unwrap();
    let listener = TcpListener::bind(listen_addr)
        .await
        .with_context(|| format!("bind ws proxy listener on {listen_addr}"))?;
    let bound = listener.local_addr()?;
    info!(listen = %bound, "yeto-fabric ws proxy listening");

    loop {
        let (mut client, peer) = listener.accept().await.context("ws proxy accept failed")?;
        let _ = client.set_nodelay(true);
        let ws_cfg_c = ws_cfg.clone();
        tokio::spawn(async move {
            match connect_ws_stream(&ws_cfg_c).await {
                Ok(mut ws) => {
                    let _ = tokio::io::copy_bidirectional_with_sizes(
                        &mut client,
                        &mut ws,
                        DEFAULT_COPY_BUF_BYTES,
                        DEFAULT_COPY_BUF_BYTES,
                    )
                    .await;
                }
                Err(e) => {
                    debug!(peer = %peer, "ws proxy dial failed: {e:#}");
                }
            }
        });
    }
}

async fn run_stdio_proxy(cfg: &ProxyConfig) -> Result<()> {
    let mut bridge = match open_bridge_stream(cfg).await {
        Ok(s) => s,
        Err(BridgeConnectError::NonDelivery(r)) => bail!("non_delivery: {r}"),
        Err(BridgeConnectError::Unauthorized(r)) => bail!("unauthorized: {r}"),
        Err(BridgeConnectError::Other(r)) => bail!("bridge error: {r}"),
    };

    let (mut br_read, mut br_write) = tokio::io::split(&mut bridge);
    let mut stdin = BufReader::with_capacity(DEFAULT_WS_FRAME_BYTES, tokio::io::stdin());
    let mut stdout = tokio::io::stdout();

    let c2s = async {
        let res = tokio::io::copy_buf(&mut stdin, &mut br_write).await;
        let _ = br_write.shutdown().await;
        res
    };
    let s2c = async {
        let mut buf = vec![0u8; DEFAULT_WS_FRAME_BYTES];
        loop {
            let n = br_read.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            stdout.write_all(&buf[..n]).await?;
            stdout.flush().await?;
        }
        Ok::<_, io::Error>(())
    };

    let (r1, r2) = tokio::join!(c2s, s2c);
    r1.context("proxy stdin -> bridge copy failed")?;
    r2.context("proxy bridge -> stdout copy failed")?;
    Ok(())
}

async fn handle_proxy_tcp_client(client: &mut TcpStream, cfg: &ProxyConfig) -> Result<()> {
    if cfg.http_mode {
        let mut head = vec![0u8; 8192];
        let n = tokio::time::timeout(Duration::from_secs(10), client.read(&mut head))
            .await
            .context("proxy HTTP read timeout")?
            .context("proxy HTTP read failed")?;
        if n == 0 {
            return Ok(());
        }
        head.truncate(n);

        match open_bridge_stream(cfg).await {
            Ok(mut bridge) => {
                bridge.write_all(&head).await?;
                let _ = tokio::io::copy_bidirectional_with_sizes(
                    client,
                    &mut bridge,
                    DEFAULT_COPY_BUF_BYTES,
                    DEFAULT_COPY_BUF_BYTES,
                )
                .await;
                Ok(())
            }
            Err(BridgeConnectError::NonDelivery(reason)) => {
                let body = serde_json::json!({
                    "error": "non_delivery",
                    "non_delivery": true,
                    "reason": reason,
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nX-Yeto-Non-Delivery: 1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                client.write_all(resp.as_bytes()).await?;
                let _ = client.shutdown().await;
                Ok(())
            }
            Err(BridgeConnectError::Unauthorized(reason)) => {
                let body = serde_json::json!({
                    "error": "unauthorized",
                    "non_delivery": false,
                    "reason": reason,
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                client.write_all(resp.as_bytes()).await?;
                let _ = client.shutdown().await;
                Ok(())
            }
            Err(BridgeConnectError::Other(reason)) => bail!("{reason}"),
        }
    } else {
        let mut bridge = match open_bridge_stream(cfg).await {
            Ok(s) => s,
            Err(BridgeConnectError::NonDelivery(r)) => bail!("non_delivery: {r}"),
            Err(BridgeConnectError::Unauthorized(r)) => bail!("unauthorized: {r}"),
            Err(BridgeConnectError::Other(r)) => bail!("{r}"),
        };
        let _ = tokio::io::copy_bidirectional_with_sizes(
            client,
            &mut bridge,
            DEFAULT_COPY_BUF_BYTES,
            DEFAULT_COPY_BUF_BYTES,
        )
        .await;
        Ok(())
    }
}
