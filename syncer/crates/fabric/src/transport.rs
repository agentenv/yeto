//! Pluggable transport abstraction (`TransportDialer` / `TransportListener`),
//! TCP+mTLS implementation, Yamux session tuning, and Yamux driver loop.

use std::collections::VecDeque;
use std::future::{poll_fn, Future};
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use futures::{AsyncRead as FuturesAsyncRead, AsyncWrite as FuturesAsyncWrite};
use rustls::pki_types::ServerName;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio_rustls::{TlsAcceptor, TlsConnector};
use tracing::debug;

use yeto_net_common::identity::PeerIdentity;
use yeto_net_common::socket::{
    apply_tcp_notsent_lowat, configure_tcp_socket, TcpSocketConfig, BULK_TCP_NOTSENT_LOWAT,
    CONTROL_TCP_NOTSENT_LOWAT,
};
use yeto_net_common::tls::verify_peer_certificate_identity;

use crate::channel::ChannelClass;
use crate::ws::{
    accept_ws_stream, connect_ws_stream, OuterTransport, WsByteStream, WsClientConfig,
    WsServerAuthConfig, DEFAULT_WS_FRAME_BYTES, DEFAULT_WS_PING_INTERVAL,
};

/// Default maximum concurrent Yamux streams per underlying TCP connection.
pub const DEFAULT_MAX_STREAMS_PER_CONN: usize = 256;
/// Default connection-level Yamux receive window bound (64 MiB).
pub const DEFAULT_MAX_CONN_RECEIVE_WINDOW: usize = 64 * 1024 * 1024;
/// Buffer size for full-duplex stream bridging (256 KiB).
pub const DEFAULT_COPY_BUF_BYTES: usize = 256 * 1024;
/// Default Yamux split send payload size for `control` pool (16 KiB).
pub const CONTROL_YAMUX_SPLIT_SEND_SIZE: usize = 16 * 1024;
/// Default Yamux split send payload size for `bulk` pool (64 KiB).
pub const BULK_YAMUX_SPLIT_SEND_SIZE: usize = 64 * 1024;

/// Build a bounded `yamux::Config` tailored to `control` or `bulk` traffic.
pub fn build_yamux_config(
    class: ChannelClass,
    max_streams: usize,
    max_conn_receive_window: usize,
) -> yamux::Config {
    let max_streams = max_streams.max(1);
    let min_window = max_streams.saturating_mul(yamux::DEFAULT_CREDIT as usize);
    let effective_window = max_conn_receive_window.max(min_window);

    let mut cfg = yamux::Config::default();
    cfg.set_max_num_streams(max_streams);
    cfg.set_max_connection_receive_window(Some(effective_window));
    cfg.set_read_after_close(true);
    cfg.set_split_send_size(match class {
        ChannelClass::Control => CONTROL_YAMUX_SPLIT_SEND_SIZE,
        ChannelClass::Bulk => BULK_YAMUX_SPLIT_SEND_SIZE,
    });
    cfg
}

/// Return the default `TCP_NOTSENT_LOWAT` for a channel class.
pub fn default_notsent_lowat(class: ChannelClass) -> u32 {
    match class {
        ChannelClass::Control => CONTROL_TCP_NOTSENT_LOWAT,
        ChannelClass::Bulk => BULK_TCP_NOTSENT_LOWAT,
    }
}

/// Underlying outer transport stream carrying inner TLS 1.3 mTLS + Yamux.
pub enum OuterStream {
    Tcp(TcpStream),
    Ws(WsByteStream),
}

impl AsyncRead for OuterStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tcp(s) => Pin::new(s).poll_read(cx, buf),
            Self::Ws(s) => Pin::new(s).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for OuterStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Tcp(s) => Pin::new(s).poll_write(cx, buf),
            Self::Ws(s) => Pin::new(s).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tcp(s) => Pin::new(s).poll_flush(cx),
            Self::Ws(s) => Pin::new(s).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tcp(s) => Pin::new(s).poll_shutdown(cx),
            Self::Ws(s) => Pin::new(s).poll_shutdown(cx),
        }
    }
}

/// Apply channel-class-specific `TCP_NOTSENT_LOWAT` on an already-accepted TLS
/// server stream once the registration handshake reveals `pool_class`.
pub fn tune_tls_server_lowat(
    tls: &tokio_rustls::server::TlsStream<OuterStream>,
    notsent_lowat: u32,
) {
    if notsent_lowat > 0 {
        if let OuterStream::Tcp(tcp) = tls.get_ref().0 {
            let _ = apply_tcp_notsent_lowat(tcp, notsent_lowat);
        }
    }
}

/// Extension point for outbound transport dialers (TCP+mTLS and WS-over-HTTPS+mTLS
/// today; QUIC can implement the same trait without changing session management).
#[async_trait]
pub trait TransportDialer: Send + Sync {
    type Stream: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static;

    async fn dial(&self, class: ChannelClass) -> Result<(Self::Stream, PeerIdentity)>;
}

/// Extension point for gateway transport listeners.
#[async_trait]
pub trait TransportListener: Send + Sync {
    type Stream: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static;

    async fn accept(&self) -> Result<(Self::Stream, PeerIdentity)>;
    fn local_addr(&self) -> Result<SocketAddr>;
}

/// TCP or WS-over-HTTPS + inner TLS 1.3 mTLS outbound dialer used by `yeto-fabric agent`.
#[derive(Clone)]
pub struct TcpMtlsDialer {
    pub gateway_addr: String,
    pub server_name: String,
    pub connector: TlsConnector,
    pub expected_run_id: Option<String>,
    pub control_notsent_lowat: u32,
    pub bulk_notsent_lowat: u32,
    pub connect_timeout: Duration,
    pub outer_transport: OuterTransport,
    pub ws_client: Option<WsClientConfig>,
}

#[async_trait]
impl TransportDialer for TcpMtlsDialer {
    type Stream = tokio_rustls::client::TlsStream<OuterStream>;

    async fn dial(&self, class: ChannelClass) -> Result<(Self::Stream, PeerIdentity)> {
        let lowat = match class {
            ChannelClass::Control => self.control_notsent_lowat,
            ChannelClass::Bulk => self.bulk_notsent_lowat,
        };
        let (outer, peer_addr) = match self.outer_transport {
            OuterTransport::Tcp => {
                let tcp = tokio::time::timeout(
                    self.connect_timeout,
                    TcpStream::connect(&self.gateway_addr),
                )
                .await
                .with_context(|| {
                    format!("connect timeout dialing gateway {}", self.gateway_addr)
                })?
                .with_context(|| format!("TCP connect to gateway {}", self.gateway_addr))?;

                let peer_addr = tcp.peer_addr().ok();
                configure_tcp_socket(
                    &tcp,
                    &TcpSocketConfig {
                        notsent_lowat: lowat,
                        ..TcpSocketConfig::default()
                    },
                );
                (OuterStream::Tcp(tcp), peer_addr)
            }
            OuterTransport::Ws => {
                let mut ws_cfg = self
                    .ws_client
                    .clone()
                    .unwrap_or_else(|| WsClientConfig::new(self.gateway_addr.clone()));
                ws_cfg.notsent_lowat = lowat;
                ws_cfg.connect_timeout = self.connect_timeout;
                let ws = connect_ws_stream(&ws_cfg)
                    .await
                    .context("WS outer transport connect to gateway failed")?;
                (OuterStream::Ws(ws), None)
            }
        };

        let sni = ServerName::try_from(self.server_name.clone())
            .map_err(|_| anyhow::anyhow!("invalid TLS server_name {:?}", self.server_name))?;
        let tls = tokio::time::timeout(self.connect_timeout, self.connector.connect(sni, outer))
            .await
            .context("TLS handshake timeout dialing gateway")?
            .context("TLS 1.3 mTLS handshake with gateway failed")?;

        let ident = verify_peer_certificate_identity(
            tls.get_ref().1.peer_certificates(),
            self.expected_run_id.as_deref(),
            peer_addr,
        )
        .context("verify gateway mTLS certificate identity")?;

        Ok((tls, ident))
    }
}

/// TCP or WS-over-HTTPS + inner TLS 1.3 mTLS listener used by `yeto-fabric gateway`.
pub struct TcpMtlsListener {
    listener: TcpListener,
    acceptor: TlsAcceptor,
    expected_run_id: Option<String>,
    default_notsent_lowat: u32,
    handshake_timeout: Duration,
    outer_transport: OuterTransport,
    ws_auth: WsServerAuthConfig,
    ws_max_frame_bytes: usize,
    ws_ping_interval: Option<Duration>,
}

impl TcpMtlsListener {
    pub async fn bind(
        addr: SocketAddr,
        acceptor: TlsAcceptor,
        expected_run_id: Option<String>,
        default_notsent_lowat: u32,
    ) -> Result<Self> {
        Self::bind_with_outer(
            addr,
            acceptor,
            expected_run_id,
            default_notsent_lowat,
            OuterTransport::Tcp,
            WsServerAuthConfig::default(),
            DEFAULT_WS_FRAME_BYTES,
            Some(DEFAULT_WS_PING_INTERVAL),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn bind_with_outer(
        addr: SocketAddr,
        acceptor: TlsAcceptor,
        expected_run_id: Option<String>,
        default_notsent_lowat: u32,
        outer_transport: OuterTransport,
        ws_auth: WsServerAuthConfig,
        ws_max_frame_bytes: usize,
        ws_ping_interval: Option<Duration>,
    ) -> Result<Self> {
        let listener = TcpListener::bind(addr)
            .await
            .with_context(|| format!("bind gateway mTLS listener on {addr}"))?;
        Ok(Self {
            listener,
            acceptor,
            expected_run_id,
            default_notsent_lowat,
            handshake_timeout: Duration::from_secs(15),
            outer_transport,
            ws_auth,
            ws_max_frame_bytes: ws_max_frame_bytes.max(1),
            ws_ping_interval,
        })
    }

    pub fn local_addr(&self) -> Result<SocketAddr> {
        self.listener.local_addr().context("gateway local_addr")
    }

    pub async fn accept_raw(&self) -> Result<(TcpStream, SocketAddr)> {
        self.listener
            .accept()
            .await
            .context("accept TCP connection on gateway")
    }

    pub async fn finish_tls(
        &self,
        tcp: TcpStream,
        peer_addr: SocketAddr,
    ) -> Result<(tokio_rustls::server::TlsStream<OuterStream>, PeerIdentity)> {
        configure_tcp_socket(
            &tcp,
            &TcpSocketConfig {
                notsent_lowat: self.default_notsent_lowat,
                ..TcpSocketConfig::default()
            },
        );
        let outer = match self.outer_transport {
            OuterTransport::Tcp => OuterStream::Tcp(tcp),
            OuterTransport::Ws => {
                let (ws, _target) = tokio::time::timeout(
                    self.handshake_timeout,
                    accept_ws_stream(
                        tcp,
                        &self.ws_auth,
                        self.ws_max_frame_bytes,
                        self.ws_ping_interval,
                    ),
                )
                .await
                .context("WS outer handshake timeout accepting agent")?
                .context("WS outer handshake failed accepting agent")?;
                OuterStream::Ws(ws)
            }
        };
        let tls = tokio::time::timeout(self.handshake_timeout, self.acceptor.accept(outer))
            .await
            .context("TLS handshake timeout accepting agent")?
            .context("TLS 1.3 mTLS handshake failed")?;
        let ident = verify_peer_certificate_identity(
            tls.get_ref().1.peer_certificates(),
            self.expected_run_id.as_deref(),
            Some(peer_addr),
        )
        .context("verify agent mTLS certificate identity")?;
        Ok((tls, ident))
    }
}

#[async_trait]
impl TransportListener for TcpMtlsListener {
    type Stream = tokio_rustls::server::TlsStream<OuterStream>;

    async fn accept(&self) -> Result<(Self::Stream, PeerIdentity)> {
        let (tcp, peer_addr) = self.accept_raw().await?;
        self.finish_tls(tcp, peer_addr).await
    }

    fn local_addr(&self) -> Result<SocketAddr> {
        self.local_addr()
    }
}

/// Request sent to a Yamux connection driver task to open an outbound stream.
pub struct OpenOutboundCmd {
    pub reply: oneshot::Sender<Result<yamux::Stream, yamux::ConnectionError>>,
}

/// Drive a single [`yamux::Connection`] concurrently for:
/// 1. Outbound stream creation (`open_rx`),
/// 2. Inbound stream acceptance (`inbound_tx`),
/// 3. Underlying frame pumping (data, window updates, RTT pings), and
/// 4. Clean Yamux `GoAway` shutdown when `close_rx` fires.
pub async fn drive_yamux_connection<T>(
    mut conn: yamux::Connection<T>,
    mut open_rx: mpsc::Receiver<OpenOutboundCmd>,
    inbound_tx: mpsc::UnboundedSender<yamux::Stream>,
    mut close_rx: oneshot::Receiver<()>,
    closed_flag: Arc<AtomicBool>,
) where
    T: FuturesAsyncRead + FuturesAsyncWrite + Unpin + Send + 'static,
{
    let mut pending_opens: VecDeque<oneshot::Sender<Result<yamux::Stream, yamux::ConnectionError>>> =
        VecDeque::new();
    let mut open_rx_closed = false;

    let should_send_goaway = poll_fn(|cx| {
        // 1. Check whether graceful close (GoAway) has been requested.
        if Pin::new(&mut close_rx).poll(cx).is_ready() {
            return Poll::Ready(true);
        }

        // 2. Collect newly queued outbound stream open requests.
        if !open_rx_closed {
            loop {
                match open_rx.poll_recv(cx) {
                    Poll::Ready(Some(cmd)) => pending_opens.push_back(cmd.reply),
                    Poll::Ready(None) => {
                        open_rx_closed = true;
                        break;
                    }
                    Poll::Pending => break,
                }
            }
        }

        // 3. Fulfill pending outbound stream opens.
        while !pending_opens.is_empty() {
            match conn.poll_new_outbound(cx) {
                Poll::Ready(Ok(stream)) => {
                    if let Some(reply) = pending_opens.pop_front() {
                        let _ = reply.send(Ok(stream));
                    }
                }
                Poll::Ready(Err(err)) => {
                    while let Some(reply) = pending_opens.pop_front() {
                        let _ = reply.send(Err(yamux::ConnectionError::Closed));
                    }
                    debug!("yamux outbound open error: {err}");
                    return Poll::Ready(false);
                }
                Poll::Pending => break,
            }
        }

        // 4. Pump incoming frames and accept inbound streams.
        loop {
            match conn.poll_next_inbound(cx) {
                Poll::Ready(Some(Ok(stream))) => {
                    let _ = inbound_tx.send(stream);
                }
                Poll::Ready(Some(Err(err))) => {
                    debug!("yamux connection error: {err}");
                    return Poll::Ready(false);
                }
                Poll::Ready(None) => {
                    return Poll::Ready(false);
                }
                Poll::Pending => break,
            }
        }

        Poll::Pending
    })
    .await;

    closed_flag.store(true, Ordering::Release);
    while let Some(reply) = pending_opens.pop_front() {
        let _ = reply.send(Err(yamux::ConnectionError::Closed));
    }

    if should_send_goaway {
        let _ = tokio::time::timeout(
            Duration::from_secs(5),
            poll_fn(|cx| conn.poll_close(cx)),
        )
        .await;
    }
}

/// Deterministic-seeded jittered exponential backoff delay without external RNG crates.
pub fn compute_backoff_delay(base: Duration, max: Duration, attempt: u32, salt: u64) -> Duration {
    let shift = attempt.min(16);
    let exp_ms = (base.as_millis() as u64)
        .saturating_mul(1u64 << shift)
        .min(max.as_millis() as u64)
        .max(1);
    // SplitMix64 mixing of time + attempt + salt for +/- 25% jitter.
    let now_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let mut z = now_ns ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (attempt as u64);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Scale in [75%, 125%].
    let factor_pct = 75 + (z % 51);
    let jittered_ms = exp_ms.saturating_mul(factor_pct) / 100;
    Duration::from_millis(jittered_ms.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_respects_bounds_and_varies() {
        let base = Duration::from_millis(100);
        let max = Duration::from_secs(2);
        let d0 = compute_backoff_delay(base, max, 0, 1);
        assert!(d0 >= Duration::from_millis(75) && d0 <= Duration::from_millis(125));
        let d10 = compute_backoff_delay(base, max, 10, 2);
        assert!(d10 >= Duration::from_millis(1500) && d10 <= Duration::from_millis(2500));
    }
}
