//! Shared TCP socket tuning: `TCP_NODELAY`, TCP keepalive, and Linux
//! `TCP_NOTSENT_LOWAT`.

use std::time::Duration;

use tokio::net::TcpStream;
use tracing::{debug, warn};

/// Default `TCP_NOTSENT_LOWAT` in bytes (128 KiB) to curb bufferbloat on high-BDP WAN links.
pub const DEFAULT_TCP_NOTSENT_LOWAT: u32 = 128 * 1024;
/// Default `TCP_NOTSENT_LOWAT` for latency-sensitive control channels (64 KiB).
pub const CONTROL_TCP_NOTSENT_LOWAT: u32 = 64 * 1024;
/// Default `TCP_NOTSENT_LOWAT` for high-throughput bulk data channels (128 KiB).
pub const BULK_TCP_NOTSENT_LOWAT: u32 = 128 * 1024;
pub const DEFAULT_KEEPALIVE_TIME: Duration = Duration::from_secs(60);
pub const DEFAULT_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
pub const DEFAULT_KEEPALIVE_RETRIES: u32 = 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TcpSocketConfig {
    pub nodelay: bool,
    pub keepalive_time: Duration,
    pub keepalive_interval: Duration,
    pub keepalive_retries: u32,
    /// `TCP_NOTSENT_LOWAT` in bytes on Linux; `0` disables setting it.
    pub notsent_lowat: u32,
}

impl Default for TcpSocketConfig {
    fn default() -> Self {
        Self {
            nodelay: true,
            keepalive_time: DEFAULT_KEEPALIVE_TIME,
            keepalive_interval: DEFAULT_KEEPALIVE_INTERVAL,
            keepalive_retries: DEFAULT_KEEPALIVE_RETRIES,
            notsent_lowat: DEFAULT_TCP_NOTSENT_LOWAT,
        }
    }
}

/// Enable kernel TCP keepalive on `stream`.
pub fn apply_keepalive(stream: &TcpStream, cfg: &TcpSocketConfig) -> std::io::Result<()> {
    let keepalive = socket2::TcpKeepalive::new().with_time(cfg.keepalive_time);
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "android",
        target_os = "freebsd"
    ))]
    let keepalive = keepalive
        .with_interval(cfg.keepalive_interval)
        .with_retries(cfg.keepalive_retries);
    socket2::SockRef::from(stream).set_tcp_keepalive(&keepalive)
}

/// Set `TCP_NOTSENT_LOWAT` on Linux sockets when `lowat_bytes > 0`.
///
/// Returns `Ok(true)` when the socket option was applied, `Ok(false)` when
/// skipped (`lowat_bytes == 0` or unsupported platform).
#[cfg(target_os = "linux")]
pub fn apply_tcp_notsent_lowat(stream: &TcpStream, lowat_bytes: u32) -> std::io::Result<bool> {
    use std::os::unix::io::AsRawFd;

    if lowat_bytes == 0 {
        return Ok(false);
    }
    let val: libc::c_int = lowat_bytes.min(libc::c_int::MAX as u32) as libc::c_int;
    // SAFETY: `stream.as_raw_fd()` is a live TCP socket owned by `stream`, and
    // `val` is a valid `c_int` of size `size_of::<libc::c_int>()`.
    let rc = unsafe {
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::IPPROTO_TCP,
            libc::TCP_NOTSENT_LOWAT,
            (&val as *const libc::c_int).cast::<libc::c_void>(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(true)
}

/// Non-Linux platforms skip `TCP_NOTSENT_LOWAT` cleanly.
#[cfg(not(target_os = "linux"))]
pub fn apply_tcp_notsent_lowat(_stream: &TcpStream, _lowat_bytes: u32) -> std::io::Result<bool> {
    Ok(false)
}

/// Apply `TCP_NODELAY`, TCP keepalive, and best-effort `TCP_NOTSENT_LOWAT`
/// before any TLS handshake or application frame I/O.
pub fn configure_tcp_socket(stream: &TcpStream, cfg: &TcpSocketConfig) {
    if cfg.nodelay {
        if let Err(e) = stream.set_nodelay(true) {
            warn!("enabling TCP_NODELAY failed: {e}");
        }
    }
    if let Err(e) = apply_keepalive(stream, cfg) {
        warn!("enabling TCP keepalive failed: {e}");
    }
    if cfg.notsent_lowat > 0 {
        match apply_tcp_notsent_lowat(stream, cfg.notsent_lowat) {
            Ok(_) => {}
            Err(e) => debug!(
                lowat = cfg.notsent_lowat,
                "setting TCP_NOTSENT_LOWAT skipped: {e}"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn configure_tcp_socket_enables_nodelay_and_keepalive() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let client_fut = TcpStream::connect(addr);
        let ((server, _), _client) = tokio::try_join!(listener.accept(), client_fut).unwrap();
        let cfg = TcpSocketConfig::default();
        configure_tcp_socket(&server, &cfg);
        assert!(server.nodelay().unwrap());
        assert!(socket2::SockRef::from(&server).keepalive().unwrap());
        assert!(!apply_tcp_notsent_lowat(&server, 0).unwrap());
    }
}
