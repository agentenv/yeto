//! Lightweight outbound-only mTLS multiplexed reverse tunnel (`yeto-fabric`).
//!
//! Architecture highlights:
//! - Outbound-only agent dial into a stateless rendezvous gateway (0 inbound ports on compute).
//! - Physically isolated TCP + Yamux pools for `control` and `bulk` channel classes, with
//!   `TCP_NOTSENT_LOWAT` (64 KiB control / 128 KiB bulk) and bounded per-stream windows.
//! - Explicit Pre-Dispatch `NonDelivery` errors when no healthy session is available.
//! - Zero-interruption graceful drain via `SIGTERM` or `POST /drain`.
//! - Stable [`channel::FabricChannel`] contract consumed by downstream streaming components.

pub mod admin;
pub mod agent;
pub mod bench;
pub mod channel;
pub mod gateway;
pub mod metrics;
pub mod protocol;
pub mod proxy;
pub mod transport;
pub mod ws;
