//! Shared TLS, peer-identity, and TCP socket tuning primitives used by
//! `yeto-syncer` and (in subsequent PRs) `yeto-fabric`.

pub mod identity;
pub mod socket;
pub mod tls;
