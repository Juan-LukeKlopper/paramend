//! Monotonic timing for inference diagnostics.
//!
//! Native builds use the platform clock. `wasm32-unknown-unknown` has no
//! monotonic clock in `std`, so the browser build records zero-valued stage
//! durations and the host measures wall time around the exported call. These
//! values are diagnostics; they never select weights, thresholds or outputs.

#[cfg(not(target_family = "wasm"))]
pub use std::time::Instant;

#[cfg(target_family = "wasm")]
#[derive(Clone, Copy, Debug, Default)]
pub struct Instant;

#[cfg(target_family = "wasm")]
impl Instant {
    /// A zero-valued clock reading.
    pub fn now() -> Self {
        Self
    }

    /// Always zero on wasm32-unknown-unknown.
    pub fn elapsed(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }
}
