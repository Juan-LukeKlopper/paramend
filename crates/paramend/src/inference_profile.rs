//! Wall-clock measurements for synchronous CPU inference.
//! Times exclude model loading and file decoding unless the caller records them.
use crate::clock::Instant;
use std::collections::BTreeMap;

/// Per-call wall times in seconds and reader workload. Nested measurements must not be summed.
/// CPU backends execute synchronously. These values are not GPU kernel timings.
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct InferenceProfile {
    /// Stage name to accumulated wall seconds. Each reader window adds to its stage.
    pub seconds: BTreeMap<String, f64>,
    /// Number of reader forward calls.
    pub reader_windows: usize,
    /// Resized strip widths in detected-region order, before geometric output sorting.
    pub strip_widths: Vec<usize>,
}
impl InferenceProfile {
    pub(crate) fn record(&mut self, stage: &str, start: Instant) {
        *self.seconds.entry(stage.into()).or_default() += start.elapsed().as_secs_f64();
    }
}
