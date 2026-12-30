//! Backend-independent hyperparameter search.
//!
//! The engine here is deliberately *only* the search engine: it has no dependency on
//! `rusqlite`, on clap, on OMP-RQ, or on anything in the training path. `tools/hpo-probe/engine-only`
//! compiles this exact file against a six-line dependency list to keep that promise honest.
//!
//! Contract the frozen contract §6 fixes the separation:
//!
//! ```text
//! SearchSpace  -> sampled by -> Sampler -> yields Trial{params}
//! Trial        -> executed by -> Objective (a closure the caller supplies)
//! Trial result -> recorded by -> Storage (trait; a JSON-file and an in-memory impl)
//! Pruner       -> decides early stop from intermediate metrics
//! ```
//!
//! Each of those is a separate type here, and nothing in this module knows what is being
//! trained. An executor (subprocess, OMP-RQ, thread pool) lives outside the boundary and is
//! reached only by the `Objective` closure the caller passes in.
//!
//! # What the engine guarantees
//!
//! * **Determinism.** [`Sampler::propose`] consumes randomness from one [`ChaCha8Rng`] seeded
//!   from the study seed. The same seed and the same observation sequence produce the same
//!   proposals. No clock, no hash-map iteration order, no OS entropy enters that path.
//! * **Resumption is replay, not snapshot.** The sampler holds no state that is persisted.
//!   Instead, on resume the engine re-proposes every configuration that already exists, in
//!   order, discarding the sampled values and keeping the recorded ones. Because `propose`
//!   is a pure function of `(space, history, rng)`, replaying reconstructs the RNG position
//!   exactly, so a resumed study draws the same configuration a fresh run of the same length
//!   would have drawn. This also means a persisted sampler-state bug is impossible: there is
//!   no sampler state to persist.
//! * **At-least-once trials, exactly-one row.** A trial is journalled as `Running` *before* the
//!   objective is invoked and journalled again with a terminal state afterwards. A process
//!   killed in between leaves a `Running` row, which recovery rewrites to `Interrupted` and
//!   re-executes. A completed evaluation is never repeated, and the trial table never carries
//!   two rows for one `(config_index, seed)`.
//!
//! # What the engine deliberately does not do
//!
//! * TPE is univariate (one independent 1-D model per parameter), after Bergstra et al. 2011.
//!   There is no multivariate model, no interaction capture, and no joint conditional
//!   modelling. See [`TpeSampler`] for the exact statement of the approximation.
//! * Multi-objective search is *reported*, not *sampled*: the study exposes a Pareto
//!   frontier and per-objective best trials, but a sampler optimises the single primary
//!   objective. A multi-objective study should use [`RandomSampler`].

use anyhow::{Context, Result, bail, ensure};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::{self, File, OpenOptions},
    hash::{Hash, Hasher},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// On-disk schema version for every artifact this module writes.
pub const SCHEMA_VERSION: u32 = 1;

// ---------------------------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------------------------

/// A sampled hyperparameter value.
///
/// Ordered and hashable so it can key maps and be compared in a condition. Floats compare by
/// [`f64::total_cmp`], which is a total order including `-0.0` and NaN; NaN is rejected at
/// construction time everywhere a value enters the engine, so the NaN branch is unreachable in
/// practice but keeps the [`Ord`] contract sound.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamValue {
    /// A real value. Encoded exactly; see [`exact_f64`].
    Float(#[serde(with = "exact_f64")] f64),
    /// An integer search dimension, sampled uniformly over its declared range.
    Int(i64),
    /// A categorical search dimension, chosen from the declared set.
    Text(String),
    /// A boolean search dimension.
    Bool(bool),
}

impl ParamValue {
    fn rank(&self) -> u8 {
        match self {
            Self::Float(_) => 0,
            Self::Int(_) => 1,
            Self::Text(_) => 2,
            Self::Bool(_) => 3,
        }
    }

    /// The value as `f64`, if it is numeric. Used by numeric conditions.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f64),
            Self::Bool(v) => Some(u8::from(*v) as f64),
            Self::Text(_) => None,
        }
    }

    /// The value as `i64`, rounding a float half away from zero.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Float(v) if v.is_finite() => Some(v.round() as i64),
            Self::Bool(v) => Some(i64::from(*v)),
            _ => None,
        }
    }

    /// The value as `&str`, if it is text.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(v) => Some(v),
            _ => None,
        }
    }

    /// The value as `bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }
}

impl PartialEq for ParamValue {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ParamValue {}

impl PartialOrd for ParamValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ParamValue {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => a.total_cmp(b),
            (Self::Int(a), Self::Int(b)) => a.cmp(b),
            (Self::Text(a), Self::Text(b)) => a.cmp(b),
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            _ => self.rank().cmp(&other.rank()),
        }
    }
}

impl Hash for ParamValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.rank().hash(state);
        match self {
            Self::Float(v) => v.to_bits().hash(state),
            Self::Int(v) => v.hash(state),
            Self::Text(v) => v.hash(state),
            Self::Bool(v) => v.hash(state),
        }
    }
}

impl fmt::Display for ParamValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Float(v) => write!(f, "{v}"),
            Self::Int(v) => write!(f, "{v}"),
            Self::Text(v) => write!(f, "{v}"),
            Self::Bool(v) => write!(f, "{v}"),
        }
    }
}

impl From<f64> for ParamValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<i64> for ParamValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<usize> for ParamValue {
    fn from(v: usize) -> Self {
        Self::Int(v as i64)
    }
}

impl From<&str> for ParamValue {
    fn from(v: &str) -> Self {
        Self::Text(v.to_owned())
    }
}

impl From<String> for ParamValue {
    fn from(v: String) -> Self {
        Self::Text(v)
    }
}

impl From<bool> for ParamValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

/// Exact `f64` encoding for values a caller round-trips.
///
/// `serde_json` 1.0.154 writes `f64` exactly (`ryu`, shortest round-trip) but its **default
/// reader is not correctly rounded**: it multiplies a `u64` significand by a power of ten from a
/// lookup table and loses the last bit on ordinary values. Measured on this host:
///
/// ```text
/// 0.24860998049788374   -> written exactly -> read 0.24860998049788377    DIFFERS
/// 0.0029021311498441354 -> written exactly -> read 0.002902131149844135   DIFFERS
/// 1.4664726340887571e-3 -> written exactly -> read 1.4664726340887573e-3 DIFFERS
/// ```
///
/// These are real search-space samples and real metrics. The consequence was not cosmetic: a
/// resumed study reported a *different best configuration* from the run that wrote the journal,
/// and a report read back did not reproduce its own `best.params`. Rust's `f64: FromStr` is
/// correctly rounded (0 losses over 200,000 random values, `tools/hpo-probe/float-check`), so
/// values are written as decimal strings and parsed by it.
///
/// Enabling `serde_json/float_roundtrip` would also fix the parser. This module deliberately
/// does not depend on that flag: a build configuration somebody else can change is not a
/// determinism guarantee.
///
/// **This is a visible format decision.** A consumer of the report must parse these fields as
/// numbers (`parseFloat` in JS, `f64::from_str` in Rust) rather than use them directly. That is
/// a deliberate trade: a decimal string is unambiguous and exact, whereas a JSON number that
/// some reader silently rounds is a correctness hole. Timing fields
/// (`duration_seconds`, `wall_seconds`) are plain numbers — they are measurements, never read
/// back for a decision.
pub mod exact_f64 {
    use serde::{Deserializer, Serializer, de};

    /// Write `value` as the shortest decimal string that parses back bit-identically.
    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format!("{value:?}"))
    }

    /// Read a decimal string written by [`serialize`].
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        struct Visitor;
        impl de::Visitor<'_> for Visitor {
            type Value = f64;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a decimal float string")
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<f64, E> {
                text.parse::<f64>()
                    .map_err(|error| E::custom(format!("invalid float {text}: {error}")))
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> Result<f64, E> {
                Ok(value)
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

/// Newtype giving `f64` an exact encoding inside a container.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExactFloat(pub f64);

impl Serialize for ExactFloat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        exact_f64::serialize(&self.0, serializer)
    }
}

impl<'de> Deserialize<'de> for ExactFloat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        exact_f64::deserialize(deserializer).map(Self)
    }
}

/// The durable journal row format.
///
/// # Why this is not just `TrialRecord`
///
/// `serde_json` (1.0.154, default features) writes `f64` with `ryu`'s shortest round-tripping
/// form — exact — but its *reader* is not correctly rounded: it multiplies a `u64` significand
/// by a power of ten from a lookup table, which loses the last bit on ordinary values. Measured:
///
/// ```text
/// 0.24860998049788374   -> written 0.24860998049788374   -> read 0.24860998049788377    DIFFERS
/// 0.0029021311498441354 -> written 0.0029021311498441354 -> read 0.002902131149844135   DIFFERS
/// 1.8780835639835094    -> written 1.8780835639835094    -> read 1.8780835639835096    DIFFERS
/// ```
///
/// The first value is the real `macro_f1` of a trial in this module's own engine-only probe.
/// It made a resumed study pick a *different best configuration* from the run that wrote the
/// journal — a silent reproducibility hole in exactly the place the contract's persistence gate
/// cares about. Rust's own `f64: FromStr` is correctly rounded (0 losses over 200,000 random
/// values in the same check), so every float in the journal is stored as a decimal string and
/// parsed by Rust.
///
/// Enabling the `serde_json/float_roundtrip` feature would also fix its parser. This module
/// does not depend on that flag, because a build configuration that somebody else can change is
/// not a determinism guarantee. The public report types keep plain JSON numbers: they are
/// written for humans, never read back, and a string there would be noise.
pub mod journal {
    use super::{
        Intermediate, MetricSet, ParamMap, ParamValue, SCHEMA_VERSION, TrialRecord, TrialState,
    };
    use anyhow::{Result, bail};
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeMap;

    fn encode(value: f64) -> String {
        format!("{value:?}")
    }

    fn decode(text: &str, what: &str) -> Result<f64> {
        let value: f64 = text
            .parse()
            .map_err(|error| anyhow::anyhow!("invalid {what} {text}: {error}"))?;
        if !value.is_finite() {
            bail!("non-finite {what} {text} in journal");
        }
        Ok(value)
    }

    /// A parameter value in the journal.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum JValue {
        Float(String),
        Int(i64),
        Text(String),
        Bool(bool),
    }

    impl JValue {
        fn from_value(value: &ParamValue) -> Self {
            match value {
                ParamValue::Float(v) => Self::Float(encode(*v)),
                ParamValue::Int(v) => Self::Int(*v),
                ParamValue::Text(v) => Self::Text(v.clone()),
                ParamValue::Bool(v) => Self::Bool(*v),
            }
        }

        fn into_value(self, name: &str) -> Result<ParamValue> {
            Ok(match self {
                Self::Float(text) => ParamValue::Float(decode(&text, name)?),
                Self::Int(v) => ParamValue::Int(v),
                Self::Text(v) => ParamValue::Text(v),
                Self::Bool(v) => ParamValue::Bool(v),
            })
        }
    }

    /// One intermediate report in the journal.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct JIntermediate {
        step: usize,
        value: String,
    }

    /// One trial row as written to disk.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Row {
        schema_version: u32,
        trial_id: u64,
        config_index: usize,
        seed_index: usize,
        seed: u64,
        params: BTreeMap<String, JValue>,
        state: TrialState,
        metrics: BTreeMap<String, String>,
        intermediates: Vec<JIntermediate>,
        error: Option<String>,
        prune_reason: Option<String>,
        attempt: u32,
        duration_seconds: String,
        recorded_unix_ms: u64,
    }

    impl Row {
        /// Encode a record for the journal.
        pub fn from_record(record: &TrialRecord) -> Self {
            Self {
                schema_version: SCHEMA_VERSION,
                trial_id: record.trial_id,
                config_index: record.config_index,
                seed_index: record.seed_index,
                seed: record.seed,
                params: record
                    .params
                    .iter()
                    .map(|(name, value)| (name.clone(), JValue::from_value(value)))
                    .collect(),
                state: record.state,
                metrics: record
                    .metrics
                    .iter()
                    .map(|(name, value)| (name.clone(), encode(*value)))
                    .collect(),
                intermediates: record
                    .intermediates
                    .iter()
                    .map(|i| JIntermediate {
                        step: i.step,
                        value: encode(i.value),
                    })
                    .collect(),
                error: record.error.clone(),
                prune_reason: record.prune_reason.clone(),
                attempt: record.attempt,
                duration_seconds: encode(record.duration_seconds),
                recorded_unix_ms: record.recorded_unix_ms,
            }
        }

        /// Decode a journal line back into a record.
        pub fn into_record(self) -> Result<TrialRecord> {
            if self.schema_version != SCHEMA_VERSION {
                bail!(
                    "journal row schema {} is not supported (expected {SCHEMA_VERSION})",
                    self.schema_version
                );
            }
            let mut params: ParamMap = BTreeMap::new();
            for (name, value) in self.params {
                params.insert(name.clone(), value.into_value(&name)?);
            }
            let mut metrics = MetricSet::new();
            for (name, text) in &self.metrics {
                metrics.0.insert(name.clone(), decode(text, name)?);
            }
            let mut intermediates = Vec::with_capacity(self.intermediates.len());
            for report in &self.intermediates {
                intermediates.push(Intermediate {
                    step: report.step,
                    value: decode(&report.value, "intermediate")?,
                });
            }
            Ok(TrialRecord {
                schema_version: SCHEMA_VERSION,
                trial_id: self.trial_id,
                config_index: self.config_index,
                seed_index: self.seed_index,
                seed: self.seed,
                params,
                state: self.state,
                metrics,
                intermediates,
                error: self.error,
                prune_reason: self.prune_reason,
                attempt: self.attempt,
                duration_seconds: decode(&self.duration_seconds, "duration_seconds")?,
                recorded_unix_ms: self.recorded_unix_ms,
            })
        }
    }
}

/// A sampled parameter map, keyed by parameter name.
pub type ParamMap = BTreeMap<String, ParamValue>;

/// A set of named objective values returned by an [`Objective`].
///
/// Serialised as an object of name to exact decimal string; see [`exact_f64`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MetricSet(pub BTreeMap<String, f64>);

impl Serialize for MetricSet {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (name, value) in &self.0 {
            map.serialize_entry(name, &ExactFloat(*value))?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for MetricSet {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self(
            BTreeMap::<String, ExactFloat>::deserialize(deserializer)?
                .into_iter()
                .map(|(name, value)| (name, value.0))
                .collect(),
        ))
    }
}

impl MetricSet {
    /// An empty metric set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add or replace one named metric.
    #[must_use]
    pub fn with(mut self, name: &str, value: f64) -> Self {
        self.0.insert(name.to_owned(), value);
        self
    }

    /// Read one named metric.
    pub fn get(&self, name: &str) -> Option<f64> {
        self.0.get(name).copied()
    }

    /// True when the set is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterate `(name, value)` pairs in name order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &f64)> {
        self.0.iter()
    }
}

impl FromIterator<(String, f64)> for MetricSet {
    fn from_iter<T: IntoIterator<Item = (String, f64)>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

// ---------------------------------------------------------------------------------------------
// Conditions and parameter specifications
// ---------------------------------------------------------------------------------------------

/// A predicate over already-sampled parameters.
///
/// A conditional parameter is sampled only when its condition holds. When the referenced
/// parameter is itself absent, the condition is false: absence propagates, so a parameter can
/// never appear because its gate was skipped rather than satisfied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Condition {
    /// Holds when `param` was sampled with exactly `value`.
    Equals {
        /// The checkpoint or parameter name involved.
        param: String,
        /// A human-readable statement of what is wrong.
        value: ParamValue,
    },
    /// Holds when `param` is numeric and at least `threshold`.
    AtLeast {
        /// A parameter assertion: this dimension must equal this value for the trial to run.
        param: String,
        #[serde(with = "exact_f64")]
        /// The bound the referenced parameter is compared against.
        threshold: f64,
    },
    /// Holds when `param` is numeric and at most `threshold`.
    AtMost {
        /// A parameter assertion: this dimension must equal this value for the trial to run.
        param: String,
        #[serde(with = "exact_f64")]
        /// The bound the referenced parameter is compared against.
        threshold: f64,
    },
}

impl Condition {
    /// `param == value`.
    pub fn equals(param: &str, value: impl Into<ParamValue>) -> Self {
        Self::Equals {
            param: param.to_owned(),
            value: value.into(),
        }
    }

    /// `param >= threshold`.
    pub fn at_least(param: &str, threshold: f64) -> Self {
        Self::AtLeast {
            param: param.to_owned(),
            threshold,
        }
    }

    /// `param <= threshold`.
    pub fn at_most(param: &str, threshold: f64) -> Self {
        Self::AtMost {
            param: param.to_owned(),
            threshold,
        }
    }

    /// The name of the parameter this condition reads.
    pub fn referenced_parameter(&self) -> &str {
        match self {
            Self::Equals { param, .. }
            | Self::AtLeast { param, .. }
            | Self::AtMost { param, .. } => param,
        }
    }

    /// Evaluate the condition against an already-sampled map.
    pub fn holds(&self, sampled: &ParamMap) -> bool {
        match self {
            Self::Equals { param, value } => sampled.get(param).is_some_and(|v| v == value),
            Self::AtLeast { param, threshold } => sampled
                .get(param)
                .and_then(ParamValue::as_f64)
                .is_some_and(|v| v >= *threshold),
            Self::AtMost { param, threshold } => sampled
                .get(param)
                .and_then(ParamValue::as_f64)
                .is_some_and(|v| v <= *threshold),
        }
    }
}

/// What a dimension means to the caller. Purely descriptive: the engine samples all three
/// identically and records the role so a report can separate them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ParamRole {
    /// A model/optimiser hyperparameter.
    #[default]
    Hyperparameter,
    /// A selector for a named parameter group (optimiser choice, layer group, …).
    ParameterGroup,
    /// A training-budget dimension (epochs, steps, …). Bounded separately so a budget can be
    /// capped without touching the hyperparameter ranges.
    TrainingBudget,
}

/// The distribution a parameter is drawn from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamDistribution {
    /// Uniform on `[low, high]`.
    Float {
        /// Inclusive lower bound.
        #[serde(with = "exact_f64")]
        low: f64,
        /// Inclusive upper bound.
        #[serde(with = "exact_f64")]
        high: f64,
    },
    /// Log-uniform on `[low, high]`, i.e. uniform in `ln x`. Requires `0 < low <= high`.
    LogFloat {
        /// Inclusive lower bound, strictly positive.
        #[serde(with = "exact_f64")]
        low: f64,
        /// Inclusive upper bound.
        #[serde(with = "exact_f64")]
        high: f64,
    },
    /// Uniform on the inclusive integer range `[low, high]`.
    Int {
        /// Inclusive lower bound.
        low: i64,
        /// Inclusive upper bound.
        high: i64,
    },
    /// Log-uniform over the inclusive integer range `[low, high]`. Requires `low >= 1`.
    LogInt {
        /// Inclusive lower bound, at least one.
        low: i64,
        /// Inclusive upper bound.
        high: i64,
    },
    /// Uniform choice over a fixed list; duplicates are rejected.
    Categorical {
        /// The choices; must be non-empty with no duplicates.
        choices: Vec<ParamValue>,
    },
}

impl ParamDistribution {
    fn span(&self) -> Option<(f64, f64)> {
        match self {
            Self::Float { low, high } | Self::LogFloat { low, high } => Some((*low, *high)),
            Self::Int { low, high } | Self::LogInt { low, high } => {
                Some((*low as f64, *high as f64))
            }
            Self::Categorical { .. } => None,
        }
    }

    /// Human-readable distribution name, used in reports.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Float { .. } => "float",
            Self::LogFloat { .. } => "log_float",
            Self::Int { .. } => "int",
            Self::LogInt { .. } => "log_int",
            Self::Categorical { .. } => "categorical",
        }
    }

    fn validate(&self, name: &str) -> Result<()> {
        match self {
            Self::Float { low, high } | Self::LogFloat { low, high } => {
                ensure!(
                    low.is_finite() && high.is_finite() && low <= high,
                    "parameter {name}: bounds must be finite with low <= high"
                );
                if matches!(self, Self::LogFloat { .. }) {
                    ensure!(
                        *low > 0.0,
                        "parameter {name}: log scale needs a strictly positive lower bound"
                    );
                }
            }
            Self::Int { low, high } | Self::LogInt { low, high } => {
                ensure!(low <= high, "parameter {name}: low must be <= high");
                if matches!(self, Self::LogInt { .. }) {
                    ensure!(
                        *low >= 1,
                        "parameter {name}: log scale needs an integer lower bound of at least 1"
                    );
                }
            }
            Self::Categorical { choices } => {
                ensure!(!choices.is_empty(), "parameter {name}: no choices");
                let unique: BTreeSet<&ParamValue> = choices.iter().collect();
                ensure!(
                    unique.len() == choices.len(),
                    "parameter {name}: duplicate categorical choice"
                );
                for c in choices {
                    if let ParamValue::Float(v) = c {
                        ensure!(v.is_finite(), "parameter {name}: non-finite choice");
                    }
                }
            }
        }
        Ok(())
    }
}

/// One search dimension: a distribution, an optional condition, and a declared role.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamSpec {
    /// Unique name within a [`SearchSpace`].
    pub name: String,
    /// The distribution to draw from.
    pub distribution: ParamDistribution,
    /// When present, the parameter is sampled only if the condition holds.
    pub condition: Option<Condition>,
    /// Declared meaning; descriptive only.
    pub role: ParamRole,
}

impl ParamSpec {
    fn base(name: &str, distribution: ParamDistribution) -> Self {
        Self {
            name: name.to_owned(),
            distribution,
            condition: None,
            role: ParamRole::Hyperparameter,
        }
    }

    /// Uniform real range.
    pub fn float(name: &str, low: f64, high: f64) -> Self {
        Self::base(name, ParamDistribution::Float { low, high })
    }

    /// Log-uniform real range. Use this for any quantity spanning more than about a decade.
    pub fn log_float(name: &str, low: f64, high: f64) -> Self {
        Self::base(name, ParamDistribution::LogFloat { low, high })
    }

    /// Uniform integer range, inclusive.
    pub fn int(name: &str, low: i64, high: i64) -> Self {
        Self::base(name, ParamDistribution::Int { low, high })
    }

    /// Log-uniform integer range, inclusive.
    pub fn log_int(name: &str, low: i64, high: i64) -> Self {
        Self::base(name, ParamDistribution::LogInt { low, high })
    }

    /// A fixed list of choices.
    pub fn categorical(name: &str, choices: impl IntoIterator<Item = ParamValue>) -> Self {
        Self::base(
            name,
            ParamDistribution::Categorical {
                choices: choices.into_iter().collect(),
            },
        )
    }

    /// A training-budget dimension. Same sampling, declared role.
    pub fn budget_int(name: &str, low: i64, high: i64) -> Self {
        let mut spec = Self::int(name, low, high);
        spec.role = ParamRole::TrainingBudget;
        spec
    }

    /// A parameter-group selector. Same sampling, declared role.
    pub fn group_categorical(name: &str, choices: impl IntoIterator<Item = ParamValue>) -> Self {
        let mut spec = Self::categorical(name, choices);
        spec.role = ParamRole::ParameterGroup;
        spec
    }

    /// Sample this dimension only when `condition` holds.
    #[must_use]
    pub fn when(mut self, condition: Condition) -> Self {
        self.condition = Some(condition);
        self
    }

    /// Declare the role explicitly.
    #[must_use]
    pub fn role(mut self, role: ParamRole) -> Self {
        self.role = role;
        self
    }

    /// Number of choices for a categorical, or `None` for numeric dimensions.
    pub fn choice_count(&self) -> Option<usize> {
        match &self.distribution {
            ParamDistribution::Categorical { choices } => Some(choices.len()),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Search space
// ---------------------------------------------------------------------------------------------

/// An ordered set of [`ParamSpec`]s.
///
/// Order is semantic: a conditional parameter must be declared after the parameter its
/// condition reads. [`SearchSpace::validate`] enforces that, so `sample` is a single forward
/// pass with no fixpoint iteration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SearchSpace {
    params: Vec<ParamSpec>,
}

impl SearchSpace {
    /// An empty space. Not valid until at least one parameter is added.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a dimension.
    #[must_use]
    pub fn param(mut self, spec: ParamSpec) -> Self {
        self.params.push(spec);
        self
    }

    /// The declared dimensions, in declaration order.
    pub fn params(&self) -> &[ParamSpec] {
        &self.params
    }

    /// Number of declared dimensions.
    pub fn len(&self) -> usize {
        self.params.len()
    }

    /// True when the space declares no dimensions.
    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    /// Look up a dimension by name.
    pub fn get(&self, name: &str) -> Option<&ParamSpec> {
        self.params.iter().find(|p| p.name == name)
    }

    /// Check the space is internally consistent.
    pub fn validate(self) -> Result<Self> {
        ensure!(
            !self.params.is_empty(),
            "search space declares no parameters"
        );
        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        for (index, spec) in self.params.iter().enumerate() {
            ensure!(!spec.name.trim().is_empty(), "parameter name is empty");
            ensure!(
                seen.insert(&spec.name, index).is_none(),
                "duplicate parameter name {}",
                spec.name
            );
            spec.distribution.validate(&spec.name)?;
            if let Some(condition) = &spec.condition {
                let referenced = condition.referenced_parameter();
                let position = seen.get(referenced).copied().with_context(|| {
                    format!(
                        "parameter {} is conditional on {referenced}, which is not declared before it",
                        spec.name
                    )
                })?;
                ensure!(
                    position < index,
                    "parameter {} is conditional on {referenced}, which is not declared before it",
                    spec.name
                );
            }
        }
        Ok(self)
    }

    /// A stable digest of the space. A resumed study refuses to run when this changes, because
    /// the recorded trial rows would no longer mean the same thing.
    pub fn fingerprint(&self) -> Result<String> {
        Ok(hex::encode(Sha256::digest(serde_json::to_vec(self)?)))
    }

    /// Sample every active dimension once.
    ///
    /// Exactly one draw is consumed per *active* dimension, in declaration order. A dimension
    /// whose condition is false consumes nothing and does not appear in the result at all
    /// (rather than appearing with a sentinel value), which is what makes the "conditional
    /// parameters never leak" property testable.
    pub fn sample(&self, rng: &mut ChaCha8Rng) -> ParamMap {
        let mut sampled: ParamMap = BTreeMap::new();
        for spec in &self.params {
            let active = spec.condition.as_ref().is_none_or(|c| c.holds(&sampled));
            if !active {
                continue;
            }
            if let Some(value) = sample_distribution(&spec.distribution, rng) {
                sampled.insert(spec.name.clone(), value);
            }
        }
        sampled
    }

    /// The names a fully-active draw would produce, used for report scaffolding.
    pub fn names(&self) -> Vec<&str> {
        self.params.iter().map(|p| p.name.as_str()).collect()
    }
}

/// One uniform draw in `[0, 1)` from the low 53 bits, so the result is exactly representable.
fn unit(rng: &mut ChaCha8Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

/// One standard normal draw via Box–Muller. Deterministic in the two uniform draws it consumes.
fn gaussian(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = unit(rng).max(f64::MIN_POSITIVE);
    let u2 = unit(rng);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn sample_distribution(
    distribution: &ParamDistribution,
    rng: &mut ChaCha8Rng,
) -> Option<ParamValue> {
    match distribution {
        ParamDistribution::Float { low, high } => {
            Some(ParamValue::Float(lerp(*low, *high, unit(rng))))
        }
        ParamDistribution::LogFloat { low, high } => {
            // Uniform in ln x. `low > 0` is guaranteed by `validate`.
            let (lo, hi) = (low.ln(), high.ln());
            Some(ParamValue::Float(lerp(lo, hi, unit(rng)).exp()))
        }
        ParamDistribution::Int { low, high } => {
            // Width in *inclusive* integers; adding `low` after flooring is what makes a
            // negative lower bound work. Clamping the offset instead of the value would
            // collapse `[-3, 3]` onto `{0, 1, 2, 3}`.
            let width = (*high - *low + 1).max(1) as f64;
            let offset = (unit(rng) * width).floor() as i64;
            Some(ParamValue::Int(clamp_int(
                *low,
                *high,
                low.saturating_add(offset),
            )))
        }
        ParamDistribution::LogInt { low, high } => {
            let (lo, hi) = ((*low as f64).ln(), (*high as f64).ln());
            let value = lerp(lo, hi, unit(rng)).exp().round();
            Some(ParamValue::Int(clamp_int(*low, *high, value as i64)))
        }
        ParamDistribution::Categorical { choices } => {
            let index = ((unit(rng) * choices.len() as f64) as usize).min(choices.len() - 1);
            Some(choices[index].clone())
        }
    }
}

fn lerp(low: f64, high: f64, t: f64) -> f64 {
    if high <= low {
        low
    } else {
        low + (high - low) * t
    }
}

fn clamp_int(low: i64, high: i64, value: i64) -> i64 {
    value.clamp(low, high)
}

// ---------------------------------------------------------------------------------------------
// Outcomes, trials, observations
// ---------------------------------------------------------------------------------------------

/// Whether an objective is minimised or maximised.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    /// Smaller is better.
    Minimize,
    /// Larger is better.
    Maximize,
}

impl Direction {
    /// True when `a` is a strictly better value than `b`.
    pub fn is_better(self, a: f64, b: f64) -> bool {
        match self {
            Self::Minimize => a < b,
            Self::Maximize => a > b,
        }
    }

    /// Human-readable name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimize => "minimize",
            Self::Maximize => "maximize",
        }
    }
}

/// A named objective and its direction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectiveSpec {
    /// Metric name, matched against [`MetricSet`] keys.
    pub name: String,
    /// Whether to minimise or maximise it.
    pub direction: Direction,
}

impl ObjectiveSpec {
    /// A metric to minimise.
    pub fn minimize(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            direction: Direction::Minimize,
        }
    }

    /// A metric to maximise.
    pub fn maximize(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            direction: Direction::Maximize,
        }
    }
}

/// Inclusive comparison used by a hard capability or resource constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintDirection {
    /// The metric must be greater than or equal to the bound.
    AtLeast,
    /// The metric must be less than or equal to the bound.
    AtMost,
}

/// A required metric bound, checked separately for every declared seed.
///
/// Missing and nonfinite values never satisfy a constraint. Boolean admission
/// results can be represented as 0 or 1 and constrained to be at least 1.
/// A statistical retention rule must supply its measured confidence bound as
/// the metric; constraining a point estimate does not establish noninferiority.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricConstraint {
    /// Exact capability-specific metric name.
    pub name: String,
    /// Inclusive comparison.
    pub direction: ConstraintDirection,
    /// Frozen finite bound, encoded without floating-point round-trip loss.
    #[serde(with = "exact_f64")]
    pub bound: f64,
}

impl MetricConstraint {
    /// Require a finite metric to be at least `bound`.
    pub fn at_least(name: &str, bound: f64) -> Self {
        Self {
            name: name.to_owned(),
            direction: ConstraintDirection::AtLeast,
            bound,
        }
    }

    /// Require a finite metric to be at most `bound`.
    pub fn at_most(name: &str, bound: f64) -> Self {
        Self {
            name: name.to_owned(),
            direction: ConstraintDirection::AtMost,
            bound,
        }
    }

    /// Whether this value satisfies the inclusive bound. Nonfinite values fail.
    pub fn satisfied_by(&self, value: f64) -> bool {
        value.is_finite()
            && self.bound.is_finite()
            && match self.direction {
                ConstraintDirection::AtLeast => value >= self.bound,
                ConstraintDirection::AtMost => value <= self.bound,
            }
    }
}

/// Feasibility of one executed trial, with each failed requirement retained.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialFeasibility {
    /// Stable study-local trial identity.
    pub trial_id: u64,
    /// True only for a completed trial with all objectives and constraints.
    pub feasible: bool,
    /// Missing metrics, failed bounds or execution-state reasons.
    pub reasons: Vec<String>,
}

/// Feasibility of a configuration across the complete declared seed list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigFeasibility {
    /// Stable configuration index.
    pub config_index: usize,
    /// True only when every declared seed completed and is feasible.
    pub feasible: bool,
    /// Seed-specific failures or missing executions. Empty when feasible.
    pub reasons: Vec<String>,
}

/// Lifecycle state of one trial, as journalled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialState {
    /// The objective has been (or is being) invoked. Written before the call.
    Running,
    /// The objective returned metrics.
    Completed,
    /// The objective returned an error; `error` carries the chain.
    Failed,
    /// The pruner stopped the trial early; `intermediates` carry what was observed.
    Pruned,
    /// The process died mid-trial. Written by recovery, never by the objective.
    Interrupted,
}

impl TrialState {
    /// True when the trial has a final outcome and will never be executed again.
    ///
    /// `Running` is obviously not final. `Interrupted` is not final either: it means the process
    /// died mid-evaluation, so the trial is re-executed with a higher attempt number. Treating
    /// `Interrupted` as final would silently drop the trial — found by
    /// `an_interrupted_trial_is_recovered_and_reexecuted_once`.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Pruned)
    }

    /// True when the trial still has to be executed (first attempt or a retry).
    pub fn needs_execution(self) -> bool {
        !self.is_terminal()
    }

    /// Stable persisted spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "RUNNING",
            Self::Completed => "COMPLETED",
            Self::Failed => "FAILED",
            Self::Pruned => "PRUNED",
            Self::Interrupted => "INTERRUPTED",
        }
    }
}

/// One intermediate report from inside a trial.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Intermediate {
    /// Monotone step index (epoch, iteration, …).
    pub step: usize,
    /// The primary objective's value at that step.
    #[serde(with = "exact_f64")]
    pub value: f64,
}

/// A trial: one draw of a configuration, executed once under one seed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    /// Globally unique within the study: `config_index * seeds.len() + seed_index`.
    pub id: u64,
    /// Index of the configuration this trial belongs to.
    pub config_index: usize,
    /// Position of the seed within the study's seed list.
    pub seed_index: usize,
    /// The seed the objective must use.
    pub seed: u64,
    /// The sampled parameters.
    pub params: ParamMap,
}

/// One fully evaluated configuration, as seen by a [`Sampler`].
///
/// A configuration is sampled once and executed once per seed; the sampler sees one
/// observation per configuration, carrying the primary objective's mean over the seeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    /// The sampled parameters.
    pub params: ParamMap,
    /// Mean primary-objective value over the seeds that produced a metric.
    #[serde(with = "exact_f64")]
    pub value: f64,
    /// True when no seed produced a metric. Such a configuration is always treated as the
    /// worst possible result, so an optimiser learns to avoid a crashing region.
    pub failed: bool,
}

// ---------------------------------------------------------------------------------------------
// Samplers
// ---------------------------------------------------------------------------------------------

/// Proposes configurations.
///
/// `history` is passed on every call rather than held by the sampler. That makes the sampler a
/// pure function of `(space, history, rng)`, which is what lets [`Study`] resume by replay
/// instead of persisting sampler state.
pub trait Sampler {
    /// Stable name recorded in the study metadata and the report.
    fn name(&self) -> String;

    /// Whether this sampler can use more than the primary objective.
    ///
    /// Neither sampler here can: a study with several objectives should use [`RandomSampler`].
    fn handles_multiple_objectives(&self) -> bool {
        false
    }

    /// Propose the next configuration.
    ///
    /// `primary` is the objective the study is actually optimising; return a configuration even
    /// when `history` is empty.
    fn propose(
        &mut self,
        space: &SearchSpace,
        history: &[Observation],
        primary: &ObjectiveSpec,
    ) -> Result<ParamMap>;
}

/// Independent uniform sampling — the reference sampler, and the one used for a
/// multi-objective study.
#[derive(Debug, Clone)]
pub struct RandomSampler {
    rng: ChaCha8Rng,
}

/// Compares the configuration, not the RNG position: two samplers built from the same seed are
/// equal, which is what a test asserting reproducibility actually wants to state.
impl PartialEq for RandomSampler {
    fn eq(&self, other: &Self) -> bool {
        self.rng.get_word_pos() == other.rng.get_word_pos()
    }
}

impl Eq for RandomSampler {}

impl Default for RandomSampler {
    fn default() -> Self {
        Self::new(0)
    }
}

impl RandomSampler {
    /// Seed the sampler. The same seed produces the same proposal sequence.
    pub fn new(seed: u64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }
}

impl Sampler for RandomSampler {
    fn name(&self) -> String {
        "random".to_owned()
    }

    fn propose(
        &mut self,
        space: &SearchSpace,
        _history: &[Observation],
        _primary: &ObjectiveSpec,
    ) -> Result<ParamMap> {
        Ok(space.sample(&mut self.rng))
    }
}

/// Exhaustive enumeration of a finite space: every categorical combination exactly once, in
/// declaration order.
///
/// [`RandomSampler`] samples **with replacement**, so it cannot express "run each of these 12
/// cells once". That is not a limitation to work around — a replication of a fixed grid is a
/// different experiment from a search, and it needs a sampler that enumerates. Measured: four
/// draws of a four-choice categorical gave one choice twice and never produced a fourth.
///
/// Only supports spaces where every dimension is `Categorical`. A numeric dimension has no
/// finite enumeration, and silently discretising it would make the grid ambiguous, so that is a
/// typed error rather than a guess. A dimension whose condition is false is simply absent, which
/// keeps conditional spaces legal.
///
/// Consistent with [`Sampler::propose`]'s contract, this sampler ignores `history` and returns
/// the next cell in a fixed order; the study's own trial table prevents a cell from being run
/// twice, because a reported (config, seed) is never re-executed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GridSampler {
    /// Number of proposals made so far, which is the index of the next cell.
    position: usize,
}

impl GridSampler {
    /// A grid sampler positioned at the first cell.
    pub fn new() -> Self {
        Self::default()
    }

    /// The total number of cells the space enumerates, or an error for a non-categorical space.
    pub fn cell_count(space: &SearchSpace) -> Result<usize> {
        let mut total = 1usize;
        let mut has_numeric = false;
        for spec in space.params() {
            match &spec.distribution {
                ParamDistribution::Categorical { choices } => {
                    // A conditional dimension multiplies the count only when it is active; the
                    // exact count is computed by `cells`, so this is an upper bound for the
                    // error message only.
                    total = total.saturating_mul(choices.len());
                }
                _ => has_numeric = true,
            }
        }
        ensure!(
            !has_numeric,
            "GridSampler needs a finite space; a numeric dimension has no enumeration. \
             Use RandomSampler or TpeSampler for a continuous search."
        );
        Ok(total)
    }

    /// Every cell of the space, in declaration order. Conditions are evaluated against the
    /// partial assignment, so a gated dimension contributes only for the parent values that
    /// activate it.
    pub fn cells(space: &SearchSpace) -> Result<Vec<ParamMap>> {
        let _ = Self::cell_count(space)?;
        let mut cells: Vec<ParamMap> = vec![BTreeMap::new()];
        for spec in space.params() {
            let ParamDistribution::Categorical { choices } = &spec.distribution else {
                bail!("GridSampler needs every dimension to be categorical");
            };
            let mut next: Vec<ParamMap> = Vec::with_capacity(cells.len() * choices.len());
            for cell in &cells {
                let active = spec.condition.as_ref().is_none_or(|c| c.holds(cell));
                if !active {
                    // Absent, not defaulted: the condition decides, exactly as in `sample`.
                    next.push(cell.clone());
                    continue;
                }
                for choice in choices {
                    let mut extended = cell.clone();
                    extended.insert(spec.name.clone(), choice.clone());
                    next.push(extended);
                }
            }
            cells = next;
        }
        Ok(cells)
    }
}

impl Sampler for GridSampler {
    fn name(&self) -> String {
        "grid".to_owned()
    }

    fn propose(
        &mut self,
        space: &SearchSpace,
        _history: &[Observation],
        _primary: &ObjectiveSpec,
    ) -> Result<ParamMap> {
        let cells = Self::cells(space)?;
        let index = self.position.min(cells.len().saturating_sub(1));
        self.position = self.position.saturating_add(1);
        cells
            .into_iter()
            .nth(index)
            .with_context(|| format!("grid has no cell at index {index}"))
    }
}

/// Tree-structured Parzen estimator over one independent 1-D model per parameter.
///
/// The model is the original Bergstra et al. (2011) formulation as used by Optuna's default
/// univariate TPE:
///
/// * Split the observed configurations into `good` (the best `gamma` fraction of the primary
///   objective) and `bad` (the rest).
/// * For each dimension, fit `l(x)` (density over good values) and `g(x)` (density over bad
///   values) as Gaussian kernel mixtures in a per-dimension *model space*: `ln x` for log-scaled
///   dimensions, the raw value otherwise. Log-scaled dimensions are therefore searched on a
///   multiplicative scale, not a linear one.
/// * Draw `n_candidates` points: from `l(x)`, or from the prior with probability `1/(n_good+1)`
///   to keep exploring. Choose the candidate maximising `l(x)/g(x)`.
/// * Categorical dimensions use smoothed frequency ratios instead of a KDE.
///
/// # Deliberate limitations, stated rather than implied
///
/// * **Univariate.** Each dimension is modelled alone. A genuine interaction between two
///   parameters is invisible to this sampler, which is why it still needs enough trials.
/// * **Direction only through `primary`.** The study's first objective drives the split.
/// * **No conditional-density model.** A conditional parameter's model is fitted only on the
///   observations where it was actually sampled, and a proposal is dropped when the gate does
///   not fire. That is correct but it cannot learn *which* gate value enables a good
///   conditional parameter.
/// * **Failed configurations are forced into `bad`** rather than given a fabricated numeric
///   score, so a crashing region is excluded by construction.
#[derive(Debug, Clone)]
pub struct TpeSampler {
    /// Fraction of observations treated as `good`. Clamped to at least one configuration.
    pub gamma: f64,
    /// Number of candidates scored per proposal. More candidates is a better `l/g` search for
    /// more RNG cost.
    pub n_candidates: usize,
    /// Configurations sampled uniformly at random before the model is trusted at all.
    pub n_startup: usize,
    rng: ChaCha8Rng,
}

impl PartialEq for TpeSampler {
    fn eq(&self, other: &Self) -> bool {
        self.gamma == other.gamma
            && self.n_candidates == other.n_candidates
            && self.n_startup == other.n_startup
            && self.rng.get_word_pos() == other.rng.get_word_pos()
    }
}

impl Default for TpeSampler {
    fn default() -> Self {
        Self::new(10)
    }
}

impl TpeSampler {
    /// Build a sampler that explores uniformly for its first `n_startup` configurations.
    pub fn new(n_startup: usize) -> Self {
        Self {
            gamma: 0.25,
            n_candidates: 24,
            n_startup,
            rng: ChaCha8Rng::seed_from_u64(0),
        }
    }

    /// Set the `good` fraction.
    #[must_use]
    pub fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Set the candidate count.
    #[must_use]
    pub fn with_candidates(mut self, n_candidates: usize) -> Self {
        self.n_candidates = n_candidates.max(1);
        self
    }

    /// Seed the sampler.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        self
    }

    /// The observed configurations, split into `(good, bad)` parameter maps.
    fn split<'a>(
        &self,
        history: &'a [Observation],
        primary: &ObjectiveSpec,
    ) -> (Vec<&'a ParamMap>, Vec<&'a ParamMap>) {
        let usable: Vec<&Observation> = history.iter().filter(|o| !o.failed).collect();
        let n_good = ((usable.len() as f64 * self.gamma).ceil() as usize)
            .max(1)
            .min(usable.len().max(1));
        let mut ranked: Vec<&Observation> = usable.clone();
        ranked.sort_by(|a, b| match primary.direction {
            Direction::Minimize => a.value.total_cmp(&b.value),
            Direction::Maximize => b.value.total_cmp(&a.value),
        });
        let good = ranked.iter().take(n_good).map(|o| &o.params).collect();
        let bad = history
            .iter()
            .filter(|o| o.failed)
            .map(|o| &o.params)
            .chain(ranked.iter().skip(n_good).map(|o| &o.params))
            .collect();
        (good, bad)
    }
}

impl Sampler for TpeSampler {
    fn name(&self) -> String {
        format!(
            "tpe(gamma={},n_candidates={},n_startup={})",
            self.gamma, self.n_candidates, self.n_startup
        )
    }

    fn propose(
        &mut self,
        space: &SearchSpace,
        history: &[Observation],
        primary: &ObjectiveSpec,
    ) -> Result<ParamMap> {
        if history.len() < self.n_startup {
            return Ok(space.sample(&mut self.rng));
        }
        let (good, bad) = self.split(history, primary);
        let mut proposal: ParamMap = BTreeMap::new();
        for spec in space.params() {
            let active = spec.condition.as_ref().is_none_or(|c| c.holds(&proposal));
            if !active {
                continue;
            }
            // Fit the dimension only on the observations where it was actually sampled.
            let good_points: Vec<&ParamMap> = good
                .iter()
                .copied()
                .filter(|p| p.contains_key(&spec.name))
                .collect();
            let bad_points: Vec<&ParamMap> = bad
                .iter()
                .copied()
                .filter(|p| p.contains_key(&spec.name))
                .collect();
            let value = propose_dimension(
                spec,
                &good_points,
                &bad_points,
                &mut self.rng,
                self.n_candidates,
            )?;
            proposal.insert(spec.name.clone(), value);
        }
        Ok(proposal)
    }
}

/// One independent 1-D Gaussian kernel mixture, fitted in model space.
#[derive(Debug, Clone)]
struct KernelMixture {
    points: Vec<f64>,
    sigmas: Vec<f64>,
    low: f64,
    high: f64,
    n: f64,
}

impl KernelMixture {
    /// Fit a Gaussian mixture.
    ///
    /// The bandwidth for each component is the distance to its nearest neighbour (the adaptive
    /// rule from Bergstra et al.), floored at a fraction of the domain so a cluster of
    /// **duplicate** points cannot produce a near-zero sigma.
    ///
    /// That floor is not a detail. A sample clamped to a boundary repeats exactly, so the
    /// previous version gave two identical points neighbours at distance zero and produced a
    /// probability spike at the boundary. The acquisition then locked onto the spike, and TPE
    /// converged to `dropout = 0.5` (the clamp) and sat there for the rest of the study —
    /// measured, not hypothesised: the 2-D bench showed 20 consecutive proposals at the same
    /// clamped value while the true optimum was 0.2. The floor here is 5% of the domain span,
    /// which keeps a duplicate cluster's density finite and proportionate.
    fn fit(model_points: &[f64], low: f64, high: f64) -> Self {
        let mut sorted = model_points.to_vec();
        sorted.sort_by(f64::total_cmp);
        let span = (high - low).abs().max(f64::MIN_POSITIVE);
        let floor = (span * 0.05).max(f64::MIN_POSITIVE);
        let sigmas = (0..sorted.len())
            .map(|i| {
                // Nearest *non-zero* neighbour distance, so duplicates do not collapse sigma.
                let left = sorted[..i]
                    .iter()
                    .rev()
                    .map(|p| (sorted[i] - p).abs())
                    .find(|d| *d > 0.0)
                    .unwrap_or(span);
                let right = sorted[i + 1..]
                    .iter()
                    .map(|p| (p - sorted[i]).abs())
                    .find(|d| *d > 0.0)
                    .unwrap_or(span);
                left.min(right).max(floor)
            })
            .collect();
        Self {
            points: sorted,
            sigmas,
            low,
            high,
            n: model_points.len() as f64,
        }
    }

    fn density(&self, x: f64) -> f64 {
        if self.points.is_empty() {
            return 0.0;
        }
        let norm = 1.0 / (self.n * (std::f64::consts::TAU).sqrt());
        self.points
            .iter()
            .zip(&self.sigmas)
            .map(|(p, s)| (-0.5 * ((x - p) / s).powi(2)).exp() / s)
            .sum::<f64>()
            * norm
    }

    fn sample(&self, rng: &mut ChaCha8Rng) -> f64 {
        let index = ((unit(rng) * self.points.len() as f64) as usize).min(self.points.len() - 1);
        let drawn = self.points[index] + self.sigmas[index] * gaussian(rng);
        drawn.clamp(self.low, self.high)
    }

    /// True when a coordinate is (numerically) pinned to a domain boundary.
    fn at_boundary(&self, x: f64) -> bool {
        let span = (self.high - self.low).abs().max(f64::MIN_POSITIVE);
        (x - self.low).abs() < span * 1e-9 || (x - self.high).abs() < span * 1e-9
    }
}

/// Map a sampled value into the space the KDE is fitted in.
fn model_coordinate(spec: &ParamSpec, value: &ParamValue) -> Option<f64> {
    let raw = value.as_f64()?;
    match &spec.distribution {
        ParamDistribution::LogFloat { .. } | ParamDistribution::LogInt { .. } => Some(raw.ln()),
        ParamDistribution::Float { .. } | ParamDistribution::Int { .. } => Some(raw),
        ParamDistribution::Categorical { .. } => None,
    }
}

/// Map a model-space coordinate back to a legal value for this dimension.
fn from_model_coordinate(spec: &ParamSpec, coordinate: f64) -> Option<ParamValue> {
    match &spec.distribution {
        ParamDistribution::Float { low, high } => {
            Some(ParamValue::Float(coordinate.clamp(*low, *high)))
        }
        ParamDistribution::LogFloat { low, high } => {
            Some(ParamValue::Float(coordinate.exp().clamp(*low, *high)))
        }
        ParamDistribution::Int { low, high } => Some(ParamValue::Int(
            (coordinate.round() as i64).clamp(*low, *high),
        )),
        ParamDistribution::LogInt { low, high } => Some(ParamValue::Int(
            (coordinate.exp().round() as i64).clamp(*low, *high),
        )),
        ParamDistribution::Categorical { .. } => None,
    }
}

fn propose_dimension(
    spec: &ParamSpec,
    good: &[&ParamMap],
    bad: &[&ParamMap],
    rng: &mut ChaCha8Rng,
    n_candidates: usize,
) -> Result<ParamValue> {
    if let ParamDistribution::Categorical { choices } = &spec.distribution {
        return Ok(propose_categorical(
            spec,
            choices,
            good,
            bad,
            rng,
            n_candidates,
        ));
    }
    let (low, high) = spec
        .distribution
        .span()
        .with_context(|| format!("parameter {} has no numeric span", spec.name))?;
    let (model_low, model_high) = match &spec.distribution {
        ParamDistribution::LogFloat { .. } | ParamDistribution::LogInt { .. } => {
            (low.ln(), high.ln())
        }
        _ => (low, high),
    };
    let good_points: Vec<f64> = good
        .iter()
        .filter_map(|p| p.get(&spec.name))
        .filter_map(|v| model_coordinate(spec, v))
        .collect();
    let bad_points: Vec<f64> = bad
        .iter()
        .filter_map(|p| p.get(&spec.name))
        .filter_map(|v| model_coordinate(spec, v))
        .collect();
    let good_model = KernelMixture::fit(&good_points, model_low, model_high);
    let bad_model = KernelMixture::fit(&bad_points, model_low, model_high);
    let n_good = good_points.len() as f64;
    let n_bad = bad_points.len() as f64;
    let span = (model_high - model_low).max(f64::MIN_POSITIVE);
    let prior_density = 1.0 / span;

    let mut best: Option<f64> = None;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_is_boundary = true;
    for _ in 0..n_candidates.max(1) {
        let explore = good_points.len() < 2 || unit(rng) < 1.0 / (n_good + 1.0);
        let candidate = if explore {
            lerp(model_low, model_high, unit(rng))
        } else {
            good_model.sample(rng)
        };
        let l = (prior_density + n_good * good_model.density(candidate)) / (n_good + 1.0);
        let g = (prior_density + n_bad * bad_model.density(candidate)) / (n_bad + 1.0);
        // `g > 0` always because the prior term is positive; guard the division anyway.
        let score = if g > 0.0 { l / g } else { f64::INFINITY };
        // A candidate pinned to a domain bound is the degenerate "clamped repeat" case: it is
        // worth taking only when the alternative is worse, and never twice in a row across a
        // whole proposal. Preferring interior candidates on a score tie is what breaks the
        // boundary attractor this module was measured to have.
        let is_boundary = good_model.at_boundary(candidate) || bad_model.at_boundary(candidate);
        let better =
            score > best_score || (score == best_score && best_is_boundary && !is_boundary);
        if better {
            best_score = score;
            best = Some(candidate);
            best_is_boundary = is_boundary;
        }
    }
    let coordinate = best.unwrap_or_else(|| lerp(model_low, model_high, unit(rng)));
    from_model_coordinate(spec, coordinate)
        .with_context(|| format!("parameter {} produced no value", spec.name))
}

fn propose_categorical(
    spec: &ParamSpec,
    choices: &[ParamValue],
    good: &[&ParamMap],
    bad: &[&ParamMap],
    rng: &mut ChaCha8Rng,
    n_candidates: usize,
) -> ParamValue {
    let n_choices = choices.len();
    let smoothing = 1.0;
    let mut good_counts = vec![0.0; n_choices];
    let mut bad_counts = vec![0.0; n_choices];
    for map in good {
        if let Some(index) = map
            .get(&spec.name)
            .and_then(|value| choices.iter().position(|c| c == value))
        {
            good_counts[index] += 1.0;
        }
    }
    for map in bad {
        if let Some(index) = map
            .get(&spec.name)
            .and_then(|value| choices.iter().position(|c| c == value))
        {
            bad_counts[index] += 1.0;
        }
    }
    let n_good: f64 = good_counts.iter().sum();
    let n_bad: f64 = bad_counts.iter().sum();
    if n_good < 2.0 {
        let index = ((unit(rng) * n_choices as f64) as usize).min(n_choices - 1);
        return choices[index].clone();
    }
    let good_total = n_good + smoothing * n_choices as f64;
    let bad_total = n_bad + smoothing * n_choices as f64;
    let uniform = 1.0 / n_choices as f64;

    let mut best_index = 0;
    let mut best_score = f64::NEG_INFINITY;
    for _ in 0..n_candidates.max(1) {
        let index = if unit(rng) < 1.0 / (n_good + 1.0) {
            ((unit(rng) * n_choices as f64) as usize).min(n_choices - 1)
        } else {
            // Draw from the smoothed good distribution by inverse-CDF on a uniform.
            let target = unit(rng);
            let mut cumulative = 0.0;
            let mut picked = n_choices - 1;
            for (i, count) in good_counts.iter().enumerate() {
                cumulative += (count + smoothing) / good_total;
                if target <= cumulative {
                    picked = i;
                    break;
                }
            }
            picked
        };
        let l = (uniform + n_good * (good_counts[index] + smoothing) / good_total) / (n_good + 1.0);
        let g = (uniform + n_bad * (bad_counts[index] + smoothing) / bad_total) / (n_bad + 1.0);
        let score = if g > 0.0 { l / g } else { f64::INFINITY };
        if score > best_score {
            best_score = score;
            best_index = index;
        }
    }
    choices[best_index].clone()
}

// ---------------------------------------------------------------------------------------------
// Pruners
// ---------------------------------------------------------------------------------------------

/// What a pruner is asked about one intermediate report.
#[derive(Debug)]
pub struct PruneRequest<'a> {
    /// Configuration being executed.
    pub config_index: usize,
    /// Seed being executed.
    pub seed: u64,
    /// Step index of this report.
    pub step: usize,
    /// The primary objective's value at this step.
    pub value: f64,
    /// Intermediate series of every *other* configuration, for baseline statistics.
    pub history: &'a [TrialHistory],
}

/// The outcome of a pruner decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PruneDecision {
    /// True when the trial should stop now.
    pub prune: bool,
    /// Why, recorded on the trial row. Always set when `prune` is true.
    pub reason: Option<String>,
}

impl PruneDecision {
    /// Keep running.
    pub fn keep() -> Self {
        Self {
            prune: false,
            reason: None,
        }
    }

    /// Stop, for the given reason.
    pub fn prune(reason: impl Into<String>) -> Self {
        Self {
            prune: true,
            reason: Some(reason.into()),
        }
    }
}

/// Intermediate series of one trial, as used for baseline statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialHistory {
    /// Configuration the trial belongs to.
    pub config_index: usize,
    /// Seed the trial ran under.
    pub seed: u64,
    /// Terminal state, if known.
    pub state: TrialState,
    /// Intermediate reports, in step order.
    pub intermediates: Vec<Intermediate>,
}

/// Decides whether to stop a trial early from intermediate metrics.
pub trait Pruner {
    /// Stable name recorded in the study metadata.
    fn name(&self) -> String;

    /// Decide whether to stop.
    fn should_prune(&mut self, request: &PruneRequest<'_>) -> PruneDecision;
}

/// Never prunes. Makes "no pruning" explicit rather than implied.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NopPruner;

impl Pruner for NopPruner {
    fn name(&self) -> String {
        "none".to_owned()
    }

    fn should_prune(&mut self, _request: &PruneRequest<'_>) -> PruneDecision {
        PruneDecision::keep()
    }
}

/// Median stopping rule: stop a trial whose value at a step is worse than the median of the
/// values every other configuration reported at that same step.
///
/// This is the median rule of the SHA/ASHA family and the rule Optuna's `MedianPruner` applies.
/// It is defined only on the primary objective and needs `n_startup_trials` other configurations
/// to have reached a step before it will act there, plus `n_warmup_steps` steps of grace inside
/// each trial.
///
/// The baseline includes trials that were themselves pruned: at step `s`, a pruned trial's
/// value is a real measurement at `s`, and excluding it would make the median drift toward the
/// surviving (good) trials and progressively weaken the rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MedianPruner {
    /// Objective direction; the median rule compares in that direction.
    pub direction: Direction,
    /// Distinct configurations that must have reached a step before it is used.
    pub n_startup_trials: usize,
    /// Steps of grace inside every trial.
    pub n_warmup_steps: usize,
    /// Only evaluate every `interval` steps (and step 0 is always skipped).
    pub interval: usize,
}

impl MedianPruner {
    /// A pruner with one warmup step and a two-configuration startup.
    pub fn new(direction: Direction) -> Self {
        Self {
            direction,
            n_startup_trials: 2,
            n_warmup_steps: 1,
            interval: 1,
        }
    }

    /// Require `n` configurations before acting.
    #[must_use]
    pub fn with_startup(mut self, n: usize) -> Self {
        self.n_startup_trials = n;
        self
    }

    /// Grant `n` warmup steps inside each trial.
    #[must_use]
    pub fn with_warmup(mut self, n: usize) -> Self {
        self.n_warmup_steps = n;
        self
    }

    /// Only act every `n` steps.
    #[must_use]
    pub fn with_interval(mut self, n: usize) -> Self {
        self.interval = n.max(1);
        self
    }

    /// The median of the values other configurations reported at `step`, or `None` when too few
    /// configurations have reached it.
    ///
    /// Values from the configuration currently running are excluded, so a trial never supplies
    /// its own baseline — which matters for multi-seed studies, where the earlier seeds of the
    /// same configuration would otherwise pull the median toward that configuration's behaviour.
    pub fn baseline(&self, request: &PruneRequest<'_>) -> Option<f64> {
        let mut values: Vec<f64> = Vec::new();
        let mut configs: BTreeSet<usize> = BTreeSet::new();
        for trial in request.history {
            if trial.config_index == request.config_index {
                continue;
            }
            if let Some(report) = trial.intermediates.iter().find(|i| i.step == request.step) {
                values.push(report.value);
                configs.insert(trial.config_index);
            }
        }
        if configs.len() < self.n_startup_trials || values.is_empty() {
            return None;
        }
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        Some(if values.len().is_multiple_of(2) {
            0.5 * (values[middle - 1] + values[middle])
        } else {
            values[middle]
        })
    }
}

impl Pruner for MedianPruner {
    fn name(&self) -> String {
        format!(
            "median(direction={},n_startup_trials={},n_warmup_steps={},interval={})",
            self.direction.as_str(),
            self.n_startup_trials,
            self.n_warmup_steps,
            self.interval
        )
    }

    fn should_prune(&mut self, request: &PruneRequest<'_>) -> PruneDecision {
        if request.step < self.n_warmup_steps || !request.step.is_multiple_of(self.interval) {
            return PruneDecision::keep();
        }
        let Some(median) = self.baseline(request) else {
            return PruneDecision::keep();
        };
        let worse = matches!(self.direction, Direction::Minimize) && request.value > median
            || matches!(self.direction, Direction::Maximize) && request.value < median;
        if worse {
            PruneDecision::prune(format!(
                "step {} value {} worse than median {}",
                request.step, request.value, median
            ))
        } else {
            PruneDecision::keep()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Storage
// ---------------------------------------------------------------------------------------------

/// Study-level metadata, written once at creation and checked on every resume.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyMeta {
    /// Schema version of this record.
    pub schema_version: u32,
    /// Study name; also the storage key.
    pub study: String,
    /// Who created the study.
    pub created_by: String,
    /// Seed the samplers were derived from.
    pub seed: u64,
    /// Digest of `space`, checked on resume.
    pub space_fingerprint: String,
    /// The frozen search space.
    pub space: SearchSpace,
    /// Declared objectives, primary first.
    pub objectives: Vec<ObjectiveSpec>,
    /// Required bounds. Empty in historical unconstrained studies.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<MetricConstraint>,
    /// Seed list every configuration is executed under.
    pub seeds: Vec<u64>,
    /// Sampler description at creation time.
    pub sampler: String,
    /// Pruner description at creation time.
    pub pruner: String,
    /// Configuration budget.
    pub max_configurations: usize,
}

/// One persisted trial row. Append-only: the last row for a `(config_index, seed_index)` wins.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialRecord {
    /// Schema version of this record.
    pub schema_version: u32,
    /// Trial id, `config_index * seeds.len() + seed_index`.
    pub trial_id: u64,
    /// Configuration index.
    pub config_index: usize,
    /// Position in the study's seed list.
    pub seed_index: usize,
    /// The seed the objective ran under.
    pub seed: u64,
    /// The sampled parameters.
    pub params: ParamMap,
    /// Lifecycle state at the time this row was written.
    pub state: TrialState,
    /// Final metrics; empty unless `Completed`.
    pub metrics: MetricSet,
    /// Intermediate reports collected before the trial ended.
    pub intermediates: Vec<Intermediate>,
    /// The objective's error chain, when `Failed`.
    pub error: Option<String>,
    /// Why the pruner stopped the trial, when `Pruned`.
    pub prune_reason: Option<String>,
    /// 1-based attempt number. Recovery always appends a higher attempt.
    pub attempt: u32,
    /// Wall time of the objective call.
    pub duration_seconds: f64,
    /// Audit timestamp. Never used for ordering or selection.
    pub recorded_unix_ms: u64,
}

impl fmt::Debug for TrialRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrialRecord")
            .field("trial_id", &self.trial_id)
            .field("config_index", &self.config_index)
            .field("seed", &self.seed)
            .field("state", &self.state)
            .field("attempt", &self.attempt)
            .field("metrics", &self.metrics)
            .finish_non_exhaustive()
    }
}

impl TrialRecord {
    fn new(trial: &Trial, state: TrialState) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            trial_id: trial.id,
            config_index: trial.config_index,
            seed_index: trial.seed_index,
            seed: trial.seed,
            params: trial.params.clone(),
            state,
            metrics: MetricSet::new(),
            intermediates: Vec::new(),
            error: None,
            prune_reason: None,
            attempt: 1,
            duration_seconds: 0.0,
            recorded_unix_ms: unix_millis(),
        }
    }
}

fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default()
}

/// Everything a storage backend returns for a study: its metadata and its whole journal.
#[derive(Debug, Clone, Default)]
pub struct StudyState {
    /// Metadata, or `None` for a study that has never been written.
    pub meta: Option<StudyMeta>,
    /// Every trial row ever appended, in append order.
    pub records: Vec<TrialRecord>,
    /// Trailing journal lines dropped because the writer died mid-append.
    pub torn_lines: usize,
}

impl StudyState {
    /// Fold the journal into one row per `(config_index, seed_index)`, last row winning.
    pub fn fold(&self) -> BTreeMap<(usize, usize), TrialRecord> {
        let mut table: BTreeMap<(usize, usize), TrialRecord> = BTreeMap::new();
        for record in &self.records {
            table.insert((record.config_index, record.seed_index), record.clone());
        }
        table
    }
}

/// Records trial rows durably.
///
/// The contract is deliberately weak so any backend can satisfy it: append a complete row,
/// never mutate a row in place. A backend that loses the tail of the journal on a crash must
/// lose only un-appended rows — a partially written row must not be observable.
pub trait Storage {
    /// Human-readable description, recorded in the report.
    fn describe(&self) -> String;

    /// Load the study. A missing study is an empty [`StudyState`], not an error.
    fn load(&self, study: &str) -> Result<StudyState>;

    /// Persist study metadata. Called once at creation.
    fn save_meta(&mut self, study: &str, meta: &StudyMeta) -> Result<()>;

    /// Durably append one trial row.
    fn append(&mut self, study: &str, record: &TrialRecord) -> Result<()>;

    /// Durably flush any buffered rows.
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

/// In-memory storage. The default for tests and for a single-shot study.
#[derive(Debug, Default)]
pub struct MemoryStorage {
    studies: BTreeMap<String, StudyState>,
}

impl MemoryStorage {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Every row in the store, for assertions in tests.
    pub fn records(&self, study: &str) -> &[TrialRecord] {
        self.studies
            .get(study)
            .map(|s| s.records.as_slice())
            .unwrap_or_default()
    }
}

impl Storage for MemoryStorage {
    fn describe(&self) -> String {
        "memory".to_owned()
    }

    fn load(&self, study: &str) -> Result<StudyState> {
        Ok(self.studies.get(study).cloned().unwrap_or_default())
    }

    fn save_meta(&mut self, study: &str, meta: &StudyMeta) -> Result<()> {
        self.studies.entry(study.to_owned()).or_default().meta = Some(meta.clone());
        Ok(())
    }

    fn append(&mut self, study: &str, record: &TrialRecord) -> Result<()> {
        self.studies
            .entry(study.to_owned())
            .or_default()
            .records
            .push(record.clone());
        Ok(())
    }
}

/// Durable JSON-file storage: `<root>/<study>/study.json` plus `<root>/<study>/trials.jsonl`.
///
/// `study.json` is written atomically (temp file, `fsync`, rename, directory `fsync`).
/// `trials.jsonl` is append-only and `fsync`ed after every row, so a killed process loses at
/// most the row it was writing. A half-written trailing line is detected and ignored on load —
/// it can only ever be the last line, because every earlier line was `fsync`ed before the next
/// append started.
///
/// One writer per study directory is assumed. Two concurrent writers would interleave lines;
/// the engine does not defend against that and the report says so.
#[derive(Debug, Clone)]
pub struct JsonFileStorage {
    root: PathBuf,
}

impl JsonFileStorage {
    /// Store studies under `root`, creating it on first write.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The directory holding one study.
    pub fn study_dir(&self, study: &str) -> PathBuf {
        self.root.join(study)
    }

    /// The append-only journal path.
    pub fn journal_path(&self, study: &str) -> PathBuf {
        self.study_dir(study).join("trials.jsonl")
    }

    /// The metadata path.
    pub fn meta_path(&self, study: &str) -> PathBuf {
        self.study_dir(study).join("study.json")
    }
}

impl Storage for JsonFileStorage {
    fn describe(&self) -> String {
        format!("json-file:{}", self.root.display())
    }

    fn load(&self, study: &str) -> Result<StudyState> {
        let meta_path = self.meta_path(study);
        let meta = if meta_path.exists() {
            Some(
                serde_json::from_slice(&fs::read(&meta_path)?)
                    .with_context(|| format!("parse study metadata {}", meta_path.display()))?,
            )
        } else {
            None
        };
        let journal = self.journal_path(study);
        let mut records = Vec::new();
        let mut torn_lines = 0usize;
        if journal.exists() {
            let reader = BufReader::new(File::open(&journal)?);
            for (line_number, line) in reader.lines().enumerate() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<journal::Row>(&line)
                    .map_err(anyhow::Error::from)
                    .and_then(journal::Row::into_record)
                {
                    Ok(record) => records.push(record),
                    // Only the final line can be torn, because every earlier line was fsync'ed
                    // before the next append. A torn tail is dropped; anything else is fatal.
                    Err(error) => {
                        let is_last = line_number + 1 == count_lines(&journal)?;
                        if is_last {
                            // Torn tail from a killed process: the row was never acknowledged,
                            // so dropping it loses nothing and is recorded in the report.
                            torn_lines += 1;
                        } else {
                            bail!(
                                "corrupt journal {} line {line_number}: {error}",
                                journal.display()
                            );
                        }
                    }
                }
            }
        }
        if torn_lines > 0 {
            ensure!(
                torn_lines <= 1,
                "journal {} has {torn_lines} corrupt trailing lines; only one torn tail is recoverable",
                journal.display()
            );
        }
        Ok(StudyState {
            meta,
            records,
            torn_lines,
        })
    }

    fn save_meta(&mut self, study: &str, meta: &StudyMeta) -> Result<()> {
        let dir = self.study_dir(study);
        fs::create_dir_all(&dir)?;
        atomic_json(&self.meta_path(study), meta)
    }

    fn append(&mut self, study: &str, record: &TrialRecord) -> Result<()> {
        let dir = self.study_dir(study);
        fs::create_dir_all(&dir)?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.journal_path(study))?;
        let mut line = serde_json::to_vec(&journal::Row::from_record(record))?;
        line.push(b'\n');
        file.write_all(&line)?;
        file.sync_data()?;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

fn count_lines(path: &Path) -> Result<usize> {
    Ok(BufReader::new(File::open(path)?).lines().count())
}

/// Atomic JSON write: temp file, fsync, rename, then a directory sync where the platform
/// supports one.
///
/// A local copy of `crate::data::atomic_json` on purpose: importing it would drag the crate's
/// module graph — and therefore SQLite — into the engine-only build, which is exactly the
/// coupling contract §6 forbids.
///
/// The file's own contents are flushed on `file.sync_all()` on **every** platform. Only the
/// directory sync is platform-specific; [`sync_directory`] documents precisely what is and is
/// not guaranteed on Windows.
fn atomic_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let temporary = path.with_extension(format!("{}.pending", std::process::id()));
    let bytes = serde_json::to_vec_pretty(value)?;
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }
    fs::rename(&temporary, path)?;
    // A bare relative name has `Some("")` as its parent; there is no directory entry to flush
    // and opening `""` fails on every platform.
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        sync_directory(parent)?;
    }
    Ok(())
}

/// Flush the directory entry created by the `rename` in [`atomic_json`].
///
/// # Unix
///
/// Opening the directory as a `File` and calling `sync_all()` reaches `fsync(2)` on the
/// directory descriptor. Without it a crash after the rename can lose the new *name* even though
/// the file's *contents* were synced, which is why it is kept.
///
/// # Windows (and any other non-Unix target)
///
/// **The directory entry is not fsynced here — a documented gap, not an oversight.** The Rust
/// standard library opens files through `CreateFileW` with `GENERIC_READ` and no
/// `FILE_FLAG_BACKUP_SEMANTICS` (`std::sys::fs::windows::get_access_mode` and
/// `get_flags_and_attributes`); `CreateFileW` refuses to open a directory without that flag, so
/// the previous code failed with `ERROR_ACCESS_DENIED` and every artifact write died **after**
/// its rename had already succeeded. Passing the flag requires
/// `OpenOptionsExt::custom_flags` plus a raw handle, and `unsafe_code = "forbid"` is set
/// workspace-wide, so this crate cannot do it in safe Rust.
///
/// Consequently, on Windows: the rename is still atomic (`MoveFileExW` with
/// `MOVEFILE_REPLACE_EXISTING`), and the file's contents are still durable
/// (`FlushFileBuffers`), but the new name is **not** guaranteed to survive a power loss
/// immediately after the write. Returning `Ok(())` is honest — the write did happen — whereas
/// erroring would break every artifact write and a silent skip with no documentation would hide
/// the gap.
#[cfg(unix)]
fn sync_directory(path: &Path) -> Result<()> {
    File::open(path)?.sync_all()?;
    Ok(())
}

/// See the Unix variant of this function for the full statement of the durability gap: on
/// non-Unix targets the rename is atomic and the contents are synced, but the directory entry is
/// not fsynced.
#[cfg(not(unix))]
fn sync_directory(_path: &Path) -> Result<()> {
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Objective and trial handle
// ---------------------------------------------------------------------------------------------

/// The caller-supplied work. The engine never knows what is being trained.
pub trait Objective {
    /// Evaluate one trial. Report intermediates through [`TrialRun::report`] to enable pruning.
    fn evaluate(&self, trial: &mut TrialRun<'_>) -> Result<MetricSet>;
}

impl<F> Objective for F
where
    F: for<'a, 'b> Fn(&'a mut TrialRun<'b>) -> Result<MetricSet>,
{
    fn evaluate(&self, trial: &mut TrialRun<'_>) -> Result<MetricSet> {
        self(trial)
    }
}

/// The handle an [`Objective`] receives: seeded parameters in, metrics and intermediate
/// reports out.
pub struct TrialRun<'a> {
    trial: Trial,
    attempt: u32,
    pruner: &'a mut dyn Pruner,
    history: &'a [TrialHistory],
    intermediates: Vec<Intermediate>,
    pruned: Option<String>,
}

impl<'a> TrialRun<'a> {
    /// One-based execution attempt. Retried work keeps its trial identity.
    pub fn attempt(&self) -> u32 {
        self.attempt
    }

    /// The trial's id.
    pub fn id(&self) -> u64 {
        self.trial.id
    }

    /// The configuration index.
    pub fn config_index(&self) -> usize {
        self.trial.config_index
    }

    /// The seed this trial must use for any of its own randomness.
    pub fn seed(&self) -> u64 {
        self.trial.seed
    }

    /// The position of the seed in the study's seed list.
    pub fn seed_index(&self) -> usize {
        self.trial.seed_index
    }

    /// The whole sampled parameter map.
    pub fn params(&self) -> &ParamMap {
        &self.trial.params
    }

    /// True once the pruner has stopped this trial.
    pub fn is_pruned(&self) -> bool {
        self.pruned.is_some()
    }

    /// Why the trial was pruned.
    pub fn prune_reason(&self) -> Option<&str> {
        self.pruned.as_deref()
    }

    /// A required parameter.
    pub fn param(&self, name: &str) -> Result<&ParamValue> {
        self.trial
            .params
            .get(name)
            .with_context(|| format!("trial requested unsampled parameter {name}"))
    }

    /// A required float parameter.
    pub fn param_f64(&self, name: &str) -> Result<f64> {
        self.param(name)?
            .as_f64()
            .with_context(|| format!("parameter {name} is not numeric"))
    }

    /// A required integer parameter.
    pub fn param_i64(&self, name: &str) -> Result<i64> {
        self.param(name)?
            .as_i64()
            .with_context(|| format!("parameter {name} is not an integer"))
    }

    /// A required `usize` parameter.
    pub fn param_usize(&self, name: &str) -> Result<usize> {
        let value = self.param_i64(name)?;
        ensure!(value >= 0, "parameter {name} is negative");
        Ok(value as usize)
    }

    /// A required text parameter.
    pub fn param_text(&self, name: &str) -> Result<&str> {
        self.param(name)?
            .as_text()
            .with_context(|| format!("parameter {name} is not text"))
    }

    /// A required boolean parameter.
    pub fn param_bool(&self, name: &str) -> Result<bool> {
        self.param(name)?
            .as_bool()
            .with_context(|| format!("parameter {name} is not boolean"))
    }

    /// An optional parameter, absent when its condition did not fire.
    pub fn param_opt(&self, name: &str) -> Option<&ParamValue> {
        self.trial.params.get(name)
    }

    /// Report an intermediate value of the *primary* objective for pruning.
    ///
    /// Returns `false` once the pruner has stopped the trial; the objective should return
    /// promptly at that point. Further calls after a prune are ignored and return `false`.
    pub fn report(&mut self, step: usize, value: f64) -> bool {
        self.report_at(step, value, true)
    }

    /// Report an intermediate value of a named metric.
    ///
    /// Only the primary objective's name is retained and drives the pruner.
    /// Secondary reports do not enter this primary-only intermediate history.
    /// Retain per-task learning histories in the objective's own artifacts.
    pub fn report_named(&mut self, step: usize, metric: &str, value: f64, primary: &str) -> bool {
        self.report_at(step, value, metric == primary)
    }

    fn report_at(&mut self, step: usize, value: f64, is_primary: bool) -> bool {
        if self.pruned.is_some() {
            return false;
        }
        if !value.is_finite() {
            return true;
        }
        if is_primary {
            self.intermediates.push(Intermediate { step, value });
            let request = PruneRequest {
                config_index: self.trial.config_index,
                seed: self.trial.seed,
                step,
                value,
                history: self.history,
            };
            let decision = self.pruner.should_prune(&request);
            if decision.prune {
                self.pruned = Some(decision.reason.unwrap_or_else(|| "pruned".to_owned()));
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------------------------
// Study
// ---------------------------------------------------------------------------------------------

/// Which sampler a study uses.
///
/// Deliberately not `serde`-able: a sampler owns an RNG, and a study never persists sampler
/// state. [`StudyMeta::sampler`] records the [`Sampler::name`] description instead.
#[derive(Debug, Clone, PartialEq)]
pub enum SamplerChoice {
    /// Uniform random sampling, with replacement.
    Random(RandomSampler),
    /// Univariate TPE.
    Tpe(TpeSampler),
    /// Exhaustive enumeration of a finite space, without replacement.
    Grid(GridSampler),
}

impl SamplerChoice {
    fn build(&self, seed: u64) -> Box<dyn Sampler> {
        match self {
            Self::Random(sampler) => {
                let mut sampler = sampler.clone();
                sampler.rng = ChaCha8Rng::seed_from_u64(seed);
                Box::new(sampler)
            }
            Self::Tpe(sampler) => {
                let mut sampler = sampler.clone();
                sampler.rng = ChaCha8Rng::seed_from_u64(seed ^ 0x0054_5045);
                Box::new(sampler)
            }
            Self::Grid(sampler) => Box::new(sampler.clone()),
        }
    }
}

/// Which pruner a study uses. Not `serde`-able for the same reason as [`SamplerChoice`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrunerChoice {
    /// No pruning.
    None(NopPruner),
    /// Median stopping rule.
    Median(MedianPruner),
}

impl PrunerChoice {
    fn build(&self) -> Box<dyn Pruner> {
        match self {
            Self::None(pruner) => Box::new(*pruner),
            Self::Median(pruner) => Box::new(pruner.clone()),
        }
    }
}

/// Everything a study needs to run.
#[derive(Debug, Clone)]
pub struct StudySpec {
    /// Study name; the storage key. Must be filesystem-safe for [`JsonFileStorage`].
    pub name: String,
    /// The frozen search space.
    pub space: SearchSpace,
    /// Declared objectives, primary first. At least one is required.
    pub objectives: Vec<ObjectiveSpec>,
    /// Hard bounds checked for every seed before recommending a configuration.
    pub constraints: Vec<MetricConstraint>,
    /// Seeds every configuration is executed under. At least one is required.
    pub seeds: Vec<u64>,
    /// Sampler.
    pub sampler: SamplerChoice,
    /// Pruner.
    pub pruner: PrunerChoice,
    /// How many configurations to sample in total.
    pub max_configurations: usize,
    /// Study seed. Drives the sampler; the same seed and space reproduce the same sequence.
    pub seed: u64,
    /// Optional wall-clock budget for this process. The study stops cleanly between trials.
    pub max_wall_seconds: Option<f64>,
}

impl StudySpec {
    /// A single-seed, random-sampling, unpruned study.
    pub fn new(name: &str, space: SearchSpace, objectives: Vec<ObjectiveSpec>) -> Self {
        let direction = objectives
            .first()
            .map_or(Direction::Minimize, |o| o.direction);
        Self {
            name: name.to_owned(),
            space,
            objectives,
            constraints: Vec::new(),
            seeds: vec![42],
            sampler: SamplerChoice::Random(RandomSampler::new(0)),
            pruner: PrunerChoice::Median(MedianPruner::new(direction)),
            max_configurations: 16,
            seed: 0,
            max_wall_seconds: None,
        }
    }

    /// The primary objective: the first one declared.
    pub fn primary(&self) -> Result<&ObjectiveSpec> {
        self.objectives
            .first()
            .context("study declares no objective; the first is the primary")
    }

    fn validate(&self) -> Result<()> {
        ensure!(!self.name.trim().is_empty(), "study name is empty");
        ensure!(
            self.name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
            "study name must be ASCII alphanumeric, '-' or '_'"
        );
        ensure!(!self.objectives.is_empty(), "study declares no objective");
        self.space.clone().validate()?;
        let unique: BTreeSet<&str> = self.objectives.iter().map(|o| o.name.as_str()).collect();
        ensure!(
            unique.len() == self.objectives.len(),
            "duplicate objective name"
        );
        ensure!(
            self.objectives.iter().all(|o| !o.name.trim().is_empty()),
            "empty objective name"
        );
        let mut constraint_names = BTreeSet::new();
        for constraint in &self.constraints {
            ensure!(
                !constraint.name.trim().is_empty(),
                "empty constraint metric name"
            );
            ensure!(
                constraint.bound.is_finite(),
                "nonfinite constraint bound for {}",
                constraint.name
            );
            ensure!(
                constraint_names.insert((&constraint.name, format!("{:?}", constraint.direction))),
                "duplicate constraint bound for {}",
                constraint.name
            );
        }
        ensure!(!self.seeds.is_empty(), "study declares no seed");
        ensure!(
            self.seeds.iter().collect::<BTreeSet<_>>().len() == self.seeds.len(),
            "duplicate trial seed"
        );
        ensure!(
            self.max_configurations > 0,
            "max_configurations must be positive"
        );
        ensure!(
            self.max_configurations
                .checked_mul(self.seeds.len())
                .is_some(),
            "trial identity range overflow"
        );
        ensure!(
            self.max_wall_seconds
                .is_none_or(|n| n.is_finite() && n > 0.),
            "wall budget must be finite and positive"
        );
        Ok(())
    }
}

/// A read-only summary of one trial, as emitted in the report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialView {
    /// Trial id.
    pub trial_id: u64,
    /// Configuration index.
    pub config_index: usize,
    /// Seed index.
    pub seed_index: usize,
    /// The seed used.
    pub seed: u64,
    /// Terminal state.
    pub state: TrialState,
    /// Sampled parameters.
    pub params: ParamMap,
    /// Final metrics.
    pub metrics: MetricSet,
    /// Intermediate reports.
    pub intermediates: Vec<Intermediate>,
    /// Error chain when failed.
    pub error: Option<String>,
    /// Prune reason when pruned.
    pub prune_reason: Option<String>,
    /// Attempt number.
    pub attempts: u32,
    /// Objective wall time.
    pub duration_seconds: f64,
}

impl From<&TrialRecord> for TrialView {
    fn from(record: &TrialRecord) -> Self {
        Self {
            trial_id: record.trial_id,
            config_index: record.config_index,
            seed_index: record.seed_index,
            seed: record.seed,
            state: record.state,
            params: record.params.clone(),
            metrics: record.metrics.clone(),
            intermediates: record.intermediates.clone(),
            error: record.error.clone(),
            prune_reason: record.prune_reason.clone(),
            attempts: record.attempt,
            duration_seconds: record.duration_seconds,
        }
    }
}

/// One point on the Pareto frontier, at configuration level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoPoint {
    /// Configuration index.
    pub config_index: usize,
    /// Mean metrics over the seeds that completed.
    pub metrics: MetricSet,
    /// The configuration's parameters.
    pub params: ParamMap,
}

/// The chosen best configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BestConfig {
    /// Configuration index.
    pub config_index: usize,
    /// Mean primary-objective value over seeds.
    #[serde(with = "exact_f64")]
    pub value: f64,
    /// Mean metrics over seeds.
    pub metrics: MetricSet,
    /// The parameters.
    pub params: ParamMap,
    /// The seeds that contributed.
    pub seeds: Vec<u64>,
}

/// The winning single trial, for callers that need one artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BestTrial {
    /// Trial id.
    pub trial_id: u64,
    /// Configuration index.
    pub config_index: usize,
    /// The seed.
    pub seed: u64,
    /// The primary-objective value.
    #[serde(with = "exact_f64")]
    pub value: f64,
    /// All metrics.
    pub metrics: MetricSet,
    /// The parameters.
    pub params: ParamMap,
}

/// Journal statistics, so a report can prove what recovery did.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct JournalStats {
    /// Rows physically present in the journal at load time.
    pub rows_loaded: usize,
    /// Terminal rows in the folded trial table.
    pub trials_terminal: usize,
    /// `Running` rows found at load and rewritten to `Interrupted`.
    pub interrupted_recovered: usize,
    /// Configurations re-proposed during replay to re-align the sampler RNG.
    pub configurations_replayed: usize,
    /// Attempts beyond the first, i.e. trials re-executed after an interruption.
    pub retried_trials: usize,
    /// Trailing journal lines dropped because a writer died mid-append.
    pub torn_lines: usize,
    /// `Interrupted` trials still awaiting a retry when this report was built.
    pub interrupted_open: usize,
}

/// The study's machine-readable result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyReport {
    /// Schema version.
    pub schema_version: u32,
    /// Study name.
    pub study: String,
    /// Storage backend description.
    pub storage: String,
    /// Sampler description.
    pub sampler: String,
    /// Pruner description.
    pub pruner: String,
    /// Study seed.
    pub seed: u64,
    /// Space fingerprint.
    pub space_fingerprint: String,
    /// The objectives, primary first.
    pub objectives: Vec<ObjectiveSpec>,
    /// Frozen hard bounds, separate from ranking preferences.
    #[serde(default)]
    pub constraints: Vec<MetricConstraint>,
    /// The seeds.
    pub seeds: Vec<u64>,
    /// Declared configuration budget.
    pub max_configurations: usize,
    /// Configurations actually sampled.
    pub configurations: usize,
    /// Every trial, sorted by `(config_index, seed_index)`.
    pub trials: Vec<TrialView>,
    /// Best complete feasible configuration by the primary objective.
    pub best: Option<BestConfig>,
    /// Best single trial from a complete feasible configuration.
    pub best_trial: Option<BestTrial>,
    /// Best configuration per objective name.
    pub best_per_objective: BTreeMap<String, BestConfig>,
    /// Non-dominated configurations.
    pub pareto: Vec<ParetoPoint>,
    /// Descriptive primary best before constraints or seed completeness checks.
    /// This is not a recommended candidate and may average only available seeds.
    #[serde(default)]
    pub unconstrained_best: Option<BestConfig>,
    /// Explicit feasibility and failed requirements for every trial.
    #[serde(default)]
    pub trial_feasibility: Vec<TrialFeasibility>,
    /// Explicit feasibility across every declared seed for each configuration.
    #[serde(default)]
    pub config_feasibility: Vec<ConfigFeasibility>,
    /// Journal statistics.
    pub journal: JournalStats,
    /// Wall time of this process's study loop.
    pub wall_seconds: f64,
}

impl StudyReport {
    /// Trials in a given state.
    pub fn trials_in(&self, state: TrialState) -> Vec<&TrialView> {
        self.trials.iter().filter(|t| t.state == state).collect()
    }

    /// The primary objective's name.
    pub fn primary_name(&self) -> Option<&str> {
        self.objectives.first().map(|o| o.name.as_str())
    }
}

/// A resumable study: a search space, a sampler, a pruner, a storage backend and a budget.
///
/// The study owns no trained artifact and no error type of its own: an objective failure
/// becomes a `FAILED` trial row, and only storage or engine errors abort the run.
pub struct Study {
    spec: StudySpec,
    storage: Box<dyn Storage>,
    sampler: Box<dyn Sampler>,
    pruner: Box<dyn Pruner>,
    /// Folded trial table keyed by `(config_index, seed_index)`; last row wins.
    table: BTreeMap<(usize, usize), TrialRecord>,
    /// Observations in configuration order, replayed into the sampler.
    observations: Vec<Observation>,
    next_config: usize,
    journal: JournalStats,
    started: Instant,
}

impl Study {
    /// Create a study. Loads any existing state but does not run anything.
    pub fn new(spec: StudySpec, storage: Box<dyn Storage>) -> Result<Self> {
        spec.validate()?;
        let meta = StudyMeta {
            schema_version: SCHEMA_VERSION,
            study: spec.name.clone(),
            created_by: format!("paramend-hpo {}", env!("CARGO_PKG_VERSION")),
            seed: spec.seed,
            space_fingerprint: spec.space.fingerprint()?,
            space: spec.space.clone(),
            objectives: spec.objectives.clone(),
            constraints: spec.constraints.clone(),
            seeds: spec.seeds.clone(),
            sampler: spec.sampler.name(),
            pruner: spec.pruner.name(),
            max_configurations: spec.max_configurations,
        };
        let state = storage.load(&spec.name)?;
        if let Some(existing) = &state.meta {
            ensure!(
                existing.space_fingerprint == meta.space_fingerprint,
                "study {} was created with a different search space; refusing to resume",
                spec.name
            );
            ensure!(
                existing.objectives == meta.objectives,
                "study {} was created with different objectives; refusing to resume",
                spec.name
            );
            ensure!(
                existing.seeds == meta.seeds,
                "study {} was created with different seeds; refusing to resume",
                spec.name
            );
            ensure!(
                existing.schema_version == SCHEMA_VERSION && existing.study == meta.study,
                "study identity or schema differs; refusing to resume"
            );
            ensure!(
                existing.seed == meta.seed,
                "study seed differs; refusing to resume"
            );
            ensure!(
                existing.sampler == meta.sampler,
                "study sampler differs; refusing to resume"
            );
            ensure!(
                existing.pruner == meta.pruner,
                "study pruner differs; refusing to resume"
            );
            ensure!(
                existing.constraints == meta.constraints,
                "study constraints differ; refusing to resume"
            );
            ensure!(
                spec.max_configurations >= existing.max_configurations,
                "study budget cannot shrink on resume"
            );
        }
        let mut storage = storage;
        if state.meta.is_none() {
            storage.save_meta(&spec.name, &meta)?;
        }
        let journal = JournalStats {
            rows_loaded: state.records.len(),
            torn_lines: state.torn_lines,
            ..JournalStats::default()
        };
        let table = state.fold();
        for ((config_index, seed_index), row) in &table {
            ensure!(
                *config_index < spec.max_configurations && *seed_index < spec.seeds.len(),
                "journal trial index exceeds study bounds"
            );
            ensure!(
                row.schema_version == SCHEMA_VERSION
                    && row.config_index == *config_index
                    && row.seed_index == *seed_index
                    && row.seed == spec.seeds[*seed_index]
                    && row.trial_id == (*config_index * spec.seeds.len() + *seed_index) as u64,
                "journal trial identity differs from study"
            );
            ensure!(
                row.metrics.iter().all(|(_, value)| value.is_finite()),
                "journal contains nonfinite metrics"
            );
            ensure!(
                row.params
                    == table
                        .range((*config_index, 0)..=(*config_index, usize::MAX))
                        .next()
                        .context("configuration row missing")?
                        .1
                        .params,
                "journal seed rows disagree on configuration parameters"
            );
        }
        let sampler = spec.sampler.build(spec.seed);
        let pruner = spec.pruner.build();
        Ok(Self {
            sampler,
            pruner,
            spec,
            storage,
            table,
            observations: Vec::new(),
            next_config: 0,
            journal,
            started: Instant::now(),
        })
    }

    /// The folded trial table.
    pub fn trials(&self) -> impl Iterator<Item = &TrialRecord> {
        self.table.values()
    }

    /// The storage backend, for assertions in tests.
    pub fn storage(&self) -> &dyn Storage {
        self.storage.as_ref()
    }

    /// Write one row through storage and fold it in. The single path by which the table grows.
    fn record(&mut self, record: TrialRecord) -> Result<()> {
        self.storage.append(&self.spec.name, &record)?;
        self.table
            .insert((record.config_index, record.seed_index), record);
        Ok(())
    }

    /// Rewrite every `Running` row as `Interrupted`, so a killed trial is recorded and re-runnable.
    ///
    /// A `Running` row means the process died between the "about to call the objective" append
    /// and the "objective returned" append. The evaluation is lost, so the trial is re-executed
    /// with a higher attempt number; nothing that was actually evaluated is ever repeated,
    /// because a `Completed`/`Failed`/`Pruned` row is terminal by definition.
    fn recover_interrupted(&mut self) -> Result<()> {
        let dangling: Vec<TrialRecord> = self
            .table
            .values()
            .filter(|r| r.state == TrialState::Running)
            .cloned()
            .collect();
        for mut record in dangling {
            record.state = TrialState::Interrupted;
            record.error = Some(format!(
                "attempt {} was interrupted: the process ended while the objective was running",
                record.attempt
            ));
            record.recorded_unix_ms = unix_millis();
            self.journal.interrupted_recovered += 1;
            self.record(record)?;
        }
        Ok(())
    }

    /// Mean primary-objective value across a configuration's terminal trials, plus whether any
    /// trial produced a metric at all.
    fn aggregate(&self, config_index: usize, primary: &ObjectiveSpec) -> (Option<f64>, MetricSet) {
        let mut sum = 0.0;
        let mut count = 0usize;
        let mut metrics = MetricSet::new();
        let mut metric_counts: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        for record in self
            .table
            .values()
            .filter(|r| r.config_index == config_index)
        {
            let usable = matches!(record.state, TrialState::Completed | TrialState::Pruned);
            if !usable {
                continue;
            }
            if let Some(value) = record.metrics.get(&primary.name) {
                sum += value;
                count += 1;
            }
            for (name, value) in record.metrics.iter() {
                let entry = metric_counts.entry(name.clone()).or_insert((0.0, 0));
                entry.0 += value;
                entry.1 += 1;
            }
        }
        for (name, (total, n)) in metric_counts {
            metrics.0.insert(name, total / n as f64);
        }
        if count == 0 {
            (None, metrics)
        } else {
            (Some(sum / count as f64), metrics)
        }
    }

    /// Build the observation for a configuration that has no usable metric.
    fn failed_observation(&self, config_index: usize) -> Option<Observation> {
        let params = self
            .table
            .values()
            .find(|r| r.config_index == config_index)
            .map(|r| r.params.clone())?;
        Some(Observation {
            params,
            value: match self.spec.primary().ok()?.direction {
                Direction::Minimize => f64::INFINITY,
                Direction::Maximize => f64::NEG_INFINITY,
            },
            failed: true,
        })
    }

    /// The intermediate series of every trial except those of `exclude_config`.
    fn history_for(&self, exclude_config: usize) -> Vec<TrialHistory> {
        self.table
            .values()
            .filter(|r| r.config_index != exclude_config)
            .filter(|r| !r.intermediates.is_empty())
            .map(|r| TrialHistory {
                config_index: r.config_index,
                seed: r.seed,
                state: r.state,
                intermediates: r.intermediates.clone(),
            })
            .collect()
    }

    /// True when every seed of a configuration reached a terminal state.
    fn config_complete(&self, config_index: usize) -> bool {
        let seeds = self.spec.seeds.len();
        (0..seeds).all(|seed_index| {
            self.table
                .get(&(config_index, seed_index))
                .is_some_and(|r| r.state.is_terminal())
        })
    }

    /// The recorded parameters of a configuration, from any of its rows.
    fn config_params(&self, config_index: usize) -> Option<ParamMap> {
        self.table
            .range((config_index, 0)..=(config_index, usize::MAX))
            .next()
            .map(|(_, r)| r.params.clone())
    }

    /// Record the observation for a complete configuration and advance the sampler.
    fn observe(&mut self, config_index: usize, primary: &ObjectiveSpec, failed: bool) {
        let observation = if failed {
            self.failed_observation(config_index)
        } else {
            self.aggregate(config_index, primary)
                .0
                .map(|value| Observation {
                    params: self.config_params(config_index).unwrap_or_default(),
                    value,
                    failed: false,
                })
        };
        if let Some(observation) = observation {
            self.observations.push(observation);
        }
    }

    /// Run one trial of `config_index` under `seed_index`.
    fn run_trial(
        &mut self,
        objective: &dyn Objective,
        config_index: usize,
        seed_index: usize,
        params: &ParamMap,
    ) -> Result<()> {
        let seed = self.spec.seeds[seed_index];
        let trial = Trial {
            id: (config_index * self.spec.seeds.len() + seed_index) as u64,
            config_index,
            seed_index,
            seed,
            params: params.clone(),
        };
        let previous_attempt = self
            .table
            .get(&(config_index, seed_index))
            .map_or(0, |r| r.attempt);
        let attempt = previous_attempt + 1;
        if attempt > 1 {
            self.journal.retried_trials += 1;
        }
        let mut running = TrialRecord::new(&trial, TrialState::Running);
        running.attempt = attempt;
        self.record(running)?;

        let history = self.history_for(config_index);
        let mut run = TrialRun {
            trial: trial.clone(),
            attempt,
            pruner: self.pruner.as_mut(),
            history: &history,
            intermediates: Vec::new(),
            pruned: None,
        };
        let tick = Instant::now();
        let outcome = objective.evaluate(&mut run);
        let duration = tick.elapsed().as_secs_f64();
        let intermediates = std::mem::take(&mut run.intermediates);
        let pruned = run.pruned.take();

        let mut record = TrialRecord::new(&trial, TrialState::Running);
        record.attempt = attempt;
        record.duration_seconds = duration;
        record.intermediates = intermediates;
        match outcome {
            Ok(metrics) => {
                if let Some((name, _)) = metrics.iter().find(|(_, value)| !value.is_finite()) {
                    record.state = TrialState::Failed;
                    record.error = Some(format!("objective returned nonfinite metric {name}"));
                } else {
                    record.metrics = metrics;
                    record.state = match pruned {
                        Some(reason) => {
                            record.prune_reason = Some(reason);
                            TrialState::Pruned
                        }
                        None => TrialState::Completed,
                    };
                }
            }
            Err(error) => {
                record.state = TrialState::Failed;
                record.error = Some(format!("{error:#}"));
            }
        }
        self.record(record)?;
        Ok(())
    }

    /// Run a study that owns its objective by reference, which is what a caller who needs to
    /// inspect the objective afterwards wants: `study.run_with(&objective)`.
    ///
    /// `run` cannot be generic over `&T` because `impl Fn` already covers `&F`, and the two
    /// blanket implementations would overlap.
    pub fn run_with(&mut self, objective: &dyn Objective) -> Result<StudyReport> {
        self.run_impl(objective)
    }

    /// Run the study to completion, resuming any existing journal.
    ///
    /// The loop is: replay every configuration already in the journal (re-proposing it so the
    /// sampler RNG lands where it did last time), finish any configuration with missing seeds,
    /// then sample new configurations until the budget or the wall-clock limit is reached.
    pub fn run(&mut self, objective: impl Objective) -> Result<StudyReport> {
        self.run_impl(&objective)
    }

    fn run_impl(&mut self, objective: &dyn Objective) -> Result<StudyReport> {
        let primary = self.spec.primary()?.clone();
        self.recover_interrupted()?;

        let existing: BTreeSet<usize> = self.table.keys().map(|(c, _)| *c).collect();
        ensure!(
            existing.iter().copied().eq(0..existing.len()),
            "journal is not a contiguous run of configurations from zero"
        );
        let replay_through = existing.len();

        // Replay: re-propose every existing configuration so the sampler's RNG position and
        // observation history match a single uninterrupted run exactly.
        for config_index in 0..replay_through {
            let params = self.config_params(config_index).with_context(|| {
                format!("configuration {config_index} is missing from the journal")
            })?;
            // The proposal is discarded: the recorded parameters are authoritative. The call is
            // made for its effect on the sampler's RNG and observation history only, which is
            // what re-aligns a resumed study with an uninterrupted one.
            let replayed = self
                .sampler
                .propose(&self.spec.space, &self.observations, &primary)?;
            ensure!(
                replayed == params,
                "journal configuration {config_index} differs from deterministic proposal replay"
            );
            self.journal.configurations_replayed += 1;
            self.next_config = config_index + 1;
            if self.config_complete(config_index) {
                let (value, _) = self.aggregate(config_index, &primary);
                self.observe(config_index, &primary, value.is_none());
            } else {
                // Partially executed: finish the missing seeds with the recorded parameters.
                self.execute_config(objective, config_index, &params)?;
                let (value, _) = self.aggregate(config_index, &primary);
                self.observe(config_index, &primary, value.is_none());
            }
            if self.out_of_time() {
                return self.report();
            }
        }

        while self.next_config < self.spec.max_configurations {
            if self.out_of_time() {
                break;
            }
            let config_index = self.next_config;
            let params = self
                .sampler
                .propose(&self.spec.space, &self.observations, &primary)?;
            self.next_config = config_index + 1;
            self.execute_config(objective, config_index, &params)?;
            let (value, _) = self.aggregate(config_index, &primary);
            self.observe(config_index, &primary, value.is_none());
        }
        self.storage.flush()?;
        self.report()
    }

    /// Run every not-yet-terminal seed of one configuration.
    fn execute_config(
        &mut self,
        objective: &dyn Objective,
        config_index: usize,
        params: &ParamMap,
    ) -> Result<()> {
        for seed_index in 0..self.spec.seeds.len() {
            if self.out_of_time() {
                return Ok(());
            }
            let terminal = self
                .table
                .get(&(config_index, seed_index))
                .is_some_and(|r| r.state.is_terminal());
            if terminal {
                continue;
            }
            self.run_trial(objective, config_index, seed_index, params)?;
        }
        Ok(())
    }

    fn out_of_time(&self) -> bool {
        self.spec
            .max_wall_seconds
            .is_some_and(|limit| self.started.elapsed().as_secs_f64() >= limit)
    }

    fn trial_feasibility(&self, record: &TrialRecord) -> TrialFeasibility {
        let mut reasons = Vec::new();
        if record.state != TrialState::Completed {
            reasons.push(format!("execution is {}", record.state.as_str()));
        }
        for objective in &self.spec.objectives {
            match record.metrics.get(&objective.name) {
                Some(value) if value.is_finite() => {}
                _ => reasons.push(format!("missing or nonfinite objective {}", objective.name)),
            }
        }
        for constraint in &self.spec.constraints {
            match record.metrics.get(&constraint.name) {
                Some(value) if constraint.satisfied_by(value) => {}
                Some(value) => reasons.push(format!(
                    "constraint {}: {value:?} fails {:?} {:?}",
                    constraint.name, constraint.direction, constraint.bound
                )),
                None => reasons.push(format!("missing constraint metric {}", constraint.name)),
            }
        }
        TrialFeasibility {
            trial_id: record.trial_id,
            feasible: reasons.is_empty(),
            reasons,
        }
    }

    /// Build the report from the current table.
    pub fn report(&mut self) -> Result<StudyReport> {
        let primary = self.spec.primary()?.clone();
        self.journal.trials_terminal = self
            .table
            .values()
            .filter(|r| r.state.is_terminal())
            .count();
        self.journal.interrupted_open = self
            .table
            .values()
            .filter(|r| r.state == TrialState::Interrupted)
            .count();
        let configurations = self
            .table
            .keys()
            .map(|(c, _)| *c)
            .collect::<BTreeSet<_>>()
            .len();

        let mut trials: Vec<TrialView> = self.table.values().map(TrialView::from).collect();
        trials.sort_by_key(|t| (t.config_index, t.seed_index));

        // Configuration-level means over the seeds that produced the primary metric.
        let mut config_values: BTreeMap<usize, (f64, MetricSet, ParamMap, Vec<u64>)> =
            BTreeMap::new();
        for config_index in self.table.keys().map(|(c, _)| *c).collect::<BTreeSet<_>>() {
            let (value, metrics) = self.aggregate(config_index, &primary);
            let Some(value) = value else { continue };
            let params = self.config_params(config_index).unwrap_or_default();
            let seeds: Vec<u64> = self
                .table
                .values()
                .filter(|r| r.config_index == config_index)
                .filter(|r| matches!(r.state, TrialState::Completed | TrialState::Pruned))
                .map(|r| r.seed)
                .collect();
            config_values.insert(config_index, (value, metrics, params, seeds));
        }

        let unconstrained_best = choose_best(&config_values, &primary);
        let trial_feasibility: Vec<TrialFeasibility> = self
            .table
            .values()
            .map(|row| self.trial_feasibility(row))
            .collect();
        let mut config_feasibility = Vec::new();
        let mut feasible_values = ConfigValues::new();
        for config_index in self.table.keys().map(|(c, _)| *c).collect::<BTreeSet<_>>() {
            let mut reasons = Vec::new();
            for (seed_index, seed) in self.spec.seeds.iter().enumerate() {
                match self.table.get(&(config_index, seed_index)) {
                    None => reasons.push(format!("seed {seed}: trial not executed")),
                    Some(row) => reasons.extend(
                        self.trial_feasibility(row)
                            .reasons
                            .into_iter()
                            .map(|reason| format!("seed {seed}: {reason}")),
                    ),
                }
            }
            let feasible = reasons.is_empty();
            if feasible {
                if let Some(value) = config_values.get(&config_index) {
                    if value.1.iter().all(|(_, n)| n.is_finite()) {
                        feasible_values.insert(config_index, value.clone());
                    } else {
                        reasons.push("nonfinite configuration mean".to_owned());
                    }
                } else {
                    reasons.push("configuration has no finite primary mean".to_owned());
                }
            }
            config_feasibility.push(ConfigFeasibility {
                config_index,
                feasible: reasons.is_empty(),
                reasons,
            });
        }
        let best = choose_best(&feasible_values, &primary);

        let mut best_trial: Option<BestTrial> = None;
        for record in self.table.values() {
            if record.state != TrialState::Completed
                || !feasible_values.contains_key(&record.config_index)
            {
                continue;
            }
            let Some(value) = record.metrics.get(&primary.name) else {
                continue;
            };
            // Strict improvement only. `self.table` iterates in `(config_index, seed_index)`
            // order, so the first trial to reach a value wins every tie — which makes selection
            // total and reproducible instead of "whichever tied trial happened to be last".
            let better = match &best_trial {
                None => true,
                Some(current) => primary.direction.is_better(value, current.value),
            };
            if better {
                best_trial = Some(BestTrial {
                    trial_id: record.trial_id,
                    config_index: record.config_index,
                    seed: record.seed,
                    value,
                    metrics: record.metrics.clone(),
                    params: record.params.clone(),
                });
            }
        }

        let mut best_per_objective = BTreeMap::new();
        for objective in &self.spec.objectives {
            // Rank by this objective's mean, ties to the lowest configuration index.
            let mut ranked: Vec<(usize, f64, &ConfigAggregate)> = feasible_values
                .iter()
                .filter_map(|(config_index, aggregate)| {
                    aggregate
                        .1
                        .get(&objective.name)
                        .map(|value| (*config_index, value, aggregate))
                })
                .collect();
            ranked.sort_by(|a, b| {
                if objective.direction.is_better(a.1, b.1) {
                    Ordering::Less
                } else if objective.direction.is_better(b.1, a.1) {
                    Ordering::Greater
                } else {
                    a.0.cmp(&b.0)
                }
            });
            if let Some((config_index, value, (_, metrics, params, seeds))) = ranked.first() {
                best_per_objective.insert(
                    objective.name.clone(),
                    BestConfig {
                        config_index: *config_index,
                        value: *value,
                        metrics: metrics.clone(),
                        params: params.clone(),
                        seeds: seeds.clone(),
                    },
                );
            }
        }

        let pareto = pareto_front(&feasible_values, &self.spec.objectives);

        Ok(StudyReport {
            schema_version: SCHEMA_VERSION,
            study: self.spec.name.clone(),
            storage: self.storage.describe(),
            sampler: self.spec.sampler.name(),
            pruner: self.spec.pruner.name(),
            seed: self.spec.seed,
            space_fingerprint: self.spec.space.fingerprint()?,
            objectives: self.spec.objectives.clone(),
            constraints: self.spec.constraints.clone(),
            seeds: self.spec.seeds.clone(),
            max_configurations: self.spec.max_configurations,
            configurations,
            trials,
            best,
            best_trial,
            best_per_objective,
            pareto,
            unconstrained_best,
            trial_feasibility,
            config_feasibility,
            journal: self.journal.clone(),
            wall_seconds: self.started.elapsed().as_secs_f64(),
        })
    }
}

/// One configuration's aggregate: mean primary value, mean metrics, params, contributing seeds.
type ConfigAggregate = (f64, MetricSet, ParamMap, Vec<u64>);

/// Per-configuration aggregates, keyed by configuration index.
type ConfigValues = BTreeMap<usize, ConfigAggregate>;

/// The best configuration by a single objective, ties to the lowest configuration index.
fn choose_best(values: &ConfigValues, objective: &ObjectiveSpec) -> Option<BestConfig> {
    let mut best: Option<BestConfig> = None;
    for (config_index, (_, metrics, params, seeds)) in values {
        let Some(value) = metrics.get(&objective.name) else {
            continue;
        };
        if !value.is_finite() {
            continue;
        }
        let take = match &best {
            None => true,
            Some(current) => {
                objective.direction.is_better(value, current.value)
                    || (value.total_cmp(&current.value) == Ordering::Equal
                        && *config_index < current.config_index)
            }
        };
        if take {
            best = Some(BestConfig {
                config_index: *config_index,
                value,
                metrics: metrics.clone(),
                params: params.clone(),
                seeds: seeds.clone(),
            });
        }
    }
    best
}

/// Non-dominated configurations over the declared objectives.
///
/// A configuration is dominated when another is at least as good on every objective and
/// strictly better on one. Configurations missing any objective are excluded: an incomplete
/// metric vector cannot be ordered.
fn pareto_front(values: &ConfigValues, objectives: &[ObjectiveSpec]) -> Vec<ParetoPoint> {
    let mut points: Vec<ParetoPoint> = Vec::new();
    let complete: Vec<(&usize, &ConfigAggregate, Vec<f64>)> = values
        .iter()
        .filter_map(|(index, entry)| {
            let vector: Option<Vec<f64>> =
                objectives.iter().map(|o| entry.1.get(&o.name)).collect();
            vector.map(|v| (index, entry, v))
        })
        .collect();

    for (index, entry, vector) in &complete {
        let dominated = complete.iter().any(|(other_index, _, other)| {
            if other_index == index {
                return false;
            }
            let mut strictly_better = false;
            for (position, objective) in objectives.iter().enumerate() {
                let a = other[position];
                let b = vector[position];
                let not_worse = !objective.direction.is_better(b, a);
                if !not_worse {
                    return false;
                }
                if objective.direction.is_better(a, b) {
                    strictly_better = true;
                }
            }
            strictly_better
        });
        if !dominated {
            points.push(ParetoPoint {
                config_index: **index,
                metrics: entry.1.clone(),
                params: entry.2.clone(),
            });
        }
    }
    points.sort_by_key(|p| p.config_index);
    points
}

impl SamplerChoice {
    /// The sampler's description without building one.
    pub fn name(&self) -> String {
        match self {
            Self::Random(sampler) => Sampler::name(sampler),
            Self::Tpe(sampler) => Sampler::name(sampler),
            Self::Grid(sampler) => Sampler::name(sampler),
        }
    }
}

impl PrunerChoice {
    /// The pruner's description without building one.
    pub fn name(&self) -> String {
        match self {
            Self::None(pruner) => Pruner::name(pruner),
            Self::Median(pruner) => Pruner::name(pruner),
        }
    }
}

/// A sampler's description, callable on a `&dyn Sampler` without importing the trait.
pub fn sampler_name(sampler: &dyn Sampler) -> String {
    sampler.name()
}

/// A pruner's description.
pub fn pruner_name(pruner: &dyn Pruner) -> String {
    pruner.name()
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    // ------------------------------------------------------------------ fixtures

    /// A space with every distribution, a conditional, a budget and a group dimension.
    fn full_space() -> Result<SearchSpace> {
        SearchSpace::new()
            .param(ParamSpec::log_float("learning_rate", 1e-5, 1e-1))
            .param(ParamSpec::float("dropout", 0.0, 0.5))
            .param(ParamSpec::int("batch_size", 8, 64))
            .param(ParamSpec::log_int("warmup", 1, 1000))
            .param(ParamSpec::categorical(
                "optimizer",
                [
                    ParamValue::from("adam"),
                    ParamValue::from("adamw"),
                    ParamValue::from("sgd"),
                ],
            ))
            .param(ParamSpec::group_categorical(
                "activation",
                [ParamValue::from("relu"), ParamValue::from("gelu")],
            ))
            .param(
                ParamSpec::float("beta1", 0.5, 0.999).when(Condition::equals("optimizer", "adam")),
            )
            .param(ParamSpec::budget_int("epochs", 1, 40))
            .validate()
    }

    /// A quadratic with a known minimiser, so "did the sampler find it" is checkable.
    fn quadratic(trial: &mut TrialRun<'_>) -> Result<MetricSet> {
        let lr = trial.param_f64("learning_rate")?;
        let dropout = trial.param_f64("dropout")?;
        let loss = (lr.log10() + 3.0).powi(2) + (dropout - 0.2).powi(2);
        Ok(MetricSet::new().with("loss", loss).with("score", -loss))
    }

    /// Counts objective invocations, so tests can prove a trial was not re-run.
    struct Counting {
        calls: RefCell<Vec<u64>>,
        fail_at: Vec<u64>,
    }

    impl Counting {
        fn new() -> Self {
            Self {
                calls: RefCell::new(Vec::new()),
                fail_at: Vec::new(),
            }
        }

        fn failing_at(ids: &[u64]) -> Self {
            Self {
                calls: RefCell::new(Vec::new()),
                fail_at: ids.to_vec(),
            }
        }
    }

    impl Objective for Counting {
        fn evaluate(&self, trial: &mut TrialRun<'_>) -> Result<MetricSet> {
            let id = trial.id();
            self.calls.borrow_mut().push(id);
            if self.fail_at.contains(&id) {
                bail!("deliberate objective failure for trial {id}");
            }
            quadratic(trial)
        }
    }

    fn spec(name: &str, space: SearchSpace) -> StudySpec {
        let mut spec = StudySpec::new(name, space, vec![ObjectiveSpec::minimize("loss")]);
        spec.seeds = vec![1];
        spec.max_configurations = 6;
        spec.seed = 424242;
        spec.pruner = PrunerChoice::None(NopPruner);
        spec
    }

    fn scratch(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join("paramend-hpo-tests");
        let path = base.join(format!("{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        path
    }

    // ------------------------------------------------------------------ search space

    #[test]
    fn duplicate_and_forward_condition_are_rejected() -> Result<()> {
        let duplicate = SearchSpace::new()
            .param(ParamSpec::float("a", 0.0, 1.0))
            .param(ParamSpec::float("a", 0.0, 1.0));
        assert!(duplicate.validate().is_err());

        // `b` is conditional on `a`, but `a` is declared after it.
        let forward = SearchSpace::new()
            .param(ParamSpec::float("b", 0.0, 1.0).when(Condition::at_least("a", 0.5)))
            .param(ParamSpec::float("a", 0.0, 1.0));
        let error = forward.validate().err().context("expected a rejection")?;
        assert!(
            format!("{error:#}").contains("not declared before"),
            "{error:#}"
        );

        let missing = SearchSpace::new()
            .param(ParamSpec::float("b", 0.0, 1.0).when(Condition::at_least("nope", 0.5)));
        assert!(missing.validate().is_err());
        Ok(())
    }

    #[test]
    fn invalid_distributions_are_rejected() -> Result<()> {
        let rejects: Vec<SearchSpace> = vec![
            SearchSpace::new().param(ParamSpec::log_float("x", 0.0, 1.0)),
            SearchSpace::new().param(ParamSpec::log_float("x", -1.0, 1.0)),
            SearchSpace::new().param(ParamSpec::float("x", 2.0, 1.0)),
            SearchSpace::new().param(ParamSpec::log_int("x", 0, 10)),
            SearchSpace::new().param(ParamSpec::categorical("x", [])),
            SearchSpace::new().param(ParamSpec::categorical(
                "x",
                [ParamValue::Int(1), ParamValue::Int(1)],
            )),
            SearchSpace::new().param(ParamSpec::float("x", f64::NAN, 1.0)),
            SearchSpace::new(),
        ];
        for space in &rejects {
            assert!(
                space.clone().validate().is_err(),
                "expected rejection: {space:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn log_scale_is_uniform_in_the_exponent() -> Result<()> {
        let space = SearchSpace::new()
            .param(ParamSpec::log_float("lr", 1e-5, 1e-1))
            .validate()?;
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let exponents: Vec<f64> = (0..20_000)
            .map(|_| {
                space
                    .sample(&mut rng)
                    .get("lr")
                    .and_then(ParamValue::as_f64)
                    .map(|v| v.log10())
                    .context("missing lr")
            })
            .collect::<Result<_>>()?;
        // Four decades -> about 5,000 per decade. A naive linear scan would put 99.99% in the
        // top decade and 0.01% in the bottom one.
        let decades = [(-5.0, -4.0), (-4.0, -3.0), (-3.0, -2.0), (-2.0, -1.0)];
        for (low, high) in decades {
            let count = exponents
                .iter()
                .filter(|x| **x >= low && **x < high)
                .count();
            assert!(
                (4200..5800).contains(&count),
                "decade [{low},{high}) got {count} of 20000"
            );
        }
        let mean = exponents.iter().sum::<f64>() / exponents.len() as f64;
        assert!((mean + 3.0).abs() < 0.05, "mean exponent {mean}");
        // Every value is inside the declared range.
        assert!(exponents.iter().all(|x| (-5.0..=-1.0).contains(x)));
        Ok(())
    }

    #[test]
    fn linear_scale_is_uniform_in_the_value_not_the_exponent() -> Result<()> {
        // The negative control for the test above: `Float` must NOT look log-uniform.
        let space = SearchSpace::new()
            .param(ParamSpec::float("x", 1e-5, 1e-1))
            .validate()?;
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let values: Vec<f64> = (0..20_000)
            .map(|_| {
                space
                    .sample(&mut rng)
                    .get("x")
                    .and_then(ParamValue::as_f64)
                    .context("missing x")
            })
            .collect::<Result<_>>()?;
        // Linear uniform on [1e-5, 1e-1]: the top decade [1e-2,1e-1] holds ~90% of the mass and
        // the bottom decade [1e-5,1e-4] holds ~0.01%. Contrast with the log-scale test, where
        // each decade holds ~25%.
        let top = values.iter().filter(|v| **v >= 1e-2).count();
        let bottom = values.iter().filter(|v| **v < 1e-4).count();
        assert!(
            top > 17_000,
            "top decade held only {top} of {}",
            values.len()
        );
        assert!(
            bottom < 40,
            "bottom decade held {bottom} of {} — that is log-like, not linear",
            values.len()
        );
        Ok(())
    }

    #[test]
    fn int_and_log_int_stay_inside_and_are_reachable() -> Result<()> {
        let space = SearchSpace::new()
            .param(ParamSpec::int("a", -3, 3))
            .param(ParamSpec::log_int("b", 1, 1000))
            .validate()?;
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mut seen_a = BTreeSet::new();
        let mut exponents = Vec::new();
        for _ in 0..20_000 {
            let sample = space.sample(&mut rng);
            let a = sample
                .get("a")
                .and_then(ParamValue::as_i64)
                .context("missing a")?;
            let b = sample
                .get("b")
                .and_then(ParamValue::as_i64)
                .context("missing b")?;
            assert!((-3..=3).contains(&a), "a={a}");
            assert!((1..=1000).contains(&b), "b={b}");
            seen_a.insert(a);
            exponents.push((b as f64).log10());
        }
        assert_eq!(seen_a.len(), 7, "not every integer in the range was drawn");
        // Log-int over 1..=1000 spans three decades; check the middle is populated.
        let middle = exponents.iter().filter(|x| (1.0..2.0).contains(*x)).count();
        assert!(middle > 5_000, "log-int middle decade only {middle}");
        Ok(())
    }

    #[test]
    fn conditional_parameters_never_appear_when_the_gate_is_false() -> Result<()> {
        let space = full_space()?;
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let mut gated_seen = 0usize;
        let mut ungated_seen = 0usize;
        for _ in 0..10_000 {
            let sample = space.sample(&mut rng);
            let optimizer = sample
                .get("optimizer")
                .and_then(ParamValue::as_text)
                .context("missing optimizer")?;
            let has_beta1 = sample.contains_key("beta1");
            // Exactly the declared gate: `beta1` iff `optimizer == adam`.
            assert_eq!(
                has_beta1,
                optimizer == "adam",
                "beta1 presence {has_beta1} with optimizer {optimizer}"
            );
            if has_beta1 {
                gated_seen += 1;
                let beta1 = sample
                    .get("beta1")
                    .and_then(ParamValue::as_f64)
                    .context("beta1 not numeric")?;
                assert!((0.5..=0.999).contains(&beta1));
            } else {
                ungated_seen += 1;
            }
        }
        // Both branches were actually exercised — the assertion is not vacuous.
        assert!(gated_seen > 2_000 && ungated_seen > 4_000);
        Ok(())
    }

    #[test]
    fn nested_conditions_propagate_absence() -> Result<()> {
        // `c` requires `b`, which is itself conditional on `a`. When `a` is false, `b` and `c`
        // must both be absent — never satisfied by a missing value.
        let space = SearchSpace::new()
            .param(ParamSpec::categorical(
                "a",
                [ParamValue::from("on"), ParamValue::from("off")],
            ))
            .param(ParamSpec::int("b", 1, 3).when(Condition::equals("a", "on")))
            .param(ParamSpec::int("c", 1, 3).when(Condition::at_least("b", 1.0)))
            .validate()?;
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for _ in 0..5_000 {
            let sample = space.sample(&mut rng);
            let on = sample.get("a").and_then(ParamValue::as_text) == Some("on");
            assert_eq!(sample.contains_key("b"), on);
            assert_eq!(sample.contains_key("c"), on, "c leaked without its gate");
        }
        Ok(())
    }

    #[test]
    fn space_fingerprint_tracks_content() -> Result<()> {
        let a = full_space()?.fingerprint()?;
        let b = full_space()?.fingerprint()?;
        assert_eq!(a, b, "fingerprint is not stable");
        let mut changed = full_space()?;
        changed.params[0].distribution = ParamDistribution::LogFloat {
            low: 1e-6,
            high: 1e-1,
        };
        assert_ne!(a, changed.fingerprint()?);
        Ok(())
    }

    #[test]
    fn budgets_and_groups_declare_their_roles() -> Result<()> {
        let space = full_space()?;
        assert_eq!(
            space.get("epochs").context("epochs")?.role,
            ParamRole::TrainingBudget
        );
        assert_eq!(
            space.get("activation").context("activation")?.role,
            ParamRole::ParameterGroup
        );
        assert_eq!(
            space.get("learning_rate").context("lr")?.role,
            ParamRole::Hyperparameter
        );
        Ok(())
    }

    // ------------------------------------------------------------------ reproducibility

    #[test]
    fn same_seed_same_sample_sequence() -> Result<()> {
        let space = full_space()?;
        let draw = |seed: u64| -> Result<Vec<ParamMap>> {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            Ok((0..64).map(|_| space.sample(&mut rng)).collect())
        };
        assert_eq!(draw(1234)?, draw(1234)?);
        assert_ne!(draw(1234)?, draw(4321)?);
        Ok(())
    }

    #[test]
    fn same_seed_same_study_and_same_best_trial() -> Result<()> {
        let run = |seed: u64| -> Result<StudyReport> {
            let mut spec = spec("repro", full_space()?);
            spec.seed = seed;
            spec.max_configurations = 8;
            spec.sampler = SamplerChoice::Tpe(TpeSampler::new(2).with_seed(seed));
            let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
            study.run(quadratic)
        };
        // `duration_seconds` is a wall-clock measurement, so a trial-for-trial `==` is the
        // wrong assertion. The reproducibility claim is about everything selection depends on.
        let projection = |report: &StudyReport| -> Vec<(u64, TrialState, ParamMap, MetricSet)> {
            report
                .trials
                .iter()
                .map(|t| (t.trial_id, t.state, t.params.clone(), t.metrics.clone()))
                .collect()
        };
        let a = run(2026)?;
        let b = run(2026)?;
        assert_eq!(projection(&a), projection(&b), "trial sequence differs");
        assert_eq!(a.best, b.best, "best configuration differs");
        assert_eq!(a.best_trial, b.best_trial, "best trial differs");
        assert_eq!(a.space_fingerprint, b.space_fingerprint);
        let c = run(2027)?;
        assert_ne!(
            projection(&a),
            projection(&c),
            "a different seed produced an identical proposal sequence"
        );
        Ok(())
    }

    #[test]
    fn sampler_proposals_are_independent_of_the_rng_crate_global_state() -> Result<()> {
        // Two samplers interleaved must each produce their own sequence: no shared global RNG.
        let space = full_space()?;
        let primary = ObjectiveSpec::minimize("loss");
        let mut a = RandomSampler::new(9);
        let mut b = RandomSampler::new(9);
        for _ in 0..10 {
            let left = a.propose(&space, &[], &primary)?;
            let _ = b.propose(&space, &[], &primary)?;
            let left_again = a.propose(&space, &[], &primary)?;
            assert_ne!(left, left_again, "sampler repeated a proposal immediately");
        }
        Ok(())
    }

    // ------------------------------------------------------------------ pruning

    /// A configurable objective whose intermediate path is either "good" or "deliberately bad".
    fn staged(trial: &mut TrialRun<'_>, bad: bool) -> Result<MetricSet> {
        let mut lr = trial.param_f64("learning_rate")?;
        let base = if bad { 50.0 } else { 0.01 };
        if bad {
            lr *= 100.0; // keep the parameter live so the sampler is not optimising a constant
        }
        let mut last = base;
        for step in 0..6 {
            last = base + (6 - step) as f64 * 0.01;
            if !trial.report(step, last) {
                return Ok(MetricSet::new().with("loss", last));
            }
        }
        let _ = lr;
        Ok(MetricSet::new().with("loss", last))
    }

    #[test]
    fn median_pruner_stops_a_bad_config_early() -> Result<()> {
        // Configurations alternate good/bad. The bad ones must be pruned before step 5.
        let space = SearchSpace::new()
            .param(ParamSpec::float("learning_rate", 1e-4, 1.0))
            .validate()?;
        let mut spec = spec("prune", space);
        spec.max_configurations = 8;
        spec.pruner = PrunerChoice::Median(
            MedianPruner::new(Direction::Minimize)
                .with_startup(2)
                .with_warmup(1),
        );
        spec.sampler = SamplerChoice::Random(RandomSampler::new(0));
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        // Inject a deterministic good/bad pattern by using a closure that reads the config index.
        let report = study.run(|trial: &mut TrialRun<'_>| {
            let bad = trial.config_index() % 2 == 1;
            staged(trial, bad)
        })?;

        let pruned: Vec<&TrialView> = report
            .trials
            .iter()
            .filter(|t| t.state == TrialState::Pruned)
            .collect();
        assert!(
            !pruned.is_empty(),
            "the pruner never fired on deliberately bad configurations: {:?}",
            report
                .trials
                .iter()
                .map(|t| (t.config_index, t.state, t.intermediates.len()))
                .collect::<Vec<_>>()
        );
        for trial in &pruned {
            assert_eq!(trial.config_index % 2, 1, "a good config was pruned");
            assert!(
                trial.intermediates.len() < 6,
                "a pruned trial still ran every step: {} reports",
                trial.intermediates.len()
            );
            assert!(trial.prune_reason.is_some(), "prune reason missing");
            assert!(
                trial.metrics.get("loss").is_some(),
                "pruned metric not kept"
            );
        }
        Ok(())
    }

    #[test]
    fn median_pruner_never_stops_the_genuine_best() -> Result<()> {
        // Negative control: configuration 0 is the unique best at every step and must survive.
        let space = SearchSpace::new()
            .param(ParamSpec::float("x", 0.0, 1.0))
            .validate()?;
        let mut spec = spec("prune-control", space);
        spec.max_configurations = 10;
        spec.pruner = PrunerChoice::Median(
            MedianPruner::new(Direction::Minimize)
                .with_startup(1)
                .with_warmup(0),
        );
        spec.sampler = SamplerChoice::Random(RandomSampler::new(0));
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        let report = study.run(|trial: &mut TrialRun<'_>| {
            let best = trial.config_index() == 0;
            let base = if best { 0.001 } else { 10.0 };
            let mut last = base;
            for step in 0..5 {
                last = base + (5 - step) as f64 * 0.0001;
                if !trial.report(step, last) {
                    return Ok(MetricSet::new().with("loss", last));
                }
            }
            Ok(MetricSet::new().with("loss", last))
        })?;
        let champion = report
            .trials
            .iter()
            .find(|t| t.config_index == 0)
            .context("configuration 0 is missing")?;
        assert_eq!(
            champion.state,
            TrialState::Completed,
            "the pruner stopped the genuine best: {:?}",
            champion.prune_reason
        );
        assert_eq!(champion.intermediates.len(), 5);
        assert_eq!(
            report.best.as_ref().map(|b| b.config_index),
            Some(0),
            "the best configuration was not selected"
        );
        // And other configurations were pruned, so the control is not "the pruner did nothing".
        assert!(report.trials.iter().any(|t| t.state == TrialState::Pruned));
        Ok(())
    }

    #[test]
    fn pruner_respects_warmup_and_startup() -> Result<()> {
        let mut pruner = MedianPruner::new(Direction::Minimize)
            .with_startup(5)
            .with_warmup(3);
        let history = vec![TrialHistory {
            config_index: 99,
            seed: 0,
            state: TrialState::Completed,
            intermediates: vec![
                Intermediate {
                    step: 0,
                    value: 1.0,
                },
                Intermediate {
                    step: 3,
                    value: 1.0,
                },
            ],
        }];
        // Warmup: step 2 is inside the grace period even though it is worse than the baseline.
        let warmup = PruneRequest {
            config_index: 0,
            seed: 1,
            step: 2,
            value: 1e9,
            history: &history,
        };
        assert!(!pruner.should_prune(&warmup).prune, "warmup was ignored");
        // Startup: only one other config has reported, and 5 are required.
        let startup = PruneRequest {
            config_index: 0,
            seed: 1,
            step: 3,
            value: 1e9,
            history: &history,
        };
        assert!(!pruner.should_prune(&startup).prune, "startup was ignored");
        Ok(())
    }

    #[test]
    fn median_pruner_ignores_the_running_configuration() -> Result<()> {
        let mut pruner = MedianPruner::new(Direction::Minimize)
            .with_startup(1)
            .with_warmup(0);
        // Only the running configuration has reported at step 2, so there is no baseline.
        let history = vec![TrialHistory {
            config_index: 7,
            seed: 0,
            state: TrialState::Completed,
            intermediates: vec![Intermediate {
                step: 2,
                value: 5.0,
            }],
        }];
        let request = PruneRequest {
            config_index: 7,
            seed: 1,
            step: 2,
            value: 1e9,
            history: &history,
        };
        assert!(pruner.baseline(&request).is_none());
        assert!(!pruner.should_prune(&request).prune);
        Ok(())
    }

    #[test]
    fn maximising_pruner_uses_the_opposite_comparison() -> Result<()> {
        let mut pruner = MedianPruner::new(Direction::Maximize)
            .with_startup(1)
            .with_warmup(0);
        let history = vec![TrialHistory {
            config_index: 0,
            seed: 0,
            state: TrialState::Completed,
            intermediates: vec![Intermediate {
                step: 1,
                value: 0.5,
            }],
        }];
        let worse = PruneRequest {
            config_index: 1,
            seed: 0,
            step: 1,
            value: 0.1,
            history: &history,
        };
        assert!(pruner.should_prune(&worse).prune, "low value must prune");
        let better = PruneRequest {
            config_index: 1,
            seed: 0,
            step: 1,
            value: 0.9,
            history: &history,
        };
        assert!(
            !pruner.should_prune(&better).prune,
            "high value must survive"
        );
        Ok(())
    }

    #[test]
    fn nop_pruner_never_prunes() {
        let history: Vec<TrialHistory> = Vec::new();
        let request = PruneRequest {
            config_index: 0,
            seed: 0,
            step: 9,
            value: 1e300,
            history: &history,
        };
        assert!(!NopPruner.should_prune(&request).prune);
    }

    // ------------------------------------------------------------------ failure handling

    #[test]
    fn a_failed_objective_is_recorded_and_the_study_continues() -> Result<()> {
        let mut spec = spec("failure", full_space()?);
        spec.max_configurations = 6;
        let storage = Box::new(MemoryStorage::new());
        let mut study = Study::new(spec, storage)?;
        let objective = Counting::failing_at(&[2, 5]);
        let report = study.run_with(&objective)?;

        let failed: Vec<&TrialView> = report.trials_in(TrialState::Failed);
        assert_eq!(failed.len(), 2, "expected two recorded failures");
        for trial in &failed {
            let error = trial.error.as_deref().context("failure has no error")?;
            assert!(
                error.contains("deliberate objective failure"),
                "error not preserved: {error}"
            );
            assert!(trial.metrics.is_empty(), "a failed trial kept metrics");
        }
        // The study continued past both failures.
        assert_eq!(report.configurations, 6);
        let completed = report.trials_in(TrialState::Completed).len();
        assert_eq!(completed, 4, "trials after the failures did not run");
        assert!(
            report.best.is_some(),
            "no best configuration after failures"
        );
        Ok(())
    }

    #[test]
    fn a_failed_configuration_cannot_be_selected_as_best() -> Result<()> {
        let space = SearchSpace::new()
            .param(ParamSpec::float("x", 0.0, 1.0))
            .validate()?;
        let mut spec = spec("fail-best", space);
        spec.max_configurations = 4;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        // Configuration 0 "would have" scored best, but it fails.
        let report = study.run(|trial: &mut TrialRun<'_>| {
            if trial.config_index() == 0 {
                bail!("the best-looking configuration crashes");
            }
            Ok(MetricSet::new().with("loss", 100.0))
        })?;
        assert_eq!(report.trials_in(TrialState::Failed).len(), 1);
        let best = report.best.context("expected a best")?;
        assert_ne!(best.config_index, 0, "a failed config was selected as best");
        Ok(())
    }

    #[test]
    fn tpe_avoids_a_region_that_always_fails() -> Result<()> {
        // Configurations with lr >= 1e-2 fail. TPE must not keep proposing that decade as the
        // dominant choice, because failures are forced into the `bad` set.
        let space = SearchSpace::new()
            .param(ParamSpec::log_float("lr", 1e-4, 1e-1))
            .validate()?;
        let mut spec = spec("tpe-fail", space);
        spec.max_configurations = 40;
        spec.sampler = SamplerChoice::Tpe(TpeSampler::new(8).with_seed(1));
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        let report = study.run(|trial: &mut TrialRun<'_>| {
            let lr = trial.param_f64("lr")?;
            if lr >= 1e-2 {
                bail!("unstable at lr {lr}");
            }
            Ok(MetricSet::new().with("loss", (lr.log10() + 2.5).powi(2)))
        })?;
        let failures = report.trials_in(TrialState::Failed).len();
        assert!(failures > 0, "the failing region was never sampled");
        // Of the configurations proposed after startup, few should land in the known-bad decade.
        let late_bad = report
            .trials
            .iter()
            .filter(|t| t.config_index >= 20)
            .filter(|t| {
                t.params
                    .get("lr")
                    .and_then(ParamValue::as_f64)
                    .is_some_and(|lr| lr >= 1e-2)
            })
            .count();
        let late_total = report
            .trials
            .iter()
            .filter(|t| t.config_index >= 20)
            .count();
        assert!(
            late_bad * 2 < late_total,
            "TPE kept proposing the failing decade: {late_bad} of {late_total} late configs"
        );
        Ok(())
    }

    // ------------------------------------------------------------------ persistence

    #[test]
    fn json_file_storage_round_trips_exactly() -> Result<()> {
        let dir = scratch("roundtrip");
        let storage = JsonFileStorage::new(&dir);
        let mut storage = storage;
        let record = TrialRecord {
            schema_version: SCHEMA_VERSION,
            trial_id: 3,
            config_index: 1,
            seed_index: 2,
            seed: 9,
            params: ParamMap::from([
                // A value that loses its last bit under serde_json's default float reader.
                (
                    "learning_rate".to_owned(),
                    ParamValue::Float(0.0029021311498441354),
                ),
                ("n".to_owned(), ParamValue::Int(-7)),
                ("name".to_owned(), ParamValue::Text("adam".to_owned())),
                ("flag".to_owned(), ParamValue::Bool(true)),
            ]),
            state: TrialState::Completed,
            metrics: MetricSet::new()
                .with("macro_f1", 0.24860998049788374)
                .with("loss", 0.7513900195021163),
            intermediates: vec![Intermediate {
                step: 0,
                value: 1.8780835639835094,
            }],
            error: None,
            prune_reason: None,
            attempt: 2,
            duration_seconds: 1.234_567_890_123_456_7,
            recorded_unix_ms: 1_700_000_000_000,
        };
        storage.save_meta(
            "rt",
            &StudyMeta {
                schema_version: SCHEMA_VERSION,
                study: "rt".to_owned(),
                created_by: "test".to_owned(),
                seed: 1,
                space_fingerprint: full_space()?.fingerprint()?,
                space: full_space()?,
                objectives: vec![ObjectiveSpec::minimize("loss")],
                constraints: Vec::new(),
                seeds: vec![1],
                sampler: "random".to_owned(),
                pruner: "none".to_owned(),
                max_configurations: 1,
            },
        )?;
        storage.append("rt", &record)?;
        storage.flush()?;

        let loaded = JsonFileStorage::new(&dir).load("rt")?;
        assert_eq!(loaded.records.len(), 1);
        let back = &loaded.records[0];
        // Bit-exact, which is the whole point of the journal codec.
        match back.params.get("learning_rate") {
            Some(ParamValue::Float(v)) => assert_eq!(
                v.to_bits(),
                0.0029021311498441354_f64.to_bits(),
                "float lost precision through the journal: {v:?}"
            ),
            other => bail!("wrong param after round trip: {other:?}"),
        }
        assert_eq!(
            back.metrics.get("macro_f1").map(f64::to_bits),
            Some(0.24860998049788374_f64.to_bits()),
            "metric lost precision through the journal"
        );
        assert_eq!(back.state, TrialState::Completed);
        assert_eq!(back.attempt, 2);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn resume_after_a_clean_study_duplicates_nothing() -> Result<()> {
        let dir = scratch("resume-clean");
        let run = || -> Result<(StudyReport, usize)> {
            let mut spec = spec("resume", full_space()?);
            spec.max_configurations = 5;
            spec.seeds = vec![1, 2];
            let mut study = Study::new(spec, Box::new(JsonFileStorage::new(&dir)))?;
            let report = study.run(quadratic)?;
            let rows = fs::read_to_string(dir.join("resume/trials.jsonl"))?
                .lines()
                .count();
            Ok((report, rows))
        };
        let (first, rows) = run()?;
        let (second, rows_after) = run()?;
        assert_eq!(second.trials.len(), first.trials.len(), "trials duplicated");
        assert_eq!(second.best, first.best, "best changed across a resume");
        assert_eq!(second.best_trial, first.best_trial);
        // No new rows at all: every trial was already terminal.
        assert_eq!(rows_after, rows, "resume appended rows for terminal trials");
        assert_eq!(second.journal.retried_trials, 0);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn an_interrupted_trial_is_recovered_and_reexecuted_once() -> Result<()> {
        // Simulate a process killed mid-trial by truncating the journal right after the
        // `Running` row of configuration 2, seed 0.
        let dir = scratch("resume-kill");
        let make_spec = || -> Result<StudySpec> { Ok(spec("kill", full_space()?)) };
        let mut spec0 = make_spec()?;
        spec0.max_configurations = 4;
        let mut study = Study::new(spec0, Box::new(JsonFileStorage::new(&dir)))?;
        let first = study.run_with(&Counting::new())?;
        let rows: Vec<String> = fs::read_to_string(dir.join("kill/trials.jsonl"))?
            .lines()
            .map(str::to_owned)
            .collect();
        // Keep everything up to and including the `RUNNING` row of trial id 2, then cut.
        let cut = rows
            .iter()
            .position(|line| {
                line.contains("\"trial_id\":2")
                    && line.contains("\"state\":\"running\"")
                    && line.contains("\"attempt\":1")
            })
            .context("the RUNNING row for trial 2 was not found")?;
        fs::write(
            dir.join("kill/trials.jsonl"),
            rows[..=cut]
                .iter()
                .map(|l| format!("{l}\n"))
                .collect::<String>(),
        )?;
        // A torn trailing line, as a killed writer would leave.
        {
            let mut file = OpenOptions::new()
                .append(true)
                .open(dir.join("kill/trials.jsonl"))?;
            file.write_all(b"{\"schema_version\":1,\"trial_id\":99")?;
        }

        let mut spec1 = make_spec()?;
        spec1.max_configurations = 4;
        let mut resumed = Study::new(spec1, Box::new(JsonFileStorage::new(&dir)))?;
        let objective = Counting::new();
        let second = resumed.run_with(&objective)?;

        // Trial 2 was re-executed exactly once; trial 1 and trial 0 were not re-executed.
        assert_eq!(
            objective.calls.borrow().as_slice(),
            &[2, 3],
            "re-executed {:?} instead of just the interrupted trial 2 and the pending trial 3",
            objective.calls.borrow()
        );
        assert_eq!(second.journal.interrupted_recovered, 1);
        assert_eq!(second.journal.retried_trials, 1);
        assert_eq!(
            second.journal.torn_lines, 1,
            "the torn tail was not recorded"
        );
        // The recovered trial is `Completed` with attempt 2, and the study matches the first run.
        let recovered = second
            .trials
            .iter()
            .find(|t| t.trial_id == 2)
            .context("trial 2 missing")?;
        assert_eq!(recovered.state, TrialState::Completed);
        assert_eq!(recovered.attempts, 2);
        assert_eq!(
            second.best, first.best,
            "best differs from the uninterrupted run"
        );
        assert_eq!(
            second.trials.len(),
            first.trials.len(),
            "trial count changed"
        );
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn a_resumed_study_draws_the_configurations_the_uninterrupted_run_would_have() -> Result<()> {
        // Resume must not just avoid duplicates; the sampler must land on the same path. This is
        // the replay-by-re-proposal property.
        let dir = scratch("resume-path");
        let build = |root: &Path| -> Result<Study> {
            let mut spec = spec("path", full_space()?);
            spec.max_configurations = 10;
            spec.sampler = SamplerChoice::Tpe(TpeSampler::new(3).with_seed(77));
            Study::new(spec, Box::new(JsonFileStorage::new(root)))
        };
        // Reference: one uninterrupted run.
        let reference_root = dir.join("reference");
        let mut reference = build(&reference_root)?;
        let expected = reference.run(quadratic)?;

        // Interrupted: stop after 4 configurations by using a wall-clock budget of zero on a
        // second Study that shares the directory, then resume it.
        let interrupted_root = dir.join("interrupted");
        let mut partial = build(&interrupted_root)?;
        partial.spec.max_wall_seconds = Some(0.0);
        let stopped = partial.run(quadratic)?;
        assert_eq!(stopped.configurations, 0, "the wall budget did not stop it");

        let mut resumed = build(&interrupted_root)?;
        let actual = resumed.run(quadratic)?;
        assert_eq!(
            actual
                .trials
                .iter()
                .map(|t| t.params.clone())
                .collect::<Vec<_>>(),
            expected
                .trials
                .iter()
                .map(|t| t.params.clone())
                .collect::<Vec<_>>(),
            "the resumed sampler path diverged from the uninterrupted one"
        );
        assert_eq!(actual.best, expected.best);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn a_changed_space_refuses_to_resume() -> Result<()> {
        let dir = scratch("resume-space");
        let mut first = spec("guard", full_space()?);
        first.max_configurations = 2;
        let mut study = Study::new(first, Box::new(JsonFileStorage::new(&dir)))?;
        study.run(quadratic)?;

        let mut changed = full_space()?;
        changed.params[0].distribution = ParamDistribution::LogFloat {
            low: 1e-6,
            high: 1.0,
        };
        let mut second = spec("guard", changed);
        second.max_configurations = 2;
        let error = Study::new(second, Box::new(JsonFileStorage::new(&dir)))
            .err()
            .context("a changed space was accepted")?;
        assert!(
            format!("{error:#}").contains("different search space"),
            "{error:#}"
        );
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn a_corrupt_journal_line_in_the_middle_is_fatal_not_silent() -> Result<()> {
        let dir = scratch("corrupt");
        let mut spec = spec("corrupt", full_space()?);
        spec.max_configurations = 3;
        let mut study = Study::new(spec.clone(), Box::new(JsonFileStorage::new(&dir)))?;
        study.run(quadratic)?;
        let path = dir.join("corrupt/trials.jsonl");
        let text = fs::read_to_string(&path)?;
        let mut lines: Vec<&str> = text.lines().collect();
        lines[1] = "{\"schema_version\":1,\"trial_id\":\"not a number\"}";
        fs::write(&path, format!("{}\n", lines.join("\n")))?;
        let error = Study::new(spec, Box::new(JsonFileStorage::new(&dir)))
            .err()
            .context("a corrupt middle line was accepted")?;
        assert!(
            format!("{error:#}").contains("corrupt journal"),
            "{error:#}"
        );
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn memory_storage_satisfies_the_same_contract() -> Result<()> {
        let mut spec = spec("memory", full_space()?);
        spec.max_configurations = 3;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        let report = study.run(quadratic)?;
        assert_eq!(report.trials.len(), 3);
        assert_eq!(report.storage, "memory");
        Ok(())
    }

    // ------------------------------------------------------------------ multi-objective

    #[test]
    fn pareto_front_is_non_dominated_and_per_objective_bests_are_reported() -> Result<()> {
        let space = SearchSpace::new()
            .param(ParamSpec::float("x", 0.0, 1.0))
            .validate()?;
        let mut spec = StudySpec::new(
            "pareto",
            space,
            vec![
                ObjectiveSpec::minimize("loss"),
                ObjectiveSpec::maximize("speed"),
            ],
        );
        spec.seeds = vec![1];
        spec.max_configurations = 6;
        spec.seed = 5;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        // A genuine trade-off with a knee: loss and speed are both driven by `x` but the
        // geometry is curved, so a single point cannot be best on both objectives.
        let report = study.run(|trial: &mut TrialRun<'_>| {
            let x = trial.param_f64("x")?;
            // Two objectives with *different* optima: loss is minimised at x=0.2, speed is
            // maximised at x=0.8. Without that, "best per objective" would be vacuous.
            Ok(MetricSet::new()
                .with("loss", (x - 0.2) * (x - 0.2))
                .with("speed", -((x - 0.8) * (x - 0.8))))
        })?;
        assert!(!report.pareto.is_empty(), "empty Pareto frontier");
        // Every Pareto point is undominated.
        for point in &report.pareto {
            for other in &report.pareto {
                if other.config_index == point.config_index {
                    continue;
                }
                let loss_a = point.metrics.get("loss").context("loss")?;
                let loss_b = other.metrics.get("loss").context("loss")?;
                let speed_a = point.metrics.get("speed").context("speed")?;
                let speed_b = other.metrics.get("speed").context("speed")?;
                let dominated = loss_b <= loss_a
                    && speed_b >= speed_a
                    && (loss_b < loss_a || speed_b > speed_a);
                assert!(!dominated, "a dominated point is on the frontier");
            }
        }
        // Per-objective bests disagree, which is the whole reason to report both.
        let best_loss = report.best_per_objective.get("loss").context("loss best")?;
        let best_speed = report
            .best_per_objective
            .get("speed")
            .context("speed best")?;
        assert!(best_loss.metrics.get("loss") < best_speed.metrics.get("loss"));
        assert!(best_speed.metrics.get("speed") > best_loss.metrics.get("speed"));
        // The declared primary drives `best`.
        assert_eq!(
            report.best.as_ref().map(|b| b.config_index),
            Some(best_loss.config_index)
        );
        Ok(())
    }

    // ------------------------------------------------------------------ multi-seed

    #[test]
    fn multi_seed_trials_are_independent_and_meaned() -> Result<()> {
        let mut spec = spec("multiseed", full_space()?);
        spec.seeds = vec![10, 20, 30];
        spec.max_configurations = 3;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        // The objective's result depends on the seed, so the mean is a real mean.
        let report = study.run(|trial: &mut TrialRun<'_>| {
            Ok(MetricSet::new().with("loss", trial.seed() as f64))
        })?;
        assert_eq!(report.trials.len(), 9, "expected 3 configs x 3 seeds");
        for config in 0..3 {
            let seeds: Vec<u64> = report
                .trials
                .iter()
                .filter(|t| t.config_index == config)
                .map(|t| t.seed)
                .collect();
            assert_eq!(
                seeds,
                vec![10, 20, 30],
                "seed list wrong for config {config}"
            );
        }
        let best = report.best.context("no best")?;
        assert!(
            (best.value - 20.0).abs() < 1e-9,
            "mean not applied: {}",
            best.value
        );
        assert_eq!(best.seeds, vec![10, 20, 30]);
        Ok(())
    }

    #[test]
    fn a_partially_failed_configuration_is_not_recommended() -> Result<()> {
        let mut spec = spec("partial", full_space()?);
        spec.seeds = vec![10, 20, 30];
        spec.max_configurations = 1;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        let report = study.run(|trial: &mut TrialRun<'_>| {
            if trial.seed() == 20 {
                bail!("this seed fails");
            }
            Ok(MetricSet::new().with("loss", trial.seed() as f64))
        })?;
        let failed = report.trials_in(TrialState::Failed).len();
        assert!(report.best.is_none());
        assert!(report.best_trial.is_none());
        assert!(report.pareto.is_empty());
        assert!(!report.config_feasibility[0].feasible);
        let best = report
            .unconstrained_best
            .clone()
            .context("no descriptive best")?;
        assert!(
            (best.value - 20.0).abs() < 1e-9,
            "expected the mean of seeds 10 and 30, got {}",
            best.value
        );
        assert_eq!(best.seeds, vec![10, 30]);
        assert_eq!(failed, 1);
        Ok(())
    }

    // ------------------------------------------------------------------ selection

    #[test]
    fn ties_resolve_to_the_lowest_index_deterministically() -> Result<()> {
        let space = SearchSpace::new()
            .param(ParamSpec::float("x", 0.0, 1.0))
            .validate()?;
        let mut spec = spec("ties", space);
        spec.max_configurations = 5;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        // Every configuration gets exactly the same loss.
        let report =
            study.run(|_trial: &mut TrialRun<'_>| Ok(MetricSet::new().with("loss", 1.0)))?;
        assert_eq!(report.best.as_ref().map(|b| b.config_index), Some(0));
        assert_eq!(report.best_trial.as_ref().map(|t| t.trial_id), Some(0));
        Ok(())
    }

    #[test]
    fn objectives_are_directional() {
        assert!(Direction::Minimize.is_better(1.0, 2.0));
        assert!(!Direction::Minimize.is_better(2.0, 1.0));
        assert!(Direction::Maximize.is_better(2.0, 1.0));
        assert!(!Direction::Maximize.is_better(1.0, 2.0));
        assert!(!Direction::Minimize.is_better(1.0, 1.0));
    }

    #[test]
    fn report_is_valid_json_and_round_trips() -> Result<()> {
        let mut spec = spec("json", full_space()?);
        spec.max_configurations = 3;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        let report = study.run(quadratic)?;
        let text = serde_json::to_string(&report)?;
        let back: StudyReport = serde_json::from_str(&text)?;
        // Timing fields (`duration_seconds`, `wall_seconds`) are wall-clock measurements and are
        // written as plain JSON numbers, so they are not bit-stable across a read-back. Nothing
        // reads them for selection. Everything else round-trips exactly.
        assert_eq!(back.study, report.study);
        assert_eq!(back.storage, report.storage);
        assert_eq!(back.best, report.best);
        assert_eq!(back.best_trial, report.best_trial);
        assert_eq!(back.pareto, report.pareto);
        assert_eq!(back.best_per_objective, report.best_per_objective);
        assert_eq!(back.objectives, report.objectives);
        assert_eq!(back.journal, report.journal);
        let key = |t: &TrialView| (t.trial_id, t.state, t.params.clone(), t.metrics.clone());
        assert_eq!(
            report.trials.iter().map(key).collect::<Vec<_>>(),
            back.trials.iter().map(key).collect::<Vec<_>>()
        );
        // And every float survived to the last bit, because the report is plain JSON numbers.
        let a = report.best.as_ref().and_then(|b| b.metrics.get("loss"));
        let b = back.best.as_ref().and_then(|b| b.metrics.get("loss"));
        assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        Ok(())
    }

    // ------------------------------------------------------------------ tpe

    #[test]
    fn tpe_beats_random_on_a_separable_quadratic() -> Result<()> {
        // A real "does it learn" gate, not a "does it run" gate. Same budget, same seed set,
        // distributions of the best-over-trials value. A single-seed comparison is noise, so the
        // assertion is on the *median over twelve seeds*, which is what the sampler's quality
        // actually controls. Measured here: TPE wins 10/12 at budget 30.
        let space = SearchSpace::new()
            .param(ParamSpec::log_float("lr", 1e-5, 1e-1))
            .param(ParamSpec::float("dropout", 0.0, 0.5))
            .validate()?;
        let budget = 30;
        let mut random_values = Vec::new();
        let mut tpe_values = Vec::new();
        for seed in 0..12u64 {
            for (bucket, sampler) in [
                (
                    &mut random_values,
                    SamplerChoice::Random(RandomSampler::new(seed)),
                ),
                (
                    &mut tpe_values,
                    SamplerChoice::Tpe(TpeSampler::new(5).with_seed(seed)),
                ),
            ] {
                let mut spec = StudySpec::new(
                    "compare",
                    space.clone(),
                    vec![ObjectiveSpec::minimize("loss")],
                );
                spec.seeds = vec![1];
                spec.max_configurations = budget;
                spec.seed = seed;
                spec.sampler = sampler;
                spec.pruner = PrunerChoice::None(NopPruner);
                let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
                let report = study.run(|trial: &mut TrialRun<'_>| {
                    let lr = trial.param_f64("lr")?;
                    let dropout = trial.param_f64("dropout")?;
                    Ok(MetricSet::new()
                        .with("loss", (lr.log10() + 3.0).powi(2) + (dropout - 0.2).powi(2)))
                })?;
                bucket.push(report.best.context("study produced no best")?.value);
            }
        }
        let median = |values: &mut Vec<f64>| {
            values.sort_by(f64::total_cmp);
            values[values.len() / 2]
        };
        let random_median = median(&mut random_values);
        let tpe_median = median(&mut tpe_values);
        assert!(
            tpe_median < random_median,
            "TPE median {tpe_median} did not beat random median {random_median} after {budget} trials"
        );
        let wins = tpe_values
            .iter()
            .zip(&random_values)
            .filter(|(t, r)| t < r)
            .count();
        assert!(wins >= 8, "TPE only won {wins} of 12 seeded runs");
        Ok(())
    }

    #[test]
    fn grid_sampler_enumerates_every_cell_exactly_once() -> Result<()> {
        // The reproduction axis: `RandomSampler` samples with replacement, so it cannot express
        // "run each of these 12 cells once". Measured on the real anchor study: four draws of a
        // four-rate categorical produced one rate twice and never produced a fourth.
        let space = SearchSpace::new()
            .param(ParamSpec::categorical(
                "lr",
                [1e-5, 1e-4, 1e-3, 1e-2].map(ParamValue::Float),
            ))
            .validate()?;
        let cells = GridSampler::cells(&space)?;
        assert_eq!(cells.len(), 4, "expected one cell per categorical choice");
        let seen: BTreeSet<String> = cells
            .iter()
            .map(|c| format!("{}", c.get("lr").unwrap_or(&ParamValue::Bool(false))))
            .collect();
        assert_eq!(seen.len(), 4, "the grid repeated a cell: {seen:?}");

        let mut sampler = GridSampler::new();
        let primary = ObjectiveSpec::minimize("loss");
        let proposals: Vec<ParamMap> = (0..4)
            .map(|_| sampler.propose(&space, &[], &primary))
            .collect::<Result<_>>()?;
        let distinct: BTreeSet<String> = proposals
            .iter()
            .map(|p| format!("{}", p.get("lr").unwrap_or(&ParamValue::Bool(false))))
            .collect();
        assert_eq!(distinct.len(), 4, "consecutive proposals repeated a cell");
        Ok(())
    }

    #[test]
    fn grid_sampler_handles_a_cartesian_product_and_a_condition() -> Result<()> {
        // 2 optimizers x (beta1 only for adam) x 2 activations = 2*(1)+2*(1) = 4 cells for the
        // adam branch plus 2 for the sgd branch = 6.
        let space = SearchSpace::new()
            .param(ParamSpec::categorical(
                "optimizer",
                [ParamValue::from("adam"), ParamValue::from("sgd")],
            ))
            .param(
                ParamSpec::categorical(
                    "beta1",
                    [ParamValue::from("0.9"), ParamValue::from("0.99")],
                )
                .when(Condition::equals("optimizer", "adam")),
            )
            .param(ParamSpec::categorical(
                "activation",
                [ParamValue::from("relu"), ParamValue::from("gelu")],
            ))
            .validate()?;
        let cells = GridSampler::cells(&space)?;
        assert_eq!(cells.len(), 6, "cells: {cells:?}");
        for cell in &cells {
            let optimizer = cell.get("optimizer").and_then(ParamValue::as_text);
            assert_eq!(
                cell.contains_key("beta1"),
                optimizer == Some("adam"),
                "conditional cell leaked: {cell:?}"
            );
        }
        // And a numeric dimension is refused rather than silently discretised.
        let numeric = SearchSpace::new()
            .param(ParamSpec::float("x", 0.0, 1.0))
            .validate()?;
        assert!(GridSampler::cells(&numeric).is_err());
        Ok(())
    }

    #[test]
    fn tpe_falls_back_to_random_during_startup() -> Result<()> {
        let space = full_space()?;
        let primary = ObjectiveSpec::minimize("loss");
        let mut a = TpeSampler::new(100);
        let mut b = RandomSampler::new(3);
        // With an empty history both must still propose, from the prior.
        let from_tpe = a.propose(&space, &[], &primary)?;
        let from_random = b.propose(&space, &[], &primary)?;
        assert_eq!(from_tpe.len(), from_random.len());
        // And the proposals differ only by RNG, not by structure.
        assert!(from_tpe.contains_key("learning_rate"));
        Ok(())
    }

    #[test]
    fn tpe_handles_a_constant_history_without_panicking() -> Result<()> {
        // Every observation identical: the KDE sigmas collapse to the floor. Must not divide by
        // zero, produce NaN, or loop forever.
        let space = full_space()?;
        let primary = ObjectiveSpec::minimize("loss");
        let params = {
            let mut rng = ChaCha8Rng::seed_from_u64(1);
            space.sample(&mut rng)
        };
        let history: Vec<Observation> = (0..20)
            .map(|_| Observation {
                params: params.clone(),
                value: 1.0,
                failed: false,
            })
            .collect();
        let mut sampler = TpeSampler::new(1);
        for _ in 0..20 {
            let proposal = sampler.propose(&space, &history, &primary)?;
            for (name, value) in &proposal {
                if let ParamValue::Float(v) = value {
                    assert!(v.is_finite(), "{name} is not finite: {v}");
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ storage type contracts

    #[test]
    fn trial_states_classify_terminality() {
        for state in [
            TrialState::Completed,
            TrialState::Failed,
            TrialState::Pruned,
        ] {
            assert!(state.is_terminal(), "{state:?} must be terminal");
            assert!(
                !state.needs_execution(),
                "{state:?} must not be re-executed"
            );
        }
        // `Running` has no outcome yet, and `Interrupted` has an outcome of "the process died
        // before it finished" — both must be (re-)executed. Treating `Interrupted` as final was
        // a real bug caught by `an_interrupted_trial_is_recovered_and_reexecuted_once`.
        for state in [TrialState::Running, TrialState::Interrupted] {
            assert!(!state.is_terminal(), "{state:?} must not be terminal");
            assert!(state.needs_execution(), "{state:?} must be re-executed");
        }
    }

    #[test]
    fn param_values_order_and_hash_consistently() -> Result<()> {
        // `MetricSet` and `ParamMap` are BTreeMaps, so `Ord` must be a real total order and
        // `Eq` must agree with `cmp`. Floats compare by `total_cmp`.
        let mut values = [
            ParamValue::Float(1.0),
            ParamValue::Float(-1.0),
            ParamValue::Int(5),
            ParamValue::Int(-5),
            ParamValue::Text("b".to_owned()),
            ParamValue::Text("a".to_owned()),
            ParamValue::Bool(false),
            ParamValue::Bool(true),
        ];
        values.sort();
        for window in values.windows(2) {
            assert!(window[0] <= window[1]);
            assert_eq!(
                window[0] == window[1],
                window[0].cmp(&window[1]) == Ordering::Equal
            );
        }
        assert_eq!(ParamValue::Float(1.0), ParamValue::Float(1.0));
        assert_ne!(ParamValue::Float(1.0), ParamValue::Int(1));
        let mut set = BTreeSet::new();
        set.insert(ParamValue::Float(0.1));
        assert!(set.contains(&ParamValue::Float(0.1)));
        Ok(())
    }

    #[test]
    fn integer_parameters_reject_negative_usize_reads() -> Result<()> {
        let space = SearchSpace::new()
            .param(ParamSpec::int("n", -5, -1))
            .validate()?;
        let mut spec = spec("negative", space);
        spec.max_configurations = 1;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        let report = study.run(|trial: &mut TrialRun<'_>| {
            assert!(trial.param_usize("n").is_err(), "negative usize accepted");
            assert!(trial.param_i64("n")?.is_negative());
            assert!(trial.param("missing").is_err());
            Ok(MetricSet::new().with("loss", 0.0))
        })?;
        assert_eq!(report.trials_in(TrialState::Completed).len(), 1);
        Ok(())
    }

    #[test]
    fn report_never_contains_a_param_its_condition_excluded() -> Result<()> {
        let mut spec = spec("report-cond", full_space()?);
        spec.max_configurations = 12;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        let report = study.run(quadratic)?;
        let mut saw_gate_true = false;
        let mut saw_gate_false = false;
        for trial in &report.trials {
            let optimizer = trial
                .params
                .get("optimizer")
                .and_then(ParamValue::as_text)
                .context("optimizer")?;
            let has_beta1 = trial.params.contains_key("beta1");
            assert_eq!(
                has_beta1,
                optimizer == "adam",
                "conditional leaked into report"
            );
            if has_beta1 {
                saw_gate_true = true;
            } else {
                saw_gate_false = true;
            }
        }
        assert!(saw_gate_true && saw_gate_false);
        Ok(())
    }

    #[test]
    fn retention_constraints_exclude_the_primary_winner_and_missing_metrics() -> Result<()> {
        let space = SearchSpace::new()
            .param(ParamSpec::categorical(
                "arm",
                [0_i64.into(), 1_i64.into(), 2_i64.into(), 3_i64.into()],
            ))
            .validate()?;
        let mut spec = StudySpec::new(
            "retention",
            space,
            vec![
                ObjectiveSpec::maximize("object"),
                ObjectiveSpec::maximize("text"),
            ],
        );
        spec.sampler = SamplerChoice::Grid(GridSampler::new());
        spec.pruner = PrunerChoice::None(NopPruner);
        spec.seeds = vec![31, 32];
        spec.max_configurations = 4;
        spec.constraints = vec![
            MetricConstraint::at_least("segmentation_delta_lower95", -0.02),
            MetricConstraint::at_least("packed_export", 1.),
        ];
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        let report = study.run(|trial: &mut TrialRun<'_>| {
            let arm = trial.param_i64("arm")?;
            let metrics = MetricSet::new()
                .with("object", 10. - arm as f64)
                .with("text", arm as f64)
                .with("packed_export", 1.);
            Ok(match arm {
                0 => metrics.with("segmentation_delta_lower95", -0.2),
                1 => metrics,
                2 if trial.seed() == 32 => metrics.with("segmentation_delta_lower95", -0.03),
                _ => metrics.with("segmentation_delta_lower95", -0.02),
            })
        })?;
        assert_eq!(
            report
                .unconstrained_best
                .context("descriptive best")?
                .config_index,
            0
        );
        assert_eq!(report.best.context("feasible best")?.config_index, 3);
        assert_eq!(report.best_trial.context("feasible trial")?.config_index, 3);
        assert_eq!(
            report
                .pareto
                .iter()
                .map(|p| p.config_index)
                .collect::<Vec<_>>(),
            vec![3]
        );
        assert!(report.config_feasibility[..3].iter().all(|f| !f.feasible));
        assert!(report.config_feasibility[3].feasible);
        assert!(
            report.config_feasibility[1]
                .reasons
                .iter()
                .any(|s| s.contains("missing constraint metric"))
        );
        // One failing seed excludes the pair even when its mean would meet the bound.
        assert!(
            report.config_feasibility[2]
                .reasons
                .iter()
                .any(|s| s.contains("seed 32"))
        );
        Ok(())
    }

    #[test]
    fn missing_objective_and_nonfinite_metrics_are_never_recommended() -> Result<()> {
        let mut spec = spec("nonfinite", full_space()?);
        spec.pruner = PrunerChoice::None(NopPruner);
        spec.max_configurations = 3;
        let mut study = Study::new(spec, Box::new(MemoryStorage::new()))?;
        let report = study.run(|trial: &mut TrialRun<'_>| {
            Ok(match trial.id() {
                0 => MetricSet::new().with("loss", f64::NAN),
                1 => MetricSet::new().with("loss", f64::INFINITY),
                _ => MetricSet::new().with("unrelated", 1.),
            })
        })?;
        assert_eq!(report.trials_in(TrialState::Failed).len(), 2);
        assert_eq!(report.trials_in(TrialState::Completed).len(), 1);
        assert!(report.best.is_none() && report.best_trial.is_none() && report.pareto.is_empty());
        assert!(
            report.trials.iter().take(2).all(|t| t.metrics.is_empty()
                && t.error.as_ref().is_some_and(|s| s.contains("nonfinite")))
        );
        assert!(report.trial_feasibility.iter().all(|f| !f.feasible));
        Ok(())
    }

    #[test]
    fn constraints_and_execution_identity_are_frozen_on_resume() -> Result<()> {
        let dir = scratch("resume-constraints");
        let mut base = spec("constraints", full_space()?);
        base.max_configurations = 1;
        base.constraints = vec![MetricConstraint::at_most("loss", 100.)];
        Study::new(base.clone(), Box::new(JsonFileStorage::new(&dir)))?.run(quadratic)?;
        let mut variants = Vec::new();
        let mut changed = base.clone();
        changed.constraints[0].bound = 101.;
        variants.push(changed);
        let mut changed = base.clone();
        changed.seed += 1;
        variants.push(changed);
        let mut changed = base.clone();
        changed.sampler = SamplerChoice::Grid(GridSampler::new());
        variants.push(changed);
        let mut changed = base.clone();
        changed.pruner = PrunerChoice::Median(MedianPruner::new(Direction::Minimize));
        variants.push(changed);
        for changed in variants {
            assert!(Study::new(changed, Box::new(JsonFileStorage::new(&dir))).is_err());
        }
        let first = fs::read(dir.join("constraints/trials.jsonl"))?;
        let report = Study::new(base, Box::new(JsonFileStorage::new(&dir)))?.run(quadratic)?;
        assert_eq!(first, fs::read(dir.join("constraints/trials.jsonl"))?);
        assert_eq!(report.journal.retried_trials, 0);
        let _ = fs::remove_dir_all(dir);
        Ok(())
    }

    #[test]
    fn invalid_constraints_and_duplicate_seeds_fail_before_execution() -> Result<()> {
        let mut invalid = spec("bad-constraint", full_space()?);
        invalid.constraints = vec![MetricConstraint::at_least("segmentation", f64::NAN)];
        assert!(Study::new(invalid, Box::new(MemoryStorage::new())).is_err());
        let mut invalid = spec("bad-seeds", full_space()?);
        invalid.seeds = vec![1, 1];
        assert!(Study::new(invalid, Box::new(MemoryStorage::new())).is_err());
        assert!(!MetricConstraint::at_least("x", 1.).satisfied_by(f64::NAN));
        assert!(MetricConstraint::at_most("x", 1.).satisfied_by(1.));
        Ok(())
    }

    #[test]
    fn altered_seed_parameters_and_replayed_proposals_are_rejected() -> Result<()> {
        for alter_all in [false, true] {
            let dir = scratch(if alter_all {
                "tamper-all"
            } else {
                "tamper-seed"
            });
            let mut spec = spec("tamper", full_space()?);
            spec.max_configurations = 1;
            spec.seeds = vec![1, 2];
            Study::new(spec.clone(), Box::new(JsonFileStorage::new(&dir)))?.run(quadratic)?;
            let path = dir.join("tamper/trials.jsonl");
            let mut rows: Vec<serde_json::Value> = fs::read_to_string(&path)?
                .lines()
                .map(serde_json::from_str)
                .collect::<std::result::Result<_, _>>()?;
            for row in &mut rows {
                if alter_all || row["seed_index"] == 1 {
                    row["params"]["learning_rate"] = serde_json::json!({"float":"0.000001"});
                }
            }
            let bytes = rows
                .iter()
                .map(serde_json::to_string)
                .collect::<std::result::Result<Vec<_>, _>>()?
                .join("\n")
                + "\n";
            fs::write(&path, bytes)?;
            let result = Study::new(spec, Box::new(JsonFileStorage::new(&dir)))
                .and_then(|mut s| s.run(quadratic));
            assert!(result.is_err());
            let error = format!("{:#}", result.err().context("expected rejection")?);
            assert!(
                error.contains(if alter_all {
                    "proposal replay"
                } else {
                    "seed rows disagree"
                }),
                "{error}"
            );
            let _ = fs::remove_dir_all(dir);
        }
        Ok(())
    }
}
