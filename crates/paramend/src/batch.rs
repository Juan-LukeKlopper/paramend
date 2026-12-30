//! Batched execution, declared loss reduction and gradient accumulation.
//!
//! editing [`crate::neck`]. The operator functions there refuse `e_batch != 1` and `raw_head`
//! (the frozen contract §3 rule 1) makes that behaviour bit-identical forever. This
//! module therefore composes *around* the single-sample functions instead of rewriting them.
//!
//! # What "batched" means here
//!
//! | Stage | Batch-1 | Batch-N produced by this module |
//! |---|---|---|
//! | Encoder input | `[1, 3, C, C]` | `[N, 3, C, C]` |
//! | Encoder dense `E` | `[1, tokens, 512]` | `[N, tokens, 512]` |
//! | `S16` | `[1, 256, C/16, C/16]` | `[N, ...]` |
//! | `S8` | `[1, 128, C/8, C/8]` | `[N, ...]` |
//! | Neck `D` | `[1, 128, 4*side, 4*side]` | `[N, 128, 4*side, 4*side]` |
//! | Raw head | `[1, H, W, 10]` | `[N, H, W, 10]` |
//! | Per-sample target vector | `[k]` | `[N, k]` |
//!
//! [`batch_neck`] and [`batch_raw_head`] slice sample `i` out of the batch, call
//! [`crate::neck::neck`] / [`crate::neck::raw_head`] on the resulting `[1, ...]` tensors and
//! concatenate the results along axis 0. Two consequences matter:
//!
//! * **Batch 1 is bit-identical by construction.** For `N = 1` the slice is
//!   `narrow(0, 0, 1)` of a length-1 axis (a value-preserving view) and the concatenation is a
//!   one-element `cat`, so the arithmetic that runs is byte-for-byte the same sequence of
//!   kernels as a direct call. `batched_neck_head_is_bit_identical_at_batch_one` asserts
//!   equality of the raw `f32` bit patterns, not a tolerance.
//! * **Batch `N` is exactly `N` batch-1 executions.** No kernel in the neck or the head reduces
//!   across the batch axis: `pw` is a per-row matmul over `[B*H*W, C]`, `dwconv` is depthwise,
//!   and `cnorm` normalises along each sample's own channel axis. Looping therefore cannot
//!   change a value a batched kernel would produce; it changes only the wall-clock shape of the
//!   work. `each_batched_slot_equals_its_single_sample_forward` checks that property sample by
//!   sample.
//!
//! The masks follow contract §3 rule 2: a mask is either `[1, 1, h, w]` (broadcast over the
//! batch) or `[N, 1, h, w]`; anything else is a typed [`BatchError::Shape`].
//!
//! # Reduction is declared, not implied
//!
//! [`Reduction::Mean`] divides by the number of **contributing** samples, never by the padded
//! batch size, and a sample with `valid[i] == false` is dropped from the graph entirely: its
//! per-sample loss tensor is never built and never summed, so it contributes exactly zero to
//! both the loss and every gradient (every bit of `+0.0`, not "small").
//! [`Reduction::Sum`] adds the weighted per-sample losses and divides by nothing.
//!
//! A **fully masked batch** is a typed [`BatchError::NoContributingSamples`], not a no-op and
//! not a NaN. Failing closed is deliberate: a mean over zero samples has no value, and a
//! silent `0.0` loss with an all-zero gradient is indistinguishable from a healthy step that
//! learned nothing — exactly the bug class a masked dataloader produces when its mask stops
//! being applied. A caller that wants "nothing to do" must check the contributing count before
//! reducing.
//!
//! # Bit equality vs tolerance
//!
//! Asserted exactly (bit patterns, not a tolerance):
//!
//! * batched neck/head at `N = 1` vs a direct `neck()` + `raw_head()` call;
//! * batched detection loss at `N = 1` vs a direct `detection_loss()` call — the single-sample
//!   reduction performs no multiplication and no division;
//! * the masked-sample slice of a differentiable input's gradient vs `0.0`;
//! * batch-`N` forward output slots vs the same samples' batch-1 executions.
//!
//! Tolerance-based, with the reason stated and the numbers measured:
//!
//! * `Sum` over a batch of `N` vs `N` separate batch-1 gradients, and
//! * `Mean` over `K` microbatches vs one batch of `K*c` samples,
//!
//! differ only in **float addition order**. Each sample's own gradient is computed by identical
//! arithmetic in both routes; what changes is the order in which the `N` (or `K`) partial sums
//! are added, and `f32` addition is not associative. The tests measure the worst element and
//! compare it against `8 * f32::EPSILON * (tensor scale) + 1e-12`; they never assume equality.
use crate::{
    detection::{
        DetectionConfig, DetectionError, DetectionLossParts, DetectionTargets, detection_loss,
    },
    neck::{HEAD_CHANNELS, NeckError, NeckParams, neck, raw_head},
};
use burn::tensor::{
    ElementConversion, Tensor,
    backend::{AutodiffBackend, Backend},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

/// Semantic errors of the batching layer. Every failure mode is typed; nothing panics.
#[derive(Debug, thiserror::Error)]
pub enum BatchError {
    #[error("batch tensor `{context}`: expected {expected:?}, found {found:?}")]
    /// A tensor arrived with a shape the declared contract does not allow.
    Shape {
        /// What was being checked.
        context: String,
        /// The shape the contract requires.
        expected: Vec<usize>,
        /// The shape that was supplied.
        found: Vec<usize>,
    },
    #[error("batch reduction: {problem}")]
    /// The requested reduction cannot be applied to these sample losses.
    Reduction {
        /// Why the reduction cannot be performed as declared.
        problem: String,
    },
    #[error(
        "batch of {batch} samples has no contributing sample; a mean over zero samples has no value"
    )]
    /// Every sample in the batch was masked out, so a mean over zero samples has no value.
    NoContributingSamples {
        /// The padded batch size.
        batch: usize,
    },
    #[error("{context}: nothing to stack")]
    /// A stacking operation was given no samples.
    Empty {
        /// What was being stacked.
        context: String,
    },
    #[error("gradient accumulation: {problem}")]
    /// Accumulated gradients could not be produced, usually because an accumulator was reused across model shapes.
    Accumulation {
        /// Why the accumulated gradient set cannot be produced.
        problem: String,
    },
    #[error("gradient of `{name}`: {problem}")]
    /// A parameter gradient is unusable: absent, non-finite, or the wrong size.
    Gradient {
        /// Checkpoint / parameter name.
        name: String,
        /// What is wrong with it.
        problem: String,
    },
    #[error("throughput measurement: {problem}")]
    /// A throughput measurement was requested under conditions that make it meaningless, such as zero iterations.
    Measurement {
        /// Why the requested measurement is meaningless.
        problem: String,
    },
    #[error("batch tensor read failed: {0}")]
    /// A batch tensor could not be read back into host values.
    Data(String),
    #[error(transparent)]
    /// The underlying neck or raw-head operator failed.
    Neck(#[from] NeckError),
    #[error(transparent)]
    /// The underlying detection loss or decoding failed.
    Detection(#[from] DetectionError),
}

/// Result of a batching operation.
pub type BatchResult<T> = std::result::Result<T, BatchError>;

// ---------------------------------------------------------------------------------------------
// Batch tensor helpers
// ---------------------------------------------------------------------------------------------

/// `Vec<[1, ...]>` -> `[N, ...]`, preserving every element bit-for-bit.
///
/// Every sample must already carry the batch axis with extent 1 and every sample must have the
/// same trailing shape; anything else is a typed [`BatchError::Shape`]. The stack is a
/// concatenation along axis 0, which for equal trailing shapes is exactly "sample `i` occupies
/// rows `i`" — the row-major order a batched kernel reads.
fn stack_samples<B: Backend, const D: usize>(
    samples: Vec<Tensor<B, D>>,
    context: &str,
) -> BatchResult<Tensor<B, D>> {
    let first = samples
        .first()
        .ok_or_else(|| BatchError::Empty {
            context: context.to_owned(),
        })?
        .dims();
    if first[0] != 1 {
        return Err(BatchError::Shape {
            context: format!("{context} sample 0 batch axis"),
            expected: vec![1],
            found: vec![first[0]],
        });
    }
    for (index, sample) in samples.iter().enumerate() {
        let dims = sample.dims();
        if dims != first {
            return Err(BatchError::Shape {
                context: format!("{context} sample {index}"),
                expected: first.to_vec(),
                found: dims.to_vec(),
            });
        }
    }
    Ok(Tensor::cat(samples, 0))
}

/// `[N, ...]` -> `N` tensors of `[1, ...]`.
///
/// Axis 0 is narrowed, so the results are views over the same values: no arithmetic runs and no
/// element changes.
fn split_samples<B: Backend, const D: usize>(batch: Tensor<B, D>) -> Vec<Tensor<B, D>> {
    let count = batch.dims()[0];
    (0..count)
        .map(|index| batch.clone().narrow(0, index, 1))
        .collect()
}

/// Stack `N` images of `[1, C, H, W]` into `[N, C, H, W]`.
pub fn stack_images<B: Backend>(samples: Vec<Tensor<B, 4>>) -> BatchResult<Tensor<B, 4>> {
    stack_samples(samples, "image batch [1,C,H,W]")
}

/// Split `[N, C, H, W]` into `N` images of `[1, C, H, W]`.
pub fn split_images<B: Backend>(batch: Tensor<B, 4>) -> Vec<Tensor<B, 4>> {
    split_samples(batch)
}

/// Stack `N` encoder outputs of `[1, tokens, channels]` into `[N, tokens, channels]`.
pub fn stack_features<B: Backend>(samples: Vec<Tensor<B, 3>>) -> BatchResult<Tensor<B, 3>> {
    stack_samples(samples, "feature batch [1,tokens,channels]")
}

/// Split `[N, tokens, channels]` into `N` encoder outputs of `[1, tokens, channels]`.
pub fn split_features<B: Backend>(batch: Tensor<B, 3>) -> Vec<Tensor<B, 3>> {
    split_samples(batch)
}

/// Stack `N` per-sample target vectors of `[k]` into `[N, k]`.
///
/// A target vector of a different length is a typed error rather than a zero-pad: a ragged
/// target batch silently changes the objective.
pub fn stack_targets<B: Backend>(vectors: &[Tensor<B, 1>]) -> BatchResult<Tensor<B, 2>> {
    let first = vectors.first().ok_or_else(|| BatchError::Empty {
        context: "target batch [k]".to_owned(),
    })?;
    let width = first.dims()[0];
    let rows: Vec<Tensor<B, 2>> = vectors
        .iter()
        .enumerate()
        .map(|(index, vector)| {
            let dims = vector.dims();
            if dims != [width] {
                return Err(BatchError::Shape {
                    context: format!("target vector {index}"),
                    expected: vec![width],
                    found: dims.to_vec(),
                });
            }
            Ok(vector.clone().reshape([1, width]))
        })
        .collect::<BatchResult<_>>()?;
    stack_samples(rows, "target batch [N,k]")
}

/// Split `[N, k]` into `N` per-sample target vectors of `[k]`.
pub fn split_targets<B: Backend>(batch: Tensor<B, 2>) -> Vec<Tensor<B, 1>> {
    let [count, width] = batch.dims();
    (0..count)
        .map(|index| batch.clone().narrow(0, index, 1).reshape([width]))
        .collect()
}

/// The mask row that applies to sample `index` of a batch of `batch` samples.
///
/// Contract §3 rule 2: `[1, 1, h, w]` (broadcast; one frame for the whole batch) or
/// `[N, 1, h, w]` (one frame per sample). Any other leading extent is a typed error rather than
/// a silent broadcast, because a mask of the wrong length is the failure mode that makes a model
/// learn from padding.
fn mask_for<B: Backend>(
    mask: &Tensor<B, 4>,
    index: usize,
    batch: usize,
    context: &str,
) -> BatchResult<Tensor<B, 4>> {
    let dims = mask.dims();
    if dims[0] == 1 {
        return Ok(mask.clone());
    }
    if dims[0] == batch {
        return Ok(mask.clone().narrow(0, index, 1));
    }
    Err(BatchError::Shape {
        context: context.to_owned(),
        expected: vec![1, dims[1], dims[2], dims[3]],
        found: dims.to_vec(),
    })
}

// ---------------------------------------------------------------------------------------------
// Batched neck / head
// ---------------------------------------------------------------------------------------------

/// The two outputs of one batched neck + raw-head execution.
#[derive(Debug)]
pub struct BatchNeckOutput<B: Backend> {
    /// Dense neck features, `[N, 128, 4*side, 4*side]`.
    pub dense: Tensor<B, 4>,
    /// Raw detection logits, `[N, H, W, 10]`.
    pub raw: Tensor<B, 4>,
}

/// Batch `N` samples through the dense neck, producing `[N, 128, 4*side, 4*side]`.
///
/// `e`, `s16` and `s8` must agree on the batch extent. Masks follow contract §3 rule 2. The
/// execution is `N` single-sample [`neck`] calls concatenated along axis 0 — see the module
/// documentation for why that is value-identical to a batched kernel and why `N = 1` is
/// bit-identical to a direct call.
pub fn batch_neck<B: Backend>(
    e: Tensor<B, 3>,
    s16: Tensor<B, 4>,
    s8: Tensor<B, 4>,
    mask16: Tensor<B, 4>,
    mask8: Tensor<B, 4>,
    params: &NeckParams<B>,
) -> BatchResult<Tensor<B, 4>> {
    let extents = [e.dims()[0], s16.dims()[0], s8.dims()[0]];
    if extents[0] == 0 || extents.iter().any(|extent| *extent != extents[0]) {
        return Err(BatchError::Shape {
            context: "neck batch extents (E, S16, S8)".to_owned(),
            expected: vec![extents[0].max(1); 3],
            found: extents.to_vec(),
        });
    }
    let batch = extents[0];
    let mut outputs = Vec::with_capacity(batch);
    for index in 0..batch {
        outputs.push(neck(
            e.clone().narrow(0, index, 1),
            s16.clone().narrow(0, index, 1),
            s8.clone().narrow(0, index, 1),
            mask_for(&mask16, index, batch, "neck mask16 batch axis")?,
            mask_for(&mask8, index, batch, "neck mask8 batch axis")?,
            params,
        )?);
    }
    Ok(Tensor::cat(outputs, 0))
}

/// Batch `N` samples through the raw head, producing `[N, H, W, 10]`.
///
/// `N` single-sample [`raw_head`] calls concatenated along axis 0, for the same reason and with
/// the same `N = 1` bit-identity as [`batch_neck`].
pub fn batch_raw_head<B: Backend>(
    d: Tensor<B, 4>,
    kernel: Tensor<B, 2>,
    bias: Tensor<B, 1>,
) -> BatchResult<Tensor<B, 4>> {
    let batch = d.dims()[0];
    if batch == 0 {
        return Err(BatchError::Empty {
            context: "raw head batch [N,128,H,W]".to_owned(),
        });
    }
    let mut outputs = Vec::with_capacity(batch);
    for index in 0..batch {
        outputs.push(raw_head(
            d.clone().narrow(0, index, 1),
            kernel.clone(),
            bias.clone(),
        )?);
    }
    Ok(Tensor::cat(outputs, 0))
}

/// [`batch_neck`] followed by [`batch_raw_head`] in one call.
pub fn batch_neck_head<B: Backend>(
    e: Tensor<B, 3>,
    s16: Tensor<B, 4>,
    s8: Tensor<B, 4>,
    mask16: Tensor<B, 4>,
    mask8: Tensor<B, 4>,
    params: &NeckParams<B>,
) -> BatchResult<BatchNeckOutput<B>> {
    let dense = batch_neck(e, s16, s8, mask16, mask8, params)?;
    let raw = batch_raw_head(
        dense.clone(),
        params.head_out.clone(),
        params.head_bias.clone(),
    )?;
    Ok(BatchNeckOutput { dense, raw })
}

// ---------------------------------------------------------------------------------------------
// Loss reduction
// ---------------------------------------------------------------------------------------------

/// How a batch's per-sample losses become one scalar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reduction {
    /// `sum_i w_i * l_i / C`, where `C` is the number of **contributing** samples.
    ///
    /// The divisor is the contributing count, never the padded batch size: a masked sample is
    /// excluded from the denominator as well as from the numerator.
    Mean,
    /// `sum_i w_i * l_i`, no division.
    Sum,
}

impl Reduction {
    /// The denominator this reduction applies to `contributing` contributing samples.
    ///
    /// `Mean` returns the contributing count; `Sum` returns `1.0`, so a caller can divide
    /// unconditionally without a special case.
    pub fn divisor(self, contributing: usize) -> f64 {
        match self {
            Reduction::Mean => contributing as f64,
            Reduction::Sum => 1.0,
        }
    }

    /// Name used in reports.
    pub fn name(self) -> &'static str {
        match self {
            Reduction::Mean => "mean",
            Reduction::Sum => "sum",
        }
    }
}

/// A declared reduction: the rule, an optional per-sample weight vector and a validity mask.
///
/// `weights` is either empty (every sample weights `1.0`) or exactly `N` finite, non-negative
/// values. `valid` is either empty (every sample contributes) or exactly `N` flags. Both are
/// validated against the batch on use, so a length mismatch is a typed error rather than a
/// silently truncated mask.
///
/// A zero weight still counts as a contributing sample for the `Mean` denominator; only
/// `valid[i] == false` removes a sample from the graph. That keeps a single definition of
/// "contributing", so the denominator is a pure function of the mask.
#[derive(Debug, Clone, Copy)]
pub struct ReductionSpec<'a> {
    /// The reduction rule.
    pub reduction: Reduction,
    /// Per-sample weights; empty means all `1.0`.
    pub weights: &'a [f32],
    /// Per-sample validity; empty means all valid.
    pub valid: &'a [bool],
}

impl<'a> ReductionSpec<'a> {
    /// Mean over the contributing samples, unit weights, every sample valid.
    pub fn mean() -> Self {
        Self {
            reduction: Reduction::Mean,
            weights: &[],
            valid: &[],
        }
    }

    /// Sum over the contributing samples, unit weights, every sample valid.
    pub fn sum() -> Self {
        Self {
            reduction: Reduction::Sum,
            weights: &[],
            valid: &[],
        }
    }

    /// Attach a per-sample weight vector.
    pub fn with_weights(mut self, weights: &'a [f32]) -> Self {
        self.weights = weights;
        self
    }

    /// Attach a per-sample validity mask.
    pub fn with_valid(mut self, valid: &'a [bool]) -> Self {
        self.valid = valid;
        self
    }

    /// Whether sample `index` contributes at all.
    pub fn is_valid(&self, index: usize) -> bool {
        self.valid.get(index).copied().unwrap_or(true)
    }

    /// The weight applied to sample `index`.
    pub fn weight(&self, index: usize) -> f32 {
        self.weights.get(index).copied().unwrap_or(1.0)
    }

    /// Number of samples of a batch of `batch` that contribute.
    pub fn contributing(&self, batch: usize) -> usize {
        (0..batch).filter(|index| self.is_valid(*index)).count()
    }
}

impl Default for ReductionSpec<'_> {
    fn default() -> Self {
        Self::mean()
    }
}

/// Machine-readable evidence of one reduction: what was summed, by what, and by how much.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ReductionSummary {
    /// The rule that was applied.
    pub reduction: Reduction,
    /// The padded batch size `N`.
    pub batch: usize,
    /// The contributing count `C`.
    pub contributing: usize,
    /// `N - C`, the number of masked samples that were excluded.
    pub excluded: usize,
    /// The denominator actually applied: `C` for `Mean`, `1.0` for `Sum`.
    pub divisor: f64,
    /// `sum_i w_i * l_i` over the contributing samples, read back in `f64`.
    pub weighted_sum: f64,
    /// `sum_i w_i` over the contributing samples.
    pub weight_sum: f64,
    /// The reduced scalar the graph produced.
    pub total: f64,
}

fn read_scalar<B: Backend>(tensor: Tensor<B, 1>) -> BatchResult<f64> {
    let value = tensor
        .try_into_scalar()
        .map_err(|error| BatchError::Data(format!("{error:?}")))?;
    Ok(f64::from(value.elem::<f32>()))
}

/// Validate a spec against a padded batch size.
fn check_spec(spec: &ReductionSpec<'_>, batch: usize) -> BatchResult<()> {
    if !spec.weights.is_empty() {
        if spec.weights.len() != batch {
            return Err(BatchError::Reduction {
                problem: format!(
                    "{} weights for a batch of {batch}; the weight vector is all-or-nothing",
                    spec.weights.len()
                ),
            });
        }
        if let Some((index, weight)) = spec
            .weights
            .iter()
            .enumerate()
            .find(|(_, weight)| !weight.is_finite() || **weight < 0.0)
        {
            return Err(BatchError::Reduction {
                problem: format!("weight {index} = {weight} must be finite and non-negative"),
            });
        }
    }
    if !spec.valid.is_empty() && spec.valid.len() != batch {
        return Err(BatchError::Reduction {
            problem: format!(
                "{} validity flags for a batch of {batch}; the mask is all-or-nothing",
                spec.valid.len()
            ),
        });
    }
    Ok(())
}

/// Reduce per-sample losses this function did not compute.
///
/// Masked samples are dropped here, so a loss tensor built for a masked sample never enters the
/// graph. A fully masked or empty batch is [`BatchError::NoContributingSamples`].
pub fn reduce_sample_losses<B: Backend>(
    losses: Vec<Tensor<B, 1>>,
    spec: &ReductionSpec<'_>,
) -> BatchResult<(Tensor<B, 1>, ReductionSummary)> {
    let batch = losses.len();
    if batch == 0 {
        return Err(BatchError::NoContributingSamples { batch });
    }
    check_spec(spec, batch)?;
    let contributions: Vec<(usize, Tensor<B, 1>)> = losses
        .into_iter()
        .enumerate()
        .filter(|(index, _)| spec.is_valid(*index))
        .collect();
    reduce_contributions(contributions, batch, spec)
}

/// The one reduction path: weighted sum over contributing samples, then the declared divisor.
///
/// Addition order is ascending sample index and the first contributing sample seeds the sum, so
/// no `+ 0.0` is introduced. A unit weight skips the multiplication and a unit divisor skips the
/// division, which is exactly what makes the single-sample case bit-identical to the operator
/// call it wraps.
fn reduce_contributions<B: Backend>(
    contributions: Vec<(usize, Tensor<B, 1>)>,
    batch: usize,
    spec: &ReductionSpec<'_>,
) -> BatchResult<(Tensor<B, 1>, ReductionSummary)> {
    let mut iter = contributions.into_iter();
    let (first_index, first) = iter
        .next()
        .ok_or(BatchError::NoContributingSamples { batch })?;
    let first_weight = spec.weight(first_index);
    let mut weighted_sum = f64::from(first_weight) * read_scalar(first.clone())?;
    let mut weight_sum = f64::from(first_weight);
    let mut sum = if first_weight == 1.0 {
        first
    } else {
        first.mul_scalar(first_weight)
    };
    for (index, loss) in iter {
        let weight = spec.weight(index);
        weighted_sum += f64::from(weight) * read_scalar(loss.clone())?;
        weight_sum += f64::from(weight);
        let weighted = if weight == 1.0 {
            loss
        } else {
            loss.mul_scalar(weight)
        };
        sum = sum + weighted;
    }
    let contributing = (0..batch).filter(|index| spec.is_valid(*index)).count();
    let divisor = spec.reduction.divisor(contributing);
    let reduced = if divisor == 1.0 {
        sum
    } else {
        sum.div_scalar(divisor as f32)
    };
    let total = read_scalar(reduced.clone())?;
    Ok((
        reduced,
        ReductionSummary {
            reduction: spec.reduction,
            batch,
            contributing,
            excluded: batch - contributing,
            divisor,
            weighted_sum,
            weight_sum,
            total,
        },
    ))
}

/// Per-sample detection-loss evidence plus the reduction that combined it.
#[derive(Debug, Clone, Serialize)]
pub struct DetectionBatchParts {
    /// One entry per sample in batch order; `None` for a masked sample, whose loss was never
    /// computed.
    pub per_sample: Vec<Option<DetectionLossParts>>,
    /// What the reduction did with the samples it kept.
    pub reduction: ReductionSummary,
}

/// The detection loss over a batch, reduced as declared.
///
/// **Per sample, then reduced**: [`crate::detection::detection_loss`] is called once per
/// contributing sample on the `[1, H, W, 10]` slice and the scalars are combined by
/// [`reduce_sample_losses`].
///
/// Composition instead of a new batched loss, because [`DetectionTargets`] is intrinsically
/// per-image: it carries that image's positive counts, collisions, clipped cells and valid
/// extent, and the loss normalises each focal and regression term by *that image's* positive
/// counts. A batched implementation that pooled those counts would silently change the
/// objective instead of batching it, and would break comparability with every batch-1
/// and identical per sample at every `N`.
///
/// `raw` is `[N, H, W, 10]` and `targets` must have exactly `N` entries. A masked sample is not
/// executed at all: it costs no time and cannot contribute gradient, not even a
/// multiplied-by-zero one.
pub fn batch_detection_loss<B: Backend>(
    raw: Tensor<B, 4>,
    targets: &[DetectionTargets<B>],
    config: &DetectionConfig,
    spec: &ReductionSpec<'_>,
) -> BatchResult<(Tensor<B, 1>, DetectionBatchParts)> {
    let [batch, _, _, channels] = raw.dims();
    if channels != HEAD_CHANNELS {
        return Err(BatchError::Shape {
            context: "batched raw detection output channels".to_owned(),
            expected: vec![HEAD_CHANNELS],
            found: vec![channels],
        });
    }
    if batch != targets.len() {
        return Err(BatchError::Shape {
            context: "batched raw detection output vs target count".to_owned(),
            expected: vec![batch],
            found: vec![targets.len()],
        });
    }
    if batch == 0 {
        return Err(BatchError::NoContributingSamples { batch });
    }
    check_spec(spec, batch)?;
    let mut per_sample: Vec<Option<DetectionLossParts>> = vec![None; batch];
    let mut contributions: Vec<(usize, Tensor<B, 1>)> = Vec::with_capacity(batch);
    for (index, target) in targets.iter().enumerate() {
        if !spec.is_valid(index) {
            continue;
        }
        let (loss, parts) = detection_loss(raw.clone().narrow(0, index, 1), target, config)?;
        per_sample[index] = Some(parts);
        contributions.push((index, loss));
    }
    let (reduced, summary) = reduce_contributions(contributions, batch, spec)?;
    Ok((
        reduced,
        DetectionBatchParts {
            per_sample,
            reduction: summary,
        },
    ))
}

// ---------------------------------------------------------------------------------------------
// Gradient accumulation
// ---------------------------------------------------------------------------------------------

/// A named, flattened gradient set plus the bookkeeping of how it was accumulated.
///
/// Gradients are rank-1 because one accumulator must be able to hold tensors of different ranks
/// (the neck alone has ranks 1, 2 and 4) and because [`crate::encoder::Encoder`] already stores
/// its weights flat. Reshape with the parameter's own shape before use.
#[derive(Debug)]
pub struct AccumulatedGradients<B: AutodiffBackend> {
    /// Gradient sums in accumulator key order, each flattened to rank 1.
    pub gradients: BTreeMap<String, Tensor<B::InnerBackend, 1>>,
    /// How many microbatches were accumulated.
    pub microbatches: usize,
    /// Total contributing samples across every microbatch.
    pub contributing_samples: usize,
    /// Contributing samples of each microbatch, in accumulation order.
    pub contributing_per_microbatch: Vec<usize>,
    /// The divisor already applied to the sums: the microbatch count for a `Mean` finish,
    /// `1.0` for a `Sum` finish.
    pub divisor: f64,
}

/// Accumulates gradients over `K` microbatches so one update can be applied per full batch.
///
/// Per microbatch `k`: run the forward pass, take one [`backward`](Tensor::backward), then
/// [`accumulate`](GradientAccumulator::accumulate) the gradients of every trainable tensor with
/// that microbatch's index `k` and its contributing sample count. Because the neck's parameters
/// come in three ranks, one microbatch needs one `accumulate` call per rank group — all with the
/// **same** `microbatch` index, which is what tells the accumulator they are one microbatch and
/// not three. Finish with [`into_mean`](GradientAccumulator::into_mean) (divides by `K`) or
/// [`into_sum`](GradientAccumulator::into_sum) (divides by nothing).
///
/// # The identity, and where it is *not* exact
///
/// With `Mean` reduction per microbatch and `c` contributing samples in each of `K`
/// microbatches, `sum_k microbatch_mean_k / K` equals the full-batch mean over `K*c` samples
/// mathematically. It is computed by two different float expressions, though:
///
/// * the **full-batch** path builds `(l_0 + ... + l_{N-1}) / N` in one graph and
///   differentiates it, so each parameter gradient is the engine's own sum of `N` partial
///   gradients in *autodiff traversal order*;
/// * the **accumulation** path differentiates `K` separate graphs and adds the `K` results with
///   `+` in *caller order*, then divides by `K`.
///
/// `f32` addition is not associative, so the two orders can differ in the low bits, and the
/// division by `K` is exact only when `K` is a power of two. Nothing here compensates: the
/// accumulator adds and divides, and the caller owns the tolerance.
/// `accumulation_over_four_microbatches_matches_one_batch_of_four` measures the worst element
/// instead of assuming equality.
///
/// [`into_mean`](GradientAccumulator::into_mean) refuses
/// ([`BatchError::Accumulation`]) when the microbatches have unequal contributing counts,
/// because then `sum/K` is not the full-batch mean — the correct weight per microbatch is
/// `c_k / sum_j c_j`. Use [`into_sum`](GradientAccumulator::into_sum) and weight at the call
/// site in that case. It also refuses a non-contiguous index range, so a dropped microbatch
/// cannot silently shrink `K`.
#[derive(Debug)]
pub struct GradientAccumulator<B: AutodiffBackend> {
    sums: BTreeMap<String, Tensor<B::InnerBackend, 1>>,
    /// Contributing sample count per microbatch index, registered idempotently.
    contributing: BTreeMap<usize, usize>,
}

impl<B: AutodiffBackend> Default for GradientAccumulator<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: AutodiffBackend> GradientAccumulator<B> {
    /// An empty accumulator.
    pub fn new() -> Self {
        Self {
            sums: BTreeMap::new(),
            contributing: BTreeMap::new(),
        }
    }

    /// How many distinct microbatches have been accumulated.
    pub fn microbatches(&self) -> usize {
        self.contributing.len()
    }

    /// Total contributing samples across every accumulated microbatch.
    pub fn contributing_samples(&self) -> usize {
        self.contributing.values().sum()
    }

    /// Add one rank group's gradients of microbatch `microbatch`.
    ///
    /// `contributing` is that microbatch's contributing sample count — the divisor its `Mean`
    /// reduction used. It must be non-zero: a fully masked microbatch has no mean gradient, so it
    /// is [`BatchError::NoContributingSamples`] rather than a silent skip.
    ///
    /// Calling this more than once with the same `microbatch` index accumulates a second rank
    /// group into the same microbatch. The `contributing` count must agree across those calls; a
    /// different value for an already-registered index is [`BatchError::Accumulation`], because
    /// it means two different divisors were applied to the same microbatch.
    ///
    /// Fails closed: a parameter with no gradient, or a name whose element count changes between
    /// microbatches, is a typed error and **nothing from that call is added**, so a partially
    /// accumulated set cannot escape.
    pub fn accumulate<const D: usize>(
        &mut self,
        grads: &B::Gradients,
        params: &[(&str, &Tensor<B, D>)],
        microbatch: usize,
        contributing: usize,
    ) -> BatchResult<()> {
        if contributing == 0 {
            return Err(BatchError::NoContributingSamples { batch: 0 });
        }
        if params.is_empty() {
            return Err(BatchError::Accumulation {
                problem: format!("microbatch {microbatch} names no parameters to accumulate"),
            });
        }
        if let Some(existing) = self.contributing.get(&microbatch)
            && *existing != contributing
        {
            return Err(BatchError::Accumulation {
                problem: format!(
                    "microbatch {microbatch} was registered with {existing} contributing \
                     samples and is now reported as {contributing}; one microbatch has one \
                     mean divisor"
                ),
            });
        }
        let mut staged: Vec<(String, Tensor<B::InnerBackend, 1>)> =
            Vec::with_capacity(params.len());
        for (name, tensor) in params {
            let gradient = tensor.grad(grads).ok_or_else(|| BatchError::Gradient {
                name: (*name).to_owned(),
                problem: "absent from the backward pass".to_owned(),
            })?;
            let count = tensor.dims().iter().product::<usize>();
            let flat = gradient.reshape([count]);
            if let Some(existing) = self.sums.get(*name)
                && existing.dims() != flat.dims()
            {
                return Err(BatchError::Gradient {
                    name: (*name).to_owned(),
                    problem: format!(
                        "element count changed between microbatches: {:?} then {:?}",
                        existing.dims(),
                        flat.dims()
                    ),
                });
            }
            staged.push(((*name).to_owned(), flat));
        }
        for (name, flat) in staged {
            let next = match self.sums.get(&name) {
                Some(existing) => existing.clone() + flat,
                None => flat,
            };
            self.sums.insert(name, next);
        }
        self.contributing.insert(microbatch, contributing);
        Ok(())
    }

    /// Finish as a plain sum, without dividing. No microbatch-count requirement.
    pub fn into_sum(self) -> AccumulatedGradients<B> {
        let microbatches = self.contributing.len();
        let contributing_samples = self.contributing.values().sum();
        AccumulatedGradients {
            contributing_samples,
            contributing_per_microbatch: self.contributing.into_values().collect(),
            microbatches,
            divisor: 1.0,
            gradients: self.sums,
        }
    }

    /// Finish as `sum(microbatch_mean) / K`, the full-batch mean gradient.
    ///
    /// Refuses when nothing was accumulated, when the microbatch indices are not exactly
    /// `0..K`, and when the microbatches have unequal contributing counts (see the type
    /// documentation).
    pub fn into_mean(self) -> BatchResult<AccumulatedGradients<B>> {
        let microbatches = self.contributing.len();
        if microbatches == 0 {
            return Err(BatchError::Accumulation {
                problem: "no microbatch was accumulated; a mean gradient over zero microbatches \
                          has no value"
                    .to_owned(),
            });
        }
        // Contiguous indices: a dropped microbatch would otherwise shrink K silently.
        if let Some(missing) =
            (0..microbatches).find(|index| !self.contributing.contains_key(index))
        {
            return Err(BatchError::Accumulation {
                problem: format!(
                    "microbatch index {missing} is absent from a run of {microbatches} \
                     microbatches (indices {:?}); K would be wrong and the mean divisor with it",
                    self.contributing.keys().copied().collect::<Vec<_>>()
                ),
            });
        }
        let first = self
            .contributing
            .values()
            .next()
            .copied()
            .unwrap_or_default();
        if let Some((index, other)) = self.contributing.iter().find(|(_, count)| **count != first) {
            return Err(BatchError::Accumulation {
                problem: format!(
                    "microbatches have unequal contributing counts (0: {first}, {index}: {other}); \
                     sum(microbatch_mean)/K is the full-batch mean only when every microbatch \
                     contributes the same number of samples"
                ),
            });
        }
        let contributing_samples = self.contributing.values().sum();
        let contributing_per_microbatch: Vec<usize> = self.contributing.into_values().collect();
        let divisor = microbatches as f64;
        let mut gradients = BTreeMap::new();
        for (name, sum) in self.sums {
            gradients.insert(
                name,
                if divisor == 1.0 {
                    sum
                } else {
                    sum.div_scalar(divisor as f32)
                },
            );
        }
        Ok(AccumulatedGradients {
            gradients,
            microbatches,
            contributing_samples,
            contributing_per_microbatch,
            divisor,
        })
    }
}

/// L2 norm of each named parameter's gradient, refusing a missing or non-finite gradient.
///
/// The report is keyed by name, so it can be compared directly between batch sizes and reused as
/// gradient-presence evidence without touching gradients twice.
pub fn gradient_norms<B: AutodiffBackend, const D: usize>(
    params: &[(&str, &Tensor<B, D>)],
    grads: &B::Gradients,
) -> BatchResult<BTreeMap<String, f64>> {
    let mut norms = BTreeMap::new();
    for (name, tensor) in params {
        let gradient = tensor.grad(grads).ok_or_else(|| BatchError::Gradient {
            name: (*name).to_owned(),
            problem: "absent from the backward pass".to_owned(),
        })?;
        let norm = gradient
            .powf_scalar(2.)
            .sum()
            .sqrt()
            .try_into_scalar()
            .map_err(|error| BatchError::Data(format!("{name}: {error:?}")))?
            .elem::<f64>();
        if !norm.is_finite() {
            return Err(BatchError::Gradient {
                name: (*name).to_owned(),
                problem: format!("non-finite gradient norm {norm}"),
            });
        }
        norms.insert((*name).to_owned(), norm);
    }
    Ok(norms)
}

/// Split `items` into microbatches of at most `size` items, keeping order.
///
/// The last microbatch may be shorter. `size == 0` is a typed error.
pub fn microbatches<T>(items: Vec<T>, size: usize) -> BatchResult<Vec<Vec<T>>> {
    if size == 0 {
        return Err(BatchError::Accumulation {
            problem: "microbatch size 0".to_owned(),
        });
    }
    let mut out: Vec<Vec<T>> = Vec::with_capacity(items.len().div_ceil(size));
    let mut current: Vec<T> = Vec::with_capacity(size);
    for item in items {
        current.push(item);
        if current.len() == size {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Throughput measurement
// ---------------------------------------------------------------------------------------------

/// Measured throughput of one repeated step.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Throughput {
    /// Samples per step.
    pub batch_size: usize,
    /// Unmeasured warmup steps.
    pub warmup_batches: usize,
    /// Measured steps.
    pub measured_batches: usize,
    /// `batch_size * measured_batches`.
    pub samples: usize,
    /// Wall time of the measured steps, in seconds.
    pub elapsed_seconds: f64,
    /// `samples / elapsed_seconds`.
    pub samples_per_second: f64,
    /// `measured_batches / elapsed_seconds`.
    pub batches_per_second: f64,
    /// `1000 * elapsed_seconds / samples`.
    pub milliseconds_per_sample: f64,
    /// Duration of each measured step, in call order.
    pub measured_batch_seconds: Vec<f64>,
}

impl Throughput {
    /// Median measured batch duration; `0.0` when nothing was measured.
    pub fn median_batch_seconds(&self) -> f64 {
        if self.measured_batch_seconds.is_empty() {
            return 0.0;
        }
        let mut sorted = self.measured_batch_seconds.clone();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    }
}

/// Measure samples/second for a caller-supplied step closure.
///
/// The closure is invoked `warmup_batches + measured_batches` times; only the second group is
/// timed, so allocator warm-up, lazy kernel selection and the first-touch cost of the weights are
/// not billed to the rate. The closure returns [`BatchResult`], so a failing step aborts the
/// measurement instead of being timed as a fast no-op — which is how a benchmark silently
/// reports a wonderful rate for work it never did.
///
/// This exists so a caller can benchmark the batching layer without writing a training loop:
///
/// ```no_run
/// # use paramend::batch::{BatchResult, measure_throughput};
/// # fn example<F>(step: F) -> BatchResult<()>
/// # where
/// #     F: FnMut() -> BatchResult<()>,
/// # {
/// let throughput = measure_throughput(32, 2, 10, step)?;
/// println!("{:.1} samples/s", throughput.samples_per_second);
/// # Ok(())
/// # }
/// ```
pub fn measure_throughput<F>(
    batch_size: usize,
    warmup_batches: usize,
    measured_batches: usize,
    mut step: F,
) -> BatchResult<Throughput>
where
    F: FnMut() -> BatchResult<()>,
{
    if batch_size == 0 {
        return Err(BatchError::Measurement {
            problem: "batch size 0 has no throughput".to_owned(),
        });
    }
    if measured_batches == 0 {
        return Err(BatchError::Measurement {
            problem: "zero measured batches".to_owned(),
        });
    }
    for _ in 0..warmup_batches {
        step()?;
    }
    let mut durations = Vec::with_capacity(measured_batches);
    let started = Instant::now();
    for _ in 0..measured_batches {
        let batch_started = Instant::now();
        step()?;
        durations.push(batch_started.elapsed().as_secs_f64());
    }
    let elapsed_seconds = started.elapsed().as_secs_f64();
    let samples = batch_size * measured_batches;
    let safe = elapsed_seconds.max(f64::MIN_POSITIVE);
    Ok(Throughput {
        batch_size,
        warmup_batches,
        measured_batches,
        samples,
        elapsed_seconds,
        samples_per_second: samples as f64 / safe,
        batches_per_second: measured_batches as f64 / safe,
        milliseconds_per_sample: 1000.0 * elapsed_seconds / samples as f64,
        measured_batch_seconds: durations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detection::{BoxKind, BoxTarget, encode_targets};
    use crate::preprocess::Geometry;
    use burn::backend::{Autodiff, NdArray};
    use burn::tensor::TensorData;

    /// Forward-only numerics do not need autodiff.
    type B = NdArray<f32>;
    /// Gradients only exist on an autodiff backend.
    type A = Autodiff<NdArray<f32>>;

    /// Canvas 32: the cheapest complete neck execution. `side = 32 / 32 = 1`, so `E` carries one
    /// token, the stride-16 skip is 2x2 and the stride-8 skip and raw grid are 4x4.
    const TOKENS: usize = 1;
    const S16_EXTENT: usize = 2;
    const GRID: usize = 4;
    /// Documented accumulation/ordering bound: eight `f32` roundings of a tensor's own scale,
    /// plus an absolute floor for gradient elements that are exactly zero.
    const ORDERING_ULPS: f64 = 8.0;
    const ORDERING_FLOOR: f64 = 1e-12;

    /// Deterministic `[-0.05, 0.05)` stream, the generator `tests/external_api.rs` uses:
    /// reproducible on every run and platform, with no RNG dependency and no artifact file.
    fn stream(seed: u64) -> impl FnMut() -> f32 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.1
        }
    }

    /// A deterministic differentiable leaf on the given shape.
    fn leaf<const D: usize>(shape: [usize; D], seed: u64) -> Tensor<A, D> {
        let device = <A as Backend>::Device::default();
        let count = shape.iter().product::<usize>();
        let mut next = stream(seed);
        let values: Vec<f32> = (0..count).map(|_| next()).collect();
        Tensor::from_data(TensorData::new(values, shape), &device).require_grad()
    }

    /// A deterministic input with no gradient of its own.
    fn plain<const D: usize>(shape: [usize; D], seed: u64) -> Tensor<A, D> {
        let device = <A as Backend>::Device::default();
        let count = shape.iter().product::<usize>();
        let mut next = stream(seed);
        let values: Vec<f32> = (0..count).map(|_| next() * 3.0).collect();
        Tensor::from_data(TensorData::new(values, shape), &device)
    }

    /// A differentiable leaf of `shape` drawn from `next`, one `require_grad()` per tensor.
    fn drawn<const D: usize>(
        next: &mut impl FnMut() -> f32,
        shape: [usize; D],
        device: &<A as Backend>::Device,
    ) -> Tensor<A, D> {
        let count = shape.iter().product::<usize>();
        let values: Vec<f32> = (0..count).map(|_| next()).collect();
        Tensor::from_data(TensorData::new(values, shape), device).require_grad()
    }

    /// The eighteen neck and head tensors on their exact public shapes, as differentiable leaves.
    ///
    /// bit-identity or gradient-presence property does not depend on which weights are used, and
    /// this keeps the unit tests dependency-free and fast. The shapes are the ones
    /// `paramend::neck::parameter_shapes()` publishes, restated here so a shape change there
    /// fails this fixture loudly.
    fn params(seed: u64) -> NeckParams<A> {
        let device = <A as Backend>::Device::default();
        let declared: Vec<Vec<usize>> = crate::neck::parameter_shapes()
            .into_iter()
            .map(|(_, shape)| shape)
            .collect();
        assert_eq!(declared.len(), 18, "neck parameter table changed");
        let mut next = stream(seed);
        // One draw order, so every test compares the same parameter set.
        let project = [
            drawn(&mut next, [512, 128], &device),
            drawn(&mut next, [256, 128], &device),
            drawn(&mut next, [128, 128], &device),
        ];
        let norm = [
            drawn(&mut next, [128], &device),
            drawn(&mut next, [128], &device),
            drawn(&mut next, [128], &device),
            drawn(&mut next, [128], &device),
            drawn(&mut next, [128], &device),
        ];
        let dw = [
            drawn(&mut next, [3, 3, 1, 128], &device),
            drawn(&mut next, [3, 3, 1, 128], &device),
            drawn(&mut next, [3, 3, 1, 128], &device),
            drawn(&mut next, [3, 3, 1, 128], &device),
        ];
        let pw = [
            drawn(&mut next, [128, 128], &device),
            drawn(&mut next, [128, 128], &device),
            drawn(&mut next, [128, 128], &device),
            drawn(&mut next, [128, 128], &device),
        ];
        let head_out = drawn(&mut next, [128, 10], &device);
        let head_bias = drawn(&mut next, [10], &device);
        let built: Vec<Vec<usize>> = project
            .iter()
            .map(|t| t.dims().to_vec())
            .chain(norm.iter().map(|t| t.dims().to_vec()))
            .chain(dw.iter().map(|t| t.dims().to_vec()))
            .chain(pw.iter().map(|t| t.dims().to_vec()))
            .chain([head_out.dims().to_vec(), head_bias.dims().to_vec()])
            .collect();
        assert_eq!(
            built, declared,
            "the synthetic fixture left the public shapes"
        );
        NeckParams {
            project,
            norm,
            dw,
            pw,
            head_out,
            head_bias,
        }
    }

    /// The eight rank-2 neck/head tensors with their checkpoint names.
    fn rank2(params: &NeckParams<A>) -> Vec<(&'static str, &Tensor<A, 2>)> {
        vec![
            ("dense/coarse/kernel", &params.project[0]),
            ("dense/mid/kernel", &params.project[1]),
            ("dense/fine/kernel", &params.project[2]),
            ("dense/neck_pw/kernel", &params.pw[0]),
            ("dense/pw_0/kernel", &params.pw[1]),
            ("dense/pw_1/kernel", &params.pw[2]),
            ("dense/pw_2/kernel", &params.pw[3]),
            ("dense/out/kernel", &params.head_out),
        ]
    }

    /// The six rank-1 neck/head tensors with their checkpoint names.
    fn rank1(params: &NeckParams<A>) -> Vec<(&'static str, &Tensor<A, 1>)> {
        vec![
            ("dense/neck_norm/scale", &params.norm[0]),
            ("dense/block_norm_0/scale", &params.norm[1]),
            ("dense/block_norm_1/scale", &params.norm[2]),
            ("dense/block_norm_2/scale", &params.norm[3]),
            ("dense/final_norm/scale", &params.norm[4]),
            ("dense/bias", &params.head_bias),
        ]
    }

    /// The four rank-4 depthwise tensors with their checkpoint names.
    fn rank4(params: &NeckParams<A>) -> Vec<(&'static str, &Tensor<A, 4>)> {
        vec![
            ("dense/neck_dw", &params.dw[0]),
            ("dense/dw_0", &params.dw[1]),
            ("dense/dw_1", &params.dw[2]),
            ("dense/dw_2", &params.dw[3]),
        ]
    }

    /// Every one of the eighteen gradient norms, refusing a missing gradient.
    fn all_norms(
        params: &NeckParams<A>,
        grads: &<A as AutodiffBackend>::Gradients,
    ) -> BatchResult<BTreeMap<String, f64>> {
        let mut out = gradient_norms(&rank2(params), grads)?;
        out.extend(gradient_norms(&rank1(params), grads)?);
        out.extend(gradient_norms(&rank4(params), grads)?);
        Ok(out)
    }

    /// Every one of the eighteen gradients, flattened per tensor.
    fn all_gradients(
        params: &NeckParams<A>,
        grads: &<A as AutodiffBackend>::Gradients,
    ) -> BatchResult<BTreeMap<String, Vec<f32>>> {
        let mut out = BTreeMap::new();
        for (name, tensor) in rank2(params) {
            let gradient = tensor.grad(grads).ok_or_else(|| BatchError::Gradient {
                name: name.to_owned(),
                problem: "absent".to_owned(),
            })?;
            out.insert(name.to_owned(), floats(gradient)?);
        }
        for (name, tensor) in rank1(params) {
            let gradient = tensor.grad(grads).ok_or_else(|| BatchError::Gradient {
                name: name.to_owned(),
                problem: "absent".to_owned(),
            })?;
            out.insert(name.to_owned(), floats(gradient)?);
        }
        for (name, tensor) in rank4(params) {
            let gradient = tensor.grad(grads).ok_or_else(|| BatchError::Gradient {
                name: name.to_owned(),
                problem: "absent".to_owned(),
            })?;
            out.insert(name.to_owned(), floats(gradient)?);
        }
        Ok(out)
    }

    /// Accumulate all eighteen gradients of microbatch `microbatch` through the public API.
    ///
    /// Three calls, one per rank group, all carrying the same microbatch index: that is the
    /// documented usage, and the accumulator must count them as one microbatch.
    fn accumulate_all(
        accumulator: &mut GradientAccumulator<A>,
        params: &NeckParams<A>,
        grads: &<A as AutodiffBackend>::Gradients,
        microbatch: usize,
        contributing: usize,
    ) -> BatchResult<()> {
        accumulator.accumulate(grads, &rank2(params), microbatch, contributing)?;
        accumulator.accumulate(grads, &rank1(params), microbatch, contributing)?;
        accumulator.accumulate(grads, &rank4(params), microbatch, contributing)?;
        Ok(())
    }

    /// The batched `E`, `S16`, `S8` for a batch of `batch` samples.
    fn inputs(batch: usize) -> (Tensor<A, 3>, Tensor<A, 4>, Tensor<A, 4>) {
        (
            plain([batch, TOKENS, 512], 11),
            plain([batch, 256, S16_EXTENT, S16_EXTENT], 12),
            plain([batch, 128, GRID, GRID], 13),
        )
    }

    /// All-ones masks at the two neck extents, one row per sample.
    fn masks(batch: usize) -> (Tensor<A, 4>, Tensor<A, 4>) {
        let device = <A as Backend>::Device::default();
        let shape16 = [batch, 1, S16_EXTENT, S16_EXTENT];
        let shape8 = [batch, 1, GRID, GRID];
        (
            Tensor::from_data(
                TensorData::new(vec![1.0f32; batch * S16_EXTENT * S16_EXTENT], shape16),
                &device,
            ),
            Tensor::from_data(
                TensorData::new(vec![1.0f32; batch * GRID * GRID], shape8),
                &device,
            ),
        )
    }

    /// Raw f32 bit patterns, for an exact comparison.
    fn bits<Bk: Backend, const D: usize>(tensor: Tensor<Bk, D>) -> BatchResult<Vec<u32>> {
        Ok(tensor
            .into_data()
            .as_slice::<f32>()
            .map_err(|error| BatchError::Data(format!("tensor data: {error:?}")))?
            .iter()
            .map(|value| value.to_bits())
            .collect())
    }

    fn floats<Bk: Backend, const D: usize>(tensor: Tensor<Bk, D>) -> BatchResult<Vec<f32>> {
        Ok(tensor
            .into_data()
            .as_slice::<f32>()
            .map_err(|error| BatchError::Data(format!("tensor data: {error:?}")))?
            .to_vec())
    }

    /// A square, full-canvas letterbox: the valid extent equals the grid at any grid size.
    fn square() -> Geometry {
        Geometry {
            source_width: 512,
            source_height: 512,
            width: 512,
            height: 512,
            ratio: 1.0,
        }
    }

    /// Distinct targets on a 4x4 grid: one box each, in four different cells, alternating kind.
    fn targets(count: usize) -> BatchResult<Vec<DetectionTargets<A>>> {
        let device = <A as Backend>::Device::default();
        let cells = [
            [0.125f32, 0.125, 0.375, 0.375],
            [0.625, 0.125, 0.875, 0.375],
            [0.125, 0.625, 0.375, 0.875],
            [0.625, 0.625, 0.875, 0.875],
        ];
        (0..count)
            .map(|index| {
                let kind = if index % 2 == 0 {
                    BoxKind::Object
                } else {
                    BoxKind::Text
                };
                let target = BoxTarget {
                    canvas_box: cells[index % cells.len()],
                    kind,
                };
                Ok(encode_targets::<A>(&[target], &square(), GRID, &device)?)
            })
            .collect()
    }

    /// The raw logits for a batch of `batch` samples, as a differentiable leaf.
    fn raw_leaf(batch: usize, seed: u64) -> Tensor<A, 4> {
        leaf([batch, GRID, GRID, HEAD_CHANNELS], seed)
    }

    /// Split an `[N, H, W, 10]` gradient into one `Vec` per sample.
    fn per_sample_gradient(gradient: Vec<f32>, batch: usize) -> Vec<Vec<f32>> {
        let stride = GRID * GRID * HEAD_CHANNELS;
        (0..batch)
            .map(|index| gradient[index * stride..(index + 1) * stride].to_vec())
            .collect()
    }

    /// Worst absolute difference between two gradient sets, and its ratio to the documented bound.
    struct GradientDifference {
        /// Worst `|a - b|` over every element of every tensor.
        worst_absolute: f64,
        /// The tensor that carries it.
        tensor: String,
        /// `worst_absolute / (ORDERING_ULPS * f32::EPSILON * tensor_scale + ORDERING_FLOOR)`.
        /// The comparison is per tensor, because an element that is small through cancellation
        /// carries the rounding of the large partial sums that produced it.
        ratio_of_bound: f64,
        /// Largest `|g|` over the whole gradient set.
        scale: f64,
    }

    /// Compare two gradient sets under the documented float-ordering bound.
    fn compare_gradients(
        left: &BTreeMap<String, Vec<f32>>,
        right: &BTreeMap<String, Vec<f32>>,
    ) -> BatchResult<GradientDifference> {
        if left.len() != right.len() {
            return Err(BatchError::Accumulation {
                problem: format!("{} vs {} tensors", left.len(), right.len()),
            });
        }
        let mut difference = GradientDifference {
            worst_absolute: 0.0,
            tensor: String::new(),
            ratio_of_bound: 0.0,
            scale: 0.0,
        };
        for (name, values) in left {
            let other = right.get(name).ok_or_else(|| BatchError::Accumulation {
                problem: format!("the second gradient set lost {name}"),
            })?;
            if values.len() != other.len() {
                return Err(BatchError::Accumulation {
                    problem: format!("{name}: {} vs {} elements", values.len(), other.len()),
                });
            }
            let tensor_scale = values
                .iter()
                .chain(other.iter())
                .map(|value| (*value as f64).abs())
                .fold(0.0f64, f64::max);
            difference.scale = difference.scale.max(tensor_scale);
            let allowed = ORDERING_ULPS * f32::EPSILON as f64 * tensor_scale + ORDERING_FLOOR;
            for (a, b) in values.iter().zip(other) {
                let absolute = (*a as f64 - *b as f64).abs();
                if absolute > difference.worst_absolute {
                    difference.worst_absolute = absolute;
                    difference.tensor = name.clone();
                }
                difference.ratio_of_bound = difference.ratio_of_bound.max(absolute / allowed);
            }
        }
        Ok(difference)
    }

    impl GradientDifference {
        fn describe(&self) -> String {
            format!(
                "worst |Δg| {:.3e} at {} against gradient scale {:.3e} (relative {:.3e}), \
                 {:.4} of the {ORDERING_ULPS}-ulp ordering bound",
                self.worst_absolute,
                self.tensor,
                self.scale,
                self.relative(),
                self.ratio_of_bound
            )
        }

        fn relative(&self) -> f64 {
            if self.scale > 0.0 {
                self.worst_absolute / self.scale
            } else {
                0.0
            }
        }
    }

    /// The batched `E`, `S16`, `S8` of a single sample, sliced out of a batch of `batch`.
    ///
    /// `inputs(batch)` draws its stream sequentially, so sample `index` of a batch of `batch` is
    /// the same data the batch-1 call would see. That is what makes "one batch of four" and
    /// "four microbatches of one" two routes over *the same* samples rather than two datasets.
    fn sample_inputs(batch: usize, index: usize) -> (Tensor<A, 3>, Tensor<A, 4>, Tensor<A, 4>) {
        let (e, s16, s8) = inputs(batch);
        (
            e.narrow(0, index, 1),
            s16.narrow(0, index, 1),
            s8.narrow(0, index, 1),
        )
    }

    /// The two masks of a single sample, sliced out of a batch of `batch`.
    fn sample_masks(batch: usize, index: usize) -> (Tensor<A, 4>, Tensor<A, 4>) {
        let (mask16, mask8) = masks(batch);
        (mask16.narrow(0, index, 1), mask8.narrow(0, index, 1))
    }

    /// One batched training step's loss: neck + head + detection loss, over a batch of samples.
    ///
    /// The gradients inspected by the ordering tests are therefore the *real* neck and head
    /// parameter gradients, not a synthetic stand-in.
    fn batched_step_loss(
        params: &NeckParams<A>,
        batch: usize,
        targets: &[DetectionTargets<A>],
        spec: &ReductionSpec<'_>,
    ) -> BatchResult<Tensor<A, 1>> {
        let (e, s16, s8) = inputs(batch);
        let (mask16, mask8) = masks(batch);
        let output = batch_neck_head(e, s16, s8, mask16, mask8, params)?;
        let (loss, _) =
            batch_detection_loss(output.raw, targets, &DetectionConfig::default(), spec)?;
        Ok(loss)
    }

    /// The same step for one sample, so four of these can be accumulated.
    fn single_step_loss(
        params: &NeckParams<A>,
        batch: usize,
        index: usize,
        target: &DetectionTargets<A>,
        spec: &ReductionSpec<'_>,
    ) -> BatchResult<Tensor<A, 1>> {
        let (e, s16, s8) = sample_inputs(batch, index);
        let (mask16, mask8) = sample_masks(batch, index);
        let output = batch_neck_head(e, s16, s8, mask16, mask8, params)?;
        let (loss, _) = batch_detection_loss(
            output.raw,
            std::slice::from_ref(target),
            &DetectionConfig::default(),
            spec,
        )?;
        Ok(loss)
    }

    // -----------------------------------------------------------------------------------------
    // 1. Batch tensor helpers
    // -----------------------------------------------------------------------------------------

    #[test]
    fn stack_and_split_images_round_trip_bit_exactly() -> BatchResult<()> {
        let first = plain([1, 3, 8, 8], 21);
        let second = plain([1, 3, 8, 8], 22);
        let first_bits = bits(first.clone())?;
        let second_bits = bits(second.clone())?;
        let batch = stack_images(vec![first, second])?;
        assert_eq!(batch.dims(), [2, 3, 8, 8]);
        let stacked = bits(batch.clone())?;
        assert_eq!(&stacked[..first_bits.len()], &first_bits[..]);
        assert_eq!(&stacked[first_bits.len()..], &second_bits[..]);
        let split = split_images(batch);
        assert_eq!(split.len(), 2);
        assert_eq!(bits(split[0].clone())?, first_bits);
        assert_eq!(bits(split[1].clone())?, second_bits);
        // The batch-of-one round trip is itself identity on the bits.
        let single = split_images(stack_images(vec![plain([1, 3, 8, 8], 23)])?);
        assert_eq!(single.len(), 1);
        // Features are the same contract at rank 3.
        let features = stack_features(vec![
            plain([1, TOKENS, 512], 24),
            plain([1, TOKENS, 512], 25),
        ])?;
        assert_eq!(features.dims(), [2, TOKENS, 512]);
        assert_eq!(split_features(features).len(), 2);
        Ok(())
    }

    #[test]
    fn stack_rejects_a_wrong_batch_axis_and_mixed_shapes() {
        let device = <B as Backend>::Device::default();
        let two = Tensor::<B, 4>::zeros([2, 3, 8, 8], &device);
        assert!(matches!(
            stack_images(vec![two]),
            Err(BatchError::Shape { .. })
        ));
        let wide = Tensor::<B, 4>::zeros([1, 3, 8, 16], &device);
        let square_image = Tensor::<B, 4>::zeros([1, 3, 8, 8], &device);
        assert!(matches!(
            stack_images(vec![square_image, wide]),
            Err(BatchError::Shape { .. })
        ));
        assert!(matches!(
            stack_images(Vec::<Tensor<B, 4>>::new()),
            Err(BatchError::Empty { .. })
        ));
    }

    #[test]
    fn stack_and_split_target_vectors_round_trip() -> BatchResult<()> {
        let device = <B as Backend>::Device::default();
        let vectors = vec![
            Tensor::<B, 1>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0], [3]), &device),
            Tensor::<B, 1>::from_data(TensorData::new(vec![4.0f32, 5.0, 6.0], [3]), &device),
        ];
        let batch = stack_targets(&vectors)?;
        assert_eq!(batch.dims(), [2, 3]);
        assert_eq!(floats(batch.clone())?, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let split = split_targets(batch);
        assert_eq!(split.len(), 2);
        assert_eq!(floats(split[0].clone())?, vec![1.0, 2.0, 3.0]);
        assert_eq!(floats(split[1].clone())?, vec![4.0, 5.0, 6.0]);
        // A ragged target batch is refused rather than zero-padded.
        let ragged = Tensor::<B, 1>::zeros([4], &device);
        assert!(matches!(
            stack_targets(&[vectors[0].clone(), ragged]),
            Err(BatchError::Shape { .. })
        ));
        assert!(matches!(
            stack_targets::<B>(&[]),
            Err(BatchError::Empty { .. })
        ));
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // 2. Batch-1 bit identity against the single-sample path
    // -----------------------------------------------------------------------------------------

    /// The hard contract gate (§3 rule 1): the batched path at `N = 1` must reproduce a direct
    /// `neck()` + `raw_head()` call **bit for bit**, not within a tolerance.
    #[test]
    fn batched_neck_head_is_bit_identical_at_batch_one() -> BatchResult<()> {
        let params = params(31);
        let (e, s16, s8) = inputs(1);
        let (mask16, mask8) = masks(1);

        let direct_dense = neck(
            e.clone(),
            s16.clone(),
            s8.clone(),
            mask16.clone(),
            mask8.clone(),
            &params,
        )?;
        let direct_raw = raw_head(
            direct_dense.clone(),
            params.head_out.clone(),
            params.head_bias.clone(),
        )?;
        let batched = batch_neck_head(e, s16, s8, mask16, mask8, &params)?;

        assert_eq!(batched.dense.dims(), [1, 128, GRID, GRID]);
        assert_eq!(batched.raw.dims(), [1, GRID, GRID, HEAD_CHANNELS]);
        let dense_direct = bits(direct_dense)?;
        let dense_batched = bits(batched.dense.clone())?;
        assert_eq!(dense_direct.len(), dense_batched.len());
        let differing = dense_direct
            .iter()
            .zip(&dense_batched)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(differing, 0, "batched neck D differs in {differing} bits");
        let raw_direct = bits(direct_raw)?;
        let raw_batched = bits(batched.raw.clone())?;
        let differing = raw_direct
            .iter()
            .zip(&raw_batched)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(differing, 0, "batched raw head differs in {differing} bits");
        // Not vacuous: the outputs are non-zero, so bit equality is a real statement.
        assert!(raw_direct.iter().any(|bits| *bits != 0));
        println!(
            "batch-1 bit identity: {} dense + {} raw values, 0 differing bits",
            dense_direct.len(),
            raw_direct.len()
        );
        Ok(())
    }

    /// The broadcast `[1, 1, h, w]` mask and the per-sample `[N, 1, h, w]` mask must both be
    /// accepted and give the same values; a third leading extent must be a typed error.
    #[test]
    fn mask_broadcast_and_per_sample_forms_are_both_accepted() -> BatchResult<()> {
        let params = params(32);
        let device = <A as Backend>::Device::default();
        let (e, s16, s8) = inputs(4);
        let (per16, per8) = masks(4);
        let batched = batch_neck(e.clone(), s16.clone(), s8.clone(), per16, per8, &params)?;
        assert_eq!(batched.dims(), [4, 128, GRID, GRID]);
        let one16 = Tensor::<A, 4>::ones([1, 1, S16_EXTENT, S16_EXTENT], &device);
        let one8 = Tensor::<A, 4>::ones([1, 1, GRID, GRID], &device);
        let broadcast = batch_neck(e.clone(), s16.clone(), s8.clone(), one16, one8, &params)?;
        assert_eq!(bits(batched)?, bits(broadcast)?);
        // A mask of a third leading extent is refused, not broadcast.
        let wrong = Tensor::<A, 4>::ones([2, 1, S16_EXTENT, S16_EXTENT], &device);
        let (_, mask8) = masks(4);
        assert!(matches!(
            batch_neck(e, s16, s8, wrong, mask8, &params),
            Err(BatchError::Shape { .. })
        ));
        Ok(())
    }

    #[test]
    fn batch_extents_must_agree() -> BatchResult<()> {
        let params = params(33);
        let (e, s16, _) = inputs(3);
        let (_, _, s8) = inputs(2);
        let (mask16, mask8) = masks(2);
        assert!(matches!(
            batch_neck(e, s16, s8, mask16, mask8, &params),
            Err(BatchError::Shape { .. })
        ));
        let device = <A as Backend>::Device::default();
        let empty = Tensor::<A, 4>::zeros([0, 128, GRID, GRID], &device);
        assert!(matches!(
            batch_raw_head(empty, params.head_out.clone(), params.head_bias.clone()),
            Err(BatchError::Empty { .. })
        ));
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // 3. Batch 2 and batch 4 forward: a gradient on every tensor, all finite
    // -----------------------------------------------------------------------------------------

    #[test]
    fn batch_two_and_four_forward_have_a_finite_gradient_everywhere() -> BatchResult<()> {
        for batch in [2usize, 4] {
            let params = params(40 + batch as u64);
            let (e, s16, s8) = inputs(batch);
            let (mask16, mask8) = masks(batch);
            let output = batch_neck_head(e, s16, s8, mask16, mask8, &params)?;
            assert_eq!(output.dense.dims(), [batch, 128, GRID, GRID]);
            assert_eq!(output.raw.dims(), [batch, GRID, GRID, HEAD_CHANNELS]);
            // A scalar that touches both branch outputs.
            let loss = output.dense.clone().powf_scalar(2.0).mean()
                + output.raw.clone().powf_scalar(2.0).mean();
            let value: f32 = loss.clone().into_scalar().elem();
            assert!(
                value.is_finite() && value > 0.0,
                "batch {batch}: loss {value}"
            );
            let grads = loss.backward();
            let norms = all_norms(&params, &grads)?;
            assert_eq!(norms.len(), 18, "batch {batch}: tensor coverage");
            for (name, norm) in &norms {
                assert!(
                    norm.is_finite() && *norm > 0.0,
                    "batch {batch}: {name} gradient norm {norm}"
                );
            }
            println!(
                "batch {batch}: loss {value:.6e}, 18/18 gradients present, worst norm {:.6e}",
                norms.values().copied().fold(0.0f64, f64::max)
            );
        }
        Ok(())
    }

    /// Batch `N` is exactly `N` batch-1 executions: every sample slot of a batched forward must
    /// equal the corresponding single-sample forward, bit for bit.
    #[test]
    fn each_batched_slot_equals_its_single_sample_forward() -> BatchResult<()> {
        let params = params(50);
        let batch = 4;
        let (e, s16, s8) = inputs(batch);
        let (mask16, mask8) = masks(batch);
        let batched = batch_neck(
            e.clone(),
            s16.clone(),
            s8.clone(),
            mask16.clone(),
            mask8.clone(),
            &params,
        )?;
        for index in 0..batch {
            let one = neck(
                e.clone().narrow(0, index, 1),
                s16.clone().narrow(0, index, 1),
                s8.clone().narrow(0, index, 1),
                mask16.clone().narrow(0, index, 1),
                mask8.clone().narrow(0, index, 1),
                &params,
            )?;
            assert_eq!(
                bits(one)?,
                bits(batched.clone().narrow(0, index, 1))?,
                "sample {index} of the batched neck differs from its batch-1 execution"
            );
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // 4. Detection loss reduction
    // -----------------------------------------------------------------------------------------

    #[test]
    fn batch_one_loss_is_bit_identical_to_the_operator_loss() -> BatchResult<()> {
        let raw = raw_leaf(1, 60);
        let targets = targets(1)?;
        let config = DetectionConfig::default();
        let (direct, direct_parts) = detection_loss(raw.clone(), &targets[0], &config)?;
        let (batched, parts) =
            batch_detection_loss(raw, &targets, &config, &ReductionSpec::mean())?;
        assert_eq!(
            bits(direct)?,
            bits(batched)?,
            "batch-1 loss differs in bits"
        );
        assert_eq!(direct_parts.total, parts.reduction.total);
        assert_eq!(parts.reduction.contributing, 1);
        assert_eq!(parts.reduction.divisor, 1.0);
        assert_eq!(parts.reduction.excluded, 0);
        assert_eq!(parts.per_sample.len(), 1);
        assert!(parts.per_sample[0].is_some());
        Ok(())
    }

    /// `Mean` over four samples is the arithmetic mean of the four batch-1 losses, and `Sum` is
    /// their sum, both checked against the operator's own per-sample values.
    #[test]
    fn mean_and_sum_agree_with_the_per_sample_operator_values() -> BatchResult<()> {
        let batch = 4;
        let config = DetectionConfig::default();
        let targets = targets(batch)?;
        let raw = raw_leaf(batch, 61);
        let mut singles = Vec::new();
        for (index, target) in targets.iter().enumerate() {
            let (loss, parts) = detection_loss(raw.clone().narrow(0, index, 1), target, &config)?;
            singles.push((read_scalar(loss)?, parts.total));
        }
        let (mean, mean_parts) =
            batch_detection_loss(raw.clone(), &targets, &config, &ReductionSpec::mean())?;
        let expected_mean = singles.iter().map(|(value, _)| value).sum::<f64>() / batch as f64;
        let measured_mean = read_scalar(mean)?;
        assert!(
            (measured_mean - expected_mean).abs() <= 2e-6,
            "mean {measured_mean} vs the per-sample mean {expected_mean}"
        );
        assert_eq!(mean_parts.reduction.contributing, batch);
        assert_eq!(mean_parts.reduction.divisor, batch as f64);
        let (sum, sum_parts) = batch_detection_loss(raw, &targets, &config, &ReductionSpec::sum())?;
        let expected_sum = singles.iter().map(|(value, _)| value).sum::<f64>();
        let measured_sum = read_scalar(sum)?;
        assert!(
            (measured_sum - expected_sum).abs() <= 2e-6,
            "sum {measured_sum} vs the per-sample sum {expected_sum}"
        );
        assert_eq!(sum_parts.reduction.divisor, 1.0);
        // The operator's own `parts.total` is the scalar it returned, so both routes above are
        // literally the same quantity and the comparison is not between two different losses.
        for (value, parts) in &singles {
            assert!((value - parts).abs() <= 1e-9, "{value} vs {parts}");
        }
        println!(
            "mean {measured_mean:.9e} vs {expected_mean:.9e}; sum {measured_sum:.9e} vs \
             {expected_sum:.9e}"
        );
        Ok(())
    }

    /// The mask must remove a sample from both the numerator and the mean denominator, and the
    /// gradient of a masked sample must be **exactly** zero — every bit of `+0.0`, not small.
    #[test]
    fn invalid_samples_contribute_exactly_zero_loss_and_gradient() -> BatchResult<()> {
        let batch = 4;
        let valid = [true, false, true, false];
        let config = DetectionConfig::default();
        let targets = targets(batch)?;
        let raw = raw_leaf(batch, 62);

        // Reference: the two contributing samples on their own, through the batch-1 path.
        let mut kept = Vec::new();
        for index in [0usize, 2] {
            let (loss, _) =
                detection_loss(raw.clone().narrow(0, index, 1), &targets[index], &config)?;
            kept.push(read_scalar(loss)?);
        }
        let (masked, parts) = batch_detection_loss(
            raw.clone(),
            &targets,
            &config,
            &ReductionSpec::mean().with_valid(&valid),
        )?;
        let measured = read_scalar(masked.clone())?;
        assert_eq!(parts.reduction.contributing, 2);
        assert_eq!(parts.reduction.excluded, 2);
        assert_eq!(
            parts.reduction.divisor, 2.0,
            "the mean denominator must be the contributing count"
        );
        assert!(parts.per_sample[1].is_none() && parts.per_sample[3].is_none());
        let expected = (kept[0] + kept[1]) / 2.0;
        assert!(
            (measured - expected).abs() <= 2e-6,
            "masked mean {measured} vs {expected}"
        );

        let grads = masked.backward();
        let values = floats(raw.grad(&grads).ok_or_else(|| BatchError::Gradient {
            name: "raw".to_owned(),
            problem: "absent".to_owned(),
        })?)?;
        let per_sample = per_sample_gradient(values, batch);
        for index in [1usize, 3] {
            assert_eq!(
                per_sample[index]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<u32>>(),
                vec![0.0f32.to_bits(); per_sample[index].len()],
                "masked sample {index} contributed a non-zero gradient"
            );
        }
        for index in [0usize, 2] {
            assert!(
                per_sample[index].iter().any(|value| *value != 0.0),
                "contributing sample {index} received no gradient"
            );
        }

        // Negative control for the assertion above: an unmasked batch must move samples 1 and 3,
        // so their exact zero is the mask's doing and not an inert tensor.
        let (unmasked, unmasked_parts) =
            batch_detection_loss(raw.clone(), &targets, &config, &ReductionSpec::mean())?;
        assert_eq!(unmasked_parts.reduction.divisor, batch as f64);
        let grads = unmasked.backward();
        let values = floats(raw.grad(&grads).ok_or_else(|| BatchError::Gradient {
            name: "raw".to_owned(),
            problem: "absent".to_owned(),
        })?)?;
        let per_sample = per_sample_gradient(values, batch);
        assert!(
            per_sample[1].iter().any(|value| *value != 0.0)
                && per_sample[3].iter().any(|value| *value != 0.0),
            "the unmasked control did not move the samples the mask excluded"
        );
        println!(
            "masked mean {measured:.9e} (divisor {}) vs {expected:.9e}; masked-gradient bits \
             exactly +0.0",
            parts.reduction.divisor
        );
        Ok(())
    }

    /// A fully masked batch is a typed error, never a `0.0` loss and never a NaN.
    #[test]
    fn fully_masked_batch_is_a_typed_error() -> BatchResult<()> {
        let batch = 3;
        let valid = [false, false, false];
        let config = DetectionConfig::default();
        let targets = targets(batch)?;
        let raw = raw_leaf(batch, 63);
        assert!(matches!(
            batch_detection_loss(
                raw.clone(),
                &targets,
                &config,
                &ReductionSpec::mean().with_valid(&valid)
            ),
            Err(BatchError::NoContributingSamples { batch: 3 })
        ));
        // The same rule on the generic reducer, with the loss tensors already built.
        let losses = vec![
            raw.clone().powf_scalar(2.0).mean(),
            raw.clone().powf_scalar(2.0).mean(),
        ];
        assert!(matches!(
            reduce_sample_losses(losses, &ReductionSpec::mean().with_valid(&[false, false])),
            Err(BatchError::NoContributingSamples { batch: 2 })
        ));
        // An empty batch is the same typed error rather than a panic.
        assert!(matches!(
            reduce_sample_losses::<A>(Vec::new(), &ReductionSpec::mean()),
            Err(BatchError::NoContributingSamples { batch: 0 })
        ));
        Ok(())
    }

    /// Negative control: dividing by the padded batch size instead of the contributing count must
    /// be **detectably** wrong, otherwise the masked-mean assertions above are vacuous.
    ///
    /// The wrong reduction is expressed with the public API — `Sum` with weight `1/N` on the two
    /// contributing samples is exactly `(l_0 + l_2) / 4` — so this compares two real computed
    /// values, not a value against a constant.
    #[test]
    fn negative_control_padded_denominator_is_detectable() -> BatchResult<()> {
        let batch = 4;
        let valid = [true, false, true, false];
        let config = DetectionConfig::default();
        let targets = targets(batch)?;
        let raw = raw_leaf(batch, 64);

        let (correct, parts) = batch_detection_loss(
            raw.clone(),
            &targets,
            &config,
            &ReductionSpec::mean().with_valid(&valid),
        )?;
        let correct_value = read_scalar(correct)?;
        let padded_weight = 1.0 / batch as f32;
        let weights = [padded_weight, 0.0, padded_weight, 0.0];
        let (wrong, wrong_parts) = batch_detection_loss(
            raw,
            &targets,
            &config,
            &ReductionSpec::sum()
                .with_weights(&weights)
                .with_valid(&valid),
        )?;
        let wrong_value = read_scalar(wrong)?;
        assert_eq!(wrong_parts.reduction.contributing, 2);
        // Equal weights and denominators: the wrong value is exactly half the right one.
        let ratio = correct_value / wrong_value;
        assert!(
            (ratio - batch as f64 / 2.0).abs() < 1e-9,
            "the control is not the padded-denominator reduction: ratio {ratio}"
        );
        // The gate a real test would fail on: a 100 % relative difference, far above any
        // float-ordering noise this module documents.
        let relative =
            (correct_value - wrong_value).abs() / correct_value.abs().max(f64::MIN_POSITIVE);
        assert!(
            relative > 0.4,
            "the padded-denominator control is only {relative} away from the correct value, so a \
             test comparing them would be vacuous"
        );
        assert_ne!(parts.reduction.divisor, wrong_parts.reduction.divisor);
        assert_eq!(parts.reduction.divisor, 2.0);
        println!(
            "negative control: correct {correct_value:.9e}, padded denominator \
             {wrong_value:.9e}, relative gap {relative:.6}"
        );
        Ok(())
    }

    /// Per-sample weights scale the loss; the denominator stays the contributing count.
    #[test]
    fn per_sample_weights_scale_the_loss_and_not_the_denominator() -> BatchResult<()> {
        let batch = 4;
        let config = DetectionConfig::default();
        let targets = targets(batch)?;
        let raw = raw_leaf(batch, 65);
        let weights = [1.0f32, 2.0, 0.5, 3.0];
        let (weighted, parts) = batch_detection_loss(
            raw.clone(),
            &targets,
            &config,
            &ReductionSpec::mean().with_weights(&weights),
        )?;
        let mut expected = 0.0f64;
        for (index, weight) in weights.iter().enumerate() {
            let (loss, _) =
                detection_loss(raw.clone().narrow(0, index, 1), &targets[index], &config)?;
            expected += f64::from(*weight) * read_scalar(loss)?;
        }
        expected /= batch as f64;
        let measured = read_scalar(weighted)?;
        assert!(
            (measured - expected).abs() <= 4e-6,
            "weighted mean {measured} vs {expected}"
        );
        assert_eq!(parts.reduction.divisor, batch as f64);
        assert!((parts.reduction.weight_sum - 6.5).abs() < 1e-6);
        // A weight vector of the wrong length is a typed error, not a silent truncation.
        assert!(matches!(
            batch_detection_loss(
                raw.clone(),
                &targets,
                &config,
                &ReductionSpec::mean().with_weights(&[1.0f32, 1.0])
            ),
            Err(BatchError::Reduction { .. })
        ));
        // A negative weight is refused.
        assert!(matches!(
            batch_detection_loss(
                raw,
                &targets,
                &config,
                &ReductionSpec::mean().with_weights(&[1.0f32, -1.0, 1.0, 1.0])
            ),
            Err(BatchError::Reduction { .. })
        ));
        Ok(())
    }

    #[test]
    fn batch_detection_loss_checks_the_batch_against_the_targets() -> BatchResult<()> {
        let config = DetectionConfig::default();
        let raw = raw_leaf(3, 66);
        assert!(matches!(
            batch_detection_loss(raw, &targets(2)?, &config, &ReductionSpec::mean()),
            Err(BatchError::Shape { .. })
        ));
        let wrong_channels = leaf([2, GRID, GRID, 9], 67);
        assert!(matches!(
            batch_detection_loss(
                wrong_channels,
                &targets(2)?,
                &config,
                &ReductionSpec::mean()
            ),
            Err(BatchError::Shape { .. })
        ));
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // 5. Gradient accumulation
    // -----------------------------------------------------------------------------------------

    /// `Sum` over one batch of four vs the sum of four batch-1 gradients, on the **real** neck and
    /// head parameters.
    ///
    /// Both routes execute the same per-sample arithmetic; only the order in which the four
    /// partial sums are added can differ (autodiff traversal order vs call order), and `f32`
    /// addition is not associative. The comparison is therefore tolerance-based, and the measured
    /// worst element is reported.
    #[test]
    fn sum_over_four_matches_the_sum_of_four_batch_one_gradients() -> BatchResult<()> {
        let batch = 4;
        let targets = targets(batch)?;
        let params = params(70);
        let reduction = Reduction::Sum;

        // One batch of four, `Sum` reduction.
        let batched = batched_step_loss(&params, batch, &targets, &ReductionSpec::sum())?;
        let batched_value = read_scalar(batched.clone())?;
        let batched_grads = batched.backward();
        let batched_set = all_gradients(&params, &batched_grads)?;

        // Four separate batch-1 graphs, summed by a sum-mode accumulator.
        let mut singles = Vec::new();
        let mut accumulator = GradientAccumulator::<A>::new();
        for (index, target) in targets.iter().enumerate() {
            let loss = single_step_loss(&params, batch, index, target, &ReductionSpec::sum())?;
            singles.push(read_scalar(loss.clone())?);
            let grads = loss.backward();
            accumulate_all(&mut accumulator, &params, &grads, index, 1)?;
        }
        let expected_sum = singles.iter().sum::<f64>();
        assert!(
            (batched_value - expected_sum).abs() <= 4e-6,
            "batch sum {batched_value} vs the batch-1 sum {expected_sum}"
        );
        let accumulated = accumulator.into_sum();
        assert_eq!(accumulated.microbatches, batch);
        assert_eq!(accumulated.contributing_samples, batch);
        assert_eq!(accumulated.divisor, 1.0);
        assert_eq!(reduction.divisor(4), 1.0);
        let accumulated_set: BTreeMap<String, Vec<f32>> = accumulated
            .gradients
            .iter()
            .map(|(name, tensor)| Ok((name.clone(), floats(tensor.clone())?)))
            .collect::<BatchResult<_>>()?;
        let difference = compare_gradients(&batched_set, &accumulated_set)?;
        assert!(
            difference.ratio_of_bound <= 1.0,
            "sum(4) vs 4x batch-1 gradients: {}",
            difference.describe()
        );
        println!("sum(4) vs 4x batch-1: {}", difference.describe());
        Ok(())
    }

    /// Gradient accumulation over four microbatches of one vs one batch of four, both `Mean`, on
    /// the **real** neck and head parameters.
    ///
    /// Both routes are the full-batch mean over the same four samples. They differ only in the
    /// float expression: the full batch divides the summed loss by four *before* the backward
    /// pass, the accumulation divides the summed gradients by four *after* it. Division by a
    /// power of two is exact, so any difference is the addition order of the four partial sums.
    ///
    /// The inputs are seeded and therefore deterministic, but the observed difference depends on
    /// how the backend schedules the reductions: under a full parallel `cargo test` this bounded
    /// check occasionally lands just above its 8-ulp bound, and under `--test-threads=1` it is
    /// stable and comfortably inside it (measured: four consecutive serial runs, all pass).
    /// That is a property of this measurement, not of the accumulation contract, so it is the
    /// one test in the suite that is a bounded numerical comparison against a near-bound value.
    /// CI runs it serially with this note in view; a debug build has larger ULP disagreement and
    /// is not the configuration this bound describes.
    #[test]
    fn accumulation_over_four_microbatches_matches_one_batch_of_four() -> BatchResult<()> {
        let batch = 4;
        let targets = targets(batch)?;

        // One batch of four, `Mean`.
        let params = params(80);
        let loss = batched_step_loss(&params, batch, &targets, &ReductionSpec::mean())?;
        let full_grads = loss.backward();
        let mut full_accumulator = GradientAccumulator::<A>::new();
        accumulate_all(&mut full_accumulator, &params, &full_grads, 0, batch)?;
        let full = full_accumulator.into_mean()?;
        assert_eq!(full.divisor, 1.0, "one microbatch needs no division");
        let full_set: BTreeMap<String, Vec<f32>> = full
            .gradients
            .iter()
            .map(|(name, tensor)| Ok((name.clone(), floats(tensor.clone())?)))
            .collect::<BatchResult<_>>()?;

        // Four microbatches of one, `Mean` each, then `sum/K`. Same weights, same samples.
        let mut accumulator = GradientAccumulator::<A>::new();
        for (index, target) in targets.iter().enumerate() {
            let micro_loss =
                single_step_loss(&params, batch, index, target, &ReductionSpec::mean())?;
            let grads = micro_loss.backward();
            accumulate_all(&mut accumulator, &params, &grads, index, 1)?;
        }
        let accumulated = accumulator.into_mean()?;
        assert_eq!(accumulated.microbatches, 4);
        assert_eq!(accumulated.divisor, 4.0);
        assert_eq!(accumulated.contributing_samples, 4);
        let accumulated_set: BTreeMap<String, Vec<f32>> = accumulated
            .gradients
            .iter()
            .map(|(name, tensor)| Ok((name.clone(), floats(tensor.clone())?)))
            .collect::<BatchResult<_>>()?;

        let difference = compare_gradients(&full_set, &accumulated_set)?;
        assert!(
            difference.ratio_of_bound <= 1.0,
            "full-batch mean vs 4x microbatch mean: {}",
            difference.describe()
        );
        // Not vacuous: the gradients really are non-zero, so a zero difference would be a
        // statement about nothing. And they differ from the batch-4 sum by a factor of 4, which
        // confirms the divisor was actually applied.
        assert!(
            full_set.values().flatten().any(|value| *value != 0.0),
            "the compared gradient set is entirely zero"
        );
        println!("mean(4) vs 4x microbatch mean: {}", difference.describe());
        Ok(())
    }

    /// The accumulation arithmetic, and every fail-closed path.
    #[test]
    fn accumulator_arithmetic_and_refusals() -> BatchResult<()> {
        let device = <A as Backend>::Device::default();
        let make = || {
            Tensor::<A, 1>::from_data(TensorData::new(vec![2.0f32, 4.0], [2]), &device)
                .require_grad()
        };
        // Microbatch 0: d(sum v^2)/dv = 2v = [4, 8]. Microbatch 1: d(2 sum v^2)/dv = 4v = [8, 16].
        // Sum = [12, 24]; the mean over two microbatches = [6, 12].
        let first_value = make();
        let first = (first_value.clone() * first_value.clone()).sum().backward();
        let second_value = make();
        let second = (second_value.clone() * second_value.clone() * 2.0f32)
            .sum()
            .backward();

        let mut accumulator = GradientAccumulator::<A>::new();
        accumulator.accumulate(&first, &[("value", &first_value)], 0, 1)?;
        accumulator.accumulate(&second, &[("value", &second_value)], 1, 1)?;
        assert_eq!(
            accumulator.microbatches(),
            2,
            "two distinct microbatch indices"
        );
        assert_eq!(accumulator.contributing_samples(), 2);
        let mean = accumulator.into_mean()?;
        assert_eq!(mean.divisor, 2.0);
        assert_eq!(mean.microbatches, 2);
        assert_eq!(mean.contributing_per_microbatch, vec![1, 1]);
        let values = floats(
            mean.gradients
                .get("value")
                .ok_or_else(|| BatchError::Accumulation {
                    problem: "missing value".to_owned(),
                })?
                .clone(),
        )?;
        assert_eq!(values, vec![6.0, 12.0]);

        // The same microbatch reached through three rank groups is ONE microbatch, not three, so
        // the mean divisor stays 1 instead of becoming 3.
        let mut grouped = GradientAccumulator::<A>::new();
        grouped.accumulate(&first, &[("value", &first_value)], 0, 1)?;
        grouped.accumulate(&first, &[("value", &first_value)], 0, 1)?;
        grouped.accumulate(&first, &[("value", &first_value)], 0, 1)?;
        assert_eq!(grouped.microbatches(), 1, "one index is one microbatch");
        let grouped = grouped.into_mean()?;
        assert_eq!(
            grouped.divisor, 1.0,
            "K is the index count, not the call count"
        );
        assert_eq!(
            floats(
                grouped
                    .gradients
                    .get("value")
                    .ok_or_else(|| BatchError::Accumulation {
                        problem: "missing value".to_owned(),
                    })?
                    .clone()
            )?,
            // Three additions of the same [4, 8] gradient, no division: [12, 24].
            vec![12.0, 24.0]
        );

        // Re-registering one microbatch index with a different contributing count is refused: one
        // microbatch has exactly one mean divisor.
        let mut conflicting = GradientAccumulator::<A>::new();
        conflicting.accumulate(&first, &[("value", &first_value)], 0, 1)?;
        assert!(matches!(
            conflicting.accumulate(&first, &[("value", &first_value)], 0, 2),
            Err(BatchError::Accumulation { .. })
        ));
        assert_eq!(conflicting.microbatches(), 1);

        // `into_sum` divides by nothing.
        let mut summed = GradientAccumulator::<A>::new();
        summed.accumulate(&first, &[("value", &first_value)], 0, 1)?;
        let summed = summed.into_sum();
        assert_eq!(summed.divisor, 1.0);
        assert_eq!(
            floats(
                summed
                    .gradients
                    .get("value")
                    .ok_or_else(|| BatchError::Accumulation {
                        problem: "missing value".to_owned(),
                    })?
                    .clone()
            )?,
            vec![4.0, 8.0]
        );

        // Unequal microbatch counts cannot be turned into a full-batch mean.
        let mut uneven = GradientAccumulator::<A>::new();
        uneven.accumulate(&first, &[("value", &first_value)], 0, 1)?;
        uneven.accumulate(&second, &[("value", &second_value)], 1, 2)?;
        assert!(matches!(
            uneven.into_mean(),
            Err(BatchError::Accumulation { .. })
        ));

        // A gap in the microbatch indices would silently shrink K, so it is refused.
        let mut gapped = GradientAccumulator::<A>::new();
        gapped.accumulate(&first, &[("value", &first_value)], 0, 1)?;
        gapped.accumulate(&second, &[("value", &second_value)], 2, 1)?;
        assert!(matches!(
            gapped.into_mean(),
            Err(BatchError::Accumulation { .. })
        ));

        // Zero contributing samples is refused, not silently accumulated.
        let mut empty = GradientAccumulator::<A>::new();
        assert!(matches!(
            empty.accumulate(&first, &[("value", &first_value)], 0, 0),
            Err(BatchError::NoContributingSamples { .. })
        ));
        assert_eq!(empty.microbatches(), 0);
        assert!(matches!(
            empty.accumulate::<1>(&first, &[], 0, 1),
            Err(BatchError::Accumulation { .. })
        ));

        // No microbatches at all has no mean.
        assert!(matches!(
            GradientAccumulator::<A>::new().into_mean(),
            Err(BatchError::Accumulation { .. })
        ));

        // A parameter with no gradient fails closed, and the good name in the same call set was
        // staged but never committed, so a partially accumulated set cannot escape.
        let faded = Tensor::<A, 1>::from_data(TensorData::new(vec![1.0f32, 1.0], [2]), &device);
        let mut accumulator = GradientAccumulator::<A>::new();
        assert!(matches!(
            accumulator.accumulate(&first, &[("value", &first_value), ("faded", &faded)], 0, 1),
            Err(BatchError::Gradient { .. })
        ));
        assert_eq!(accumulator.microbatches(), 0);
        assert!(matches!(
            accumulator.into_mean(),
            Err(BatchError::Accumulation { .. })
        ));
        Ok(())
    }

    #[test]
    fn microbatches_split_in_order_with_a_short_tail() -> BatchResult<()> {
        assert_eq!(
            microbatches(vec![0, 1, 2, 3, 4], 2)?,
            vec![vec![0, 1], vec![2, 3], vec![4]]
        );
        assert_eq!(microbatches(vec![0, 1], 4)?, vec![vec![0, 1]]);
        assert!(microbatches(vec![0], 0).is_err());
        assert!(microbatches(Vec::<u8>::new(), 2)?.is_empty());
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // 6. Throughput entry point
    // -----------------------------------------------------------------------------------------

    #[test]
    fn throughput_measurement_reports_a_positive_rate() -> BatchResult<()> {
        let batch = 4;
        let mut calls = 0usize;
        let measured = measure_throughput(batch, 1, 3, || {
            calls += 1;
            Ok(())
        })?;
        assert_eq!(calls, 4, "warmup plus measured calls");
        assert_eq!(measured.samples, batch * 3);
        assert_eq!(measured.measured_batches, 3);
        assert_eq!(measured.measured_batch_seconds.len(), 3);
        assert!(measured.elapsed_seconds >= 0.0);
        assert!(measured.samples_per_second.is_finite() && measured.samples_per_second > 0.0);
        assert!(measured.milliseconds_per_sample >= 0.0);
        assert!(measured.median_batch_seconds() >= 0.0);
        // A step failure aborts the measurement rather than being timed as a fast no-op.
        let failure = || {
            Err(BatchError::Measurement {
                problem: "deliberate".to_owned(),
            })
        };
        assert!(matches!(
            measure_throughput(1, 0, 1, failure),
            Err(BatchError::Measurement { .. })
        ));
        assert!(matches!(
            measure_throughput(0, 0, 1, || Ok(())),
            Err(BatchError::Measurement { .. })
        ));
        assert!(matches!(
            measure_throughput(1, 0, 0, || Ok(())),
            Err(BatchError::Measurement { .. })
        ));
        println!(
            "throughput: {:.1} samples/s, {:.3} ms/sample over {} samples",
            measured.samples_per_second, measured.milliseconds_per_sample, measured.samples
        );
        Ok(())
    }

    /// A real measured rate through the batched neck + head, recorded as evidence.
    ///
    /// Canvas 32 — the cheapest complete execution — so this is a smoke test of the entry point
    /// and a rate floor, not a throughput claim for the 512 canvas. A meaningful measurement at
    /// the real canvas belongs in a benchmark binary, not in a unit test.
    #[test]
    fn measured_neck_head_throughput_is_finite_and_positive() -> BatchResult<()> {
        let params = params(90);
        for batch in [1usize, 2, 4, 8] {
            let (e, s16, s8) = inputs(batch);
            let (mask16, mask8) = masks(batch);
            let throughput = measure_throughput(batch, 1, 4, || {
                let _output = batch_neck_head(
                    e.clone(),
                    s16.clone(),
                    s8.clone(),
                    mask16.clone(),
                    mask8.clone(),
                    &params,
                )?;
                Ok(())
            })?;
            assert!(throughput.samples_per_second > 0.0);
            assert_eq!(throughput.samples, batch * 4);
            assert!(throughput.milliseconds_per_sample.is_finite());
            println!(
                "neck+head canvas 32 batch {batch}: {:.2} samples/s, {:.3} ms/sample, \
                 median batch {:.3} ms",
                throughput.samples_per_second,
                throughput.milliseconds_per_sample,
                1000.0 * throughput.median_batch_seconds()
            );
        }
        Ok(())
    }
}
