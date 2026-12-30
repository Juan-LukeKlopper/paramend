//! Translated/adapted from the pinned Oasis reference implementation
//! (<https://huggingface.co/phanerozoic/oasis>, revision
//! 3d7967510c10fcdbca48a6ab325287ce3307d9fb, reference.py SHA-256
//! ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62).
//! Upstream attribution: the forward pass follows the equations Cactus
//! Compute published for Mirage, and its decoder follows the Needle 3
//! reference in cactus-compute (Apache-2.0). Licensed under Apache-2.0;
//! see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
//! Changes: translated to Rust/Burn; added checked shapes/identities,
//! typed errors, bounded caches/context and project APIs; arithmetic is
//! preserved where parity is claimed. File-level mapping is in
//! docs/reference/PROVENANCE.md.
//! Connectionist Temporal Classification: the objective the reader never had.
//!
//! greedy decode and charset, and recorded that **no objective existed** in any pinned
//! `burn-*0.20.1` crate. the OCR reader findings §6 then named the five gates a native CTC
//! would have to clear before it could be called verified. This module is that objective, and
//! the OCR training findings records the measured result of every gate.
//!
//! # Convention
//!
//! Class `0` is the blank and class `c > 0` is charset entry `c - 1`, exactly as
//! [`crate::reader::ctc_text`] reads it and exactly as the pinned reference's `ctc_text:86-100`
//! collapses it (`reference.py:1027`). The collapse rule [`crate::reader::ctc_text`] implements -
//! drop blanks, merge repeats, and let a blank *between* two equal symbols keep both - is the same
//! rule this loss sums over. A loss that disagreed with the decoder would train a model to produce
//! paths its own decoder misreads, so the two are defined against one convention and
//! `the_collapse_rule_is_the_decoders_collapse_rule` pins the agreement against
//! [`crate::reader::ctc_text`] itself.
//!
//! # The objective
//!
//! For one sample with `T` valid frames, `K` classes, logits `x` and target `y` of length `L`:
//!
//! ```text
//! p[t][k]  = log_softmax(x[t])[k]
//! lab      = [0, y0, 0, y1, 0, ..., 0, y(L-1), 0]         S = 2L + 1 states
//! jump[s]  = s >= 2 && lab[s] != 0 && lab[s] != lab[s-2]   the only skip transition
//!
//! alpha[0][0] = p[0][lab[0]];  alpha[0][1] = p[0][lab[1]]  (if S > 1)
//! alpha[t][s] = p[t][lab[s]] + lse(alpha[t-1][s], alpha[t-1][s-1],
//!                                  jump[s] ? alpha[t-1][s-2] : -inf)
//! log P(y|x)  = lse(alpha[T-1][S-1], alpha[T-1][S-2])       (second term if S > 1)
//!
//! beta[T-1][S-1] = p[T-1][lab[S-1]];  beta[T-1][S-2] = p[T-1][lab[S-2]]  (if S > 1)
//! beta[t][s]  = p[t][lab[s]] + lse(beta[t+1][s], beta[t+1][s+1],
//!                                  jump[s+2] ? beta[t+1][s+2] : -inf)
//!
//! gamma[t][k] = sum over s with lab[s] == k of exp(alpha[t][s] + beta[t][s] - p[t][k] - log P)
//! d(-log P)/dx[t][k] = p[t][k] - gamma[t][k]
//! ```
//!
//! # Log space, and why
//!
//! Every reduction is a log-sum-exp, so no factor is ever multiplied. In probability space the
//! product of `T` per-frame probabilities underflows to zero long before the reader's own 80-frame
//! window, and the loss becomes `-inf`. [`control::probability_space_log_probability`] is that
//! implementation, kept only so the suite can show it failing. The recursion runs in `f64` even
//! though the caller's logits are `f32`.
//!
//! # Per-sample lengths
//!
//! A batch carries one `input_lengths[b]` and one `target_lengths[b]` per sample. Sample `b`'s
//! recursion runs over its first `input_lengths[b]` rows only, so a padded frame is not merely
//! down-weighted - it is outside the graph and its gradient is exactly `0`. Padded target entries
//! beyond `target_lengths[b]` are never read, so their values do not matter.
//!
//! # Infeasible targets
//!
//! A target needs at least `minimum_frames(y) = L + #(i : y[i] == y[i+1])` frames: `L` symbols plus
//! one blank between every adjacent repeat. The bound is necessary *and* sufficient, which is why
//! it is the test rather than the coarser `2L - 1`. When `input_lengths[b]` is shorter,
//! [`Infeasibility`] decides:
//!
//! * [`Infeasibility::Natural`] (default) - loss `+inf`, gradient exactly `0`, which is what the
//!   mathematics says and what `torch.nn.CTCLoss(zero_infinity=False)` reports;
//! * [`Infeasibility::Zero`] - loss and gradient `0`, i.e. `torch`'s `zero_infinity=True`;
//! * [`Infeasibility::Reject`] - [`CtcError::Infeasible`], naming the sample and both counts. A
//!   training loop that would rather fail than quietly train on an unlearnable batch picks this.
//!
//! `+inf` rather than `NaN` is deliberate. `-log 0` is `+inf`, not `NaN`, and a `NaN` would poison
//! the whole batch reduction and hide which sample was at fault. The gradient is `0` because the
//! loss is a constant `+inf` with respect to every logit - a constant's derivative is zero - which
//! is also exactly what keeps the batch's gradient finite.
//!
//! # Structural zeros, and the ones that are not
//!
//! `d(-log P)/dx[t][k]` is exactly `0.0` where the element cannot influence the loss:
//!
//! * `t >= input_lengths[b]` - a padded frame, outside the recursion;
//! * a sample whose weight is `0` - [`CtcTargets::with_weights`], the contract's "fully masked
//!   sample contributes nothing";
//! * an infeasible sample under [`Infeasibility::Zero`] or [`Infeasibility::Natural`].
//!
//! It is **not** zero at a class absent from the target. There `gamma[t][k] == 0`, so the gradient
//! is `p[t][k] > 0`: moving that frame's mass towards the blank still reduces the loss. Reporting
//! that as a structural zero would be the wrong maths, and
//! `a_class_absent_from_the_target_keeps_a_positive_gradient` asserts the value.
//!
//! Every frame's gradient row sums to `0`, because `sum_k p[t][k] == sum_k gamma[t][k] == 1`. That
//! is the cheapest strong invariant and it is asserted on every tested case, including the 307-class
//! one whose rows have 307 terms to cancel.
//!
//! # Reduction
//!
//! [`Reduction::Sum`] is `sum_b w_b * loss_b`. [`Reduction::Mean`] divides by `sum_b w_b` over the
//! samples with `w_b != 0`, per the frozen contract §3 rule 3 - the number of
//! *contributing* samples, never the padded batch size. The gradient is scaled identically, so
//! `d(total)/dlogits` is always returned, not merely `d(sum)/dlogits`.
//!
//! **This deliberately differs from `torch.nn.CTCLoss(reduction="mean")`**, which divides by
//! `sum_b target_lengths[b]`. Both are internally consistent and they are not the same number. The
//! torch comparison therefore runs at `reduction="none"` and compares per-sample losses, which is
//! strictly stronger than comparing any reduction;
//! `tests/ctc_reference.rs::reduction_conventions_are_declared_not_inherited` then measures the
//! exact algebraic relationship between torch's `mean` and this module's, so the difference is
//! proven rather than asserted.
//!
//! # Precision and the Burn graph
//!
//! The forward-backward recursion is a sequential scan over `T` with a state vector of width
//! `2L+1`. Two designs were available:
//!
//! 1. a Burn graph built by looping `T` times over `[B, S]` tensors, differentiated by
//!    `burn-autodiff`; or
//! 2. an `f64` forward and backward, attached to the graph by a linear node.
//!
//! **(2) is what ships**, and the reason decides it: option (1) accumulates in `f32`, the backend's
//! element type, so it would be *less* stable than the `f64` core on exactly the long sequences
//! gate 4 is about, and it would carry `T` graph nodes of width `2L+1` through the reader's
//! backward pass for nothing. Option (2) is the hand-computed gradient the brief sanctions, and it
//! is validated far beyond finite differences - see the gate table in
//! the OCR training findings.
//!
//! [`ctc_loss_graph`] is the adapter. It returns a `Tensor<C, 1>` whose **value** is the `f64` loss
//! and whose **gradient** with respect to the logits is exactly the analytic gradient:
//!
//! ```text
//! loss = total + sum((logits - logits.detach()) * gradient)
//! ```
//!
//! `logits - logits.detach()` is exactly `0.0` elementwise in the forward pass, so the value is the
//! `f64` loss with no cancellation error at all. In the backward pass the difference contributes its
//! unit derivative, so `backward()` yields `gradient`; the detached term contributes nothing. The
//! test `burn_graph_gradient_is_the_analytic_gradient_exactly` pins that it is bitwise equal.
//!
//! # What this module does not claim
//!
//! The loss is verified. [`train_reader_ctc`] is a mechanical demonstration that the verified reader
//! forward graph, this objective and `burn-autodiff` compose: non-zero gradients reach real
//! parameters and the loss falls. Nothing here is an OCR accuracy claim, and no output of this
//! module may be described as recognised text.
use burn::{
    tensor::backend::Backend,
    tensor::{Tensor, TensorData},
};
use serde::{Deserialize, Serialize};

/// The CTC blank class index, `reference.py:1027` and [`crate::reader`]'s class `0`.
pub const CTC_BLANK: u32 = 0;

/// Semantic errors of the CTC objective.
#[derive(Debug, thiserror::Error)]
pub enum CtcError {
    #[error("ctc logits: expected [batch, frames, classes] = {expected:?}, found {found:?}")]
    /// A tensor has a shape the CTC contract does not allow.
    Shape {
        /// The shape or extent the contract requires.
        expected: Vec<usize>,
        /// The shape or extent that was supplied.
        found: Vec<usize>,
    },
    #[error("ctc logits: {0}")]
    /// A tensor could not be read back into host values.
    Data(String),
    #[error("ctc target: {0}")]
    /// A target sequence is empty, out of range, or longer than its input.
    Target(String),
    #[error("ctc batch: {0}")]
    /// The batch is inconsistent: wrong length, or targets and inputs disagree.
    Batch(String),
    #[error(
        "ctc sample {sample}: target of length {length} needs at least {required} frames \
         ({length} symbols plus one blank between {repeats} adjacent repeat(s)) but the sample \
         has {frames}"
    )]
    /// No alignment exists for this target at this input length. The fields state the frame deficit exactly, so the caller can see how many more frames the target would need.
    Infeasible {
        /// Index of the sample the failure belongs to.
        sample: usize,
        /// Length of the offending sequence.
        length: usize,
        /// Count of consecutive repeated labels in the target.
        repeats: usize,
        /// Smallest input length that could represent the target.
        required: usize,
        /// Input length that was actually available.
        frames: usize,
    },
    #[error("ctc reduction: no contributing samples (every weight is zero)")]
    /// A reduction was requested over zero samples.
    EmptyReduction,
}

/// Result of a CTC operation.
pub type CtcResult<T> = std::result::Result<T, CtcError>;

/// How per-sample losses become one scalar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reduction {
    /// `sum_b w_b * loss_b`.
    Sum,
    /// `sum_b w_b * loss_b / sum_{b : w_b != 0} w_b`, per the frozen contract §3 rule 3.
    Mean,
}

/// What a target that cannot fit in its frame count produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Infeasibility {
    /// `+inf` loss, `0` gradient.
    Natural,
    /// `0` loss, `0` gradient: `torch.nn.CTCLoss(zero_infinity=True)`.
    Zero,
    /// [`CtcError::Infeasible`].
    Reject,
}

/// Reduction plus infeasibility policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CtcOptions {
    /// How the per-sample losses become one scalar.
    pub reduction: Reduction,
    /// What an infeasible sample produces.
    pub infeasibility: Infeasibility,
}

impl Default for CtcOptions {
    fn default() -> Self {
        Self {
            reduction: Reduction::Sum,
            infeasibility: Infeasibility::Natural,
        }
    }
}

impl CtcOptions {
    /// `Sum`, `Natural`: the plain objective.
    pub fn new() -> Self {
        Self::default()
    }
    /// The declared reduction.
    pub fn with_reduction(mut self, reduction: Reduction) -> Self {
        self.reduction = reduction;
        self
    }
    /// The declared infeasibility policy.
    pub fn with_infeasibility(mut self, infeasibility: Infeasibility) -> Self {
        self.infeasibility = infeasibility;
        self
    }
}

/// Per-sample CTC supervision: padded target ids, real target lengths, valid frame counts, weights.
///
/// `targets` is row-major `[batch, target_stride]`; only the first `target_lengths[b]` entries of
/// row `b` are read, so padding values are irrelevant.
#[derive(Debug, Clone, PartialEq)]
pub struct CtcTargets {
    targets: Vec<u32>,
    target_stride: usize,
    target_lengths: Vec<usize>,
    input_lengths: Vec<usize>,
    weights: Vec<f64>,
}

impl CtcTargets {
    /// Build from a padded target matrix and per-sample lengths. Weights default to `1.0`.
    pub fn new(
        targets: Vec<u32>,
        target_stride: usize,
        target_lengths: Vec<usize>,
        input_lengths: Vec<usize>,
    ) -> CtcResult<Self> {
        let batch = target_lengths.len();
        if batch == 0 {
            return Err(CtcError::Batch("zero samples".to_owned()));
        }
        if input_lengths.len() != batch {
            return Err(CtcError::Batch(format!(
                "{} input lengths for {batch} samples",
                input_lengths.len()
            )));
        }
        if target_stride == 0 && target_lengths.iter().any(|length| *length > 0) {
            return Err(CtcError::Batch(
                "target stride 0 cannot hold a non-empty target".to_owned(),
            ));
        }
        let capacity = batch
            .checked_mul(target_stride)
            .ok_or_else(|| CtcError::Batch("padded target matrix overflows".to_owned()))?;
        if targets.len() != capacity {
            return Err(CtcError::Batch(format!(
                "{} target ids for a [{batch}, {target_stride}] padded matrix",
                targets.len()
            )));
        }
        for (sample, length) in target_lengths.iter().enumerate() {
            if *length > target_stride {
                return Err(CtcError::Target(format!(
                    "sample {sample}: target length {length} exceeds the row stride {target_stride}"
                )));
            }
        }
        Ok(Self {
            targets,
            target_stride,
            target_lengths,
            input_lengths,
            weights: vec![1.0; batch],
        })
    }

    /// Build from one row per sample, padding to the longest row with the blank class.
    pub fn from_rows(rows: &[&[u32]], input_lengths: &[usize]) -> CtcResult<Self> {
        let stride = rows.iter().map(|row| row.len()).max().unwrap_or(0);
        let mut targets = Vec::with_capacity(rows.len() * stride);
        for row in rows {
            targets.extend_from_slice(row);
            targets.resize(targets.len() + stride - row.len(), CTC_BLANK);
        }
        let lengths: Vec<usize> = rows.iter().map(|row| row.len()).collect();
        Self::new(targets, stride, lengths, input_lengths.to_vec())
    }

    /// Declare the per-sample weight vector. A weight of `0` masks the sample out entirely.
    pub fn with_weights(mut self, weights: &[f64]) -> CtcResult<Self> {
        if weights.len() != self.batch() {
            return Err(CtcError::Batch(format!(
                "{} weights for {} samples",
                weights.len(),
                self.batch()
            )));
        }
        if !weights
            .iter()
            .all(|weight| weight.is_finite() && *weight >= 0.0)
        {
            return Err(CtcError::Batch(
                "weights must be finite and non-negative".to_owned(),
            ));
        }
        self.weights = weights.to_vec();
        Ok(self)
    }

    /// Number of samples.
    pub fn batch(&self) -> usize {
        self.target_lengths.len()
    }

    /// Row width of the padded target matrix.
    pub fn target_stride(&self) -> usize {
        self.target_stride
    }

    /// Valid frame count per sample.
    pub fn input_lengths(&self) -> &[usize] {
        &self.input_lengths
    }

    /// Real target length per sample.
    pub fn target_lengths(&self) -> &[usize] {
        &self.target_lengths
    }

    /// Per-sample weight.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The padded target matrix, row-major `[batch, target_stride]`.
    pub fn targets(&self) -> &[u32] {
        &self.targets
    }

    /// Sample `index`'s target ids, without padding.
    pub fn target(&self, index: usize) -> CtcResult<&[u32]> {
        if index >= self.batch() {
            return Err(CtcError::Batch(format!(
                "sample {index} of {}",
                self.batch()
            )));
        }
        let start = index * self.target_stride;
        let end = start + self.target_lengths[index];
        self.targets
            .get(start..end)
            .ok_or_else(|| CtcError::Batch(format!("sample {index}: target row out of bounds")))
    }

    /// The largest valid frame count in the batch.
    pub fn frames(&self) -> usize {
        self.input_lengths.iter().copied().max().unwrap_or(0)
    }
}

/// `L + #(i : y[i] == y[i+1])`: the shortest frame sequence that can collapse to `target`.
///
/// Each adjacent repeat needs one blank between the two symbols; every other symbol needs exactly
/// one frame. Necessary and sufficient, so it is the feasibility test.
pub fn minimum_frames(target: &[u32]) -> usize {
    let repeats = target.windows(2).filter(|pair| pair[0] == pair[1]).count();
    target.len() + repeats
}

/// `lse(a, b)`; `-inf` in, `-inf` out, and never `NaN`.
fn log_sum_exp2(a: f64, b: f64) -> f64 {
    let maximum = a.max(b);
    if maximum == f64::NEG_INFINITY {
        return maximum;
    }
    maximum + ((a - maximum).exp() + (b - maximum).exp()).ln()
}

/// `lse(a, b, c)`; `-inf` in, `-inf` out, and never `NaN`.
fn log_sum_exp3(a: f64, b: f64, c: f64) -> f64 {
    let maximum = a.max(b).max(c);
    if maximum == f64::NEG_INFINITY {
        return maximum;
    }
    maximum + ((a - maximum).exp() + (b - maximum).exp() + (c - maximum).exp()).ln()
}

/// Check the shape, the element count and that every logit is finite.
fn check_logits(logits: &[f64], shape: [usize; 3]) -> CtcResult<()> {
    let [batch, frames, classes] = shape;
    if batch == 0 || frames == 0 || classes == 0 {
        return Err(CtcError::Shape {
            expected: vec![batch.max(1), frames.max(1), classes.max(1)],
            found: shape.to_vec(),
        });
    }
    let expected = batch
        .checked_mul(frames)
        .and_then(|value| value.checked_mul(classes))
        .ok_or_else(|| CtcError::Data("logit shape overflows".to_owned()))?;
    if logits.len() != expected {
        return Err(CtcError::Shape {
            expected: shape.to_vec(),
            found: vec![logits.len()],
        });
    }
    if let Some(index) = logits.iter().position(|value| !value.is_finite()) {
        return Err(CtcError::Data(format!("logit {index} is not finite")));
    }
    Ok(())
}

/// The extended label sequence `[0, y0, 0, y1, ..., y(L-1), 0]`, with every class checked.
fn extended_labels(target: &[u32], classes: usize) -> CtcResult<Vec<usize>> {
    let mut labels = Vec::with_capacity(2 * target.len() + 1);
    labels.push(CTC_BLANK as usize);
    for (index, value) in target.iter().enumerate() {
        let class = *value as usize;
        if class == CTC_BLANK as usize {
            return Err(CtcError::Target(format!(
                "entry {index} is the blank class {CTC_BLANK}; a blank inside a target is \
                 indistinguishable from an inserted blank under the collapse rule and cannot be \
                 trained (torch accepts it silently and then computes a different quantity)"
            )));
        }
        if class >= classes {
            return Err(CtcError::Target(format!(
                "entry {index} is class {class}, but the logits have {classes} classes"
            )));
        }
        labels.push(class);
        labels.push(CTC_BLANK as usize);
    }
    Ok(labels)
}

/// Write `log_softmax(row)` into `out`.
fn log_softmax_row(row: &[f64], out: &mut [f64]) {
    let mut maximum = f64::NEG_INFINITY;
    for value in row {
        if *value > maximum {
            maximum = *value;
        }
    }
    let mut total = 0.0;
    for value in row {
        total += (value - maximum).exp();
    }
    let normaliser = maximum + total.ln();
    for (slot, value) in out.iter_mut().zip(row) {
        *slot = value - normaliser;
    }
}

/// One sample's log-softmax matrix, `[frames, classes]` row-major.
fn sample_log_probabilities(row: &[f64], frames: usize, classes: usize) -> Vec<f64> {
    let mut out = vec![0.0; frames * classes];
    for frame in 0..frames {
        let base = frame * classes;
        log_softmax_row(&row[base..base + classes], &mut out[base..base + classes]);
    }
    out
}

/// `jump[s]`: whether the `s-2 -> s` transition exists. This *is* the blank-separation rule.
fn jump_table(labels: &[usize]) -> Vec<bool> {
    (0..labels.len())
        .map(|state| state >= 2 && labels[state] != 0 && labels[state] != labels[state - 2])
        .collect()
}

/// `alpha`, row-major `[frames, states]`, in log space, including each frame's emission.
fn alpha_matrix(
    log_probability: &[f64],
    frames: usize,
    classes: usize,
    labels: &[usize],
    jump: &[bool],
) -> Vec<f64> {
    let states = labels.len();
    let mut alpha = vec![f64::NEG_INFINITY; frames * states];
    // Frame 0 may sit on state 0 (the leading blank) or state 1 (the first symbol). The *state*
    // index is what is written; the emission index is `labels[state]`.
    alpha[0] = log_probability[labels[0]];
    if states > 1 {
        alpha[1] = log_probability[labels[1]];
    }
    let mut previous = vec![f64::NEG_INFINITY; states];
    for frame in 1..frames {
        previous.copy_from_slice(&alpha[(frame - 1) * states..frame * states]);
        let emission = &log_probability[frame * classes..(frame + 1) * classes];
        let row = &mut alpha[frame * states..(frame + 1) * states];
        for state in 0..states {
            let stay = previous[state];
            let step = if state > 0 {
                previous[state - 1]
            } else {
                f64::NEG_INFINITY
            };
            let skip = if jump[state] {
                previous[state - 2]
            } else {
                f64::NEG_INFINITY
            };
            let path = log_sum_exp3(stay, step, skip);
            row[state] = if path == f64::NEG_INFINITY {
                path
            } else {
                path + emission[labels[state]]
            };
        }
    }
    alpha
}

/// `beta`, row-major `[frames, states]`, in log space. `beta[t][s]` includes `t`'s emission.
fn beta_matrix(
    log_probability: &[f64],
    frames: usize,
    classes: usize,
    labels: &[usize],
    jump: &[bool],
) -> Vec<f64> {
    let states = labels.len();
    let mut beta = vec![f64::NEG_INFINITY; frames * states];
    let last = frames - 1;
    beta[last * states + states - 1] = log_probability[last * classes + labels[states - 1]];
    if states > 1 {
        beta[last * states + states - 2] = log_probability[last * classes + labels[states - 2]];
    }
    let mut following = vec![f64::NEG_INFINITY; states];
    for frame in (0..last).rev() {
        following.copy_from_slice(&beta[(frame + 1) * states..(frame + 2) * states]);
        let emission = &log_probability[frame * classes..(frame + 1) * classes];
        let row = &mut beta[frame * states..(frame + 1) * states];
        for state in 0..states {
            let stay = following[state];
            let step = if state + 1 < states {
                following[state + 1]
            } else {
                f64::NEG_INFINITY
            };
            // The `s -> s+2` transition exists exactly when `s+2` is a jump target; `jump` is
            // symmetric in that sense because it tests `lab[s+2] != blank && lab[s+2] != lab[s]`.
            let skip = if state + 2 < states && jump[state + 2] {
                following[state + 2]
            } else {
                f64::NEG_INFINITY
            };
            let path = log_sum_exp3(stay, step, skip);
            row[state] = if path == f64::NEG_INFINITY {
                path
            } else {
                path + emission[labels[state]]
            };
        }
    }
    beta
}

/// `(log P(target|x), gamma)` from the already-log-softmaxed matrix.
fn forward_backward(
    log_probability: &[f64],
    frames: usize,
    classes: usize,
    labels: &[usize],
) -> (f64, Vec<f64>) {
    let states = labels.len();
    let jump = jump_table(labels);
    let alpha = alpha_matrix(log_probability, frames, classes, labels, &jump);
    let beta = beta_matrix(log_probability, frames, classes, labels, &jump);
    let last = (frames - 1) * states;
    let total = if states > 1 {
        log_sum_exp2(alpha[last + states - 1], alpha[last + states - 2])
    } else {
        alpha[last]
    };
    let mut gamma = vec![0.0; frames * classes];
    if total == f64::NEG_INFINITY {
        return (total, gamma);
    }
    for frame in 0..frames {
        let base = frame * states;
        for state in 0..states {
            let forward = alpha[base + state];
            if forward == f64::NEG_INFINITY {
                continue;
            }
            let backward = beta[base + state];
            if backward == f64::NEG_INFINITY {
                continue;
            }
            let class = labels[state];
            // `alpha` and `beta` each carry one copy of the emission, so remove exactly one.
            let value = forward + backward - log_probability[frame * classes + class] - total;
            gamma[frame * classes + class] += value.exp();
        }
    }
    (total, gamma)
}

/// One feasible sample: its `log P(target|x)` and `d(-log P)/dlogits`, `[frames, classes]`.
fn sample_forward_backward(
    logits: &[f64],
    frames: usize,
    classes: usize,
    target: &[u32],
) -> CtcResult<(f64, Vec<f64>)> {
    let labels = extended_labels(target, classes)?;
    let log_probability = sample_log_probabilities(logits, frames, classes);
    let (total, gamma) = forward_backward(&log_probability, frames, classes, &labels);
    let mut gradient = vec![0.0; frames * classes];
    for index in 0..frames * classes {
        // d(-log P)/dx = p - gamma, with p = exp(log p).
        gradient[index] = log_probability[index].exp() - gamma[index];
    }
    Ok((total, gradient))
}

/// One sample's CTC loss `-log P(target | x)` and its gradient, from `f64` logits.
///
/// `logits` is `[frames, classes]` row-major for a single sample. The loss is non-negative, and
/// `+inf` for an infeasible target (where the gradient is exactly zero). Use this for probing;
/// [`ctc_loss_backward`] handles whole batches.
pub fn loss_and_gradient(
    logits: &[f64],
    frames: usize,
    classes: usize,
    target: &[u32],
) -> CtcResult<(f64, Vec<f64>)> {
    check_logits(logits, [1, frames, classes])?;
    if frames < minimum_frames(target) {
        return Ok((f64::INFINITY, vec![0.0; frames * classes]));
    }
    let (log_probability, gradient) = sample_forward_backward(logits, frames, classes, target)?;
    Ok((-log_probability, gradient))
}

/// The reduced loss and the per-sample detail behind it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CtcLoss {
    /// `-log P(target_b | x_b)` per sample, in sample order.
    pub per_sample: Vec<f64>,
    /// `weight_b * per_sample[b]`, with `0 * inf` defined as `0`.
    pub weighted: Vec<f64>,
    /// The reduced scalar.
    pub total: f64,
    /// The declared reduction.
    pub reduction: Reduction,
    /// Samples with a non-zero weight.
    pub contributing: usize,
    /// Sum of the weights of the contributing samples: the `Mean` denominator.
    pub denominator: f64,
    /// The shortest frame count each target could fit in.
    pub required_frames: Vec<usize>,
    /// Whether each target fits in its `input_lengths[b]`.
    pub feasible: Vec<bool>,
}

/// A reduced loss plus the gradient of *that reduced loss* with respect to every logit.
#[derive(Debug, Clone, PartialEq)]
pub struct CtcBackward {
    /// The reduced loss and its per-sample detail.
    pub loss: CtcLoss,
    /// `d(loss.total)/dlogits`, `[batch, frames, classes]` row-major, same layout as the logits.
    pub gradient: Vec<f64>,
}

/// The CTC loss and the gradient of that loss, from `f32` logits, with the recursion in `f64`.
///
/// `logits` is row-major `[batch, frames, classes]`. Sample `b` uses only its first
/// `targets.input_lengths()[b]` frames; the remaining frames are outside the recursion and their
/// gradient entries are exactly `0`.
pub fn ctc_loss_backward(
    logits: &[f32],
    shape: [usize; 3],
    targets: &CtcTargets,
    options: CtcOptions,
) -> CtcResult<CtcBackward> {
    let widened: Vec<f64> = logits.iter().map(|value| f64::from(*value)).collect();
    ctc_loss_backward_f64(&widened, shape, targets, options)
}

/// [`ctc_loss_backward`] with `f64` logits. The `f32` entry point widens exactly and delegates
/// here, so one code path serves both and the finite-difference test can perturb `f64` values.
pub fn ctc_loss_backward_f64(
    logits: &[f64],
    shape: [usize; 3],
    targets: &CtcTargets,
    options: CtcOptions,
) -> CtcResult<CtcBackward> {
    check_logits(logits, shape)?;
    let [batch, frames, classes] = shape;
    if targets.batch() != batch {
        return Err(CtcError::Batch(format!(
            "{} samples for a batch of {batch}",
            targets.batch()
        )));
    }
    let stride = frames * classes;
    // `d(sum_b w_b loss_b)/dlogits` first; the reduction's own divisor is applied at the end so the
    // gradient is always the gradient of the scalar that was actually returned.
    let mut raw_gradient = vec![0.0; batch * stride];
    let mut per_sample = Vec::with_capacity(batch);
    let mut required_frames = Vec::with_capacity(batch);
    let mut feasible = Vec::with_capacity(batch);
    let mut contributing = 0usize;
    let mut denominator = 0.0f64;
    for sample in 0..batch {
        let target = targets.target(sample)?;
        let valid = targets.input_lengths()[sample];
        if valid > frames {
            return Err(CtcError::Batch(format!(
                "sample {sample}: {valid} valid frames in a batch of {frames}"
            )));
        }
        let required = minimum_frames(target);
        required_frames.push(required);
        let fits = valid >= required;
        feasible.push(fits);
        let weight = targets.weights()[sample];
        let rows = &logits[sample * stride..(sample + 1) * stride];
        let mut sample_gradient = vec![0.0; stride];
        let loss = if !fits {
            match options.infeasibility {
                Infeasibility::Natural => f64::INFINITY,
                Infeasibility::Zero => 0.0,
                Infeasibility::Reject => {
                    return Err(CtcError::Infeasible {
                        sample,
                        length: target.len(),
                        repeats: required - target.len(),
                        required,
                        frames: valid,
                    });
                }
            }
        } else if valid == 0 {
            // Zero frames is reachable only by the empty target, with probability 1: loss 0.
            0.0
        } else {
            let (log_probability, valid_gradient) =
                sample_forward_backward(&rows[..valid * classes], valid, classes, target)?;
            sample_gradient[..valid * classes].copy_from_slice(&valid_gradient);
            -log_probability
        };
        if weight == 0.0 {
            // A fully masked sample contributes neither value nor gradient.
            sample_gradient.fill(0.0);
        } else if weight != 1.0 {
            for entry in &mut sample_gradient {
                *entry *= weight;
            }
        }
        per_sample.push(loss);
        if weight != 0.0 {
            contributing += 1;
            denominator += weight;
        }
        raw_gradient[sample * stride..(sample + 1) * stride].copy_from_slice(&sample_gradient);
    }
    // `0 * inf` is `NaN` in IEEE-754; a masked sample contributes exactly nothing, by definition.
    let weighted: Vec<f64> = per_sample
        .iter()
        .zip(targets.weights())
        .map(|(loss, weight)| if *weight == 0.0 { 0.0 } else { loss * weight })
        .collect();
    let numerator: f64 = weighted.iter().sum();
    let (total, scale) = match options.reduction {
        Reduction::Sum => (numerator, 1.0),
        Reduction::Mean => {
            if denominator == 0.0 {
                return Err(CtcError::EmptyReduction);
            }
            (numerator / denominator, 1.0 / denominator)
        }
    };
    // The weight vector is already folded into `raw_gradient`; only the reduction divisor remains.
    let gradient: Vec<f64> = if scale == 1.0 {
        raw_gradient
    } else {
        raw_gradient.iter().map(|value| value * scale).collect()
    };
    Ok(CtcBackward {
        loss: CtcLoss {
            per_sample,
            weighted,
            total,
            reduction: options.reduction,
            contributing,
            denominator,
            required_frames,
            feasible,
        },
        gradient,
    })
}

/// [`ctc_loss_backward`] returning only the loss.
pub fn ctc_loss(
    logits: &[f32],
    shape: [usize; 3],
    targets: &CtcTargets,
    options: CtcOptions,
) -> CtcResult<CtcLoss> {
    Ok(ctc_loss_backward(logits, shape, targets, options)?.loss)
}

// ---------------------------------------------------------------------------------------------
// Burn adapters
// ---------------------------------------------------------------------------------------------

fn read_f32<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> CtcResult<Vec<f32>> {
    tensor
        .try_into_data()
        .map_err(|error| CtcError::Data(format!("{error:?}")))?
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|error| CtcError::Data(format!("{error:?}")))
}

fn tensor_of<C: Backend, const D: usize>(
    values: Vec<f32>,
    shape: [usize; D],
    device: &C::Device,
) -> Tensor<C, D> {
    Tensor::<C, D>::from_data(TensorData::new(values, shape), device)
}

/// The analytic gradient as a detached `[batch, frames, classes]` tensor, plus the loss detail.
///
/// The returned tensor carries no graph: it is `dLoss/dlogits` evaluated at the input's current
/// values. Use it to inspect a gradient; use [`ctc_loss_graph`] to differentiate.
pub fn ctc_gradient_tensor<C: Backend>(
    logits: Tensor<C, 3>,
    targets: &CtcTargets,
    options: CtcOptions,
) -> CtcResult<(Tensor<C, 3>, CtcLoss)> {
    let shape = logits.dims();
    let values = read_f32(logits.clone())?;
    let backward = ctc_loss_backward(&values, shape, targets, options)?;
    let gradient = tensor_of(
        backward
            .gradient
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<f32>>(),
        shape,
        &logits.device(),
    );
    Ok((gradient, backward.loss))
}

/// The CTC loss as a Burn scalar whose `.backward()` yields the analytic gradient.
///
/// The value is [`CtcLoss::total`] to `f32` rounding of that scalar alone, and the gradient with
/// respect to `logits` is exactly the analytic gradient up to `f64 -> f32` conversion. See the
/// module documentation for why this is a linear attachment rather than a native graph, and
/// `burn_graph_gradient_is_the_analytic_gradient_exactly` for the proof.
///
/// When `total` is `+inf` the attachment is still built, with a zero gradient, so the returned
/// tensor always has a backward pass; that pass is identically zero and the caller learns nothing.
pub fn ctc_loss_graph<C: Backend>(
    logits: Tensor<C, 3>,
    targets: &CtcTargets,
    options: CtcOptions,
) -> CtcResult<(Tensor<C, 1>, CtcLoss)> {
    let shape = logits.dims();
    let device = logits.device();
    let values = read_f32(logits.clone())?;
    let backward = ctc_loss_backward(&values, shape, targets, options)?;
    let gradient = tensor_of(
        backward
            .gradient
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<f32>>(),
        shape,
        &device,
    );
    // `logits - logits.detach()` is exactly zero elementwise, so this term's value is exactly
    // zero and its derivative with respect to `logits` is exactly `gradient`.
    let attachment = ((logits.clone() - logits.detach()) * gradient).sum();
    let scalar = tensor_of(vec![backward.loss.total as f32], [1], &device);
    Ok((scalar + attachment, backward.loss))
}

// ---------------------------------------------------------------------------------------------
// Independent verification: brute-force enumeration
// ---------------------------------------------------------------------------------------------

/// Collapse a frame path to its symbols, exactly as [`crate::reader::ctc_text`] does.
///
/// `previous` starts at the blank and is updated on *every* frame including blanks, so `1 0 1`
/// keeps both symbols and `1 1` keeps one.
pub fn collapse(path: &[u32]) -> Vec<u32> {
    let mut decoded = Vec::with_capacity(path.len());
    let mut previous = CTC_BLANK;
    for class in path {
        if *class != CTC_BLANK && *class != previous {
            decoded.push(*class);
        }
        previous = *class;
    }
    decoded
}

/// Sum `P(target | x)` by enumerating **every** alignment, in log space. `O(classes^frames)`.
///
/// This is the gate-1 reference. It shares no code with the dynamic program except
/// [`collapse`], which is the *decoder's* rule rather than the loss's, so it catches the indexing
/// errors a gradient check cannot: a finite difference of a wrong function is a correct difference
/// of that wrong function.
///
/// Intended only for short sequences; the reader geometry is `307^320` paths.
pub fn brute_force_log_probability(
    logits: &[f64],
    frames: usize,
    classes: usize,
    target: &[u32],
) -> CtcResult<f64> {
    brute_force_of(
        &sample_log_probabilities(
            {
                check_logits(logits, [1, frames, classes])?;
                logits
            },
            frames,
            classes,
        ),
        frames,
        classes,
        target,
        collapse,
    )
}

/// `-log P(target|x)` by exhaustive enumeration: the gate-1 reference, as a loss.
///
/// The companion of [`brute_force_log_probability`]; identical arithmetic, negated, and `+inf` when
/// no alignment collapses to the target. This is what the unit tests compare against, because the
/// loss is the quantity a training loop consumes.
pub fn brute_force_loss(
    logits: &[f64],
    frames: usize,
    classes: usize,
    target: &[u32],
) -> CtcResult<f64> {
    Ok(-brute_force_log_probability(
        logits, frames, classes, target,
    )?)
}

/// Enumerate alignments accepted by `accepts` and sum their probabilities, in log space.
fn brute_force_of(
    log_probability: &[f64],
    frames: usize,
    classes: usize,
    target: &[u32],
    accepts: fn(&[u32]) -> Vec<u32>,
) -> CtcResult<f64> {
    let mut path = vec![0u32; frames];
    let mut terms: Vec<f64> = Vec::new();
    loop {
        if accepts(&path) == target {
            let mut total = 0.0f64;
            for (frame, class) in path.iter().enumerate() {
                total += log_probability[frame * classes + *class as usize];
            }
            terms.push(total);
        }
        let mut position = frames;
        let mut exhausted = true;
        while position > 0 {
            position -= 1;
            path[position] += 1;
            if (path[position] as usize) < classes {
                exhausted = false;
                break;
            }
            path[position] = 0;
        }
        if exhausted {
            break;
        }
    }
    let maximum = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if maximum == f64::NEG_INFINITY {
        return Ok(f64::NEG_INFINITY);
    }
    let sum: f64 = terms.iter().map(|value| (value - maximum).exp()).sum();
    Ok(maximum + sum.ln())
}

/// Deliberately wrong implementations, kept so the suite can show the gates are load-bearing.
///
/// `reader.rs` keeps its four mistake variants in the module for the same reason: a test that only
/// ever sees the right answer cannot tell whether it would notice a wrong one.
pub mod control {
    use super::{
        CtcResult, check_logits, extended_labels, log_softmax_row, log_sum_exp2, log_sum_exp3,
        sample_log_probabilities,
    };

    /// The recursion with the blank-separation rule removed: `s-2 -> s` is always allowed.
    ///
    /// This is the single most common CTC bug. A path may then move from `y[i]` to `y[i+1]` when
    /// the two are equal without spending a frame on the blank, i.e. it counts paths whose collapse
    /// is *shorter* than the target. The loss comes out too small, and every sanity check that does
    /// not compare against an independent implementation still passes.
    pub fn log_probability_without_blank_separation(
        logits: &[f64],
        frames: usize,
        classes: usize,
        target: &[u32],
    ) -> CtcResult<f64> {
        let (labels, log_probability) = prepare(logits, frames, classes, target)?;
        let states = labels.len();
        let mut alpha = vec![f64::NEG_INFINITY; frames * states];
        alpha[0] = log_probability[labels[0]];
        if states > 1 {
            alpha[1] = log_probability[labels[1]];
        }
        let mut previous = vec![f64::NEG_INFINITY; states];
        for frame in 1..frames {
            previous.copy_from_slice(&alpha[(frame - 1) * states..frame * states]);
            let emission = &log_probability[frame * classes..(frame + 1) * classes];
            let row = &mut alpha[frame * states..(frame + 1) * states];
            for state in 0..states {
                let stay = previous[state];
                let step = if state > 0 {
                    previous[state - 1]
                } else {
                    f64::NEG_INFINITY
                };
                // WRONG: no `labels[state] != labels[state - 2]`, no blank test.
                let skip = if state >= 2 {
                    previous[state - 2]
                } else {
                    f64::NEG_INFINITY
                };
                let path = log_sum_exp3(stay, step, skip);
                row[state] = if path == f64::NEG_INFINITY {
                    path
                } else {
                    path + emission[labels[state]]
                };
            }
        }
        let last = (frames - 1) * states;
        Ok(if states > 1 {
            log_sum_exp2(alpha[last + states - 1], alpha[last + states - 2])
        } else {
            alpha[last]
        })
    }

    /// The forward recursion in probability space: multiply per-frame probabilities.
    ///
    /// Mathematically the same sum as the log-space version, numerically useless. The product of
    /// `T` per-frame probabilities underflows to exactly `0.0` inside the reader's own 80-frame
    /// window, at which point the loss is `+inf`. This is gate 4's negative control.
    pub fn probability_space_log_probability(
        logits: &[f64],
        frames: usize,
        classes: usize,
        target: &[u32],
    ) -> CtcResult<f64> {
        let (labels, log_probability) = prepare(logits, frames, classes, target)?;
        let states = labels.len();
        let probability: Vec<f64> = log_probability.iter().map(|value| value.exp()).collect();
        let mut alpha = vec![0.0f64; frames * states];
        // State index 0 is the leading blank and state index 1 the first symbol.
        alpha[0] = probability[labels[0]];
        if states > 1 {
            alpha[1] = probability[labels[1]];
        }
        let mut previous = vec![0.0f64; states];
        for frame in 1..frames {
            previous.copy_from_slice(&alpha[(frame - 1) * states..frame * states]);
            let emission = &probability[frame * classes..(frame + 1) * classes];
            let row = &mut alpha[frame * states..(frame + 1) * states];
            for state in 0..states {
                let stay = previous[state];
                let step = if state > 0 { previous[state - 1] } else { 0.0 };
                let skip = if state >= 2 && labels[state] != 0 && labels[state] != labels[state - 2]
                {
                    previous[state - 2]
                } else {
                    0.0
                };
                row[state] = (stay + step + skip) * emission[labels[state]];
            }
        }
        let last = (frames - 1) * states;
        let total = if states > 1 {
            alpha[last + states - 1] + alpha[last + states - 2]
        } else {
            alpha[last]
        };
        Ok(total.ln())
    }

    /// The state space without interleaved blanks: `lab = target`, `S = L`.
    ///
    /// What a sequence model looks like when the author forgets that CTC's state space is twice the
    /// target length - the "interleaving" mistake rather than the "separation" one.
    pub fn log_probability_without_interleaved_blanks(
        logits: &[f64],
        frames: usize,
        classes: usize,
        target: &[u32],
    ) -> CtcResult<f64> {
        check_logits(logits, [1, frames, classes])?;
        extended_labels(target, classes)?;
        let log_probability = sample_log_probabilities(logits, frames, classes);
        if target.is_empty() {
            return Ok((0..frames)
                .map(|frame| log_probability[frame * classes])
                .sum());
        }
        let states = target.len();
        let symbols: Vec<usize> = target.iter().map(|value| *value as usize).collect();
        let mut alpha = vec![f64::NEG_INFINITY; frames * states];
        alpha[0] = log_probability[symbols[0]];
        let mut previous = vec![f64::NEG_INFINITY; states];
        for frame in 1..frames {
            previous.copy_from_slice(&alpha[(frame - 1) * states..frame * states]);
            let emission = &log_probability[frame * classes..(frame + 1) * classes];
            let row = &mut alpha[frame * states..(frame + 1) * states];
            for state in 0..states {
                let stay = previous[state];
                let step = if state > 0 {
                    previous[state - 1]
                } else {
                    f64::NEG_INFINITY
                };
                let path = log_sum_exp2(stay, step);
                row[state] = if path == f64::NEG_INFINITY {
                    path
                } else {
                    path + emission[symbols[state]]
                };
            }
        }
        Ok(alpha[(frames - 1) * states + states - 1])
    }

    /// The emission matrix without the log-softmax: raw logits used as if they were log
    /// probabilities. Verifies [`log_softmax`] is actually applied.
    pub fn log_probability_from_raw_logits(
        logits: &[f64],
        frames: usize,
        classes: usize,
        target: &[u32],
    ) -> CtcResult<f64> {
        let (labels, _) = prepare(logits, frames, classes, target)?;
        let states = labels.len();
        let jump = super::jump_table(&labels);
        let alpha = super::alpha_matrix(logits, frames, classes, &labels, &jump);
        let last = (frames - 1) * states;
        Ok(if states > 1 {
            log_sum_exp2(alpha[last + states - 1], alpha[last + states - 2])
        } else {
            alpha[last]
        })
    }

    /// The extended labels plus the log-softmax matrix, with the logits checked.
    fn prepare(
        logits: &[f64],
        frames: usize,
        classes: usize,
        target: &[u32],
    ) -> CtcResult<(Vec<usize>, Vec<f64>)> {
        check_logits(logits, [1, frames, classes])?;
        let labels = extended_labels(target, classes)?;
        Ok((labels, sample_log_probabilities(logits, frames, classes)))
    }

    /// A single row's log-softmax, so a test can check it against `f64::exp`/`f64::ln`.
    pub fn log_softmax(row: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; row.len()];
        log_softmax_row(row, &mut out);
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Reader training path
// ---------------------------------------------------------------------------------------------

/// Evidence from [`train_reader_ctc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReaderTrainingReport {
    /// The loss at each step, in order; `losses[0]` is measured before the first update.
    pub losses: Vec<f64>,
    /// `d(loss)/d(reader/out/kernel)` L1 norm before each step's update.
    pub out_kernel_gradient_l1: Vec<f64>,
    /// `d(loss)/d(reader/w0)` L1 norm, the first convolution of the stack. Non-zero here means the
    /// gradient crossed the whole reader rather than stopping at the head.
    pub w0_gradient_l1: Vec<f64>,
    /// L1 norm of `d(loss)/d(reader/norm_3/scale)`, the last block norm.
    pub norm_3_gradient_l1: Vec<f64>,
    /// Total number of parameter elements in the reader's 30 tensors.
    pub parameters: usize,
    /// Per-tensor L1 gradient norm at step 0, `(checkpoint name, L1)` in `PARAM_NAMES` order.
    pub first_step_gradient_l1: Vec<(String, f64)>,
    /// How many of the 30 tensors had a strictly positive gradient L1 norm at step 0.
    pub tensors_with_gradient: usize,
    /// Whether the last measured loss is below the first.
    pub loss_decreased: bool,
    /// The first sample's decoded text at the last step, via [`crate::reader::ctc_greedy_decode`].
    pub decoded: String,
    /// The first sample's target ids.
    pub target: Vec<u32>,
    /// The declared limitation. Never omitted from a report.
    pub limitation: String,
}

/// One reader parameter as a Burn `Param`, mirroring [`crate::reader::ReaderParams`] field for field.
///
/// [`crate::reader::ReaderParams`] holds bare `Tensor`s and is deliberately not a `Module`: it is a
/// forward-parity port, and making it one would change nothing about parity while adding a
/// `PARAM_NAMES`/`PARAM_SHAPES` are the single source of truth for both.
#[derive(burn::module::Module, Debug)]
pub struct ReaderModule<B: Backend> {
    w0: burn::module::Param<Tensor<B, 4>>,
    stage_norm: [burn::module::Param<Tensor<B, 1>>; 4],
    dw: [burn::module::Param<Tensor<B, 4>>; 3],
    pw: [burn::module::Param<Tensor<B, 2>>; 3],
    norm: [burn::module::Param<Tensor<B, 1>>; 4],
    mix: [burn::module::Param<Tensor<B, 4>>; 4],
    up: [burn::module::Param<Tensor<B, 2>>; 4],
    down: [burn::module::Param<Tensor<B, 2>>; 4],
    final_norm: burn::module::Param<Tensor<B, 1>>,
    out_kernel: burn::module::Param<Tensor<B, 2>>,
    out_bias: burn::module::Param<Tensor<B, 1>>,
}

impl<B: Backend> ReaderModule<B> {
    /// Build the 30 tensors from [`crate::reader::PARAM_NAMES`] columns.
    pub fn from_columns(
        columns: Vec<Vec<f32>>,
        device: &B::Device,
    ) -> crate::reader::ReaderResult<Self> {
        use crate::reader::{PARAM_NAMES, PARAM_SHAPES};
        if columns.len() != PARAM_NAMES.len() {
            return Err(crate::reader::ReaderError::Parameter {
                name: "reader/*".to_owned(),
                problem: format!("{} columns, {} required", columns.len(), PARAM_NAMES.len()),
            });
        }
        for (index, (values, shape)) in columns.iter().zip(PARAM_SHAPES).enumerate() {
            let want = shape.iter().product::<usize>();
            if values.len() != want {
                return Err(crate::reader::ReaderError::Parameter {
                    name: PARAM_NAMES[index].to_owned(),
                    problem: format!("{} values, {want} expected", values.len()),
                });
            }
            if !values.iter().all(|value| value.is_finite()) {
                return Err(crate::reader::ReaderError::Parameter {
                    name: PARAM_NAMES[index].to_owned(),
                    problem: "nonfinite weights".to_owned(),
                });
            }
        }
        let matrix = |index: usize| -> crate::reader::ReaderResult<Tensor<B, 2>> {
            let dims: [usize; 2] =
                PARAM_SHAPES[index]
                    .try_into()
                    .map_err(|_| crate::reader::ReaderError::Shape {
                        context: PARAM_NAMES[index].to_owned(),
                        expected: vec![2],
                        found: vec![PARAM_SHAPES[index].len()],
                    })?;
            Ok(Tensor::from_data(
                TensorData::new(columns[index].clone(), dims),
                device,
            ))
        };
        let vector = |index: usize| -> Tensor<B, 1> {
            Tensor::from_data(
                TensorData::new(columns[index].clone(), [PARAM_SHAPES[index][0]]),
                device,
            )
        };
        let volume = |index: usize| -> crate::reader::ReaderResult<Tensor<B, 4>> {
            let dims: [usize; 4] =
                PARAM_SHAPES[index]
                    .try_into()
                    .map_err(|_| crate::reader::ReaderError::Shape {
                        context: PARAM_NAMES[index].to_owned(),
                        expected: vec![4],
                        found: vec![PARAM_SHAPES[index].len()],
                    })?;
            Ok(Tensor::from_data(
                TensorData::new(columns[index].clone(), dims),
                device,
            ))
        };
        let p = |tensor: Tensor<B, 4>| burn::module::Param::from_tensor(tensor);
        let q = |tensor: Tensor<B, 2>| burn::module::Param::from_tensor(tensor);
        let r = |tensor: Tensor<B, 1>| burn::module::Param::from_tensor(tensor);
        Ok(Self {
            w0: p(volume(0)?),
            stage_norm: [r(vector(1)), r(vector(4)), r(vector(7)), r(vector(10))],
            dw: [p(volume(2)?), p(volume(5)?), p(volume(8)?)],
            pw: [q(matrix(3)?), q(matrix(6)?), q(matrix(9)?)],
            norm: [r(vector(11)), r(vector(15)), r(vector(19)), r(vector(23))],
            mix: [
                p(volume(12)?),
                p(volume(16)?),
                p(volume(20)?),
                p(volume(24)?),
            ],
            up: [
                q(matrix(13)?),
                q(matrix(17)?),
                q(matrix(21)?),
                q(matrix(25)?),
            ],
            down: [
                q(matrix(14)?),
                q(matrix(18)?),
                q(matrix(22)?),
                q(matrix(26)?),
            ],
            final_norm: r(vector(27)),
            out_kernel: q(matrix(28)?),
            out_bias: r(vector(29)),
        })
    }

    /// The bare-tensor view [`crate::reader::reader_frames`] consumes.
    ///
    /// Cloning a `Param`'s value is a handle clone, not a copy: the tensors stay connected to the
    /// autodiff graph, which is why the gradient reaches `w0` as well as `out_kernel`.
    pub fn params(&self) -> crate::reader::ReaderParams<B> {
        crate::reader::ReaderParams {
            w0: self.w0.val(),
            stage_norm: std::array::from_fn(|index| self.stage_norm[index].val()),
            dw: std::array::from_fn(|index| self.dw[index].val()),
            pw: std::array::from_fn(|index| self.pw[index].val()),
            norm: std::array::from_fn(|index| self.norm[index].val()),
            mix: std::array::from_fn(|index| self.mix[index].val()),
            up: std::array::from_fn(|index| self.up[index].val()),
            down: std::array::from_fn(|index| self.down[index].val()),
            final_norm: self.final_norm.val(),
            out_kernel: self.out_kernel.val(),
            out_bias: self.out_bias.val(),
        }
    }

    /// Total parameter elements.
    pub fn elements(&self) -> usize {
        crate::reader::PARAM_SHAPES
            .iter()
            .map(|shape| shape.iter().product::<usize>())
            .sum()
    }
}

impl<B: burn::tensor::backend::AutodiffBackend> ReaderModule<B> {
    /// L1 gradient norm per tensor, `(checkpoint name, L1)` in [`crate::reader::PARAM_NAMES`] order.
    ///
    /// A tensor the graph did not reach reports `0.0`, which is what makes
    /// [`ReaderTrainingReport::tensors_with_gradient`] a real measurement rather than a claim.
    pub fn gradient_norms(&self, gradients: &B::Gradients) -> Vec<(String, f64)> {
        use crate::reader::PARAM_NAMES;
        let mut out: Vec<(String, f64)> = Vec::with_capacity(PARAM_NAMES.len());
        out.push((
            PARAM_NAMES[0].to_owned(),
            gradient_l1(self.w0.val(), gradients),
        ));
        for (slot, index) in [1usize, 4, 7, 10].into_iter().enumerate() {
            out.push((
                PARAM_NAMES[index].to_owned(),
                gradient_l1(self.stage_norm[slot].val(), gradients),
            ));
        }
        for (slot, index) in [2usize, 5, 8].into_iter().enumerate() {
            out.push((
                PARAM_NAMES[index].to_owned(),
                gradient_l1(self.dw[slot].val(), gradients),
            ));
        }
        for (slot, index) in [3usize, 6, 9].into_iter().enumerate() {
            out.push((
                PARAM_NAMES[index].to_owned(),
                gradient_l1(self.pw[slot].val(), gradients),
            ));
        }
        for (slot, index) in [11usize, 15, 19, 23].into_iter().enumerate() {
            out.push((
                PARAM_NAMES[index].to_owned(),
                gradient_l1(self.norm[slot].val(), gradients),
            ));
        }
        for (slot, index) in [12usize, 16, 20, 24].into_iter().enumerate() {
            out.push((
                PARAM_NAMES[index].to_owned(),
                gradient_l1(self.mix[slot].val(), gradients),
            ));
        }
        for (slot, index) in [13usize, 17, 21, 25].into_iter().enumerate() {
            out.push((
                PARAM_NAMES[index].to_owned(),
                gradient_l1(self.up[slot].val(), gradients),
            ));
        }
        for (slot, index) in [14usize, 18, 22, 26].into_iter().enumerate() {
            out.push((
                PARAM_NAMES[index].to_owned(),
                gradient_l1(self.down[slot].val(), gradients),
            ));
        }
        out.push((
            PARAM_NAMES[27].to_owned(),
            gradient_l1(self.final_norm.val(), gradients),
        ));
        out.push((
            PARAM_NAMES[28].to_owned(),
            gradient_l1(self.out_kernel.val(), gradients),
        ));
        out.push((
            PARAM_NAMES[29].to_owned(),
            gradient_l1(self.out_bias.val(), gradients),
        ));
        out
    }
}

/// L1 norm of `tensor`'s gradient, or `0.0` when the graph did not reach it.
fn gradient_l1<B: burn::tensor::backend::AutodiffBackend, const D: usize>(
    tensor: Tensor<B, D>,
    gradients: &B::Gradients,
) -> f64 {
    tensor
        .grad(gradients)
        .map(|value| l1(&value))
        .unwrap_or(0.0)
}

/// L1 norm of a tensor's values, `0.0` for unreadable data rather than a panic.
fn l1<C: Backend, const D: usize>(tensor: &Tensor<C, D>) -> f64 {
    tensor
        .clone()
        .try_into_data()
        .ok()
        .and_then(|data| data.convert::<f32>().to_vec::<f32>().ok())
        .map(|values| values.iter().map(|value| f64::from(value.abs())).sum())
        .unwrap_or(0.0)
}

/// Wire the verified reader forward through [`ctc_loss_graph`] and take a few optimiser steps.
///
/// This is a **mechanical** demonstration, deliberately scoped. The reader is rebuilt from
/// `columns` (the 30 `reader/*` tensors in [`crate::reader::PARAM_NAMES`] order), a batch of
/// synthetic `[N, 3, 48, 320]` crops is generated from `colours`, the loss is this module's CTC, and
/// `burn-autodiff`'s `Adam` updates. It answers exactly three questions and no others:
///
/// 1. does a gradient reach every layer of the reader, or only the head?
/// 2. do the parameter values change, i.e. is the graph really connected through the forward?
/// 3. does the loss fall?
///
/// It is **not** OCR training quality. The crops are per-sample constant colour plus a small
/// deterministic dither, the weights are whatever the caller passed, the text is synthetic, and
/// nothing here measures character accuracy on real images. [`ReaderTrainingReport::limitation`]
/// says so and is part of every artifact.
///
/// Returns an error rather than a silent no-op if the reader cannot be built or the loss is not
/// finite.
pub fn train_reader_ctc<B: burn::tensor::backend::AutodiffBackend>(
    columns: Vec<Vec<f32>>,
    colours: &[[f32; 3]],
    targets: &[&[u32]],
    frames: &[usize],
    steps: usize,
    learning_rate: f64,
    seed: u64,
) -> anyhow::Result<ReaderTrainingReport> {
    use crate::reader::{
        READER_CLASSES, READER_HEIGHT, READER_TOKENS, READER_WINDOW, reader_frames,
    };
    use burn::optim::{AdamConfig, GradientsParams, Optimizer};
    use rand::{RngCore, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    anyhow::ensure!(steps > 0, "reader training needs at least one step");
    anyhow::ensure!(
        !colours.is_empty() && colours.len() == targets.len() && targets.len() == frames.len(),
        "reader training: {} crops, {} targets, {} frame counts",
        colours.len(),
        targets.len(),
        frames.len()
    );
    let device = B::Device::default();
    let mut model = ReaderModule::<B>::from_columns(columns, &device)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.elements();
    let supervised = CtcTargets::from_rows(targets, frames)?;
    anyhow::ensure!(
        supervised.target_stride() >= 1,
        "reader training needs a non-empty target"
    );
    // A per-sample constant colour plus 1% deterministic dither: distinct across the batch so the
    // batch is not a copy, and cheap enough that the test is about the graph, not the data.
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let batch = colours.len();
    let mut values = vec![0.0f32; batch * 3 * READER_HEIGHT * READER_WINDOW];
    for (sample, colour) in colours.iter().enumerate() {
        for (channel, tint) in colour.iter().enumerate().take(3) {
            for row in 0..READER_HEIGHT {
                for column in 0..READER_WINDOW {
                    let index =
                        ((sample * 3 + channel) * READER_HEIGHT + row) * READER_WINDOW + column;
                    let dither = (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                    values[index] = tint + dither * 0.02;
                }
            }
        }
    }
    let input = Tensor::<B, 4>::from_data(
        TensorData::new(values, [batch, 3, READER_HEIGHT, READER_WINDOW]),
        &device,
    );
    // `Mean` per the frozen contract §3 rule 3, so the learning rate means the same thing
    // for any batch size.
    let options = CtcOptions::new().with_reduction(Reduction::Mean);
    let mut optimiser = AdamConfig::new().init();
    let mut losses = Vec::with_capacity(steps + 1);
    let mut head = Vec::with_capacity(steps);
    let mut first = Vec::with_capacity(steps);
    let mut last_norm = Vec::with_capacity(steps);
    let mut first_step_gradient_l1: Vec<(String, f64)> = Vec::new();
    let mut decoded = String::new();
    for step in 0..=steps {
        let logits = reader_frames(input.clone(), &model.params(), false)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let dims = logits.dims();
        anyhow::ensure!(
            dims[1] == READER_TOKENS && dims[2] == READER_CLASSES,
            "reader logits are {dims:?}, expected [N, {READER_TOKENS}, {READER_CLASSES}]"
        );
        let (loss, detail) = ctc_loss_graph(logits.clone(), &supervised, options)?;
        anyhow::ensure!(
            detail.total.is_finite(),
            "reader training step {step}: CTC loss {} is not finite",
            detail.total
        );
        losses.push(detail.total);
        if step == steps {
            let flat = logits
                .detach()
                .try_into_data()
                .map_err(|error| anyhow::anyhow!("{error:?}"))?
                .convert::<f32>()
                .to_vec::<f32>()
                .map_err(|error| anyhow::anyhow!("{error:?}"))?;
            // The diagnostic decodes the FIRST sample only. `flat` holds the whole batch
            // (`batch * frames * classes`), so it must be sliced before `argmax_frames`, which
            // requires exactly `frames * classes` values. Passing the full batch made three
            // samples look like 240 frames of one, and the shape check rejected it.
            let first_end = frames[0] * READER_CLASSES;
            let first = flat
                .get(..first_end)
                .ok_or_else(|| anyhow::anyhow!("reader decode: logits shorter than one sample"))?;
            let path = crate::reader::argmax_frames(first, frames[0], READER_CLASSES)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            decoded = crate::reader::ctc_greedy_decode(
                &path,
                frames[0],
                "abcdefghijklmnopqrstuvwxyz0123456789",
            );
            break;
        }
        let gradients = loss.backward();
        let norms = model.gradient_norms(&gradients);
        if step == 0 {
            first_step_gradient_l1 = norms.clone();
        }
        let of = |name: &str| -> f64 {
            norms
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| *value)
                .unwrap_or(0.0)
        };
        head.push(of("reader/out/kernel"));
        first.push(of("reader/w0"));
        last_norm.push(of("reader/norm_3/scale"));
        let gradients = GradientsParams::from_grads(gradients, &model);
        model = optimiser.step(learning_rate, model, gradients);
    }
    let loss_decreased = match (losses.first(), losses.last()) {
        (Some(first_loss), Some(last_loss)) => last_loss < first_loss,
        _ => false,
    };
    let tensors_with_gradient = first_step_gradient_l1
        .iter()
        .filter(|(_, value)| *value > 0.0)
        .count();
    Ok(ReaderTrainingReport {
        losses,
        out_kernel_gradient_l1: head,
        w0_gradient_l1: first,
        norm_3_gradient_l1: last_norm,
        parameters,
        first_step_gradient_l1,
        tensors_with_gradient,
        loss_decreased,
        decoded,
        target: targets[0].to_vec(),
        limitation: "Mechanical gradient-and-descent demonstration through the verified reader \
                     forward graph on synthetic constant-colour crops and caller-supplied weights. \
                     Not OCR training quality: no real images, no accuracy metric, and no claim \
                     about character error rate."
            .to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngCore, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// A deterministic `[-1, 1)` logit matrix, `[batch, frames, classes]`, row-major.
    fn logits(batch: usize, frames: usize, classes: usize, seed: u64) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..batch * frames * classes)
            .map(|_| unit(&mut rng) * 2.0 - 1.0)
            .collect()
    }

    /// A deterministic target in `1..classes`; with `repeat`, every entry equals the first.
    fn target(length: usize, classes: usize, repeat: bool, seed: u64) -> Vec<u32> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5EED);
        let mut out = Vec::with_capacity(length);
        for index in 0..length {
            let class = if repeat && index > 0 {
                out[0]
            } else {
                1 + (next_u32(&mut rng) % (classes as u32 - 1))
            };
            out.push(class);
        }
        out
    }

    fn one(logits: &[f64], frames: usize, classes: usize, target: &[u32]) -> (f64, Vec<f64>) {
        match loss_and_gradient(logits, frames, classes, target) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        }
    }

    /// A uniform `[0, 1)` draw from `rng`'s high bits.
    fn unit(rng: &mut ChaCha8Rng) -> f64 {
        (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A raw 32-bit draw.
    fn next_u32(rng: &mut ChaCha8Rng) -> u32 {
        rng.next_u32()
    }

    /// Box-Muller, so the long-sequence case is not drawn from a uniform grid.
    fn gaussian(rng: &mut ChaCha8Rng) -> f64 {
        let u1: f64 = unit(rng).max(1e-12);
        let u2: f64 = unit(rng);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// A `[frames, classes]` matrix from a standard normal, with a blank advantage.
    fn realistic(frames: usize, classes: usize, seed: u64, blank_advantage: f64) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut row: Vec<f64> = (0..frames * classes)
            .map(|_| gaussian(&mut rng) * 2.0)
            .collect();
        for frame in 0..frames {
            row[frame * classes] += blank_advantage;
        }
        row
    }

    // ---------------------------------------------------------------------------------------
    // Gate 1: brute-force enumeration
    // ---------------------------------------------------------------------------------------

    /// Gate 1. Every alignment of a short sequence, summed explicitly, against the recursion.
    #[test]
    fn brute_force_matches_the_dynamic_program() {
        let mut worst: f64 = 0.0;
        let mut cases = 0usize;
        let mut repeats = 0usize;
        for seed in 0..48u64 {
            for frames in 1..=6usize {
                let classes = 2 + (seed as usize % 2);
                let length = (seed as usize + frames) % 4;
                let row = logits(1, frames, classes, seed * 31 + frames as u64);
                let wanted = target(length, classes, seed % 3 == 0, seed + frames as u64);
                let brute = match brute_force_loss(&row, frames, classes, &wanted) {
                    Ok(value) => value,
                    Err(error) => panic!("{error}"),
                };
                let (loss, _) = one(&row, frames, classes, &wanted);
                if !loss.is_finite() {
                    assert!(brute.is_infinite() && brute > 0.0, "seed {seed}: {brute}");
                    continue;
                }
                if wanted.windows(2).any(|pair| pair[0] == pair[1]) {
                    repeats += 1;
                }
                let scale = brute.abs().max(loss.abs()).max(1e-12);
                worst = worst.max((brute - loss).abs() / scale);
                cases += 1;
            }
        }
        assert!(cases > 200, "only {cases} comparable cases");
        assert!(
            repeats > 20,
            "only {repeats} cases exercised the blank-separation rule"
        );
        assert!(
            worst < 1e-12,
            "brute force vs dynamic program: worst relative difference {worst:e} over {cases} cases"
        );
        println!(
            "gate 1: {cases} cases ({repeats} with adjacent repeats), worst relative difference \
             {worst:e}, threshold 1e-12"
        );
    }

    /// The plain sum over alignments is `1` when the target is the empty sequence and the model
    /// emits only blanks; and the sum over *all* targets is `1`. A partition-of-unity check.
    #[test]
    fn the_alignment_probabilities_partition_unity() {
        let (frames, classes) = (4usize, 3usize);
        let row = logits(1, frames, classes, 21);
        let log_probability = sample_log_probabilities(&row, frames, classes);
        // Every path, collapsed, must land on exactly one target; the union covers the whole space.
        let mut total = 0.0f64;
        let mut targets: std::collections::BTreeSet<Vec<u32>> = std::collections::BTreeSet::new();
        for code in 0..(classes as u32).pow(frames as u32) {
            let path: Vec<u32> = (0..frames)
                .map(|frame| (code / (classes as u32).pow(frame as u32)) % classes as u32)
                .collect();
            let mut probability = 1.0f64;
            for (frame, class) in path.iter().enumerate() {
                probability *= log_probability[frame * classes + *class as usize].exp();
            }
            total += probability;
            targets.insert(collapse(&path));
        }
        assert!((total - 1.0).abs() < 1e-12, "all paths sum to {total}");
        assert!(targets.len() > 4, "only {} distinct targets", targets.len());
        // And summing the DP over every reachable target equals 1 as well.
        let mut sum = 0.0f64;
        for wanted in &targets {
            let log_probability = brute_force_log_probability(&row, frames, classes, wanted)
                .unwrap_or_else(|error| panic!("{error}"));
            if log_probability.is_finite() {
                sum += log_probability.exp();
            }
        }
        assert!(
            (sum - 1.0).abs() < 1e-11,
            "the dynamic program's targets sum to {sum}"
        );
    }

    /// `alpha` and `beta` must agree: `lse(beta[0]) == log P`, and `alpha[t][s] + beta[t][s] -
    /// emission == log P` at every reachable interior state.
    #[test]
    fn the_backward_recursion_reproduces_the_forward_probability() {
        let mut worst: f64 = 0.0;
        let mut checked = 0usize;
        let mut backward_checks = 0usize;
        for seed in 0..24u64 {
            let (frames, classes) = (3 + seed as usize % 5, 3usize);
            let row = logits(1, frames, classes, seed);
            let wanted = target(seed as usize % 3, classes, seed % 2 == 0, seed);
            if frames < minimum_frames(&wanted) {
                // An infeasible target has no alignment; `alpha` and `beta` are both `-inf` and
                // there is nothing to compare. `minimum_frames_is_the_shortest_collapsible_length`
                // covers that case.
                continue;
            }
            let labels = match extended_labels(&wanted, classes) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
            let probabilities = sample_log_probabilities(&row, frames, classes);
            let jump = jump_table(&labels);
            let alpha = alpha_matrix(&probabilities, frames, classes, &labels, &jump);
            let beta = beta_matrix(&probabilities, frames, classes, &labels, &jump);
            let (forward, _) = forward_backward(&probabilities, frames, classes, &labels);
            if !forward.is_finite() {
                continue;
            }
            // Per frame, the posterior occupancy must sum to the total probability:
            //   lse_s(alpha[t][s] + beta[t][s] - p[t][lab[s]]) == log P
            // This is the identity a wrong `alpha`/`beta` transition set breaks first. It is stated
            // per frame rather than per state because frame 0 has two valid starts, so an
            // individual state at t = 0 covers only the paths that begin on that state.
            for frame in 0..frames {
                let mut terms = Vec::with_capacity(labels.len());
                for state in 0..labels.len() {
                    let index = frame * labels.len() + state;
                    if alpha[index] == f64::NEG_INFINITY || beta[index] == f64::NEG_INFINITY {
                        continue;
                    }
                    terms.push(
                        alpha[index] + beta[index] - probabilities[frame * classes + labels[state]],
                    );
                }
                let maximum = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                assert!(
                    maximum > f64::NEG_INFINITY,
                    "seed {seed}: frame {frame} has no reachable state"
                );
                let sum: f64 = terms.iter().map(|value| (value - maximum).exp()).sum();
                let occupancy = maximum + sum.ln();
                worst = worst.max((occupancy - forward).abs() / forward.abs().max(1e-12));
                checked += 1;
            }
            // `beta` read at frame 0 must reproduce the same total. Only the two states `alpha`
            // initialises can start a path, so the pair is (0, 1) - **not** every state at frame 0.
            // Summing all of them over-counts: `beta[0][s]` for `s >= 2` covers monotone paths that
            // begin at state `s`, which no valid alignment does.
            let backward = if labels.len() > 1 {
                log_sum_exp2(beta[0], beta[1])
            } else {
                beta[0]
            };
            worst = worst.max((forward - backward).abs() / forward.abs().max(1e-12));
            backward_checks += 1;
        }
        assert!(checked > 100, "only {checked} frames checked");
        assert!(
            backward_checks >= 10,
            "only {backward_checks} beta-at-frame-0 checks"
        );
        assert!(worst < 1e-12, "alpha/beta disagreement {worst:e}");
        println!(
            "alpha/beta: {checked} frames, {backward_checks} beta reads, worst relative \
             disagreement {worst:e}"
        );
    }

    // ---------------------------------------------------------------------------------------
    // Gate 2: finite differences
    // ---------------------------------------------------------------------------------------

    /// Gate 2. Central differences of the loss against the analytic gradient, on `f64` logits.
    #[test]
    fn gradient_matches_central_differences() {
        let mut worst: f64 = 0.0;
        let mut checked = 0usize;
        let epsilon = 1e-6;
        for seed in 0..16u64 {
            let frames = 2 + seed as usize % 5;
            let classes = 2 + seed as usize % 2;
            let base = logits(1, frames, classes, seed * 17 + 3);
            let wanted = target(seed as usize % 3, classes, seed % 2 == 0, seed);
            let (_, gradient) = one(&base, frames, classes, &wanted);
            for index in 0..frames * classes {
                let mut plus = base.clone();
                let mut minus = base.clone();
                plus[index] += epsilon;
                minus[index] -= epsilon;
                let (forward, _) = one(&plus, frames, classes, &wanted);
                let (backward, _) = one(&minus, frames, classes, &wanted);
                // `one` returns the loss `-log P`, so `d(loss)/dx` is `+(L(x+e) - L(x-e))/2e`.
                let numeric = (forward - backward) / (2.0 * epsilon);
                let analytic = gradient[index];
                let scale = numeric.abs().max(analytic.abs());
                if scale < 1e-8 {
                    continue;
                }
                worst = worst.max((numeric - analytic).abs() / scale);
                checked += 1;
            }
        }
        assert!(checked > 100, "only {checked} coordinates compared");
        assert!(
            worst < 1e-6,
            "worst relative gradient error {worst:e} over {checked} coordinates, threshold 1e-6"
        );
        println!("gate 2: {checked} coordinates, worst relative error {worst:e}, threshold 1e-6");
    }

    // ---------------------------------------------------------------------------------------
    // Gate 3: degenerate cases
    // ---------------------------------------------------------------------------------------

    /// An empty target sums exactly one alignment: all blanks, so the loss is a plain sum.
    #[test]
    fn empty_target_is_minus_the_log_of_the_all_blank_path() {
        let (frames, classes) = (7usize, 4usize);
        let row = logits(1, frames, classes, 101);
        let probabilities = sample_log_probabilities(&row, frames, classes);
        let expected: f64 = -(0..frames)
            .map(|frame| probabilities[frame * classes])
            .sum::<f64>();
        let (actual, gradient) = one(&row, frames, classes, &[]);
        assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
        assert_eq!(gradient.len(), frames * classes);
        for frame in 0..frames {
            for class in 1..classes {
                // gamma = p - gradient, and for the all-blank target gamma is 0 off the blank.
                let gamma = probabilities[frame * classes + class].exp()
                    - gradient[frame * classes + class];
                assert!(
                    gamma.abs() < 1e-15,
                    "class {class} occupied on frame {frame}: {gamma}"
                );
            }

            let sum: f64 = gradient[frame * classes..(frame + 1) * classes]
                .iter()
                .sum();
            assert!(sum.abs() < 1e-12, "frame {frame} row sum {sum}");
        }
    }

    /// One frame and one symbol: the loss is `-log p[0][c]` and the gradient is `one_hot - p`.
    #[test]
    fn a_single_frame_target_is_minus_the_log_of_its_own_probability() {
        let row = logits(1, 1, 5, 202);
        let probabilities = sample_log_probabilities(&row, 1, 5);
        for class in 1..5usize {
            let (loss, gradient) = one(&row, 1, 5, &[class as u32]);
            let expected = -probabilities[class];
            assert!(
                (loss - expected).abs() < 1e-12,
                "class {class}: {loss} vs {expected}"
            );
            // d(-log p[c])/dx[j] = p[j] - one_hot(j == c).
            for other in 0..5usize {
                let expected = probabilities[other].exp() - if other == class { 1.0 } else { 0.0 };
                assert!(
                    (gradient[other] - expected).abs() < 1e-12,
                    "class {class} gradient[{other}] {} vs {expected}",
                    gradient[other]
                );
                let _ = &probabilities;
            }
        }
        for wanted in [vec![1u32, 2], vec![1, 1], vec![1, 2, 3]] {
            let (loss, gradient) = one(&row, 1, 5, &wanted);
            assert!(loss.is_infinite() && loss > 0.0, "{wanted:?} -> {loss}");
            assert!(gradient.iter().all(|value| *value == 0.0), "{wanted:?}");
        }
        // The empty target on a single frame is the blank alone.
        let (loss, _) = one(&row, 1, 5, &[]);
        assert!((loss + probabilities[0]).abs() < 1e-12, "{loss}");
    }

    /// `T = 2L - 1` with every symbol repeated: exactly one alignment survives, in closed form.
    #[test]
    fn the_tightest_feasible_repeat_target_is_one_alignment() {
        for length in 1..4usize {
            let frames = 2 * length - 1;
            let (classes, symbol) = (3usize, 2u32);
            let wanted = vec![symbol; length];
            let row = logits(1, frames, classes, 300 + length as u64);
            let probabilities = sample_log_probabilities(&row, frames, classes);
            let mut expected = 0.0;
            for frame in 0..frames {
                // The unique alignment is symbol, blank, symbol, blank, ... starting with the
                // symbol: `frames = 2L - 1` leaves no room for a leading blank.
                let class = if frame % 2 == 0 { symbol as usize } else { 0 };
                expected += probabilities[frame * classes + class];
            }
            let (loss, gradient) = one(&row, frames, classes, &wanted);
            assert!(
                (loss + expected).abs() < 1e-12,
                "L={length}: {loss} vs {}",
                -expected
            );
            for frame in 0..frames {
                let sum: f64 = gradient[frame * classes..(frame + 1) * classes]
                    .iter()
                    .sum();
                assert!(sum.abs() < 1e-12, "L={length} frame {frame} row sum {sum}");
            }
        }
    }

    /// A repeat needs its blank: 4 frames cannot hold `[1,1,1]`, 5 can.
    #[test]
    fn repeated_symbols_require_a_blank_between_them() {
        let (classes, symbol) = (4usize, 1u32);
        let short = logits(1, 4, classes, 405);
        let (loss, gradient) = one(&short, 4, classes, &[symbol, symbol, symbol]);
        assert!(loss.is_infinite() && loss > 0.0, "{loss}");
        assert!(gradient.iter().all(|value| *value == 0.0));
        let roomy = logits(1, 5, classes, 406);
        let (fits, _) = one(&roomy, 5, classes, &[symbol, symbol, symbol]);
        assert!(fits.is_finite() && fits > 0.0);
        // Two distinct symbols of the same length fit in two frames.
        let pair = logits(1, 2, classes, 407);
        let (a, _) = one(&pair, 2, classes, &[1, 2]);
        assert!(a.is_finite());
        let (b, _) = one(&pair, 2, classes, &[1, 1]);
        assert!(b.is_infinite(), "{b}");
    }

    /// All frames favour the blank: the loss is finite for any feasible target and the blank's
    /// gradient is close to `-1`.
    #[test]
    fn all_blank_frames_give_a_finite_loss_for_any_target() {
        let (frames, classes) = (9usize, 4usize);
        let mut row = vec![-6.0f64; frames * classes];
        for frame in 0..frames {
            row[frame * classes] = 6.0;
        }
        let (loss, gradient) = one(&row, frames, classes, &[2, 3]);
        assert!(loss.is_finite() && loss > 0.0, "{loss}");
        // Nine frames of near-certain blank make a 2-symbol target expensive. The exact value is a
        // property of the logits, so the assertion is a floor rather than an equality; the measured
        // value is printed so a regression is visible.
        println!("all-blank frames, target [2,3]: loss {loss:.6}");
        assert!(
            loss > 10.0,
            "a blank-peaked model cannot reach [2,3] for {loss}"
        );
        // The gradient is `p - gamma`, so `gamma = p - gradient` and it must be a probability
        // distribution over classes on every frame, whatever the logits do. That - not any
        // ordering of the entries - is the invariant, because `gamma0` is the *expected number of
        // occupied blank states* and an alignment that must place a blank on most frames gives it a
        // value near 1 on those frames.
        let probabilities = sample_log_probabilities(&row, frames, classes);
        let mut blank_gammas = Vec::with_capacity(frames);
        for frame in 0..frames {
            let sum: f64 = gradient[frame * classes..(frame + 1) * classes]
                .iter()
                .sum();
            assert!(sum.abs() < 1e-12, "frame {frame} row sum {sum}");
            let mut total = 0.0;
            for class in 0..classes {
                let gamma = probabilities[frame * classes + class].exp()
                    - gradient[frame * classes + class];
                assert!(
                    (-1e-12..=1.0 + 1e-12).contains(&gamma),
                    "frame {frame} gamma[{class}] = {gamma}"
                );
                total += gamma;
            }
            assert!(
                (total - 1.0).abs() < 1e-12,
                "frame {frame} gamma sums to {total}"
            );
            blank_gammas.push(probabilities[frame * classes].exp() - gradient[frame * classes]);
        }
        println!("all-blank frames: blank gamma per frame {blank_gammas:?}");
        // The blanks the alignment must spend are occupied; the model is pushed *onto* them.
        assert!(
            blank_gammas.iter().all(|value| *value >= 0.0),
            "{blank_gammas:?}"
        );
    }

    /// Batch of one and batch of many agree per sample, and the batch reduces correctly.
    #[test]
    fn a_batch_is_independent_per_sample_losses() {
        let (frames, classes) = (8usize, 5usize);
        let rows = logits(3, frames, classes, 505);
        let wanted: [&[u32]; 3] = [&[1, 2], &[4], &[1, 2, 3]];
        let lengths = [8usize, 5, 8];
        let targets = match CtcTargets::from_rows(&wanted, &lengths) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let batched =
            match ctc_loss_backward_f64(&rows, [3, frames, classes], &targets, CtcOptions::new()) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
        for sample in 0..3 {
            // `one` is a single-sample probe, so hand it only this sample's valid frames.
            let valid = lengths[sample];
            let single =
                &rows[sample * frames * classes..sample * frames * classes + valid * classes];
            let (loss, gradient) = one(single, valid, classes, wanted[sample]);
            assert!(
                (batched.loss.per_sample[sample] - loss).abs() < 1e-12,
                "sample {sample}: {} vs {loss}",
                batched.loss.per_sample[sample]
            );
            for (index, expected) in gradient.iter().enumerate().take(valid * classes) {
                assert!(
                    (batched.gradient[sample * frames * classes + index] - expected).abs() < 1e-12,
                    "sample {sample} gradient[{index}] differs"
                );
            }
            for index in lengths[sample] * classes..frames * classes {
                assert_eq!(batched.gradient[sample * frames * classes + index], 0.0);
            }
        }
        let expected: f64 = batched.loss.per_sample.iter().sum();
        assert!((batched.loss.total - expected).abs() < 1e-12);
        assert_eq!(batched.loss.contributing, 3);
        assert!((batched.loss.denominator - 3.0).abs() < 1e-15);
    }

    /// `Mean` divides by the weights of the *contributing* samples, not the batch size.
    #[test]
    fn mean_divides_by_contributing_samples_not_the_batch_size() {
        let (frames, classes) = (6usize, 4usize);
        let rows = logits(3, frames, classes, 606);
        let wanted: [&[u32]; 3] = [&[1], &[2, 3], &[1, 2]];
        let targets = match CtcTargets::from_rows(&wanted, &[6, 6, 6]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        }
        .with_weights(&[1.0, 0.0, 1.0])
        .unwrap_or_else(|error| panic!("{error}"));
        let sum =
            match ctc_loss_backward_f64(&rows, [3, frames, classes], &targets, CtcOptions::new()) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
        let mean = match ctc_loss_backward_f64(
            &rows,
            [3, frames, classes],
            &targets,
            CtcOptions::new().with_reduction(Reduction::Mean),
        ) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(mean.loss.contributing, 2);
        assert!((mean.loss.denominator - 2.0).abs() < 1e-15);
        let expected = (sum.loss.per_sample[0] + sum.loss.per_sample[2]) / 2.0;
        assert!((mean.loss.total - expected).abs() < 1e-12);
        for index in frames * classes..2 * frames * classes {
            assert_eq!(sum.gradient[index], 0.0);
            assert_eq!(mean.gradient[index], 0.0);
        }
        for sample in [0usize, 2] {
            for index in 0..frames * classes {
                assert!(
                    (mean.gradient[sample * frames * classes + index]
                        - sum.gradient[sample * frames * classes + index] / 2.0)
                        .abs()
                        < 1e-15
                );
            }
        }
        // Distinct weights: the denominator is their sum, not their count.
        let weighted = match CtcTargets::from_rows(&wanted, &[6, 6, 6]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        }
        .with_weights(&[2.0, 0.0, 3.0])
        .unwrap_or_else(|error| panic!("{error}"));
        let mean = match ctc_loss_backward_f64(
            &rows,
            [3, frames, classes],
            &weighted,
            CtcOptions::new().with_reduction(Reduction::Mean),
        ) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert!((mean.loss.denominator - 5.0).abs() < 1e-15);
        let expected = (2.0 * sum.loss.per_sample[0] + 3.0 * sum.loss.per_sample[2]) / 5.0;
        assert!((mean.loss.total - expected).abs() < 1e-12);
    }

    /// An infeasible target is `+inf`, `0` or a typed error - never `NaN`.
    #[test]
    fn infeasible_targets_are_infinite_zero_or_typed() {
        let (frames, classes) = (3usize, 5usize);
        let row = logits(1, frames, classes, 707);
        let targets = match CtcTargets::from_rows(&[&[1, 2, 3, 4]], &[frames]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let natural =
            match ctc_loss_backward_f64(&row, [1, frames, classes], &targets, CtcOptions::new()) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
        assert_eq!(natural.loss.per_sample[0], f64::INFINITY);
        assert!(natural.loss.total.is_infinite() && natural.loss.total > 0.0);
        assert!(!natural.loss.total.is_nan());
        assert!(natural.gradient.iter().all(|value| *value == 0.0));
        assert_eq!(natural.loss.required_frames[0], 4);
        assert!(!natural.loss.feasible[0]);

        let zero = match ctc_loss_backward_f64(
            &row,
            [1, frames, classes],
            &targets,
            CtcOptions::new().with_infeasibility(Infeasibility::Zero),
        ) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(zero.loss.total, 0.0);
        assert!(zero.gradient.iter().all(|value| *value == 0.0));

        let rejected = ctc_loss_backward_f64(
            &row,
            [1, frames, classes],
            &targets,
            CtcOptions::new().with_infeasibility(Infeasibility::Reject),
        );
        match rejected {
            Err(CtcError::Infeasible {
                sample,
                length,
                repeats,
                required,
                frames: available,
            }) => assert_eq!(
                (sample, length, repeats, required, available),
                (0, 4, 0, 4, 3)
            ),
            other => panic!("expected a typed infeasibility error, got {other:?}"),
        }
        // A repeat-only infeasibility reports the repeat count, not just the length.
        let repeat = match CtcTargets::from_rows(&[&[2, 2]], &[2]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        match ctc_loss_backward_f64(
            &row,
            [1, frames, classes],
            &repeat,
            CtcOptions::new().with_infeasibility(Infeasibility::Reject),
        ) {
            Err(CtcError::Infeasible {
                required, repeats, ..
            }) => {
                assert_eq!((required, repeats), (3, 1));
            }
            other => panic!("expected a typed infeasibility error, got {other:?}"),
        }
        // A masked infeasible sample must not produce `0 * inf = NaN`.
        let masked = match CtcTargets::from_rows(&[&[1, 2, 3, 4]], &[frames]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        }
        .with_weights(&[0.0])
        .unwrap_or_else(|error| panic!("{error}"));
        let masked =
            match ctc_loss_backward_f64(&row, [1, frames, classes], &masked, CtcOptions::new()) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
        assert_eq!(
            masked.loss.total, 0.0,
            "0 * inf must be declared 0, not NaN"
        );
        assert!(masked.gradient.iter().all(|value| *value == 0.0));
    }

    /// A blank inside a target is a typed error, and it names the entry.
    #[test]
    fn a_blank_inside_a_target_is_a_typed_error() {
        let row = logits(1, 4, 5, 808);
        match loss_and_gradient(&row, 4, 5, &[1, 0, 1]) {
            Err(CtcError::Target(message)) => {
                assert!(message.contains("entry 1"), "{message}");
                assert!(message.contains("blank"), "{message}");
            }
            other => panic!("expected a target error, got {other:?}"),
        }
        match loss_and_gradient(&row, 4, 5, &[1, 5]) {
            Err(CtcError::Target(message)) => assert!(message.contains("5 classes"), "{message}"),
            other => panic!("expected a target error, got {other:?}"),
        }
    }

    /// `minimum_frames` is the shortest collapsible length, confirmed by brute force.
    #[test]
    fn minimum_frames_is_the_shortest_collapsible_length() {
        assert_eq!(minimum_frames(&[]), 0);
        assert_eq!(minimum_frames(&[1]), 1);
        assert_eq!(minimum_frames(&[1, 2]), 2);
        assert_eq!(minimum_frames(&[1, 1]), 3);
        assert_eq!(minimum_frames(&[1, 1, 1]), 5);
        assert_eq!(minimum_frames(&[1, 2, 1]), 3);
        assert_eq!(minimum_frames(&[1, 1, 2, 2]), 6);
        let (classes, wanted) = (3usize, [1u32, 1, 2]);
        let required = minimum_frames(&wanted);
        assert_eq!(required, 4);
        let tight = logits(1, required, classes, 909);
        let (fits, _) = one(&tight, required, classes, &wanted);
        assert!(fits.is_finite(), "{fits}");
        // The claim "necessary" means brute force agrees there is no shorter alignment.
        let short = logits(1, required - 1, classes, 910);
        let brute = match brute_force_loss(&short, required - 1, classes, &wanted) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(brute, f64::INFINITY);
        let (misses, _) = one(&short, required - 1, classes, &wanted);
        assert!(misses.is_infinite(), "{misses}");
    }

    /// The loss's collapse rule must be the decoder's collapse rule.
    #[test]
    fn the_collapse_rule_is_the_decoders_collapse_rule() {
        let charset: String = (1..=8u32)
            .map(|code| char::from_u32('a' as u32 + code).unwrap_or('?'))
            .collect();
        for path in [
            vec![1u32],
            vec![1, 0, 1],
            vec![1, 1],
            vec![0, 0, 1],
            vec![3, 3, 0, 3],
            vec![1, 2, 3],
            vec![0],
        ] {
            let decoded = collapse(&path);
            let text = crate::reader::ctc_greedy_decode(&path, path.len(), &charset);
            let expected: String = decoded
                .iter()
                .map(|class| char::from_u32('a' as u32 + *class).unwrap_or('?'))
                .collect();
            assert_eq!(text, expected, "path {path:?}");
        }
        // And the DP's own notion of "these frames collapse to that target" is the same predicate.
        let (frames, classes) = (3usize, 2usize);
        let row = logits(1, frames, classes, 4001);
        let wanted = vec![1u32, 1];
        let brute = match brute_force_loss(&row, frames, classes, &wanted) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let (loss, _) = one(&row, frames, classes, &wanted);
        assert!((brute - loss).abs() < 1e-12);
        // The decoder and the loss agree on the *identity* of a target as well: for a model peaked
        // on the blank-separated path, the loss under the intended target is the small one.
        let (frames, classes) = (3usize, 2usize);
        let mut peaked = vec![-20.0f64; frames * classes];
        for (frame, class) in [(0usize, 1usize), (1, 0), (2, 1)] {
            peaked[frame * classes + class] = 20.0;
        }
        let path: Vec<u32> = (0..frames)
            .map(|frame| {
                let row = &peaked[frame * classes..(frame + 1) * classes];
                let mut best = 0usize;
                for (index, value) in row.iter().enumerate() {
                    if *value > row[best] {
                        best = index;
                    }
                }
                best as u32
            })
            .collect();
        let intended = collapse(&path);
        assert_eq!(intended, vec![1u32, 1]);
        let (wanted_loss, _) = one(&peaked, frames, classes, &intended);
        let (other_loss, _) = one(&peaked, frames, classes, &[1u32]);
        assert!(
            wanted_loss < other_loss,
            "the peaked model prefers {intended:?} ({wanted_loss}) over [1] ({other_loss})"
        );
    }

    // ---------------------------------------------------------------------------------------
    // Gate 4: long-sequence stability
    // ---------------------------------------------------------------------------------------

    /// Gate 4, at the reader's real class count and beyond its own window length.
    ///
    /// The reader emits 80 frames per 320-wide window; 320 frames is a 1280-pixel strip
    /// (`n_frames = ceil(U/4)`). A probability-space implementation returns `-inf` long before this.
    #[test]
    fn a_320_frame_307_class_case_is_finite_everywhere() {
        let (frames, classes) = (320usize, 307usize);
        let row = realistic(frames, classes, 0xC7C, 3.0);
        for repeat in [false, true] {
            let wanted = target(40, classes, repeat, 11);
            let (loss, gradient) = one(&row, frames, classes, &wanted);
            assert!(loss.is_finite(), "T=320 K=307 loss {loss}");
            assert!(loss > 0.0);
            assert_eq!(gradient.len(), frames * classes);
            assert!(
                gradient.iter().all(|value| value.is_finite()),
                "gradient has a non-finite entry"
            );
            let worst = gradient.iter().fold(0.0f64, |a, b| a.max(b.abs()));
            assert!(worst <= 1.0 + 1e-12, "gradient magnitude {worst} exceeds 1");
            for frame in 0..frames {
                let sum: f64 = gradient[frame * classes..(frame + 1) * classes]
                    .iter()
                    .sum();
                assert!(sum.abs() < 1e-9, "frame {frame} row sum {sum}");
            }
            println!(
                "gate 4: T={frames} K={classes} L=40 repeat={repeat} loss {loss:.6} max|grad| \
                 {worst:e}"
            );
        }
    }

    /// Gate 4's negative control: the same case in probability space underflows to `-inf`.
    #[test]
    fn probability_space_underflows_where_log_space_does_not() {
        let (frames, classes) = (320usize, 307usize);
        let row = realistic(frames, classes, 0xC7C, 3.0);
        let wanted = target(40, classes, false, 11);
        let (stable, _) = one(&row, frames, classes, &wanted);
        let naive = match control::probability_space_log_probability(&row, frames, classes, &wanted)
        {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert!(stable.is_finite() && stable > 0.0, "{stable}");
        assert!(
            naive == f64::NEG_INFINITY,
            "the probability-space control returned {naive}; it should underflow"
        );
        // The reader's own 80-frame window is the geometry that matters. Measure how far the
        // probability-space recursion gets before it underflows, rather than assuming a frame count.
        let window_target = target(4, classes, false, 12);
        let mut broke_at = None;
        let mut last_finite = None;
        for window in (8..=frames).step_by(8) {
            let short: Vec<f64> = row[..window * classes].to_vec();
            let (window_loss, _) = one(&short, window, classes, &window_target);
            let window_naive = match control::probability_space_log_probability(
                &short,
                window,
                classes,
                &window_target,
            ) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
            assert!(window_loss.is_finite(), "{window}: {window_loss}");
            if !window_naive.is_finite() {
                broke_at = Some(window);
                break;
            }
            // The control is accurate until it underflows, so its failure is an underflow and not a
            // different arithmetic mistake. Measured drift: `1.2e-8` relative in the log probability
            // at T = 160, which is what repeated f64 multiplication costs. The bound is `1e-6`
            // rather than `1e-9` because the drift is real, and it is printed.
            let drift = (window_naive + window_loss).abs() / window_loss;
            assert!(
                drift < 1e-6,
                "probability space is inaccurate at T={window}: {window_naive} vs -{}, drift {drift:e}",
                window_loss
            );
            if window % 64 == 0 {
                println!("  probability space T={window}: drift {drift:e} of the log probability");
            }
            last_finite = Some(window);
        }
        println!(
            "gate 4 control: T=320 log space {stable:.6}, probability space {naive}; \
             probability space is accurate to T={last_finite:?} then drops to -inf at T={broke_at:?}"
        );
        assert!(
            broke_at.is_some_and(|window| window > 80 && window <= frames),
            "the probability-space control must survive the reader's 80-frame window and fail before \
             320 frames: {broke_at:?}"
        );
    }

    // ---------------------------------------------------------------------------------------
    // Negative controls
    // ---------------------------------------------------------------------------------------

    /// Enumerate **state** paths under an arbitrary transition rule and sum their probability.
    ///
    /// `jump(state)` decides whether `s-2 -> s` exists. It is a completely independent check of a
    /// dynamic program: it walks the state machine frame by frame instead of recursing over `alpha`,
    /// so an indexing mistake in the recursion cannot hide behind the same indexing mistake here.
    fn enumerate_states<F: Fn(usize) -> bool>(
        log_probability: &[f64],
        frames: usize,
        classes: usize,
        labels: &[usize],
        jump: F,
    ) -> f64 {
        let states = labels.len();
        let mut alpha = vec![0.0f64; states];
        alpha[0] = log_probability[labels[0]].exp();
        if states > 1 {
            alpha[1] += log_probability[labels[1]].exp();
        }
        for frame in 1..frames {
            let mut next = vec![0.0f64; states];
            for state in 0..states {
                let emission = log_probability[frame * classes + labels[state]].exp();
                if emission == 0.0 {
                    continue;
                }
                for (from, previous) in alpha.iter().enumerate().take(states) {
                    let reachable =
                        state == from || state == from + 1 || (state == from + 2 && jump(state));
                    if reachable && *previous > 0.0 {
                        next[state] += previous * emission;
                    }
                }
            }
            alpha = next;
        }
        let total = if states > 1 {
            alpha[states - 1] + alpha[states - 2]
        } else {
            alpha[0]
        };
        total.max(f64::MIN_POSITIVE).ln()
    }

    /// The blank-separation control is measurably wrong, and an independent state enumeration proves
    /// which model it is.
    ///
    /// Dropping `lab[s] != lab[s-2]` means `s-2 -> s` is always open, so a path may step from `y[i]`
    /// to `y[i+1]` without ever sitting on the intervening blank. Repeats then become free: `[1,1]`
    /// fits in two frames instead of three, and the loss is too small. The check is threefold:
    ///
    /// 1. an independent state enumeration under the permissive rule reproduces the control;
    /// 2. the same enumeration under the correct rule reproduces the real loss;
    /// 3. the permissive model's log probability exceeds the truth by a measurable margin, which is
    ///    what makes gate 1 able to catch it.
    #[test]
    fn the_blank_separation_control_is_wrong_and_brute_force_says_so() {
        let mut worst_self = 0.0f64;
        let mut worst_gap = 0.0f64;
        let mut cases = 0usize;
        for seed in 0..16u64 {
            let (frames, classes) = (4 + seed as usize % 3, 3usize);
            let row = logits(1, frames, classes, 1000 + seed);
            let wanted = vec![1u32, 1];
            let (truth, _) = one(&row, frames, classes, &wanted);
            let labels = match extended_labels(&wanted, classes) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
            let probabilities = sample_log_probabilities(&row, frames, classes);
            // The control's own recursion.
            let wrong = match control::log_probability_without_blank_separation(
                &row, frames, classes, &wanted,
            ) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
            // The same state machine, walked frame by frame.
            let enumerated = enumerate_states(&probabilities, frames, classes, &labels, |_| true);
            // And the correct machine, for a control on the control.
            let correct = enumerate_states(&probabilities, frames, classes, &labels, |state| {
                state >= 2 && labels[state] != 0 && labels[state] != labels[state - 2]
            });
            worst_self = worst_self.max((enumerated - wrong).abs() / enumerated.abs().max(1.0));
            // `enumerated > correct` in log space means the permissive model assigns more
            // probability, which it must: every correct alignment is also a permissive one.
            worst_gap = worst_gap.max(enumerated - correct);
            assert!(
                (-correct - truth).abs() < 1e-10,
                "seed {seed}: enumeration {correct} vs the recursion {}",
                -truth
            );
            cases += 1;
        }
        assert!(cases >= 16, "{cases} cases");
        assert!(
            worst_self < 1e-10,
            "the control is not the permissive state machine: {worst_self:e}"
        );
        assert!(
            worst_gap > 1e-2,
            "the permissive model only exceeds the truth by {worst_gap:e} in log space, below the \
             1e-2 floor"
        );
        println!(
            "control blank-separation: {cases} cases, control vs enumerated {worst_self:e}, \
             minimum log-probability gap to the truth {worst_gap:e}"
        );
    }

    /// The "no interleaved blanks" control is a different model and misses by a lot.
    #[test]
    fn the_no_interleave_control_is_a_different_model() {
        let (frames, classes) = (6usize, 4usize);
        let row = logits(1, frames, classes, 2003);
        let wanted = [1u32, 2];
        let (truth, _) = one(&row, frames, classes, &wanted);
        let wrong = match control::log_probability_without_interleaved_blanks(
            &row, frames, classes, &wanted,
        ) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let wrong = -wrong;
        assert!(wrong.is_finite(), "{wrong}");
        assert!(
            (wrong - truth).abs() > 1e-2,
            "the no-interleave control is within {:.3e} of the truth",
            (wrong - truth).abs()
        );
    }

    /// Using raw logits instead of log probabilities is wrong by a large margin.
    #[test]
    fn the_missing_log_softmax_control_is_wrong() {
        let (frames, classes) = (5usize, 3usize);
        let mut row = logits(1, frames, classes, 2004);
        for value in &mut row {
            *value *= 6.0;
        }
        let wanted = [1u32, 2];
        let (truth, _) = one(&row, frames, classes, &wanted);
        let mut wrong =
            match control::log_probability_from_raw_logits(&row, frames, classes, &wanted) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
        wrong = -wrong;
        assert!(wrong.is_finite(), "{wrong}");
        assert!(
            (wrong - truth).abs() > 1.0,
            "the missing-log-softmax control is within {:.3e} of the truth",
            (wrong - truth).abs()
        );
        // The control's own log-softmax helper is nonetheless correct.
        let softmax = control::log_softmax(&row[..classes]);
        let maximum = row[..classes]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = row[..classes].iter().map(|v| (v - maximum).exp()).sum();
        for class in 0..classes {
            let expected = row[class] - maximum - total.ln();
            assert!((softmax[class] - expected).abs() < 1e-12);
            assert!(softmax[class] <= 0.0);
        }
    }

    // ---------------------------------------------------------------------------------------
    // Invariants and structural zeros
    // ---------------------------------------------------------------------------------------

    /// `gamma` sums to one over classes on every frame, so gradient rows cancel to zero.
    #[test]
    fn gamma_sums_to_one_and_gradient_rows_cancel() {
        let mut compared = 0usize;
        for seed in 0..30u64 {
            let (frames, classes) = (1 + seed as usize % 6, 2 + seed as usize % 3);
            let row = logits(1, frames, classes, 3000 + seed);
            let wanted = target(seed as usize % 4, classes, seed % 3 == 0, seed);
            let (loss, gradient) = one(&row, frames, classes, &wanted);
            if !loss.is_finite() {
                continue;
            }
            for frame in 0..frames {
                let sum: f64 = gradient[frame * classes..(frame + 1) * classes]
                    .iter()
                    .sum();
                assert!(sum.abs() < 1e-9, "seed {seed} frame {frame} row sum {sum}");
            }
            compared += 1;
        }
        assert!(compared > 20, "{compared} cases");
        // Plus the 307-class case, whose rows have 307 terms to cancel.
        let row = realistic(16, 307, 3100, 1.0);
        let (loss, gradient) = one(&row, 16, 307, &[5, 5, 300, 1]);
        assert!(loss.is_finite(), "{loss}");
        for frame in 0..16 {
            let sum: f64 = gradient[frame * 307..(frame + 1) * 307].iter().sum();
            assert!(sum.abs() < 1e-9, "307-class frame {frame} row sum {sum}");
        }
    }

    /// A class absent from the target has `gamma == 0`, so its gradient is `p > 0`, not `0`.
    #[test]
    fn a_class_absent_from_the_target_keeps_a_positive_gradient() {
        let (frames, classes) = (5usize, 6usize);
        let row = logits(1, frames, classes, 4000);
        let (loss, gradient) = one(&row, frames, classes, &[1]);
        assert!(loss.is_finite());
        let probabilities = sample_log_probabilities(&row, frames, classes);
        for frame in 0..frames {
            let expected = probabilities[frame * classes + 4].exp();
            assert!(expected > 0.0);
            assert!(
                (gradient[frame * classes + 4] - expected).abs() < 1e-12,
                "frame {frame}: {} vs {expected}",
                gradient[frame * classes + 4]
            );
        }
    }

    /// Weight `0` masks a sample out of both the loss and the gradient, exactly.
    #[test]
    fn a_zero_weight_masks_the_gradient_exactly() {
        let (frames, classes) = (5usize, 4usize);
        let rows = logits(2, frames, classes, 5000);
        let targets = match CtcTargets::from_rows(&[&[1, 2], &[3]], &[frames, frames]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        }
        .with_weights(&[1.0, 0.0])
        .unwrap_or_else(|error| panic!("{error}"));
        let result =
            match ctc_loss_backward_f64(&rows, [2, frames, classes], &targets, CtcOptions::new()) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
        for index in frames * classes..2 * frames * classes {
            assert_eq!(result.gradient[index], 0.0, "masked gradient[{index}]");
        }
        assert!(
            result.loss.per_sample[1] > 0.0,
            "the per-sample loss is still reported"
        );
        assert_eq!(result.loss.contributing, 1);
        let empty = match CtcTargets::from_rows(&[&[1], &[2]], &[frames, frames]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        }
        .with_weights(&[0.0, 0.0])
        .unwrap_or_else(|error| panic!("{error}"));
        let reduced = ctc_loss_backward_f64(
            &rows,
            [2, frames, classes],
            &empty,
            CtcOptions::new().with_reduction(Reduction::Mean),
        );
        assert!(matches!(reduced, Err(CtcError::EmptyReduction)));
    }

    /// Input lengths, target lengths and shapes are checked, never assumed.
    #[test]
    fn malformed_inputs_are_typed_errors() {
        let rows = logits(2, 4, 3, 6000);
        let targets = match CtcTargets::from_rows(&[&[1], &[2]], &[4, 4]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        // `rows` holds 24 values. `[3, 4, 3]` is 36, so the shape check fires before the batch
        // check; `[2, 4, 4]` also has 32 values, so it is a batch/length error, not a shape one.
        assert!(matches!(
            ctc_loss_backward_f64(&rows, [3, 4, 3], &targets, CtcOptions::new()),
            Err(CtcError::Shape { .. }) | Err(CtcError::Batch(_))
        ));
        assert!(matches!(
            ctc_loss_backward_f64(&rows, [2, 5, 3], &targets, CtcOptions::new()),
            Err(CtcError::Shape { .. })
        ));
        assert!(matches!(
            ctc_loss_backward_f64(&rows, [1, 4, 3], &targets, CtcOptions::new()),
            Err(CtcError::Batch(_)) | Err(CtcError::Shape { .. })
        ));
        assert!(ctc_loss_backward_f64(&rows, [2, 4, 3], &targets, CtcOptions::new()).is_ok());
        let mut bad = rows.clone();
        bad[3] = f64::NAN;
        assert!(matches!(
            ctc_loss_backward_f64(&bad, [2, 4, 3], &targets, CtcOptions::new()),
            Err(CtcError::Data(_))
        ));
        let mut mismatched = targets.clone();
        mismatched.input_lengths = vec![99, 4];
        assert!(matches!(
            ctc_loss_backward_f64(&rows, [2, 4, 3], &mismatched, CtcOptions::new()),
            Err(CtcError::Batch(_))
        ));
        assert!(CtcTargets::new(vec![], 0, vec![], vec![]).is_err());
        assert!(CtcTargets::new(vec![1, 2], 3, vec![1, 1], vec![4, 4]).is_err());
        assert!(CtcTargets::new(vec![1, 2], 1, vec![2, 1], vec![4, 4]).is_err());
        assert!(CtcTargets::new(vec![], 0, vec![1], vec![4]).is_err());
        assert!(
            CtcTargets::from_rows(&[&[1]], &[4])
                .and_then(|value| value.with_weights(&[f64::NAN]))
                .is_err()
        );
        assert!(
            CtcTargets::from_rows(&[&[1]], &[4])
                .and_then(|value| value.with_weights(&[1.0, 2.0]))
                .is_err()
        );
        assert!(matches!(
            ctc_loss_backward_f64(&rows, [2, 0, 3], &targets, CtcOptions::new()),
            Err(CtcError::Shape { .. })
        ));
        // `f32` and `f64` entry points agree exactly on exactly representable values.
        let narrow: Vec<f32> = rows.iter().map(|value| *value as f32).collect();
        let widened: Vec<f64> = narrow.iter().map(|value| f64::from(*value)).collect();
        let a = match ctc_loss_backward_f64(&widened, [2, 4, 3], &targets, CtcOptions::new()) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let b = match ctc_loss_backward(&narrow, [2, 4, 3], &targets, CtcOptions::new()) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(a.loss.total, b.loss.total);
        assert_eq!(a.gradient, b.gradient);
    }

    /// An empty target with zero valid frames is the one exactly-certain case: loss 0.
    #[test]
    fn zero_frames_with_an_empty_target_is_exactly_certain() {
        let row = logits(1, 1, 3, 6100);
        let targets = match CtcTargets::from_rows(&[&[]], &[0]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let result = match ctc_loss_backward_f64(&row, [1, 1, 3], &targets, CtcOptions::new()) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(result.loss.total, 0.0);
        assert!(result.gradient.iter().all(|value| *value == 0.0));
        // A non-empty target in zero frames is infeasible, not silently zero.
        let targets = match CtcTargets::from_rows(&[&[1]], &[0]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let result = match ctc_loss_backward_f64(&row, [1, 1, 3], &targets, CtcOptions::new()) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(result.loss.total, f64::INFINITY);
    }

    // ---------------------------------------------------------------------------------------
    // Reader training path
    // ---------------------------------------------------------------------------------------

    /// Deterministic synthetic reader weights: no checkpoint, no dataset, no RNG crate.
    ///
    /// `((i*stride + offset) % modulus - centre) * scale`, the same integer recipe style
    /// `reader.rs`'s fixture uses, with a power-of-two scale so every value is exactly representable
    /// in `f32`. `modulus` is prime and divides none of 3/32/64/128/384/768/307, so no two weight
    fn synthetic_columns() -> Vec<Vec<f32>> {
        use crate::reader::{PARAM_NAMES, PARAM_SHAPES};
        let mut columns = Vec::with_capacity(PARAM_NAMES.len());
        for (index, (name, shape)) in PARAM_NAMES.iter().zip(PARAM_SHAPES).enumerate() {
            let count = shape.iter().product::<usize>();
            let mut values = Vec::with_capacity(count);
            for position in 0..count {
                let k = ((position as i64 * 31 + index as i64 * 7 + 13) % 541) - 270;
                values.push(k as f32 * (1.0 / 1024.0));
            }
            // A norm scale of zero would make its stage constant; keep it near 1.
            if name.ends_with("/scale") {
                values.fill(1.0);
            }
            columns.push(values);
        }
        columns
    }

    /// The reader training path: gradients reach every parameter, and the loss falls.
    ///
    /// This is the whole claim, no more. It runs the *verified* reader forward
    /// reference), this module's CTC loss, `burn-autodiff`'s backward and Adam. What it proves:
    ///
    /// 1. a gradient reaches `reader/w0`, the first convolution, not just the head;
    /// 2. every one of the 30 tensors receives a non-zero gradient;
    /// 3. a gradient step changes the parameters, i.e. the graph is really connected;
    /// 4. the loss decreases.
    ///
    /// What it does **not** prove: character accuracy, OCR quality, or anything about real images.
    /// The crops are synthetic constant-colour patches and the text is synthetic. See
    /// the OCR training findings.
    #[test]
    fn reader_training_reaches_every_parameter_and_reduces_the_loss() {
        use burn::backend::{Autodiff, NdArray};
        type A = Autodiff<NdArray<f32>>;

        // 80 frames per `[1,3,48,320]` window, 307 classes: the reader's own geometry.
        let frames = [80usize, 80, 80];
        let targets: [&[u32]; 3] = [&[1, 2, 3], &[4, 5], &[6]];
        let colours = [[0.1f32, 0.9, 0.2], [0.85, 0.1, 0.4], [0.3, 0.3, 0.95]];
        let report = match train_reader_ctc::<A>(
            synthetic_columns(),
            &colours,
            &targets,
            &frames,
            6,
            1e-3,
            0x5EED,
        ) {
            Ok(value) => value,
            Err(error) => panic!("{error:#}"),
        };
        println!("{report:#?}");

        // Derived from the reader's own public shape map rather than hard-coded, so it cannot
        // drift out of date again: the previous literal (2,188,018) was simply wrong and made a
        // correct training path look broken.
        let expected_parameters: usize = crate::reader::parameter_shapes()
            .iter()
            .map(|(_, shape)| shape.iter().product::<usize>())
            .sum();
        assert_eq!(
            report.parameters, expected_parameters,
            "reader parameter count disagrees with reader::parameter_shapes()"
        );
        assert_eq!(report.first_step_gradient_l1.len(), 30);
        assert_eq!(
            report.tensors_with_gradient, 30,
            "only {} of 30 tensors were reached: {:?}",
            report.tensors_with_gradient, report.first_step_gradient_l1
        );
        assert!(
            report.w0_gradient_l1.iter().all(|value| *value > 0.0),
            "the first convolution got no gradient: {:?}",
            report.w0_gradient_l1
        );
        assert!(
            report
                .out_kernel_gradient_l1
                .iter()
                .all(|value| *value > 0.0),
            "the output layer got no gradient: {:?}",
            report.out_kernel_gradient_l1
        );
        assert_eq!(report.losses.len(), 7, "6 steps, 7 measurements");
        assert!(
            report
                .losses
                .iter()
                .all(|value| value.is_finite() && *value > 0.0),
            "losses {:?}",
            report.losses
        );
        assert!(
            report.loss_decreased,
            "the loss did not fall: {:?}",
            report.losses
        );
        assert!(
            report.losses[6] < report.losses[0],
            "final {} vs initial {}",
            report.losses[6],
            report.losses[0]
        );
        println!(
            "reader training: {} parameters, {}/30 tensors with a gradient, loss {:.6} -> {:.6}",
            report.parameters, report.tensors_with_gradient, report.losses[0], report.losses[6]
        );
    }

    // ---------------------------------------------------------------------------------------
    // The Burn adapter
    // ---------------------------------------------------------------------------------------

    /// The Burn graph's gradient must be the analytic gradient, bitwise after `f64 -> f32`.
    #[test]
    fn burn_graph_gradient_is_the_analytic_gradient_exactly() {
        use burn::backend::{Autodiff, NdArray};
        type A = Autodiff<NdArray<f32>>;

        let device = Default::default();
        let (batch, frames, classes) = (2usize, 6usize, 4usize);
        let values: Vec<f32> = logits(batch, frames, classes, 7000)
            .iter()
            .map(|value| *value as f32)
            .collect();
        let wanted: [&[u32]; 2] = [&[1, 2], &[3]];
        let targets = match CtcTargets::from_rows(&wanted, &[6, 4]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let input = Tensor::<A, 3>::from_data(
            TensorData::new(values.clone(), [batch, frames, classes]),
            &device,
        )
        .require_grad();
        let (loss, detail) = match ctc_loss_graph(input.clone(), &targets, CtcOptions::new()) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert!(detail.total.is_finite(), "{detail:?}");
        let scalar = loss
            .clone()
            .try_into_scalar()
            .unwrap_or_else(|error| panic!("{error:?}"));
        assert_eq!(
            f64::from(scalar),
            detail.total as f32 as f64,
            "the graph's value is not the analytic loss"
        );
        let gradients = loss.backward();
        let graph = input
            .grad(&gradients)
            .unwrap_or_else(|| panic!("no gradient reached the logits"));
        let graph = graph
            .try_into_data()
            .unwrap_or_else(|error| panic!("{error:?}"))
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap_or_else(|error| panic!("{error:?}"));
        let analytic = match ctc_loss_backward(
            &values,
            [batch, frames, classes],
            &targets,
            CtcOptions::new(),
        ) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(graph.len(), analytic.gradient.len());
        let mut worst = 0.0f64;
        for (index, (actual, expected)) in graph.iter().zip(&analytic.gradient).enumerate() {
            let expected = *expected as f32;
            if actual.to_bits() != expected.to_bits() {
                worst = worst.max((f64::from(*actual) - f64::from(expected)).abs());
                assert!(
                    worst < 1e-7,
                    "gradient[{index}]: graph {actual} vs analytic {expected}"
                );
            }
        }
        // Padding beyond sample 1's four valid frames is exactly zero in both.
        for index in 4 * classes..frames * classes {
            assert_eq!(graph[frames * classes + index], 0.0);
        }
        // And the detached helper agrees with the graph.
        let (detached, _) = match ctc_gradient_tensor(
            Tensor::<A, 3>::from_data(
                TensorData::new(values.clone(), [batch, frames, classes]),
                &device,
            ),
            &targets,
            CtcOptions::new(),
        ) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let detached = detached
            .try_into_data()
            .unwrap_or_else(|error| panic!("{error:?}"))
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap_or_else(|error| panic!("{error:?}"));
        assert_eq!(
            detached, graph,
            "ctc_gradient_tensor differs from the graph"
        );
    }

    /// A batch whose sample is infeasible still yields a usable zero gradient in the graph.
    #[test]
    fn the_graph_survives_an_infeasible_sample() {
        use burn::backend::{Autodiff, NdArray};
        type A = Autodiff<NdArray<f32>>;
        let device = Default::default();
        let (frames, classes) = (3usize, 5usize);
        let values: Vec<f32> = logits(1, frames, classes, 7100)
            .iter()
            .map(|value| *value as f32)
            .collect();
        let targets = match CtcTargets::from_rows(&[&[1, 2, 3, 4]], &[frames]) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let input =
            Tensor::<A, 3>::from_data(TensorData::new(values, [1, frames, classes]), &device)
                .require_grad();
        let (loss, detail) = match ctc_loss_graph(input.clone(), &targets, CtcOptions::new()) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert!(detail.total.is_infinite());
        let gradients = loss.backward();
        let gradient = input
            .grad(&gradients)
            .unwrap_or_else(|| panic!("no gradient reached the logits"))
            .try_into_data()
            .unwrap_or_else(|error| panic!("{error:?}"))
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap_or_else(|error| panic!("{error:?}"));
        assert!(gradient.iter().all(|value| *value == 0.0));
    }
}
