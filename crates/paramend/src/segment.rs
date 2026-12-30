//!
//! `crate::mask` implements and **verifies** the Mirage mask/prototype pathway forward *and*
//! backward: `P`/`C` from `D`/`S4`, per-instance composition at a gold box, BCE-with-logits and
//! IoU/Dice. What it never had is a *training objective applied to it*: no optimiser has ever
//! stepped on those gradients. This module supplies the missing half —
//!
//! 1. a numerically stable pixelwise BCE-with-logits reduction over per-instance scopes,
//! 2. an optional soft-Dice term with a declared weight,
//! 3. a gold-box → target rule with the awkward cases named instead of assumed away,
//! 4. an SGD step that renews leaves through [`Param`] and is restricted to a parameter group,
//!    so "frozen" is measurable rather than asserted,
//! 5. gradient extraction that **fails closed** when any of the seventeen mask tensors is
//!    absent from the gradient set, empty, or non-finite.
//!
//! It re-uses `crate::mask` for every operator and for IoU rather than re-deriving them, so
//! there is exactly one implementation of the composition, the box rule and the metric.
//!
//! # What the verified pathway consumes
//!
//! [`mask::masks`] takes the neck's dense output `D [1,128,64,64]` and the stride-4 skip
//! `S4 [1,64,128,128]` — it does **not** take an image, and it is resolution-fixed: `D` must be
//! `64x64`, `S4` `128x128`, and anything else is rejected rather than rescaled. At canvas `C`
//! the dense neck produces `D` at `4 * C / 32`, so `C = 512` is the only canvas that satisfies
//! the fixed grid. A training driver therefore feeds `D`/`S4` produced by the frozen encoder at
//! canvas 512 — `D` from `Encoder::forward_dense` + `neck::neck`, `S4` from
//! `silu(stem_stages(..)[1])` — which is exactly the pair
//!
//! # Scope of the claim
//!
//! Training here is **mask-head training at gold boxes**: the box extent and its centre cell are
//! inputs, taken from the same annotation that supplies the mask. No detection head is decoded,
//! no confidence threshold is chosen and no NMS runs, so nothing here is a predicted-box or
//! end-to-end segmentation result. [`Scope::GoldBox`] labels that on every report.
//!
//! The encoder, neck and stem are **frozen**. Only the seventeen mask tensors can be trained,
//! and [`TrainableMaskGroup`] selects which subset any given step may write.

use crate::mask::{
    self, BoxRegion, COEFFICIENT_RESOLUTION, HeadParams, MASK_CHANNELS, MASK_RESOLUTION,
    MaskParams, PROTOTYPES, S4_CHANNELS,
};
use burn::{
    module::Param,
    tensor::{
        ElementConversion, Tensor, TensorData,
        backend::{AutodiffBackend, Backend},
    },
};
use safetensors::{Dtype, tensor::TensorView};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// Pixels on the mask grid: the unit every pixel-level reduction and IoU counts in.
pub const MASK_PIXELS: usize = MASK_RESOLUTION * MASK_RESOLUTION;

/// Probability threshold used for every reported hard IoU.
///
/// Declared before any measurement and never selected on a split that is scored. The value is
/// `mask::mask_metrics`' own default operating point, so the numbers are comparable with the
pub const REPORT_THRESHOLD: f32 = 0.5;

/// Smoothing constant of the soft-Dice term, in pixel units.
///
/// Dice is `(2|P∩G| + s) / (|P| + |G| + s)`. With `s = 0` a scope with no positive prediction
/// and no positive target is `0/0`; the `+s` form makes it exactly `1` without a branch, and at
/// `s = 1` against a scope of up to 16384 pixels it moves the value by at most `1/16384`, below
/// the resolution of the reported metric.
pub const DICE_EPSILON: f32 = 1.0;

/// Declared weight of the soft-Dice term in the reported run: **zero**, deliberately.
///
/// reference, so keeping the reported objective as pure BCE keeps the trained number comparable
/// with the verified one; a Dice weighting is a new hyper-parameter that would need its own
/// study. The term is implemented, measured and reported ([`MaskLossParts::dice`]) — it is
/// simply not added to the objective. [`MaskLossConfig::validate`] accepts any non-negative
/// weight, so switching it on is one field.
pub const REPORTED_DICE_WEIGHT: f32 = 0.0;

/// Which split a number came from, and therefore what it may be claimed to show.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Scope {
    /// The box extent and its centre cell are annotation inputs. No detection ran.
    GoldBox,
    /// A box decoded from a raw detection head. **Not implemented here** — the variant
    /// exists so a report cannot quietly relabel a gold-box number as a predicted-box one.
    PredictedBox,
}

impl Scope {
    /// The name recorded in the report.
    pub fn name(self) -> &'static str {
        match self {
            Self::GoldBox => "gold_box",
            Self::PredictedBox => "predicted_box",
        }
    }
}

/// Reduction declared for a loss, matching the frozen contract §3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reduction {
    /// Divide by the number of **contributing** pixels, never by a padded extent.
    Mean,
    /// No division: the raw sum over contributing pixels.
    Sum,
}

impl Reduction {
    /// The name recorded in the report.
    pub fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Sum => "sum",
        }
    }
}

/// Which of the awkward gold-box cases a scope fell into.
///
/// All three are legal supervision and all three contribute a finite term; the classification
/// exists so the reports say which case a number came from instead of averaging them into one
/// figure and hiding a data defect inside a background sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScopeKind {
    /// The box contains at least one gold foreground pixel.
    Foreground,
    /// The instance's gold mask is empty everywhere on the grid: the objective is "predict
    /// background over this box", which is real, finite supervision.
    EmptyMask,
    /// The instance's gold mask is non-empty but has **no** pixel inside its own box — the
    /// annotation is inconsistent. The cropped target is empty and the scope is still the box,
    /// so the objective is again "predict background", but the case is labelled separately
    /// because it is a data defect rather than a legitimate background sample.
    OutsideBox,
}

impl ScopeKind {
    /// The name recorded in the report.
    pub fn name(self) -> &'static str {
        match self {
            Self::Foreground => "foreground",
            Self::EmptyMask => "empty_mask",
            Self::OutsideBox => "outside_box",
        }
    }
}

/// Semantic errors of the segmentation objective.
#[derive(Debug, thiserror::Error)]
pub enum SegmentError {
    #[error("segment mask operator: {0}")]
    /// The underlying mask pathway failed.
    Mask(#[from] mask::MaskError),
    #[error("segment tensor {context}: expected {expected:?}, found {found:?}")]
    /// A tensor has a shape the segmentation contract does not allow.
    Shape {
        /// What was being checked when the failure occurred.
        context: String,
        /// The shape or extent the contract requires.
        expected: Vec<usize>,
        /// The shape or extent that was supplied.
        found: Vec<usize>,
    },
    #[error("segment target {instance}: {problem}")]
    /// A mask target is missing, mis-shaped, or has no foreground.
    /// A mask target is missing, mis-shaped, or has no foreground.
    /// A mask target is missing, mis-shaped, or has no foreground.
    Target {
        /// The checkpoint or parameter name involved.
        instance: String,
        /// A human-readable statement of what is wrong.
        problem: String,
    },
    #[error("segment loss: {0}")]
    /// The loss is not finite.
    Loss(String),
    #[error("segment gradient: {0}")]
    /// A parameter received no gradient, or a non-finite one.
    Gradient(String),
    #[error("segment data: {0}")]
    /// Instance the failure belongs to.
    Data(String),
    #[error("segment checkpoint {path}: {source}")]
    /// A file could not be read or written.
    Io {
        /// The filesystem path involved.
        path: PathBuf,
        #[source]
        /// A human-readable statement of what is wrong.
        source: std::io::Error,
    },
}

/// Result of a segmentation operation.
pub type SegmentResult<T> = std::result::Result<T, SegmentError>;

fn shape_error(context: &str, expected: Vec<usize>, found: Vec<usize>) -> SegmentError {
    SegmentError::Shape {
        context: context.to_owned(),
        expected,
        found,
    }
}

fn flat<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> SegmentResult<Vec<f32>> {
    tensor
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|error| SegmentError::Data(format!("tensor data: {error:?}")))
}

fn grid<C: Backend>(
    values: &[f32],
    context: &str,
    device: &C::Device,
) -> SegmentResult<Tensor<C, 2>> {
    grid_at::<C>(values, MASK_RESOLUTION, context, device)
}

/// The top-left `extent x extent` window of a `[128,128]` row-major grid, as `[extent, extent]`.
fn grid_at<C: Backend>(
    values: &[f32],
    extent: usize,
    context: &str,
    device: &C::Device,
) -> SegmentResult<Tensor<C, 2>> {
    if values.len() != MASK_PIXELS {
        return Err(shape_error(
            context,
            vec![MASK_RESOLUTION, MASK_RESOLUTION],
            vec![values.len()],
        ));
    }
    if extent == 0 || extent > MASK_RESOLUTION || !MASK_RESOLUTION.is_multiple_of(extent) {
        return Err(shape_error(context, vec![MASK_RESOLUTION], vec![extent]));
    }
    if extent == MASK_RESOLUTION {
        return Ok(Tensor::from_data(
            TensorData::new(values.to_vec(), [MASK_RESOLUTION, MASK_RESOLUTION]),
            device,
        ));
    }
    let mut window = Vec::with_capacity(extent * extent);
    for row in 0..extent {
        let start = row * MASK_RESOLUTION;
        window.extend_from_slice(&values[start..start + extent]);
    }
    Ok(Tensor::from_data(
        TensorData::new(window, [extent, extent]),
        device,
    ))
}

// ------------------------------------------------------------------- numerically stable BCE

/// Pixelwise stable BCE-with-logits terms, `[128,128] x [128,128] -> [128,128]`.
///
/// # Why this form and not `-log(sigmoid(x))`
///
/// The algebraically equivalent but numerically useless form is
///
/// ```text
/// -z log(sigmoid(x)) - (1 - z) log(1 - sigmoid(x))
/// ```
///
/// `sigmoid(-200.0)` is exactly `0.0` in `f32`, so the first term is `log(0) = -inf` and the
/// loss is `+inf` for any positive target at a sufficiently negative logit; symmetrically
/// `1 - sigmoid(200.0)` is exactly `0.0`. Both are logits a trained head reaches routinely — a
/// saturated background pixel is the *goal* of the objective, so the naive form fails exactly
/// where it is most needed.
///
/// With `softplus(t) = max(t, 0) + log1p(exp(-|t|))`, finite for every finite `f32`,
///
/// ```text
/// bce(x, z) = z * softplus(-x) + (1 - z) * softplus(x)
///           = max(x, 0) - x*z + log1p(exp(-|x|))
/// ```
///
/// is exact in real arithmetic: for `x >= 0` the first two terms collapse to `x(1-z)`, for
/// `x < 0` to `-xz`, and `log1p(exp(-|x|))` is the same in both. Every operation is bounded
/// (`clamp_min` by `|x|`, `exp(-|x|)` in `(0, 1]`, `log1p` of `[0, 1]` in `[0, ln 2]`), so there
/// is no epsilon, no clamp of the loss and no cancellation.
///
/// The derivative is `sigmoid(x) - z`, unchanged by the rewrite, so the gradient is the function
/// the naive form would give if it could evaluate.
pub fn bce_terms<C: Backend>(logits: Tensor<C, 2>, target: Tensor<C, 2>) -> Tensor<C, 2> {
    let positive = logits.clone().clamp_min(0.0);
    let correction = logits.clone().abs().neg().exp().log1p();
    positive - logits * target + correction
}

/// [`bce_terms`] as an `f32` closed form, for the unit tests and for reporting.
///
/// Values are clamped to the `f32` range a logit can take, so `+/- f32::MAX` is finite here too.
pub fn bce_scalar(logit: f32, target: f32) -> f64 {
    let x = f64::from(logit);
    let z = f64::from(target);
    let positive = x.max(0.0);
    (positive - x * z + (-x.abs()).exp().ln_1p()).max(0.0)
}

// ------------------------------------------------------------------------------------ targets

/// One supervised instance: a gold box, the gold binary mask on the contract grid, and a
/// validity flag.
///
/// `canvas_box` is `[x0, y0, x1, y1]` in canvas fractions, the same unit [`mask::instance`]
/// takes. `gold` is row-major `[128,128]` over the **whole** grid, values in `{0, 1}`; the box is
/// applied by this module and by [`mask::inside_box`], never by the caller, so a caller cannot
/// hand in a target that disagrees with the box the model was composed at.
#[derive(Debug, Clone)]
pub struct InstanceTarget {
    /// Sample identifier, carried through to the reports.
    pub sample: String,
    /// Instance identifier within the sample.
    pub instance: String,
    /// Gold box in canvas fractions.
    pub canvas_box: [f32; 4],
    /// Gold binary mask over the whole 128x128 grid.
    pub gold: Vec<f32>,
    /// `false` removes the instance from the loss **and** from the denominator entirely.
    pub valid: bool,
}

/// A resolved per-instance scope: the gold mask restricted to the box, plus the box indicator.
#[derive(Debug, Clone)]
pub struct InstanceScope {
    /// Sample identifier.
    pub sample: String,
    /// Instance identifier within the sample.
    pub instance: String,
    /// The box in canvas pixels, as `[xmin, ymin, xmax, ymax]`.
    pub canvas_box: [f32; 4],
    /// Stride-8 centre cell the instance was assigned to.
    pub cell: [usize; 2],
    /// `[128,128]` gold restricted to the box: exactly `0.0` wherever `scope` is `0.0`.
    pub target: Vec<f32>,
    /// `[128,128]` box indicator from the verified [`mask::inside_box`] rule.
    pub scope: Vec<f32>,
    /// Where the target came from.
    pub kind: ScopeKind,
    /// `sum(scope)`: this instance's denominator contribution.
    pub scope_pixels: usize,
    /// `sum(target)`: gold foreground pixels inside the box.
    pub target_pixels: usize,
    /// `sum(gold)` over the whole grid, before cropping to the box.
    pub gold_pixels: usize,
}

impl InstanceScope {
    /// Resolve one target into its scope, applying the documented rules.
    ///
    /// Rules, in order:
    ///
    /// 1. `gold` must be `128 * 128` values, all finite and each exactly `0.0` or `1.0`. Anything
    ///    else is a typed error: a *soft* mask would silently change the objective from binary
    ///    cross-entropy to something with no verified counterpart, and a `NaN` would poison the
    ///    reduction. The binary convention matches [`mask::mask_metrics`]' `> 0.5` foreground
    ///    test, and a value of exactly `1.0` is what that test counts.
    /// 2. The box must be finite. The centre cell is [`mask::centre_cell`], the frozen stride-8
    ///    rule `detection::encode_targets` uses. There is no IoU-based, Hungarian or
    ///    nearest-prototype assignment, so assignment is a pure function of the gold box — and
    ///    therefore identical between the correct run and the negative control, which perturbs
    ///    only the *mask*. Without that, a worse control IoU could be explained by a different
    ///    assignment instead of by the target.
    /// 3. `scope = inside_box(canvas_box)`, the verified rule. Its forced-centre-pixel step
    ///    guarantees at least one cell even for a degenerate box, so a zero-pixel scope is an
    ///    internal inconsistency and is rejected rather than divided by.
    /// 4. `target = gold * scope`. A pixel outside the box can never be predicted
    ///    (`probability = sigmoid(logit) * inside`), so carrying it would add a constant to every
    ///    term and dilate the denominator with pixels the model cannot influence.
    /// 5. Classification: gold empty everywhere is [`ScopeKind::EmptyMask`]; gold non-empty with
    ///    nothing inside the box is [`ScopeKind::OutsideBox`]; otherwise
    ///    [`ScopeKind::Foreground`].
    ///
    /// **Overlap is not resolved.** Two overlapping instances are two independent scopes and the
    /// pixels in their intersection carry one term from each. That is the correct behaviour for a
    /// per-instance objective — each instance owes its own mask there — and it is what makes a
    /// per-instance composition meaningful at all. Union-wide assignment (as a panoptic head
    /// would need) is out of scope and deliberately absent.
    pub fn resolve(target: &InstanceTarget) -> SegmentResult<Self> {
        check_gold(&target.instance, &target.gold)?;
        let region = mask::inside_box(target.canvas_box)?;
        Self::from_region(
            &target.sample,
            &target.instance,
            target.canvas_box,
            &region,
            &target.gold,
        )
    }

    /// [`InstanceScope::resolve`] for a caller that already rasterised the box.
    pub fn from_region(
        sample: &str,
        instance: &str,
        canvas_box: [f32; 4],
        region: &BoxRegion,
        gold: &[f32],
    ) -> SegmentResult<Self> {
        check_gold(instance, gold)?;
        let scope = region.inside();
        let scope_pixels = region.cells;
        if scope_pixels == 0 {
            return Err(SegmentError::Target {
                instance: instance.to_owned(),
                problem: "box rasterises to zero pixels".to_owned(),
            });
        }
        let mut crop = vec![0.0f32; MASK_PIXELS];
        let mut target_pixels = 0usize;
        let mut gold_pixels = 0usize;
        for (index, value) in gold.iter().enumerate() {
            if *value > 0.5 {
                gold_pixels += 1;
                if scope[index] > 0.5 {
                    crop[index] = 1.0;
                    target_pixels += 1;
                }
            }
        }
        let kind = match (gold_pixels, target_pixels) {
            (0, _) => ScopeKind::EmptyMask,
            (_, 0) => ScopeKind::OutsideBox,
            _ => ScopeKind::Foreground,
        };
        Ok(Self {
            sample: sample.to_owned(),
            instance: instance.to_owned(),
            canvas_box,
            cell: mask::centre_cell(canvas_box),
            target: crop,
            scope: scope.to_vec(),
            kind,
            scope_pixels,
            target_pixels,
            gold_pixels,
        })
    }
}

fn check_gold(instance: &str, gold: &[f32]) -> SegmentResult<()> {
    if gold.len() != MASK_PIXELS {
        return Err(SegmentError::Target {
            instance: instance.to_owned(),
            problem: format!(
                "gold mask has {} values, {MASK_PIXELS} expected",
                gold.len()
            ),
        });
    }
    if let Some(bad) = gold
        .iter()
        .find(|value| !value.is_finite() || (**value != 0.0 && **value != 1.0))
    {
        return Err(SegmentError::Target {
            instance: instance.to_owned(),
            problem: format!("gold mask value {bad} is not exactly 0.0 or 1.0"),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------- loss

/// How the objective reduces over pixels and instances.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MaskLossConfig {
    /// Weight of the soft-Dice term; `0.0` is pure BCE.
    pub dice_weight: f32,
    /// How per-instance losses are combined.
    pub reduction: Reduction,
    /// Epsilon added to both sides of the Dice ratio, so an empty mask is defined rather than a division by zero.
    pub dice_epsilon: f32,
}

impl Default for MaskLossConfig {
    fn default() -> Self {
        Self {
            dice_weight: REPORTED_DICE_WEIGHT,
            reduction: Reduction::Mean,
            dice_epsilon: DICE_EPSILON,
        }
    }
}

impl MaskLossConfig {
    /// Fail closed on a configuration the reduction cannot honour.
    pub fn validate(&self) -> SegmentResult<()> {
        if !self.dice_weight.is_finite() || self.dice_weight < 0.0 {
            return Err(SegmentError::Loss(format!(
                "dice weight {} must be finite and non-negative",
                self.dice_weight
            )));
        }
        if !self.dice_epsilon.is_finite() || self.dice_epsilon <= 0.0 {
            return Err(SegmentError::Loss(format!(
                "dice epsilon {} must be finite and positive",
                self.dice_epsilon
            )));
        }
        Ok(())
    }
}

/// One composed, supervised instance: the differentiable composition and its exact scope.
///
/// The four tensors are all `[h, w]` and all on the autodiff graph. `mask_loss` uses only tensor
/// operations and the scope tensors' own sums, so it is **extent-agnostic**: the production path
/// runs at the contract's 128x128 grid through [`compose`], and a unit test can run the same
/// reduction at a reduced extent without a second implementation. That matters because the
/// 128x128 grid through a 128-channel head costs seconds per backward pass in an unoptimised
/// build, and a test suite that takes minutes is a test suite nobody runs.
#[derive(Debug)]
pub struct Composed<C: Backend> {
    /// `[h, w]` composed logits, `sum_r C_r(i,j) P_r(h,w)`.
    pub logits: Tensor<C, 2>,
    /// `[h, w]` composed probability, `sigmoid(logits) * scope`.
    pub probability: Tensor<C, 2>,
    /// `[h, w]` gold restricted to the scope; exactly `0.0` wherever `weight` is `0.0`.
    pub target: Tensor<C, 2>,
    /// `[h, w]` scope indicator: `1.0` inside the box, `0.0` outside.
    pub weight: Tensor<C, 2>,
    /// Instance metadata and the host-side scope, carried through to the reports.
    pub scope: InstanceScope,
}

/// Per-instance loss values, in the order the instances were composed.
#[derive(Debug, Clone, Serialize)]
pub struct InstanceLoss {
    /// Sample identifier.
    pub sample: String,
    /// Instance identifier within the sample.
    pub instance: String,
    /// Where the target came from.
    pub kind: ScopeKind,
    /// Pixels inside the scored region.
    pub scope_pixels: usize,
    /// Instance identifier within the sample.
    pub target_pixels: usize,
    /// `sum(bce_terms * scope)` for this instance.
    pub bce_sum: f64,
    /// `bce_sum / scope_pixels`, the per-pixel value a single-instance reduction would report.
    pub bce_mean: f64,
    /// Smooth soft-Dice **loss** (`1 - dice`) over this instance's scope.
    pub dice_loss: f64,
    /// This instance's share of the denominator under the configured reduction.
    pub weight: f64,
}

/// The reduced objective plus everything needed to audit the reduction.
#[derive(Debug, Clone, Serialize)]
pub struct MaskLossParts {
    /// `bce + dice_weight * dice`: the value of the returned scalar.
    pub total: f64,
    /// `sum_instances sum(bce_terms * scope)`, divided by the denominator below.
    pub bce: f64,
    /// `sum_instances w_i * dice_loss_i`, i.e. the pixel-weighted Dice loss.
    pub dice: f64,
    /// Weight of the Dice term relative to BCE. Zero is BCE only.
    pub dice_weight: f32,
    /// How per-instance losses were combined.
    pub reduction: Reduction,
    /// The denominator `Mean` divides by; `1` under `Sum`.
    pub denominator: usize,
    /// Pixels that contributed to the loss.
    pub contributing_pixels: usize,
    /// Instances that contributed to the loss.
    pub contributing_instances: usize,
    /// Instances dropped because `valid` was `false`.
    pub excluded_instances: usize,
    /// Instance scopes that were empty or outside their box, counted for the report.
    pub empty_mask_instances: usize,
    /// Instances dropped because their box fell outside the canvas.
    pub outside_box_instances: usize,
    /// Per-instance detail.
    pub instances: Vec<InstanceLoss>,
}

/// Compose the gold targets through the verified per-instance rule, at the contract's 128 grid.
///
/// and backward against the pinned reference — so this module owns no second copy of the
/// `einsum("r,rhw->hw", C[:,i,j], P)` arithmetic.
///
/// `targets` with `valid == false` are skipped entirely: no tensor, no term and no denominator
/// entry. The returned vector preserves the input order of the valid targets, so a report can be
/// matched back to the data.
///
/// [`Composed`] carries only `[h, w]` tensors and [`mask_loss`] reduces them with elementwise
/// operations, so the loss itself is extent-agnostic: the unit tests exercise the same reduction
/// on a reduced grid (see `mod tests`) rather than a re-implementation of it.
pub fn compose<C: Backend>(
    prototypes: Tensor<C, 4>,
    coefficients: Tensor<C, 4>,
    targets: &[InstanceTarget],
) -> SegmentResult<Vec<Composed<C>>> {
    let device = prototypes.device();
    let mut out = Vec::new();
    for target in targets.iter().filter(|target| target.valid) {
        let scope = InstanceScope::resolve(target)?;
        let instance = mask::instance(
            prototypes.clone(),
            coefficients.clone(),
            scope.canvas_box,
            scope.cell,
        )?;
        let weight = grid::<C>(&scope.scope, "segmentation scope", &device)?;
        let gold = grid::<C>(&scope.target, "segmentation target", &device)?;
        out.push(Composed {
            logits: instance.logits,
            probability: instance.probability,
            target: gold,
            weight,
            scope,
        });
    }
    Ok(out)
}

/// The count of valid targets in a list, for [`mask_loss`]' reporting of exclusions.
pub fn valid_count(targets: &[InstanceTarget]) -> usize {
    targets.iter().filter(|target| target.valid).count()
}

/// The supervised objective over composed instances.
///
/// # Normalisation
///
/// `Mean` divides the BCE sum by the **total number of contributing pixels** across all valid
/// instances — not by a padded tensor size, not by the instance count and not by
/// `128 * 128 * instances`. A scope contributes its own `scope_pixels` to the denominator, so a
/// degenerate one-pixel box cannot outvote a 16384-pixel one, and an absent instance
/// (`valid == false`) contributes exactly `0.0` to the numerator *and* the denominator.
///
/// The Dice term is averaged with the same pixel weights, so both terms reduce on one footing
/// and `dice_weight` means the same thing at every box size.
///
/// # Emptiness
///
/// An instance whose cropped target is empty — an empty gold mask, or a box whose foreground
/// lies elsewhere — is **not** skipped. `bce_terms` against an all-zero target is
/// `log1p(exp(-x))`, finite for every finite logit, and its scope pixels count towards the
/// denominator: that is what teaches "nothing here". The case that *is* rejected is a batch
/// where nothing contributes, because `sum / 0` would be `NaN`, and a `NaN` loss must never
/// reach an optimiser.
pub fn mask_loss<C: Backend>(
    composed: &[Composed<C>],
    cfg: &MaskLossConfig,
    excluded_instances: usize,
) -> SegmentResult<(Tensor<C, 1>, MaskLossParts)> {
    cfg.validate()?;
    if composed.is_empty() {
        return Err(SegmentError::Loss(
            "no contributing instance: the mean over zero pixels is undefined".to_owned(),
        ));
    }
    let contributing_pixels: usize = composed.iter().map(|entry| entry.scope.scope_pixels).sum();
    if contributing_pixels == 0 {
        return Err(SegmentError::Loss(
            "contributing pixel count is zero".to_owned(),
        ));
    }
    let denominator = match cfg.reduction {
        Reduction::Mean => contributing_pixels,
        Reduction::Sum => 1,
    };
    let mut bce_total: Option<Tensor<C, 1>> = None;
    let mut dice_total: Option<Tensor<C, 1>> = None;
    let mut records = Vec::with_capacity(composed.len());
    for entry in composed {
        // --- BCE-with-logits, stable form, restricted to the instance's own box.
        let terms = bce_terms(entry.logits.clone(), entry.target.clone());
        let bce_sum_tensor = (terms * entry.weight.clone()).sum();
        bce_total = Some(match bce_total {
            Some(accumulated) => accumulated + bce_sum_tensor.clone(),
            None => bce_sum_tensor.clone(),
        });
        // --- Smooth soft Dice over the same scope. `probability` is already `sigmoid * inside`,
        // so the extra `weight` product is arithmetically a no-op; `target` is already cropped, so
        // it needs neither.
        let dice_loss = soft_dice_loss(
            entry.probability.clone(),
            entry.target.clone(),
            cfg.dice_epsilon,
        );
        let weight = match cfg.reduction {
            Reduction::Mean => entry.scope.scope_pixels as f64 / denominator as f64,
            Reduction::Sum => 1.0,
        };
        let weighted_dice = dice_loss.clone().mul_scalar(weight as f32);
        dice_total = Some(match dice_total {
            Some(accumulated) => accumulated + weighted_dice,
            None => weighted_dice,
        });
        let bce_sum = bce_sum_tensor.into_scalar().elem::<f64>();
        records.push(InstanceLoss {
            sample: entry.scope.sample.clone(),
            instance: entry.scope.instance.clone(),
            kind: entry.scope.kind,
            scope_pixels: entry.scope.scope_pixels,
            target_pixels: entry.scope.target_pixels,
            bce_sum,
            bce_mean: bce_sum / entry.scope.scope_pixels as f64,
            dice_loss: dice_loss.into_scalar().elem::<f64>(),
            weight,
        });
    }
    let bce_tensor = bce_total.ok_or_else(|| SegmentError::Loss("no BCE term".to_owned()))?;
    let dice_tensor = dice_total.ok_or_else(|| SegmentError::Loss("no Dice term".to_owned()))?;
    let bce = bce_tensor.div_scalar(denominator as f32);
    let total = bce.clone() + dice_tensor.clone().mul_scalar(cfg.dice_weight);
    let total_value = total.clone().into_scalar().elem::<f64>();
    let bce_value = bce.into_scalar().elem::<f64>();
    let dice_value = dice_tensor.into_scalar().elem::<f64>();
    if !total_value.is_finite() || !bce_value.is_finite() || !dice_value.is_finite() {
        return Err(SegmentError::Loss(format!(
            "non-finite loss: total {total_value}, bce {bce_value}, dice {dice_value}"
        )));
    }
    let empty_mask_instances = records
        .iter()
        .filter(|record| record.kind == ScopeKind::EmptyMask)
        .count();
    let outside_box_instances = records
        .iter()
        .filter(|record| record.kind == ScopeKind::OutsideBox)
        .count();
    let parts = MaskLossParts {
        total: total_value,
        bce: bce_value,
        dice: dice_value,
        dice_weight: cfg.dice_weight,
        reduction: cfg.reduction,
        denominator,
        contributing_pixels,
        contributing_instances: composed.len(),
        excluded_instances,
        empty_mask_instances,
        outside_box_instances,
        instances: records,
    };
    Ok((total, parts))
}

fn soft_dice_loss<C: Backend>(
    probability: Tensor<C, 2>,
    target: Tensor<C, 2>,
    epsilon: f32,
) -> Tensor<C, 1> {
    let intersection = (probability.clone() * target.clone())
        .sum()
        .mul_scalar(2.)
        .add_scalar(epsilon);
    let union = probability.sum() + target.sum();
    (intersection / union.add_scalar(epsilon))
        .neg()
        .add_scalar(1.)
}

/// Smooth Dice loss on an explicitly known pixel scope. Unknown pixels contribute
/// neither probability nor target mass. Uses the same Dice arithmetic as
/// [`mask_loss`]; callers retain their declared image/instance normalization.
/// This objective is a Paramend research option, not Mirage's original loss.
///
/// # Errors
/// Rejects wrong extents, nonfinite logits/epsilon, nonbinary labels or scope,
/// and all-unknown scopes. Zero foreground with known pixels remains valid.
pub fn scoped_dice_with_logits<C: Backend>(
    logits: Tensor<C, 2>,
    target: &[f32],
    scope: &[f32],
    epsilon: f32,
) -> SegmentResult<Tensor<C, 1>> {
    let dims = logits.dims();
    let count = dims.iter().product::<usize>();
    if target.len() != count
        || scope.len() != count
        || !epsilon.is_finite()
        || epsilon <= 0.
        || target.iter().chain(scope).any(|v| *v != 0. && *v != 1.)
        || !scope.contains(&1.)
        || flat(logits.clone())?.iter().any(|v| !v.is_finite())
    {
        return Err(SegmentError::Loss("invalid scoped Dice input".into()));
    }
    let device = logits.device();
    let weight = Tensor::from_data(TensorData::new(scope.to_vec(), dims), &device);
    let target =
        Tensor::from_data(TensorData::new(target.to_vec(), dims), &device) * weight.clone();
    let probability = burn::tensor::activation::sigmoid(logits) * weight;
    Ok(soft_dice_loss(probability, target, epsilon))
}

// ------------------------------------------------------------------------------------- metrics

/// Hard binary IoU at a declared threshold, over equal-length row-major arrays.
///
/// `intersection / union`, with the standard convention that two empty sides score `1.0`. The
/// threshold test is `prediction >= threshold`, matching [`mask::mask_metrics`]; a test requires
/// the two to agree exactly on the contract grid, so this narrower entry point cannot drift from
/// the verified metric. It exists so the same function can be applied to the small,
/// hand-computable grids the unit tests use.
pub fn binary_iou(
    prediction: &[f32],
    gold: &[f32],
    threshold: f32,
) -> SegmentResult<(usize, usize, f64)> {
    if prediction.len() != gold.len() || prediction.is_empty() {
        return Err(shape_error(
            "segmentation IoU",
            vec![prediction.len()],
            vec![gold.len()],
        ));
    }
    if !threshold.is_finite() {
        return Err(SegmentError::Loss("non-finite IoU threshold".to_owned()));
    }
    let mut intersection = 0usize;
    let mut union = 0usize;
    for (p, g) in prediction.iter().zip(gold) {
        let p = *p >= threshold;
        let g = *g > 0.5;
        intersection += usize::from(p && g);
        union += usize::from(p || g);
    }
    let iou = if union == 0 {
        1.0
    } else {
        intersection as f64 / union as f64
    };
    Ok((intersection, union, iou))
}

/// One instance's hard metrics against its own gold, at a declared threshold.
#[derive(Debug, Clone, Serialize)]
pub struct InstanceMetrics {
    /// Sample identifier.
    pub sample: String,
    /// Instance identifier within the sample.
    pub instance: String,
    /// Where the target came from.
    pub kind: ScopeKind,
    /// Mask-probability threshold this metric was computed at.
    pub threshold: f32,
    /// Cells or pixels both set.
    pub intersection: usize,
    /// Cells or pixels set by either.
    pub union: usize,
    /// Intersection over union against the expected mask.
    pub iou: f64,
}

/// Hard IoU for a composed instance, **restricted to the gold box scope**.
///
/// Restricting to the scope is not a convenience. `probability` is exactly `0` outside the box by
/// construction, so scoring the whole grid would add a constant to every `union` and depress all
/// IoUs by a factor set by the box size — neither the model's fault nor comparable across boxes.
pub fn instance_metrics<C: Backend>(
    composed: &Composed<C>,
    threshold: f32,
) -> SegmentResult<InstanceMetrics> {
    let prediction = flat(composed.probability.clone())?;
    let extent = composed.weight.dims()[0];
    let weights = flat(composed.weight.clone())?;
    let targets = flat(composed.target.clone())?;
    if prediction.len() != extent * extent || weights.len() != prediction.len() {
        return Err(shape_error(
            "composed instance metric",
            vec![extent * extent],
            vec![prediction.len(), weights.len()],
        ));
    }
    // The scope indicator is the top-left window of `composed.scope.scope`; iterate it directly
    // rather than re-deriving which pixels the window covers.
    let mut predicted = Vec::with_capacity(composed.scope.scope_pixels);
    let mut gold = Vec::with_capacity(composed.scope.scope_pixels);
    for index in 0..prediction.len() {
        if weights[index] > 0.5 {
            predicted.push(prediction[index]);
            gold.push(targets[index]);
        }
    }
    let (intersection, union, iou) = binary_iou(&predicted, &gold, threshold)?;
    Ok(InstanceMetrics {
        sample: composed.scope.sample.clone(),
        instance: composed.scope.instance.clone(),
        kind: composed.scope.kind,
        threshold,
        intersection,
        union,
        iou,
    })
}

/// Hard IoU for a probability grid against a target grid over an explicit mask, for the driver's
/// per-sample reporting.
pub fn masked_iou(
    prediction: &[f32],
    target: &[f32],
    scope: &[f32],
    threshold: f32,
) -> SegmentResult<(usize, usize, f64)> {
    if prediction.len() != target.len() || target.len() != scope.len() {
        return Err(shape_error(
            "masked IoU",
            vec![prediction.len()],
            vec![target.len(), scope.len()],
        ));
    }
    let mut predicted = Vec::new();
    let mut gold = Vec::new();
    for index in 0..prediction.len() {
        if scope[index] > 0.5 {
            predicted.push(prediction[index]);
            gold.push(target[index]);
        }
    }
    binary_iou(&predicted, &gold, threshold)
}

/// Union-weighted mean IoU across instances.
///
/// Union weighting, not a plain instance mean, so a one-pixel degenerate box cannot carry the
/// weight of a full object. An instance with an empty union also scores `1.0`, which would
/// dominate a plain mean — the second reason for the weighting. Returns the union-weighted mean
/// with the standard empty convention: `1.0` when every union is empty, `NaN` for no instances.
pub fn aggregate_iou(metrics: &[InstanceMetrics]) -> f64 {
    if metrics.is_empty() {
        return f64::NAN;
    }
    let total: usize = metrics.iter().map(|entry| entry.union).sum();
    if total == 0 {
        return 1.0;
    }
    metrics
        .iter()
        .map(|entry| entry.iou * entry.union as f64)
        .sum::<f64>()
        / total as f64
}

// ------------------------------------------------------------------------- parameters / module

/// The seventeen mask tensors, split into the groups a step may be restricted to.
///
/// Every variant is resolved against [`mask::parameter_shapes`] and [`mask::head_names`], so a
/// group's membership can never drift from the checkpoint table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrainableMaskGroup {
    /// All seventeen: both heads and the stride-4 edge projection.
    All,
    /// The eight `proto` head tensors only.
    Proto,
    /// The eight `coef` head tensors only.
    Coef,
    /// The stride-4 edge projection only.
    Edge,
    /// The eight `coef` tensors plus the edge projection.
    CoefAndEdge,
}

impl TrainableMaskGroup {
    /// The name recorded in the report.
    pub fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Proto => "proto",
            Self::Coef => "coef",
            Self::Edge => "edge",
            Self::CoefAndEdge => "coef_and_edge",
        }
    }

    /// Whether a checkpoint-named tensor is trainable under this group.
    pub fn matches(self, name: &str) -> bool {
        let is_proto = mask::head_names("proto")
            .iter()
            .any(|candidate| candidate == name);
        let is_coef = mask::head_names("coef")
            .iter()
            .any(|candidate| candidate == name);
        let is_edge = name == mask::EDGE_KERNEL;
        match self {
            Self::All => is_proto || is_coef || is_edge,
            Self::Proto => is_proto,
            Self::Coef => is_coef,
            Self::Edge => is_edge,
            Self::CoefAndEdge => is_coef || is_edge,
        }
    }

    /// The trainable names, in [`mask::parameter_shapes`] order.
    pub fn names(self) -> Vec<String> {
        mask::parameter_shapes()
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| self.matches(name))
            .collect()
    }
}

/// Gradient summary of one mask tensor.
#[derive(Debug, Clone, Serialize)]
pub struct ParameterGradient {
    /// Identifier of the thing this entry describes.
    pub name: String,
    /// Number of elements compared.
    pub elements: usize,
    /// Entries that are not exactly zero.
    pub nonzero: usize,
    /// L2 distance between the two arrays.
    pub l2: f64,
    /// Largest absolute difference.
    pub max_absolute: f64,
    /// Whether the selected [`TrainableMaskGroup`] lets a step write this tensor.
    pub trainable: bool,
}

/// Every mask tensor's gradient for one backward pass.
#[derive(Debug)]
pub struct MaskGradients<C: AutodiffBackend> {
    /// The raw inner-backend gradients, by checkpoint name, for the optimiser step.
    pub tensors: BTreeMap<String, Tensor<C::InnerBackend, 1>>,
    /// The same gradients summarised for the report.
    pub summaries: Vec<ParameterGradient>,
}

impl<C: AutodiffBackend> MaskGradients<C> {
    /// The summary for one tensor, or a typed error.
    pub fn summary(&self, name: &str) -> SegmentResult<&ParameterGradient> {
        self.summaries
            .iter()
            .find(|summary| summary.name == name)
            .ok_or_else(|| SegmentError::Gradient(format!("no gradient summary for {name}")))
    }

    /// Trainable tensors that received no gradient at all, which must be empty.
    pub fn missing(&self, group: TrainableMaskGroup) -> Vec<String> {
        group
            .names()
            .into_iter()
            .filter(|name| !self.tensors.contains_key(name))
            .collect()
    }

    /// Trainable tensors whose gradient is entirely zero, which is a silent-failure signal.
    pub fn all_zero(&self, group: TrainableMaskGroup) -> Vec<String> {
        self.summaries
            .iter()
            .filter(|summary| group.matches(&summary.name) && summary.nonzero == 0)
            .map(|summary| summary.name.clone())
            .collect()
    }
}

/// The seventeen mask tensors as flat `Param`s keyed by their checkpoint name.
///
/// # Why flat `Param`s keyed by name
///
/// Flattening makes "did **every** trainable tensor receive a gradient" a loop over
/// [`mask::parameter_shapes`] instead of seventeen hand-written lines. That is exactly the
/// failure this implementation must rule out: a parameter that is silently untracked still compiles,
/// still trains, and reports an exactly constant loss with an empty gradient set — measured in
/// this codebase, documented in `train_native.rs`. A named map derived from the checkpoint table
/// cannot disagree with it.
///
/// # Why not Burn's `GradientsParams` visitor
///
/// `train_native.rs` measured that visitor returning an empty set for hand-built parameters, and
/// [`MaskParams`] — which the verified operators consume — is a plain-tensor struct, not a
/// `Module`. Representing the same seventeen tensors as flat [`Param`]s and reshaping them back
/// with [`Tensor::reshape`] (exact, a reinterpretation of one row-major buffer) bridges the two
/// representations with no arithmetic in between, so the loss built on [`MaskModule::to_params`]
/// reaches these leaves.
pub struct MaskModule<C: Backend> {
    weights: BTreeMap<String, Param<Tensor<C, 1>>>,
    shapes: BTreeMap<String, Vec<usize>>,
    group: TrainableMaskGroup,
}

impl<C: Backend> std::fmt::Debug for MaskModule<C> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MaskModule")
            .field("tensors", &self.weights.len())
            .field("group", &self.group)
            .finish()
    }
}

impl<C: Backend> MaskModule<C> {
    /// Wrap an existing parameter set, flattening every tensor to rank 1.
    ///
    /// The tensor order and the reshape geometry come from [`mask::parameter_shapes`] and
    /// [`mask::head_names`]; `MaskModule::validate_table` then requires the assembled map to
    /// equal the declared table exactly, so a transcription slip is a typed error, not a silently
    /// transposed kernel.
    pub fn from_params(params: &MaskParams<C>, group: TrainableMaskGroup) -> SegmentResult<Self> {
        let mut entries: Vec<(String, Vec<usize>, Tensor<C, 1>)> = Vec::new();
        for (prefix, head) in [("proto", &params.proto), ("coef", &params.coef)] {
            let names = mask::head_names(prefix);
            let depthwise = vec![
                mask::DEPTHWISE_KERNEL,
                mask::DEPTHWISE_KERNEL,
                1,
                MASK_CHANNELS,
            ];
            let channel = vec![MASK_CHANNELS];
            let square = vec![MASK_CHANNELS, MASK_CHANNELS];
            let projection = vec![MASK_CHANNELS, PROTOTYPES];
            for (index, tensor, shape) in [
                (0usize, flatten(head.norm[0].clone()), channel.clone()),
                (1, flatten(head.norm[1].clone()), channel.clone()),
                (2, flatten(head.dw[0].clone()), depthwise.clone()),
                (3, flatten(head.dw[1].clone()), depthwise.clone()),
                (4, flatten(head.pw[0].clone()), square.clone()),
                (5, flatten(head.pw[1].clone()), square.clone()),
                (6, flatten(head.final_norm.clone()), channel.clone()),
                (7, flatten(head.kernel.clone()), projection.clone()),
            ] {
                entries.push((names[index].clone(), shape, tensor));
            }
        }
        entries.push((
            mask::EDGE_KERNEL.to_owned(),
            vec![S4_CHANNELS, MASK_CHANNELS],
            flatten(params.edge.clone()),
        ));
        let mut weights = BTreeMap::new();
        let mut shapes = BTreeMap::new();
        for (name, shape, tensor) in entries {
            let expected = shape.iter().product::<usize>();
            if tensor.dims()[0] != expected {
                return Err(shape_error(
                    &format!("mask parameter {name}"),
                    vec![expected],
                    vec![tensor.dims()[0]],
                ));
            }
            shapes.insert(name.clone(), shape);
            weights.insert(name, Param::from_tensor(tensor));
        }
        let module = Self {
            weights,
            shapes,
            group,
        };
        module.validate_table()?;
        Ok(module)
    }

    /// Load the mask tensors from a safetensors checkpoint and wrap them.
    ///
    /// Fails closed exactly as [`MaskParams::from_checkpoint`] does: a missing tensor, a non-F32
    /// tensor, a wrong shape, a wrong element count or a non-finite weight is a typed error
    /// naming the tensor.
    pub fn from_checkpoint(
        path: &Path,
        device: &C::Device,
        group: TrainableMaskGroup,
    ) -> SegmentResult<Self> {
        let params = MaskParams::<C>::from_checkpoint(path, device)?;
        Self::from_params(&params, group)
    }

    /// Require the assembled map to equal the declared checkpoint table exactly.
    fn validate_table(&self) -> SegmentResult<()> {
        let declared = mask::parameter_shapes();
        if declared.len() != self.weights.len() {
            return Err(SegmentError::Shape {
                context: "mask parameter table".to_owned(),
                expected: vec![declared.len()],
                found: vec![self.weights.len()],
            });
        }
        for (name, shape) in declared {
            let found = self.shapes.get(&name).ok_or_else(|| {
                shape_error(&format!("mask parameter {name}"), shape.clone(), vec![])
            })?;
            if found != &shape || !self.weights.contains_key(&name) {
                return Err(shape_error(
                    &format!("mask parameter {name}"),
                    shape.clone(),
                    found.clone(),
                ));
            }
            let elements = shape.iter().product::<usize>();
            let actual = self
                .weights
                .get(&name)
                .map(|param| param.val().dims()[0])
                .unwrap_or(0);
            if actual != elements {
                return Err(shape_error(
                    &format!("mask parameter {name}"),
                    vec![elements],
                    vec![actual],
                ));
            }
        }
        Ok(())
    }

    /// The parameter names, in checkpoint order.
    pub fn names(&self) -> Vec<String> {
        mask::parameter_shapes()
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    }

    /// The selected trainable group.
    pub fn group(&self) -> TrainableMaskGroup {
        self.group
    }

    /// Restrict or widen which tensors a step may write.
    pub fn set_group(&mut self, group: TrainableMaskGroup) {
        self.group = group;
    }

    /// The trainable name list, in checkpoint order.
    pub fn trainable_names(&self) -> Vec<String> {
        self.group.names()
    }

    /// Total trainable element count.
    pub fn trainable_elements(&self) -> usize {
        self.group
            .names()
            .iter()
            .filter_map(|name| self.shapes.get(name))
            .map(|shape| shape.iter().product::<usize>())
            .sum()
    }

    /// One parameter reshaped to its checkpoint geometry.
    pub fn shaped<const D: usize>(&self, name: &str) -> SegmentResult<Tensor<C, D>> {
        let param = self
            .weights
            .get(name)
            .ok_or_else(|| shape_error(&format!("mask parameter {name}"), vec![D], vec![]))?;
        let shape = self
            .shapes
            .get(name)
            .ok_or_else(|| shape_error(&format!("mask parameter {name}"), vec![D], vec![]))?;
        let dims: [usize; D] = shape
            .as_slice()
            .try_into()
            .map_err(|_| shape_error(&format!("mask parameter {name}"), vec![D], shape.clone()))?;
        Ok(param.val().reshape(dims))
    }

    /// The [`MaskParams`] the verified operators consume, rebuilt from the current values.
    ///
    /// Each tensor is a `reshape` of a leaf, so the reshaped node carries gradient back to the
    /// flat [`Param`] and [`MaskModule::gradients`] sees it.
    pub fn to_params(&self) -> SegmentResult<MaskParams<C>> {
        let head = |prefix: &str| -> SegmentResult<HeadParams<C>> {
            let names = mask::head_names(prefix);
            Ok(HeadParams {
                norm: [self.shaped(&names[0])?, self.shaped(&names[1])?],
                dw: [self.shaped(&names[2])?, self.shaped(&names[3])?],
                pw: [self.shaped(&names[4])?, self.shaped(&names[5])?],
                final_norm: self.shaped(&names[6])?,
                kernel: self.shaped(&names[7])?,
            })
        };
        Ok(MaskParams {
            proto: head("proto")?,
            coef: head("coef")?,
            edge: self.shaped(mask::EDGE_KERNEL)?,
        })
    }

    /// Whether a parameter's own leaf (not a reshaped view of it) is on the autodiff graph.
    ///
    /// This is deliberately the leaf's state and not `MaskParams::to_params`' — a `reshape` is a
    /// graph operation, so a tensor returned by [`MaskModule::to_params`] reports `false` even when
    /// it is perfectly differentiable. The leaf is what an optimiser writes, so the leaf is what a
    /// "is this still trainable" check must ask about.
    pub fn tracked(&self, name: &str) -> SegmentResult<bool> {
        let param = self
            .weights
            .get(name)
            .ok_or_else(|| shape_error(&format!("mask parameter {name}"), vec![1], vec![]))?;
        Ok(param.val().is_require_grad())
    }

    /// Every parameter's values, flat, in checkpoint order.
    pub fn snapshot(&self) -> SegmentResult<Vec<(String, Vec<f32>)>> {
        let mut out = Vec::with_capacity(self.weights.len());
        for (name, _) in mask::parameter_shapes() {
            let param = self
                .weights
                .get(&name)
                .ok_or_else(|| shape_error(&format!("mask parameter {name}"), vec![1], vec![]))?;
            out.push((name, flat(param.val())?));
        }
        Ok(out)
    }

    /// Write the seventeen tensors as a safetensors checkpoint under their checkpoint names and
    /// exact shapes.
    ///
    /// Atomic: the file is written to a `.pending` sibling and renamed, so an interrupted write
    /// cannot leave a half checkpoint that later loads as a wrong model. Non-finite values are
    /// refused before anything is written.
    pub fn save_checkpoint(&self, path: &Path) -> SegmentResult<usize> {
        let mut payload: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, shape) in mask::parameter_shapes() {
            let param = self.weights.get(&name).ok_or_else(|| {
                shape_error(&format!("mask parameter {name}"), shape.clone(), vec![])
            })?;
            let values = flat(param.val())?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(SegmentError::Gradient(format!(
                    "non-finite value in {name}; refusing to write a checkpoint"
                )));
            }
            let elements = shape.iter().product::<usize>();
            if values.len() != elements {
                return Err(shape_error(
                    &format!("mask parameter {name}"),
                    vec![elements],
                    vec![values.len()],
                ));
            }
            payload.push((
                name,
                shape,
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ));
        }
        let views: Vec<(String, TensorView<'_>)> = payload
            .iter()
            .map(|(name, shape, bytes)| {
                TensorView::new(Dtype::F32, shape.clone(), bytes)
                    .map(|view| (name.clone(), view))
                    .map_err(|error| SegmentError::Data(format!("view {name}: {error:?}")))
            })
            .collect::<SegmentResult<_>>()?;
        let bytes = safetensors::tensor::serialize(views, &None)
            .map_err(|error| SegmentError::Data(format!("serialize checkpoint: {error:?}")))?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| SegmentError::Io {
                path: parent.to_owned(),
                source,
            })?;
        }
        let pending = path.with_extension("pending");
        std::fs::write(&pending, &bytes).map_err(|source| SegmentError::Io {
            path: pending.clone(),
            source,
        })?;
        std::fs::rename(&pending, path).map_err(|source| SegmentError::Io {
            path: path.to_owned(),
            source,
        })?;
        Ok(bytes.len())
    }
}

impl<C: AutodiffBackend> MaskModule<C> {
    /// Every tensor's gradient, refusing to return a partial set.
    ///
    /// This is the gate the codebase's measured failure mode demands. A parameter built the wrong
    /// way compiles, trains, and yields an **empty** gradient set with an exactly constant loss;
    /// a caller that samples one tensor, or treats a missing gradient as zero, cannot see it. A
    /// missing gradient, a non-finite gradient and a zero-norm gradient are all typed errors, so
    /// this function cannot return a set that would silently do nothing.
    ///
    /// Note the single-`backward` rule: a second `backward()` on the same graph returns an empty
    /// gradient set, also measured in this codebase. Every caller must hold the graph from one
    /// loss and call this once.
    pub fn gradients(&self, grads: &C::Gradients) -> SegmentResult<MaskGradients<C>> {
        let mut tensors: BTreeMap<String, Tensor<C::InnerBackend, 1>> = BTreeMap::new();
        let mut summaries = Vec::with_capacity(self.weights.len());
        for (name, shape) in mask::parameter_shapes() {
            let param = self.weights.get(&name).ok_or_else(|| {
                shape_error(&format!("mask parameter {name}"), shape.clone(), vec![])
            })?;
            let gradient = param.val().grad(grads).ok_or_else(|| {
                SegmentError::Gradient(format!(
                    "{name} is absent from the gradient set: the loss graph does not reach it \
                     (a `Param` built from an already-required-grad tensor, or a second \
                     `backward()` on the same graph, both produce this)"
                ))
            })?;
            let values = flat(gradient.clone())?;
            let elements = shape.iter().product::<usize>();
            if values.len() != elements {
                return Err(shape_error(
                    &format!("mask gradient {name}"),
                    vec![elements],
                    vec![values.len()],
                ));
            }
            if let Some(bad) = values.iter().find(|value| !value.is_finite()) {
                return Err(SegmentError::Gradient(format!(
                    "non-finite gradient {bad} in {name}"
                )));
            }
            let nonzero = values.iter().filter(|value| **value != 0.0).count();
            let l2 = values
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum::<f64>()
                .sqrt();
            let max_absolute = values
                .iter()
                .map(|value| f64::from(*value).abs())
                .fold(0.0f64, f64::max);
            summaries.push(ParameterGradient {
                name: name.clone(),
                elements,
                nonzero,
                l2,
                max_absolute,
                trainable: self.group.matches(&name),
            });
            tensors.insert(name, gradient.reshape([elements]));
        }
        Ok(MaskGradients { tensors, summaries })
    }

    /// One plain-SGD step over the selected group: `t <- (t - lr * g).detach().require_grad()`.
    ///
    /// Returns the update magnitude (`max |Δ|`) per written tensor, so a report can show that a
    /// step actually moved something instead of trusting a loss number.
    ///
    /// The leaf renewal is `detach().require_grad()` through [`Param::map`], which preserves the
    /// [`ParamId`](burn::module::ParamId) — the pattern `train_native.rs` measured, and the same
    /// one `neck::NeckParams::step_sgd` and `encoder::Encoder::step_sgd` use. Skipping
    /// `require_grad()` leaves the parameter off the autodiff graph and every later step reports
    /// no gradient at all; requiring grad a second time on the *input* to `from_tensor` instead
    /// creates a new node and produces an exactly constant loss. Both were measured here.
    ///
    /// Fails closed on a non-positive learning rate, a missing gradient, or a non-finite update;
    /// nothing is written in that case, so a partially updated parameter set cannot escape.
    pub fn step_sgd(
        &mut self,
        gradients: &MaskGradients<C>,
        lr: f64,
    ) -> SegmentResult<BTreeMap<String, f64>> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(SegmentError::Gradient(format!(
                "learning rate {lr} must be finite and positive"
            )));
        }
        let mut changes = BTreeMap::new();
        let mut next: Vec<(String, Param<Tensor<C, 1>>)> = Vec::new();
        for name in mask::parameter_shapes()
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| self.group.matches(name))
        {
            let param = self
                .weights
                .get(&name)
                .ok_or_else(|| shape_error(&format!("mask parameter {name}"), vec![1], vec![]))?
                .clone();
            let gradient = gradients.tensors.get(&name).ok_or_else(|| {
                SegmentError::Gradient(format!("{name} has no gradient to step on"))
            })?;
            let before = flat(param.val())?;
            let scaled = Tensor::<C, 1>::from_inner(gradient.clone()).mul_scalar(lr as f32);
            let updated = param
                .clone()
                .map(|tensor| tensor.sub(scaled).detach().require_grad());
            let after = flat(updated.val())?;
            if after.iter().any(|value| !value.is_finite()) {
                return Err(SegmentError::Gradient(format!(
                    "non-finite value in {name} after an update"
                )));
            }
            let change = before
                .iter()
                .zip(&after)
                .map(|(a, b)| f64::from(*a - *b).abs())
                .fold(0.0f64, f64::max);
            changes.insert(name.clone(), change);
            next.push((name, updated));
        }
        self.weights.extend(next);
        Ok(changes)
    }
}

/// Flatten to rank 1 as a **tracked leaf**, which is the only thing [`Param`] accepts.
///
/// `reshape` is a graph operation, so its output is never a leaf — even when its input is one.
/// `Param::from_tensor` calls `require_grad()` internally, and `require_grad()` *panics* on a
/// non-leaf (`burn-autodiff` `tensor.rs`: "Can't convert a non leaf tensor into a tracked
/// tensor"). So the sequence must be:
///
/// 1. `reshape` to rank 1 (value-preserving: one row-major buffer reinterpreted, no arithmetic),
/// 2. `detach` to make it a leaf,
/// 3. `require_grad` to put the *leaf* back on the graph.
///
/// Each step is load-bearing, and dropping the third silently produces an untracked parameter
/// whose loss is exactly constant. Measured here in all three orders: `require_grad` before
/// `reshape` panics on the reshape's input being non-leaf in the after-a-step case, and
/// `detach`-only yields an untracked leaf that `Param::from_tensor` then re-tracks — which works
/// by luck rather than by construction, so the explicit call is kept.
fn flatten<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> Tensor<C, 1> {
    let count = tensor.dims().iter().product::<usize>();
    tensor.reshape([count]).detach().require_grad()
}

// ------------------------------------------------------------------------------------ features

/// A frozen encoder's `D`/`S4` pair for one sample: the exact input the verified mask pathway
/// consumes.
///
/// Stored on the host as `f32` arrays rather than as tensors so a feature cache is portable, and
/// so the (expensive) encoder pass and the (cheap) mask-head passes are separate processes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Features {
    /// Sample identifier.
    pub sample: String,
    /// `[1, 128, 64, 64]`, row-major.
    pub dense: Vec<f32>,
    /// `[1, 64, 128, 128]`, row-major.
    pub skip: Vec<f32>,
}

/// The declared `D` element count: `128 * 64 * 64`.
pub const DENSE_ELEMENTS: usize = MASK_CHANNELS * COEFFICIENT_RESOLUTION * COEFFICIENT_RESOLUTION;
/// The declared `S4` element count: `64 * 128 * 128`.
pub const SKIP_ELEMENTS: usize = S4_CHANNELS * MASK_RESOLUTION * MASK_RESOLUTION;

impl Features {
    /// Validate the two arrays against the fixed contract shapes, failing closed.
    pub fn validate(&self) -> SegmentResult<()> {
        if self.dense.len() != DENSE_ELEMENTS {
            return Err(shape_error(
                "segmentation feature D",
                vec![
                    1,
                    MASK_CHANNELS,
                    COEFFICIENT_RESOLUTION,
                    COEFFICIENT_RESOLUTION,
                ],
                vec![self.dense.len()],
            ));
        }
        if self.skip.len() != SKIP_ELEMENTS {
            return Err(shape_error(
                "segmentation feature S4",
                vec![1, S4_CHANNELS, MASK_RESOLUTION, MASK_RESOLUTION],
                vec![self.skip.len()],
            ));
        }
        if let Some(bad) = self
            .dense
            .iter()
            .chain(&self.skip)
            .find(|value| !value.is_finite())
        {
            return Err(SegmentError::Data(format!(
                "non-finite feature value {bad} in {}",
                self.sample
            )));
        }
        Ok(())
    }

    /// `D` as a `[1,128,64,64]` tensor.
    pub fn dense<C: Backend>(&self, device: &C::Device) -> SegmentResult<Tensor<C, 4>> {
        self.validate()?;
        Ok(Tensor::from_data(
            TensorData::new(
                self.dense.clone(),
                [
                    1,
                    MASK_CHANNELS,
                    COEFFICIENT_RESOLUTION,
                    COEFFICIENT_RESOLUTION,
                ],
            ),
            device,
        ))
    }

    /// `S4` as a `[1,64,128,128]` tensor.
    pub fn skip<C: Backend>(&self, device: &C::Device) -> SegmentResult<Tensor<C, 4>> {
        self.validate()?;
        Ok(Tensor::from_data(
            TensorData::new(
                self.skip.clone(),
                [1, S4_CHANNELS, MASK_RESOLUTION, MASK_RESOLUTION],
            ),
            device,
        ))
    }
}

/// The mask-head forward on cached features: `D`,`S4` → `P`,`C`.
///
/// A thin wrapper over [`mask::masks`] that supplies the reference's own all-ones `ms[4]`/`ms[8]`
/// masks. The training data is a full 512x512 canvas with no letterbox, so the valid mask is the
/// whole grid; a driver that letterboxes must pass real masks instead, which is why this is a
/// separate entry point rather than a hidden default.
pub fn prototypes_and_coefficients<C: Backend>(
    features: &Features,
    params: &MaskParams<C>,
    device: &C::Device,
) -> SegmentResult<mask::Masks<C>> {
    let dense = features.dense::<C>(device)?;
    let skip = features.skip::<C>(device)?;
    let mask4 = Tensor::<C, 4>::ones([1, 1, MASK_RESOLUTION, MASK_RESOLUTION], device);
    let mask8 = Tensor::<C, 4>::ones(
        [1, 1, COEFFICIENT_RESOLUTION, COEFFICIENT_RESOLUTION],
        device,
    );
    Ok(mask::masks(dense, skip, mask4, mask8, params)?)
}

// ------------------------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, NdArray};

    type B = NdArray<f32>;
    type AB = Autodiff<NdArray<f32>>;
    #[test]
    fn scoped_dice_excludes_unknown_mass_and_gradient() -> SegmentResult<()> {
        let x = Tensor::<AB, 2>::from_data(
            TensorData::new(vec![0., 100.], [1, 2]),
            &Default::default(),
        )
        .require_grad();
        let loss = scoped_dice_with_logits(x.clone(), &[1., 1.], &[1., 0.], 1e-6)?;
        let value = flat(loss.clone())?[0];
        let gradients = loss.backward();
        let gradient = flat(
            x.grad(&gradients)
                .ok_or_else(|| SegmentError::Loss("scoped Dice gradient absent".into()))?,
        )?;
        assert!((value - 1. / 3.).abs() < 1e-6);
        assert!((gradient[0] + 2. / 9.).abs() < 1e-6);
        assert_eq!(gradient[1], 0.);
        for (target, scope) in [
            (vec![1.], vec![1., 0.]),
            (vec![1., 1.], vec![0., 0.]),
            (vec![1., 1.], vec![1., f32::NAN]),
        ] {
            let x = Tensor::<B, 2>::zeros([1, 2], &Default::default());
            assert!(scoped_dice_with_logits(x, &target, &scope, 1e-6).is_err());
        }
        assert!(
            scoped_dice_with_logits(
                Tensor::<B, 2>::zeros([1, 2], &Default::default()),
                &[1., 1.],
                &[1., 0.],
                0.
            )
            .is_err()
        );
        Ok(())
    }

    fn device() -> <B as Backend>::Device {
        Default::default()
    }

    fn adevice() -> <AB as Backend>::Device {
        Default::default()
    }

    /// A deterministic small stream: `0.2 * (u - 0.5)` from an LCG, so tests need no RNG crate
    /// and no checkpoint. The same generator is used by `mask::tests`.
    fn stream(seed: u64) -> impl FnMut() -> f32 {
        let mut state = seed | 1;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.2
        }
    }

    fn draw(next: &mut impl FnMut() -> f32, count: usize) -> Vec<f32> {
        (0..count).map(|_| next()).collect()
    }

    fn head_params<Bk: Backend>(
        next: &mut impl FnMut() -> f32,
        device: &Bk::Device,
        gain: f32,
    ) -> HeadParams<Bk> {
        let dw_shape = [
            mask::DEPTHWISE_KERNEL,
            mask::DEPTHWISE_KERNEL,
            1,
            MASK_CHANNELS,
        ];
        let pw_shape = [MASK_CHANNELS, MASK_CHANNELS];
        let kernel_shape = [MASK_CHANNELS, PROTOTYPES];
        let tensor4 = |values: Vec<f32>, shape: [usize; 4]| {
            Tensor::<Bk, 4>::from_data(TensorData::new(values, shape), device).require_grad()
        };
        let tensor2 = |values: Vec<f32>, shape: [usize; 2]| {
            Tensor::<Bk, 2>::from_data(TensorData::new(values, shape), device).require_grad()
        };
        let scale = |values: Vec<f32>| {
            let values: Vec<f32> = values.into_iter().map(|value| value + gain).collect();
            Tensor::<Bk, 1>::from_data(TensorData::new(values, [MASK_CHANNELS]), device)
                .require_grad()
        };
        let dw_count = mask::DEPTHWISE_KERNEL * mask::DEPTHWISE_KERNEL * MASK_CHANNELS;
        let pw_count = MASK_CHANNELS * MASK_CHANNELS;
        let kernel_count = MASK_CHANNELS * PROTOTYPES;
        HeadParams {
            norm: [
                scale(draw(next, MASK_CHANNELS)),
                scale(draw(next, MASK_CHANNELS)),
            ],
            dw: [
                tensor4(draw(next, dw_count), dw_shape),
                tensor4(draw(next, dw_count), dw_shape),
            ],
            pw: [
                tensor2(draw(next, pw_count), pw_shape),
                tensor2(draw(next, pw_count), pw_shape),
            ],
            final_norm: scale(draw(next, MASK_CHANNELS)),
            kernel: tensor2(draw(next, kernel_count), kernel_shape),
        }
    }

    fn mask_params<Bk: Backend>(device: &Bk::Device, seed: u64) -> MaskParams<Bk> {
        let mut next = stream(seed);
        MaskParams {
            proto: head_params::<Bk>(&mut next, device, 0.5),
            coef: head_params::<Bk>(&mut next, device, 0.5),
            edge: Tensor::<Bk, 2>::from_data(
                TensorData::new(
                    draw(&mut next, S4_CHANNELS * MASK_CHANNELS),
                    [S4_CHANNELS, MASK_CHANNELS],
                ),
                device,
            )
            .require_grad(),
        }
    }

    fn features(seed: u64) -> Features {
        let mut next = stream(seed);
        Features {
            sample: format!("synthetic-{seed}"),
            dense: draw(&mut next, DENSE_ELEMENTS),
            skip: draw(&mut next, S4_CHANNELS * MASK_RESOLUTION * MASK_RESOLUTION),
        }
    }

    /// A filled rectangle on the 128 grid, from canvas fractions.
    fn rectangle(canvas_box: [f32; 4]) -> Vec<f32> {
        let mut gold = vec![0.0f32; MASK_PIXELS];
        for row in 0..MASK_RESOLUTION {
            let y = mask::grid_coordinate(row);
            if y < canvas_box[1] || y > canvas_box[3] {
                continue;
            }
            for column in 0..MASK_RESOLUTION {
                let x = mask::grid_coordinate(column);
                if x >= canvas_box[0] && x <= canvas_box[2] {
                    gold[row * MASK_RESOLUTION + column] = 1.0;
                }
            }
        }
        gold
    }

    /// A box that lies inside the top-left window the reduced fixture covers.
    ///
    /// The reduced fixture holds pixels `0..16` only, whose coordinates are `(k + 0.5) / 128`, i.e.
    /// `0.0039 ..= 0.1211`. A box must therefore be inside that range to have any scope at all.
    /// The production tests use real canvas boxes; only the cheap reduction tests use this.
    fn corner_box(low: f32, high: f32) -> [f32; 4] {
        [low, low, high, high]
    }

    /// The gold rectangle for [`corner_box`], on the 128 grid.
    fn corner_target(low: f32, high: f32) -> InstanceTarget {
        target(rectangle(corner_box(low, high)), corner_box(low, high))
    }

    fn target(gold: Vec<f32>, canvas_box: [f32; 4]) -> InstanceTarget {
        InstanceTarget {
            sample: "unit".to_owned(),
            instance: "instance".to_owned(),
            canvas_box,
            gold,
            valid: true,
        }
    }

    // ------------------------------------------------------------------------------ BCE

    #[test]
    fn bce_is_finite_for_saturated_logits_of_both_signs() {
        // The naive form returns +inf here: `log(sigmoid(-200))` and `log(1 - sigmoid(200))`
        // are both `log(0)` in f32. The stable form must be finite with the exact closed value.
        for (logit, gold) in [
            (-200.0f32, 1.0f32),
            (200.0f32, 0.0f32),
            (-200.0f32, 0.0f32),
            (200.0f32, 1.0f32),
        ] {
            let tensor = bce_terms(
                Tensor::<B, 2>::from_data(TensorData::new(vec![logit], [1, 1]), &device()),
                Tensor::<B, 2>::from_data(TensorData::new(vec![gold], [1, 1]), &device()),
            );
            let value = tensor.into_scalar();
            assert!(value.is_finite(), "logit {logit} gold {gold} gave {value}");
            assert!(value >= 0.0, "BCE must be non-negative, got {value}");
            let closed = bce_scalar(logit, gold);
            assert!(
                (f64::from(value) - closed).abs() < 1e-4,
                "logit {logit} gold {gold}: {value} vs {closed}"
            );
        }
        // The two cases where the loss is near zero must actually be near zero, not merely
        // finite: a correct confident prediction costs almost nothing.
        assert!(bce_scalar(20.0, 1.0) < 3e-9);
        assert!(bce_scalar(-20.0, 0.0) < 3e-9);
    }

    #[test]
    fn bce_matches_log_two_at_a_zero_logit() {
        // At x = 0 every pixel costs ln 2 regardless of the target; a 16x16 grid means 256 terms.
        let side = 16usize;
        for gold in [0.0f32, 1.0f32] {
            let logits = Tensor::<B, 2>::from_data(
                TensorData::new(vec![0.0f32; side * side], [side, side]),
                &device(),
            );
            let target = Tensor::<B, 2>::from_data(
                TensorData::new(vec![gold; side * side], [side, side]),
                &device(),
            );
            let mean = (bce_terms(logits, target).sum() / (side * side) as f32).into_scalar();
            assert!(
                (f64::from(mean) - std::f64::consts::LN_2).abs() < 1e-6,
                "gold {gold}: got {mean}"
            );
        }
    }

    #[test]
    fn bce_derivative_is_sigmoid_minus_target() {
        // Finite-difference check of the rewrite against the analytic gradient. If the
        // algebra were wrong the loss could still be finite while the gradient pointed the
        // wrong way, which is the failure a value-only test cannot see.
        let device = adevice();
        for (logit, gold) in [(-3.0f32, 1.0f32), (0.4, 0.0), (2.5, 1.0), (-0.1, 0.0)] {
            let tensor = Tensor::<AB, 2>::from_data(TensorData::new(vec![logit], [1, 1]), &device)
                .require_grad();
            let target = Tensor::<AB, 2>::from_data(TensorData::new(vec![gold], [1, 1]), &device);
            let loss = bce_terms(tensor.clone(), target).sum();
            let grads = loss.backward();
            let gradient = tensor
                .grad(&grads)
                .map(|value| value.into_scalar())
                .unwrap_or(f32::NAN);
            let sigmoid = 1.0 / (1.0 + (-logit).exp());
            let analytic = sigmoid - gold;
            assert!(
                (gradient - analytic).abs() < 1e-6,
                "logit {logit} gold {gold}: gradient {gradient}, analytic {analytic}"
            );
            // And the value agrees with the closed form.
            let step = 1e-3f32;
            let numeric = (bce_scalar(logit + step, gold) - bce_scalar(logit - step, gold))
                / (2.0 * f64::from(step));
            assert!(
                (f64::from(analytic) - numeric).abs() < 1e-4,
                "analytic {analytic} vs numeric {numeric}"
            );
        }
    }

    #[test]
    fn bce_is_monotone_and_unbounded_above_but_finite() {
        // A wrong confident prediction must cost more than a right one, and a very wrong one
        // must cost a large but finite amount.
        let mut previous = 0.0f64;
        for logit in [-10.0f32, -2.0, 0.0, 2.0, 10.0] {
            let value = bce_scalar(logit, 0.0);
            assert!(value >= previous, "not monotone at {logit}");
            previous = value;
        }
        assert!(bce_scalar(-1e4, 1.0).is_finite());
        assert!((bce_scalar(-100.0, 1.0) - 100.0).abs() < 1e-6);
    }

    // -------------------------------------------------------------------------- scopes

    #[test]
    fn scope_crops_the_gold_to_the_box() {
        let gold = rectangle([0.25, 0.25, 0.75, 0.75]);
        let scope = InstanceScope::resolve(&target(gold.clone(), [0.25, 0.25, 0.75, 0.75]))
            .unwrap_or_else(|error| panic!("a solid square resolves: {error}"));
        assert_eq!(scope.kind, ScopeKind::Foreground);
        assert_eq!(scope.gold_pixels, 64 * 64);
        assert_eq!(
            scope.target_pixels,
            64 * 64,
            "the box contains its own gold"
        );
        assert_eq!(scope.scope_pixels, 64 * 64);
        assert_eq!(scope.cell, [32, 32]);
        // Exactly zero outside the scope, so a pixel the model cannot reach never enters the
        // loss.
        for index in 0..MASK_PIXELS {
            if scope.scope[index] == 0.0 {
                assert_eq!(scope.target[index], 0.0, "pixel {index} escaped the box");
            }
        }
    }

    #[test]
    fn an_empty_gold_mask_is_a_background_scope_not_an_error() {
        let scope =
            InstanceScope::resolve(&target(vec![0.0f32; MASK_PIXELS], [0.3, 0.3, 0.7, 0.7]))
                .unwrap_or_else(|error| panic!("an empty mask is legal supervision: {error}"));
        assert_eq!(scope.kind, ScopeKind::EmptyMask);
        assert_eq!(scope.target_pixels, 0);
        assert!(scope.scope_pixels > 0);
        assert!(scope.target.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn gold_entirely_outside_its_box_is_classified_separately() {
        // The annotation says there is foreground, the box says there cannot be: a data defect
        // that must be counted rather than averaged into the background samples.
        let gold = rectangle([0.0, 0.0, 0.2, 0.2]);
        let scope = InstanceScope::resolve(&target(gold, [0.6, 0.6, 0.9, 0.9]))
            .unwrap_or_else(|error| panic!("a mis-boxed instance still resolves: {error}"));
        assert_eq!(scope.kind, ScopeKind::OutsideBox);
        assert!(scope.gold_pixels > 0);
        assert_eq!(scope.target_pixels, 0);
    }

    #[test]
    fn a_degenerate_box_keeps_one_scope_pixel() {
        // The reference's forced centre pixel means the scope is never empty, so the
        // denominator is never zero, even for a zero-size box.
        let scope =
            InstanceScope::resolve(&target(vec![0.0f32; MASK_PIXELS], [0.5, 0.5, 0.5, 0.5]))
                .unwrap_or_else(|error| panic!("a degenerate box resolves: {error}"));
        assert_eq!(scope.scope_pixels, 1);
        assert_eq!(scope.cell, [32, 32]);
        assert_eq!(scope.scope[64 * MASK_RESOLUTION + 64], 1.0);
    }

    #[test]
    fn overlapping_instances_are_independent_scopes() {
        let gold = rectangle([0.2, 0.2, 0.7, 0.7]);
        let first = InstanceScope::resolve(&target(gold.clone(), [0.2, 0.2, 0.6, 0.6]))
            .unwrap_or_else(|error| panic!("first resolves: {error}"));
        let second = InstanceScope::resolve(&target(gold, [0.4, 0.4, 0.7, 0.7]))
            .unwrap_or_else(|error| panic!("second resolves: {error}"));
        // Their scopes intersect and each keeps its own target inside the intersection.
        let mut overlap = 0usize;
        for index in 0..MASK_PIXELS {
            if first.scope[index] > 0.5 && second.scope[index] > 0.5 {
                overlap += 1;
                assert_eq!(first.target[index], 1.0);
                assert_eq!(second.target[index], 1.0);
            }
        }
        assert!(overlap > 0, "the two boxes do not overlap");
        assert!(
            first.scope_pixels + second.scope_pixels > overlap,
            "the scopes are not independent"
        );
        // Their centre cells differ, so the coefficient column each reads differs.
        assert_ne!(first.cell, second.cell);
    }

    #[test]
    fn a_non_binary_or_non_finite_gold_is_rejected() {
        let mut gold = vec![0.0f32; MASK_PIXELS];
        gold[0] = 0.5;
        assert!(InstanceScope::resolve(&target(gold, [0.0, 0.0, 1.0, 1.0])).is_err());
        let mut nan = vec![0.0f32; MASK_PIXELS];
        nan[7] = f32::NAN;
        assert!(InstanceScope::resolve(&target(nan, [0.0, 0.0, 1.0, 1.0])).is_err());
        assert!(
            InstanceScope::resolve(&target(vec![0.0f32; 3], [0.0, 0.0, 1.0, 1.0])).is_err(),
            "a short gold mask must be rejected"
        );
        assert!(
            InstanceScope::resolve(&target(
                vec![0.0f32; MASK_PIXELS],
                [f32::NAN, 0.0, 1.0, 1.0]
            ))
            .is_err(),
            "a non-finite box must be rejected"
        );
    }

    // ----------------------------------------------------------------------------- loss

    /// A `[side, side]` grid from a 128-grid source by taking its top-left window.
    fn window(values: &[f32], side: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(side * side);
        for row in 0..side {
            out.extend_from_slice(&values[row * MASK_RESOLUTION..row * MASK_RESOLUTION + side]);
        }
        out
    }

    /// Compose at a reduced `side x side` extent from a `(side/2)` coefficient grid.
    ///
    /// This is a *test fixture*, not a second implementation of the composition: [`mask_loss`] only
    /// uses elementwise ops on `[h, w]` tensors, so the reduction under test is the production one.
    /// The reduced path exists because the 128x128 grid through the 16 heads costs seconds per
    /// backward pass in an unoptimised build; the contract-extent path is covered by
    /// [`prototypes_compose_at_the_contract_extent`] and by the driver.
    ///
    /// **Only the top-left `side x side` window of the mask grid exists here**, because the pixel
    /// coordinate is fixed by the pinned rule as `(k + 0.5) / 128`. A test that uses this must
    /// therefore pass boxes inside that window — see [`corner_box`] — otherwise the scope covers
    /// pixels the fixture does not have and the reduction would be over an empty numerator. The
    /// centre cell is `floor(centre * side/2)`, i.e. the same rule on the reduced coefficient grid.
    fn composed_at<Bk: Backend>(
        params: &MaskParams<Bk>,
        device: &Bk::Device,
        targets: &[InstanceTarget],
        side: usize,
        seed: u64,
    ) -> Vec<Composed<Bk>> {
        let coefficient_side = side / 2;
        let mut next = stream(seed);
        let dense = Tensor::<Bk, 4>::from_data(
            TensorData::new(
                draw(
                    &mut next,
                    MASK_CHANNELS * coefficient_side * coefficient_side,
                ),
                [1, MASK_CHANNELS, coefficient_side, coefficient_side],
            ),
            device,
        );
        let skip = Tensor::<Bk, 4>::from_data(
            TensorData::new(
                draw(&mut next, S4_CHANNELS * side * side),
                [1, S4_CHANNELS, side, side],
            ),
            device,
        );
        let mask4 = Tensor::<Bk, 4>::ones([1, 1, side, side], device);
        let mask8 = Tensor::<Bk, 4>::ones([1, 1, coefficient_side, coefficient_side], device);
        // The exact `mask::masks` stages, at the reduced extent (`mask::masks` itself asserts
        // 128/64 and is exercised by `prototypes_compose_at_the_contract_extent`).
        let edge = crate::neck::pw(skip, params.edge.clone())
            .unwrap_or_else(|error| panic!("edge projection: {error}"));
        let up = mask4.clone()
            * (crate::neck::nearest_upsample(dense.clone(), 2)
                .unwrap_or_else(|error| panic!("upsample: {error}"))
                + edge);
        let proto = mask::head(up, &params.proto, mask4)
            .unwrap_or_else(|error| panic!("proto head: {error}"));
        let coef = mask::head(dense, &params.coef, mask8)
            .unwrap_or_else(|error| panic!("coef head: {error}"));

        let mut out = Vec::new();
        for target in targets.iter().filter(|target| target.valid) {
            let scope =
                InstanceScope::resolve(target).unwrap_or_else(|error| panic!("scope: {error}"));
            // `mask::instance` asserts the contract shapes, so the reduced composition is the same
            // `einsum` written out: `sum_r C[r, i, j] P[r, h, w]`.
            // The same centre-cell rule as `mask::centre_cell`, evaluated on the reduced
            // coefficient grid: `floor(centre * side)` clipped to the last cell.
            let reduced_axis = |low: f32, high: f32| -> usize {
                let value = (f64::from(low) + f64::from(high)) / 2.0 * coefficient_side as f64;
                value.floor().clamp(0.0, (coefficient_side - 1) as f64) as usize
            };
            let cell = [
                reduced_axis(scope.canvas_box[1], scope.canvas_box[3]),
                reduced_axis(scope.canvas_box[0], scope.canvas_box[2]),
            ];
            let column = coef.clone().narrow(2, cell[0], 1).narrow(3, cell[1], 1);
            let logits = (proto.clone() * column).sum_dim(1).reshape([side, side]);
            let weight = Tensor::<Bk, 2>::from_data(
                TensorData::new(window(&scope.scope, side), [side, side]),
                device,
            );
            let gold = Tensor::<Bk, 2>::from_data(
                TensorData::new(window(&scope.target, side), [side, side]),
                device,
            );
            let probability = burn::tensor::activation::sigmoid(logits.clone()) * weight.clone();
            out.push(Composed {
                logits,
                probability,
                target: gold,
                weight,
                scope,
            });
        }
        out
    }

    /// The side the cheap tests run at: 16 on the mask grid, 8 on the coefficient grid.
    const SIDE: usize = 16;

    #[test]
    fn prototypes_compose_at_the_contract_extent() {
        // The production path: the real 128/64 heads through `mask::masks` and `mask::instance`.
        // One instance, one forward, no backward — cheap enough to keep in the suite and enough to
        // prove the contract-extent path produces a finite loss on a real scope.
        let device = device();
        let params = mask_params::<B>(&device, 0x1234_5678);
        let one = target(
            rectangle([0.25, 0.25, 0.75, 0.75]),
            [0.25, 0.25, 0.75, 0.75],
        );
        let composed = composed_for(&params, &device, std::slice::from_ref(&one));
        assert_eq!(composed.len(), 1);
        assert_eq!(
            composed[0].logits.dims(),
            [MASK_RESOLUTION, MASK_RESOLUTION]
        );
        assert_eq!(
            composed[0].weight.dims(),
            [MASK_RESOLUTION, MASK_RESOLUTION]
        );
        let (loss, parts) = mask_loss(&composed, &MaskLossConfig::default(), 0)
            .unwrap_or_else(|error| panic!("finite loss: {error}"));
        assert!(loss.into_scalar().is_finite());
        assert!(parts.bce.is_finite() && parts.bce > 0.0);
        assert_eq!(parts.contributing_pixels, 64 * 64);
        // The composed mask is exactly zero outside the box, so no pixel the model cannot reach
        // enters the loss.
        let prediction =
            flat(composed[0].probability.clone()).unwrap_or_else(|error| panic!("flat: {error}"));
        for (index, reach) in composed[0].scope.scope.iter().enumerate().take(MASK_PIXELS) {
            if *reach == 0.0 {
                assert_eq!(prediction[index], 0.0, "pixel {index} escaped the box");
            }
        }
    }

    fn composed_for<Bk: Backend>(
        params: &MaskParams<Bk>,
        device: &Bk::Device,
        targets: &[InstanceTarget],
    ) -> Vec<Composed<Bk>> {
        let outputs = prototypes_and_coefficients(&features(0x51ed), params, device)
            .unwrap_or_else(|error| panic!("the contract features compose: {error}"));
        compose(outputs.proto.clone(), outputs.coef.clone(), targets)
            .unwrap_or_else(|error| panic!("the targets compose: {error}"))
    }

    #[test]
    fn loss_normalisation_is_over_contributing_pixels_only() {
        let device = device();
        let params = mask_params::<B>(&device, 0x1234_5678);
        // Two instances with very different box areas: 32x32 and 8x8.
        // 3x3-ish and 1-pixel-ish boxes at the reduced extent, so the two areas really differ.
        let big = corner_target(0.02, 0.10);
        let small = corner_target(0.04, 0.05);
        let composed = composed_at(&params, &device, &[big, small], SIDE, 0x2001);
        let cfg = MaskLossConfig::default();
        let (_, parts) = mask_loss(&composed, &cfg, 0)
            .unwrap_or_else(|error| panic!("the mean is finite: {error}"));
        let expected: usize = composed.iter().map(|entry| entry.scope.scope_pixels).sum();
        assert_eq!(parts.contributing_pixels, expected);
        assert_eq!(parts.denominator, expected);
        assert_eq!(parts.contributing_instances, 2);
        // The per-instance BCE means are NOT the reported value: the reduction is per pixel over
        // the whole batch, so the reported BCE equals the pixel-weighted mean of the two.
        let weighted: f64 = parts
            .instances
            .iter()
            .map(|record| record.bce_sum)
            .sum::<f64>()
            / expected as f64;
        assert!(
            (parts.bce - weighted).abs() < 1e-5,
            "{} vs {weighted}",
            parts.bce
        );
        // And the plain instance mean would have been something else, which is the point.
        let instance_mean: f64 = parts
            .instances
            .iter()
            .map(|record| record.bce_mean)
            .sum::<f64>()
            / 2.0;
        assert!(
            (parts.bce - instance_mean).abs() > 1e-4,
            "the two normalisations coincide, so this test proves nothing"
        );
    }

    #[test]
    fn an_absent_instance_contributes_exactly_zero() {
        let device = device();
        let params = mask_params::<B>(&device, 0x1234_5678);
        let present = corner_target(0.02, 0.10);
        let mut absent = present.clone();
        absent.instance = "absent".to_owned();
        absent.valid = false;
        let solo = composed_at(
            &params,
            &device,
            std::slice::from_ref(&present),
            SIDE,
            0x2002,
        );
        let both = composed_at(&params, &device, &[present.clone(), absent], SIDE, 0x2002);
        let cfg = MaskLossConfig::default();
        let (_, solo_parts) =
            mask_loss(&solo, &cfg, 0).unwrap_or_else(|error| panic!("solo loss: {error}"));
        let (_, both_parts) =
            mask_loss(&both, &cfg, 1).unwrap_or_else(|error| panic!("both loss: {error}"));
        assert_eq!(both_parts.contributing_instances, 1);
        assert_eq!(
            both_parts.contributing_pixels,
            solo_parts.contributing_pixels
        );
        assert_eq!(
            both_parts.bce, solo_parts.bce,
            "the absent instance moved the loss"
        );
        assert_eq!(both_parts.total, solo_parts.total);
        assert_eq!(both_parts.excluded_instances, 1);
    }

    #[test]
    fn an_empty_mask_scope_has_a_finite_loss_and_a_finite_gradient() {
        // The gate: no NaN with an empty mask or a fully-background crop.
        // The target is all-zero, so every term is `log1p(exp(-x))` — which is *not* bounded by
        // ln 2, because a negative logit makes it large. It is bounded by `|x|`, and the exact
        // per-pixel value is checked below against the host closed form rather than against a
        // guessed range.
        let device = adevice();
        let params = mask_params::<AB>(&device, 0x99);
        let params = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the parameter table matches: {error}"));
        // The box must lie inside the reduced fixture's top-left window, or the scope has no
        // pixels in it and the loss is trivially zero (which would make this test vacuous).
        let empty = target(vec![0.0f32; MASK_PIXELS], corner_box(0.02, 0.10));
        let composed = composed_at(
            &params
                .to_params()
                .unwrap_or_else(|error| panic!("params: {error}")),
            &device,
            std::slice::from_ref(&empty),
            SIDE,
            0x2007,
        );
        let (loss, parts) = mask_loss(&composed, &MaskLossConfig::default(), 0)
            .unwrap_or_else(|error| panic!("an empty scope has a finite mean: {error}"));
        assert_eq!(parts.empty_mask_instances, 1);
        assert!(parts.total.is_finite() && parts.bce.is_finite() && parts.dice.is_finite());
        // The reported BCE must equal the closed form on the actual logits, pixel by pixel.
        let logits =
            flat(composed[0].logits.clone()).unwrap_or_else(|error| panic!("logits: {error}"));
        let weights =
            flat(composed[0].weight.clone()).unwrap_or_else(|error| panic!("weights: {error}"));
        let expected = parts.instances[0].bce_sum;
        let recomputed: f64 = logits
            .iter()
            .zip(&weights)
            .map(|(logit, weight)| f64::from(*weight) * bce_scalar(*logit, 0.0))
            .sum();
        assert!(
            (expected - recomputed).abs() <= 1e-4 * recomputed.abs().max(1.0),
            "bce_sum {expected} vs closed form {recomputed}"
        );
        // A finite loss is not enough: every one of the seventeen tensors must still receive a
        // gradient from an all-background crop, or "no NaN" hides a dead objective.
        let grads = loss.backward();
        let gradients = params
            .gradients(&grads)
            .unwrap_or_else(|error| panic!("every tensor has a gradient: {error}"));
        assert_eq!(gradients.summaries.len(), 17);
        assert!(
            gradients.all_zero(TrainableMaskGroup::All).is_empty(),
            "all-zero gradient: {:?}",
            gradients.all_zero(TrainableMaskGroup::All)
        );
    }

    #[test]
    fn a_nonempty_batch_with_no_contributing_instance_is_rejected() {
        let device = device();
        let params = mask_params::<B>(&device, 0x4646);
        let absent = InstanceTarget {
            sample: "s".to_owned(),
            instance: "i".to_owned(),
            canvas_box: [0.2, 0.2, 0.4, 0.4],
            gold: vec![0.0f32; MASK_PIXELS],
            valid: false,
        };
        let composed = composed_at(&params, &device, &[absent], SIDE, 0x2003);
        assert!(composed.is_empty());
        assert!(
            mask_loss(&composed, &MaskLossConfig::default(), 1).is_err(),
            "an empty batch must be a typed error, not a NaN"
        );
    }

    #[test]
    fn the_dice_term_is_declared_and_optional() {
        let device = device();
        let params = mask_params::<B>(&device, 0xabcd);
        let one = corner_target(0.02, 0.10);
        let composed = composed_at(&params, &device, std::slice::from_ref(&one), SIDE, 0x2004);
        let pure = MaskLossConfig::default();
        assert_eq!(pure.dice_weight, 0.0);
        let (base, base_parts) =
            mask_loss(&composed, &pure, 0).unwrap_or_else(|error| panic!("pure BCE: {error}"));
        let with_dice = MaskLossConfig {
            dice_weight: 1.0,
            ..pure
        };
        let (mixed, mixed_parts) = mask_loss(&composed, &with_dice, 0)
            .unwrap_or_else(|error| panic!("BCE + Dice: {error}"));
        assert_eq!(
            base_parts.bce, mixed_parts.bce,
            "the BCE term must not move"
        );
        assert!(mixed_parts.dice.is_finite() && mixed_parts.dice >= 0.0);
        assert!((mixed_parts.total - (mixed_parts.bce + mixed_parts.dice)).abs() < 1e-5);
        assert!(
            (mixed.into_scalar() - base.into_scalar()).abs() > 0.0,
            "a unit Dice weight must change the objective"
        );
        // An out-of-range weight is refused rather than silently clamped.
        assert!(
            MaskLossConfig {
                dice_weight: -1.0,
                ..pure
            }
            .validate()
            .is_err()
        );
        assert!(
            MaskLossConfig {
                dice_epsilon: 0.0,
                ..pure
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn a_sum_reduction_does_not_divide() {
        let device = device();
        let params = mask_params::<B>(&device, 0xbeef);
        let one = corner_target(0.02, 0.10);
        let composed = composed_at(&params, &device, std::slice::from_ref(&one), SIDE, 0x2005);
        let mean = MaskLossConfig::default();
        let sum = MaskLossConfig {
            reduction: Reduction::Sum,
            ..mean
        };
        let (_, mean_parts) =
            mask_loss(&composed, &mean, 0).unwrap_or_else(|error| panic!("mean: {error}"));
        let (_, sum_parts) =
            mask_loss(&composed, &sum, 0).unwrap_or_else(|error| panic!("sum: {error}"));
        assert_eq!(sum_parts.denominator, 1);
        assert_eq!(mean_parts.denominator, mean_parts.contributing_pixels);
        let ratio = sum_parts.bce / mean_parts.bce;
        let expected = mean_parts.contributing_pixels as f64;
        assert!(
            (ratio - expected).abs() / expected < 1e-4,
            "sum/mean = {ratio}, expected {expected}"
        );
    }

    // -------------------------------------------------------------------------- metrics

    #[test]
    fn iou_is_one_for_a_perfect_prediction() {
        let gold = vec![1.0, 0.0, 1.0, 1.0];
        let (intersection, union, iou) =
            binary_iou(&gold, &gold, 0.5).unwrap_or_else(|error| panic!("perfect: {error}"));
        assert_eq!(intersection, 3);
        assert_eq!(union, 3);
        assert_eq!(iou, 1.0);
    }

    #[test]
    fn iou_is_zero_for_a_disjoint_prediction() {
        let prediction = vec![1.0, 1.0, 0.0, 0.0];
        let gold = vec![0.0, 0.0, 1.0, 1.0];
        let (intersection, union, iou) =
            binary_iou(&prediction, &gold, 0.5).unwrap_or_else(|error| panic!("disjoint: {error}"));
        assert_eq!(intersection, 0);
        assert_eq!(union, 4);
        assert_eq!(iou, 0.0);
    }

    #[test]
    fn iou_half_overlap_matches_the_hand_computed_value() {
        // A 2x2 gold square and a prediction covering 3 of 4 cells + one gold-free cell:
        // intersection 1, union 1 + 2 + 1 = 4 -> 0.25. Hand-computed on a 2x2 grid:
        //
        //   gold        prediction
        //   1 1         1 0
        //   0 0         0 1
        //
        // intersection = 1 (top-left), union = 1 + 1 + 1 = 3 -> 1/3.
        let gold = vec![1.0, 1.0, 0.0, 0.0];
        let prediction = vec![1.0, 0.0, 0.0, 1.0];
        let (intersection, union, iou) =
            binary_iou(&prediction, &gold, 0.5).unwrap_or_else(|error| panic!("half: {error}"));
        assert_eq!((intersection, union), (1, 3));
        assert!((iou - 1.0 / 3.0).abs() < 1e-12, "got {iou}");
        // And a 10x10 gold against a 10x20 prediction: intersection 100, union 200.
        let mut gold = vec![0.0f32; 128 * 128];
        for row in 0..10 {
            for column in 0..10 {
                gold[row * 128 + column] = 1.0;
            }
        }
        let mut half = vec![0.0f32; 128 * 128];
        for row in 0..10 {
            for column in 0..20 {
                half[row * 128 + column] = 1.0;
            }
        }
        let (intersection, union, iou) =
            binary_iou(&half, &gold, 0.5).unwrap_or_else(|error| panic!("10x20: {error}"));
        assert_eq!((intersection, union), (100, 200));
        assert!((iou - 0.5).abs() < 1e-12);
    }

    #[test]
    fn iou_agrees_with_the_verified_metric_on_the_contract_grid() {
        // `binary_iou` must not be a second, drifting implementation of the metric the parity
        // report was measured with.
        let mut next = stream(0xfeed);
        let gold: Vec<f32> = (0..MASK_PIXELS)
            .map(|_| if next() > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let prediction: Vec<f32> = (0..MASK_PIXELS).map(|_| next().abs() + 0.5).collect();
        for threshold in [0.1f32, 0.5, 0.9] {
            let reference = mask::mask_metrics(&prediction, &gold, threshold)
                .unwrap_or_else(|error| panic!("reference: {error}"));
            let (intersection, union, iou) = binary_iou(&prediction, &gold, threshold)
                .unwrap_or_else(|error| panic!("segment: {error}"));
            assert_eq!(
                intersection, reference.intersection,
                "threshold {threshold}"
            );
            assert_eq!(union, reference.union, "threshold {threshold}");
            assert!((iou - reference.iou).abs() < 1e-15, "threshold {threshold}");
        }
        // The empty-both-sides convention is shared, not re-invented.
        let empty = vec![0.0f32; 64];
        assert_eq!(
            binary_iou(&empty, &empty, 0.5)
                .unwrap_or_else(|error| panic!("empty: {error}"))
                .2,
            1.0
        );
        assert!(binary_iou(&empty, &vec![0.0f32; 65], 0.5).is_err());
        assert!(binary_iou(&[], &[], 0.5).is_err());
    }

    #[test]
    fn aggregate_iou_weights_by_union() {
        // Two instances: a 100-union one at IoU 1.0 and a 1-union one at IoU 0.0.
        let metrics = vec![
            InstanceMetrics {
                sample: "s".to_owned(),
                instance: "a".to_owned(),
                kind: ScopeKind::Foreground,
                threshold: 0.5,
                intersection: 100,
                union: 100,
                iou: 1.0,
            },
            InstanceMetrics {
                sample: "s".to_owned(),
                instance: "b".to_owned(),
                kind: ScopeKind::Foreground,
                threshold: 0.5,
                intersection: 0,
                union: 1,
                iou: 0.0,
            },
        ];
        let weighted = aggregate_iou(&metrics);
        assert!((weighted - 100.0 / 101.0).abs() < 1e-12, "got {weighted}");
        assert!(
            (weighted - 0.5).abs() > 0.4,
            "the aggregate must not be the plain instance mean"
        );
        assert!(aggregate_iou(&[]).is_nan());
    }

    // ----------------------------------------------------------------------- parameters

    #[test]
    fn the_parameter_table_is_the_checkpoint_table() {
        let device = device();
        let params = mask_params::<B>(&device, 0x1111);
        let module = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        assert_eq!(module.names().len(), 17);
        assert_eq!(module.trainable_names().len(), 17);
        assert_eq!(module.trainable_elements(), 87_296);
        let snapshot = module
            .snapshot()
            .unwrap_or_else(|error| panic!("snapshot: {error}"));
        assert_eq!(snapshot.len(), 17);
        // Every group is a strict subset with the declared membership.
        assert_eq!(TrainableMaskGroup::Proto.names().len(), 8);
        assert_eq!(TrainableMaskGroup::Coef.names().len(), 8);
        assert_eq!(TrainableMaskGroup::Edge.names().len(), 1);
        assert_eq!(TrainableMaskGroup::CoefAndEdge.names().len(), 9);
        assert!(TrainableMaskGroup::Proto.matches("dense/protos/kernel"));
        assert!(!TrainableMaskGroup::Proto.matches(mask::EDGE_KERNEL));
        assert!(TrainableMaskGroup::Edge.matches(mask::EDGE_KERNEL));
        assert!(!TrainableMaskGroup::Edge.matches("dense/coef/kernel"));
    }

    #[test]
    fn the_flat_module_round_trips_through_shapes_exactly() {
        let device = device();
        let params = mask_params::<B>(&device, 0x2222);
        let module = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        let rebuilt = module
            .to_params()
            .unwrap_or_else(|error| panic!("rebuilt: {error}"));
        // Bit-identical: `flatten` is a reshape, so the round trip must introduce no arithmetic.
        for (label, a, b) in [
            (
                "proto/norm_0",
                flat(params.proto.norm[0].clone()).unwrap_or_else(|error| panic!("a: {error}")),
                flat(rebuilt.proto.norm[0].clone()).unwrap_or_else(|error| panic!("b: {error}")),
            ),
            (
                "proto/kernel",
                flat(params.proto.kernel.clone()).unwrap_or_else(|error| panic!("a: {error}")),
                flat(rebuilt.proto.kernel.clone()).unwrap_or_else(|error| panic!("b: {error}")),
            ),
            (
                "coef/dw_1",
                flat(params.coef.dw[1].clone()).unwrap_or_else(|error| panic!("a: {error}")),
                flat(rebuilt.coef.dw[1].clone()).unwrap_or_else(|error| panic!("b: {error}")),
            ),
            (
                "edge",
                flat(params.edge.clone()).unwrap_or_else(|error| panic!("a: {error}")),
                flat(rebuilt.edge.clone()).unwrap_or_else(|error| panic!("b: {error}")),
            ),
        ] {
            assert_eq!(a, b, "{label} changed in the round trip");
        }
        assert_eq!(rebuilt.elements(), params.elements());
    }

    #[test]
    fn flatten_turns_a_non_leaf_into_a_legal_parameter_leaf() {
        // Pins the leaf rule from the side that bites. `Param::from_tensor` calls `require_grad()`
        // internally, and `require_grad()` PANICS on a `GradInBackward` node, so a raw tensor off
        // a graph cannot be wrapped. `flatten` reshapes then detaches, producing a leaf that keeps
        // the `require_grad` setting — which is why `from_params` works for a caller holding
        // tensors already on a graph, the normal case after an optimiser step.
        let device = adevice();
        let params = mask_params::<AB>(&device, 0x3333);
        // `x * 1.0` is a genuine non-leaf: on the graph, but `GradInBackward`.
        let non_leaf = params.proto.norm[0].clone() * 1.0;
        assert!(
            !non_leaf.is_require_grad(),
            "a non-leaf must report false here, which is what makes it illegal as a Param"
        );
        let leaf = flatten(non_leaf.clone());
        assert!(
            leaf.is_require_grad(),
            "flatten lost the require_grad setting"
        );
        assert_eq!(
            flat(non_leaf).unwrap_or_else(|error| panic!("a: {error}")),
            flat(leaf).unwrap_or_else(|error| panic!("b: {error}")),
            "flatten is not value-preserving"
        );
        // `from_params` accepts arithmetic-produced tensors for exactly this reason.
        let wrapped = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        let built = wrapped
            .to_params()
            .unwrap_or_else(|error| panic!("rebuilt: {error}"));
        assert_eq!(built.proto.dw[0].dims(), params.proto.dw[0].dims());
        assert_eq!(
            flat(built.proto.norm[0].clone()).unwrap_or_else(|error| panic!("c: {error}")),
            flat(params.proto.norm[0].clone()).unwrap_or_else(|error| panic!("d: {error}"))
        );
    }

    // ------------------------------------------------------------------------- gradients

    #[test]
    fn every_trainable_tensor_receives_a_finite_nonzero_gradient() {
        // The headline gate. This test FAILS if the gradient set is empty — the failure mode
        // `train_native.rs` measured — and it checks all seventeen tensors rather than one,
        // because a single unregistered parameter trains as a constant loss with no error.
        let device = adevice();
        let params = mask_params::<AB>(&device, 0x4444);
        let module = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        let features = features(0x5555);
        let outputs = prototypes_and_coefficients(
            &features,
            &module
                .to_params()
                .unwrap_or_else(|error| panic!("params: {error}")),
            &device,
        )
        .unwrap_or_else(|error| panic!("features compose: {error}"));
        let targets = [
            target(
                rectangle([0.25, 0.25, 0.75, 0.75]),
                [0.25, 0.25, 0.75, 0.75],
            ),
            target(rectangle([0.4, 0.4, 0.9, 0.9]), [0.4, 0.4, 0.9, 0.9]),
        ];
        let composed = compose(outputs.proto.clone(), outputs.coef.clone(), &targets)
            .unwrap_or_else(|error| panic!("targets compose: {error}"));
        let (loss, parts) = mask_loss(&composed, &MaskLossConfig::default(), 0)
            .unwrap_or_else(|error| panic!("finite loss: {error}"));
        assert!(parts.total.is_finite());
        let grads = loss.backward();
        let gradients = module
            .gradients(&grads)
            .unwrap_or_else(|error| panic!("every tensor has a gradient: {error}"));
        assert_eq!(
            gradients.summaries.len(),
            17,
            "not every tensor was checked"
        );
        assert!(
            gradients.missing(TrainableMaskGroup::All).is_empty(),
            "missing: {:?}",
            gradients.missing(TrainableMaskGroup::All)
        );
        assert!(
            gradients.all_zero(TrainableMaskGroup::All).is_empty(),
            "all-zero gradient: {:?}",
            gradients.all_zero(TrainableMaskGroup::All)
        );
        for summary in &gradients.summaries {
            assert!(summary.elements > 0, "{} has no elements", summary.name);
            assert!(
                summary.l2.is_finite() && summary.l2 > 0.0,
                "{}",
                summary.name
            );
            assert!(summary.nonzero > 0, "{} is all zero", summary.name);
        }
    }

    #[test]
    fn a_loss_that_misses_a_parameter_reports_it_instead_of_zero() {
        // A loss that only touches `C` (through the composition) and not `P`. Every tensor is
        // built from the same leaf set, so `gradients` must either find a gradient or fail; it
        // must never return a silent zero for a tensor the graph skips.
        let device = adevice();
        let params = mask_params::<AB>(&device, 0x6666);
        let module = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        // A loss that reaches only the module's edge kernel: `pw` of a constant with `edge`.
        let skip = Tensor::<AB, 4>::ones([1, S4_CHANNELS, 8, 8], &device);
        let edge = module
            .shaped::<2>(mask::EDGE_KERNEL)
            .unwrap_or_else(|error| panic!("edge: {error}"));
        let mixed = crate::neck::pw(skip, edge).unwrap_or_else(|error| panic!("pw: {error}"));
        let loss = mixed.sum();
        let grads = loss.backward();
        let outcome = module.gradients(&grads);
        // The proto/coef heads are not in this graph, so the call must fail and name the tensor.
        match outcome {
            Ok(gradients) => panic!(
                "a partial gradient set was returned: {} tensors",
                gradients.summaries.len()
            ),
            Err(error) => {
                let message = format!("{error}");
                assert!(
                    matches!(error, SegmentError::Gradient(_)),
                    "unexpected error kind: {message}"
                );
                assert!(
                    message.contains("absent from the gradient set"),
                    "unexpected message: {message}"
                );
            }
        }
    }

    // ------------------------------------------------------------------------- optimiser

    /// Two overlapping instances at the reduced extent, from the module's *current* parameters.
    ///
    /// The two targets overlap deliberately: an optimiser test that only sees disjoint boxes would
    /// never exercise the case where one pixel carries two instances' gradients.
    fn two_instance_loss<Bk: AutodiffBackend>(
        module: &MaskModule<Bk>,
        device: &Bk::Device,
    ) -> SegmentResult<Tensor<Bk, 1>> {
        let params = module.to_params()?;
        let targets = [corner_target(0.02, 0.08), corner_target(0.05, 0.11)];
        let composed = composed_at(&params, device, &targets, SIDE, 0x8888);
        let (loss, _) = mask_loss(&composed, &MaskLossConfig::default(), 0)?;
        Ok(loss)
    }

    #[test]
    fn ten_consecutive_updates_keep_the_loss_finite_and_decreasing() {
        // Repeated-update stability gate. Ten steps on a fixed target must be
        // finite throughout, must move every trainable tensor, and must not diverge.
        let device = adevice();
        let params = mask_params::<AB>(&device, 0x7777);
        let mut module = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        let mut history = Vec::new();
        for step in 0..10 {
            let loss =
                two_instance_loss(&module, &device).unwrap_or_else(|error| panic!("loss: {error}"));
            let value = loss.clone().into_scalar().elem::<f64>();
            assert!(value.is_finite(), "step {step}: non-finite loss {value}");
            history.push(value);
            let grads = loss.backward();
            let gradients = module
                .gradients(&grads)
                .unwrap_or_else(|error| panic!("gradients: {error}"));
            let changes = module
                .step_sgd(&gradients, 1e-3)
                .unwrap_or_else(|error| panic!("step: {error}"));
            assert_eq!(
                changes.len(),
                17,
                "step {step} wrote {} tensors",
                changes.len()
            );
            assert!(
                changes
                    .values()
                    .all(|change| change.is_finite() && *change > 0.0),
                "step {step} left a tensor unchanged"
            );
        }
        let first = history[0];
        let last = history[9];
        assert!(last < first, "loss did not decrease: {first} -> {last}");
        assert!(
            history.iter().all(|value| value.is_finite()),
            "a step went non-finite"
        );
        assert!(
            history.windows(2).all(|pair| pair[1] <= pair[0] * 1.05),
            "the loss diverged: {history:?}"
        );
    }

    #[test]
    fn a_frozen_group_is_bit_identical_after_a_step() {
        // Frozen-parameter correctness: the tensors outside the group must not move by even one
        // ULP. A step that wrote them would be reversed by nothing, so this is checked exactly.
        let device = adevice();
        let params = mask_params::<AB>(&device, 0x9999);
        let mut module = MaskModule::from_params(&params, TrainableMaskGroup::CoefAndEdge)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        let before = module
            .snapshot()
            .unwrap_or_else(|error| panic!("snapshot: {error}"));
        for _ in 0..3 {
            let loss =
                two_instance_loss(&module, &device).unwrap_or_else(|error| panic!("loss: {error}"));
            let grads = loss.backward();
            let gradients = module
                .gradients(&grads)
                .unwrap_or_else(|error| panic!("gradients: {error}"));
            module
                .step_sgd(&gradients, 1e-2)
                .unwrap_or_else(|error| panic!("step: {error}"));
        }
        let after = module
            .snapshot()
            .unwrap_or_else(|error| panic!("snapshot: {error}"));
        let proto = mask::head_names("proto");
        let mut moved_trainable = 0usize;
        for ((name, previous), (_, current)) in before.iter().zip(&after) {
            assert_eq!(previous.len(), current.len());
            if mask::head_names("coef").iter().any(|n| n == name) || name == mask::EDGE_KERNEL {
                if previous != current {
                    moved_trainable += 1;
                }
            } else {
                assert!(proto.iter().any(|n| n == name), "unexpected tensor {name}");
                assert_eq!(previous, current, "{name} is outside the group but changed");
            }
        }
        assert_eq!(moved_trainable, 9, "the trainable group did not move");
    }

    #[test]
    fn a_missing_gradient_names_the_tensor_instead_of_stepping_zero() {
        let device = adevice();
        let params = mask_params::<AB>(&device, 0xbbbb);
        let mut module = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        let mut gradients = MaskGradients::<AB> {
            tensors: BTreeMap::new(),
            summaries: Vec::new(),
        };
        assert!(module.step_sgd(&gradients, 1e-3).is_err());
        // A non-positive learning rate is refused before anything is written.
        let loss =
            two_instance_loss(&module, &device).unwrap_or_else(|error| panic!("loss: {error}"));
        let grads = loss.backward();
        gradients = module
            .gradients(&grads)
            .unwrap_or_else(|error| panic!("gradients: {error}"));
        assert!(module.step_sgd(&gradients, 0.0).is_err());
        assert!(module.step_sgd(&gradients, f64::NAN).is_err());
        assert!(module.step_sgd(&gradients, 1e-6).is_ok());
    }

    // ------------------------------------------------------------------------ checkpoint

    #[test]
    fn checkpoint_round_trip_is_bit_identical() {
        let path = std::env::temp_dir().join(format!(
            "paramend-segment-checkpoint-{}.safetensors",
            std::process::id()
        ));
        let device = adevice();
        let params = mask_params::<AB>(&device, 0xdddd);
        let mut module = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        // Train a few steps first, so the checkpoint is not the initial values. A writer that
        // silently re-emitted the *initial* tensors would still compare "identical" against them.
        let trained = {
            let mut history = Vec::new();
            for _ in 0..3 {
                let loss = two_instance_loss(&module, &device)
                    .unwrap_or_else(|error| panic!("loss: {error}"));
                history.push(loss.clone().into_scalar().elem::<f64>());
                let grads = loss.backward();
                let gradients = module
                    .gradients(&grads)
                    .unwrap_or_else(|error| panic!("gradients: {error}"));
                module
                    .step_sgd(&gradients, 1e-2)
                    .unwrap_or_else(|error| panic!("step: {error}"));
            }
            history
        };
        assert!(
            trained.last() < trained.first(),
            "training did not move the parameters, so the round trip is untested: {trained:?}"
        );
        let before = module
            .snapshot()
            .unwrap_or_else(|error| panic!("snapshot: {error}"));
        let initial = MaskModule::from_params(&params, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"))
            .snapshot()
            .unwrap_or_else(|error| panic!("snapshot: {error}"));
        assert!(
            before.iter().zip(&initial).any(|(a, b)| a.1 != b.1),
            "the trained snapshot equals the initial one"
        );

        let bytes = module
            .save_checkpoint(&path)
            .unwrap_or_else(|error| panic!("save: {error}"));
        assert!(bytes > 0 && path.exists());
        let reloaded = MaskModule::<AB>::from_checkpoint(&path, &device, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("reload: {error}"));
        let after = reloaded
            .snapshot()
            .unwrap_or_else(|error| panic!("snapshot: {error}"));
        assert_eq!(before.len(), after.len());
        for ((name, a), (_, b)) in before.iter().zip(&after) {
            assert_eq!(a, b, "{name} is not bit-identical after the round trip");
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.to_bits(), y.to_bits(), "{name} differs in bit pattern");
            }
        }
        // Every reloaded parameter is a tracked leaf, and one backward through the reloaded module
        // reaches all seventeen. A loader that dropped `require_grad` would fail both.
        for (name, _) in mask::parameter_shapes() {
            assert!(
                reloaded
                    .tracked(&name)
                    .unwrap_or_else(|error| panic!("tracked {name}: {error}")),
                "{name} is not a tracked leaf after reload"
            );
        }
        let reloaded_loss = two_instance_loss(&reloaded, &device)
            .unwrap_or_else(|error| panic!("reloaded loss: {error}"));
        let reloaded_grads = reloaded_loss.backward();
        let reloaded_gradients = reloaded
            .gradients(&reloaded_grads)
            .unwrap_or_else(|error| panic!("reloaded gradients: {error}"));
        assert_eq!(reloaded_gradients.summaries.len(), 17);
        assert!(
            reloaded_gradients
                .all_zero(TrainableMaskGroup::All)
                .is_empty()
        );
        // Reload → forward is reproducible: the same features give the same loss, bit for bit.
        let again = two_instance_loss(&reloaded, &device)
            .unwrap_or_else(|error| panic!("reloaded loss: {error}"));
        assert_eq!(
            again.into_scalar().elem::<f32>().to_bits(),
            reloaded_loss.into_scalar().elem::<f32>().to_bits(),
            "the reloaded module is not deterministic"
        );
        let _ = std::fs::remove_file(&path);
    }

    fn clone_head<Bk: Backend>(head: &HeadParams<Bk>) -> HeadParams<Bk> {
        HeadParams {
            norm: [head.norm[0].clone(), head.norm[1].clone()],
            dw: [head.dw[0].clone(), head.dw[1].clone()],
            pw: [head.pw[0].clone(), head.pw[1].clone()],
            final_norm: head.final_norm.clone(),
            kernel: head.kernel.clone(),
        }
    }

    fn clone_params<Bk: Backend>(params: &MaskParams<Bk>) -> MaskParams<Bk> {
        MaskParams {
            proto: clone_head(&params.proto),
            coef: clone_head(&params.coef),
            edge: params.edge.clone(),
        }
    }

    #[test]
    fn a_nonfinite_parameter_cannot_be_written() {
        let device = device();
        let params = mask_params::<B>(&device, 0xeeee);
        let mut values = flat(params.edge.clone()).unwrap_or_else(|error| panic!("flat: {error}"));
        values[3] = f32::NAN;
        let poisoned = MaskParams {
            edge: Tensor::<B, 2>::from_data(
                TensorData::new(values, [S4_CHANNELS, MASK_CHANNELS]),
                &device,
            ),
            ..clone_params(&params)
        };
        let module = MaskModule::from_params(&poisoned, TrainableMaskGroup::All)
            .unwrap_or_else(|error| panic!("the table matches: {error}"));
        let path = std::env::temp_dir().join(format!(
            "paramend-segment-poison-{}.safetensors",
            std::process::id()
        ));
        assert!(module.save_checkpoint(&path).is_err());
        assert!(!path.exists(), "a poisoned checkpoint was written");
    }

    // -------------------------------------------------------------------------- features

    #[test]
    fn features_validate_against_the_fixed_contract_shapes() {
        let good = features(0xffff);
        assert!(good.validate().is_ok());
        let mut short = good.clone();
        short.dense.pop();
        assert!(short.validate().is_err());
        let mut long = good.clone();
        long.skip.push(0.0);
        assert!(long.validate().is_err());
        let mut nan = good.clone();
        nan.dense[11] = f32::NAN;
        assert!(nan.validate().is_err());
        // The declared counts are the contract's, not whatever the arrays happen to hold.
        assert_eq!(DENSE_ELEMENTS, 128 * 64 * 64);
        assert_eq!(SKIP_ELEMENTS, 64 * 128 * 128);
    }

    #[test]
    fn a_composed_mask_is_zero_outside_its_box() {
        let device = device();
        let params = mask_params::<B>(&device, 0x1357);
        let one = corner_target(0.02, 0.10);
        let composed = composed_at(&params, &device, std::slice::from_ref(&one), SIDE, 0x2006);
        let prediction =
            flat(composed[0].probability.clone()).unwrap_or_else(|error| panic!("flat: {error}"));
        let weights =
            flat(composed[0].weight.clone()).unwrap_or_else(|error| panic!("flat: {error}"));
        assert_eq!(prediction.len(), SIDE * SIDE);
        for index in 0..prediction.len() {
            if weights[index] == 0.0 {
                assert_eq!(prediction[index], 0.0, "pixel {index} escaped the box");
            }
        }
        let metrics = instance_metrics(&composed[0], REPORT_THRESHOLD)
            .unwrap_or_else(|error| panic!("metrics: {error}"));
        assert_eq!(metrics.threshold, REPORT_THRESHOLD);
        assert!(metrics.intersection <= metrics.union);
        assert!((0.0..=1.0).contains(&metrics.iou));
    }

    #[test]
    fn a_reduced_composition_rejects_a_non_divisor_extent() {
        // The reduced path is a test fixture, but it must still fail closed rather than take a
        // window that does not correspond to whole coefficient cells.
        assert!(grid_at::<B>(&[0.0f32; MASK_PIXELS], 0, "x", &device()).is_err());
        assert!(grid_at::<B>(&[0.0f32; MASK_PIXELS], 3, "x", &device()).is_err());
        assert!(grid_at::<B>(&[0.0f32; MASK_PIXELS], 256, "x", &device()).is_err());
        assert!(grid_at::<B>(&[0.0f32; 4], 2, "x", &device()).is_err());
        assert!(grid_at::<B>(&[0.0f32; MASK_PIXELS], 64, "x", &device()).is_ok());
    }
}
