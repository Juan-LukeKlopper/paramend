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
//! Native Mirage detection supervision: target encoding, loss, decoding and metrics.
//!
//! The raw contract this module trains against is frozen by the frozen detection contract §2 and
//! implemented by `neck::raw_head`: one tensor of shape `[1, H, W, 10]` at the stride-8 grid
//! (`H = W = canvas / 8`), whose ten channels are two independent kinds (`0` object, `1` text) of
//! `(centre logit, width, height, cx, cy)`:
//!
//! | ch | meaning | decode |
//! |---|---|---|
//! | `k` | centre logit for kind `k` | `sigmoid` -> heat |
//! | `2+2k` | width, grid units | `abs` |
//! | `3+2k` | height, grid units | `abs` |
//! | `6+2k` | cx offset from the cell origin | `cx = j + v` |
//! | `7+2k` | cy offset from the cell origin | `cy = i + v` |
//!
//! so `box = [cx-w/2, cy-h/2, cx+w/2, cy+h/2] / W` in canvas fractions, exactly as the pinned
//! reference divides by 64 at the 512 canvas (`reference.py:676`, revision
//! `3d7967510c10fcdbca48a6ab325287ce3307d9fb`). Sigmoid, 3x3 local maxima, confidence thresholds,
//! NMS and the 64/32 candidate caps are **inference-time selection**: they live in [`decode`] and
//! never inside the loss.
//!
//! # This loss is a historical design, not the public objective
//!
//! The pinned public source ships **no assignment function and no detection loss**; `Mirage` is an
//! inference model (`detect` at `reference.py:661` is wrapped in `torch.inference_mode`).
//! Everything below - centre-cell assignment, per-kind collision resolution, sigmoid focal heatmap
//! loss, smooth-L1 on sizes and offsets at positive centres - is the owner's historical design
//! at line 572), reported in the detection path findings. It must never be described as
//! the public model's own training objective.
//!
//! # Frozen API
//!
//! ```text
//! pub struct DetectionConfig { object_weight, text_weight, size_weight, offset_weight,
//!                              focal_alpha, focal_gamma, iou_threshold }   // all f32
//! pub struct BoxTarget { canvas_box: [f32; 4], kind: BoxKind }            // canvas fractions
//! pub fn boxes_to_grid(&[[f32; 4]], &PreprocessGeometry, usize) -> Result<Vec<GridBox>>;
//! pub struct DetectionTargets<C: Backend> {
//!     assignments: Vec<PositiveAssignment>,
//!     object_centres: Vec<usize>, text_centres: Vec<usize>,
//!     width_height: Tensor<C, 4>, offsets: Tensor<C, 4>, positive_mask: Tensor<C, 4>,
//!     grid: [usize; 2], valid_extent: [usize; 2], clipped: usize, collisions: usize,
//! }
//! pub fn encode_targets<C: Backend>(&[BoxTarget], &PreprocessGeometry, usize, &C::Device)
//!     -> Result<DetectionTargets<C>>;
//! pub fn detection_loss<C: Backend>(Tensor<C, 4>, &DetectionTargets<C>, &DetectionConfig)
//!     -> Result<(Tensor<C, 1>, DetectionLossParts)>;
//! pub fn decode<C: Backend>(Tensor<C, 4>, &DetectionConfig) -> Result<Vec<DetectedBox>>;
//! pub fn evaluate(&[DetectedBox], &[DetectedBox], f32) -> DetectionMetrics;
//! ```
//!
//! `C: Backend` throughout. `Autodiff<NdArray<f32>>` appears only in the `#[cfg(test)]` gradient
//!
//! # Target units (contract §2, frozen)
//!
//! original image pixels -> letterbox geometry (`preprocess::Geometry`) -> stride-8 grid units.
//! A source pixel `x` becomes `x * geom.width / geom.source_width` letterboxed canvas pixels (the
//! reference resizes to the *rounded* extent and pastes at the top-left, `reference.py:540`), then
//! divides by `stride = CANVAS / grid`. The valid extent is the reference's own mask extent,
//! `ceil(canvas_height / stride)` rows by `ceil(canvas_width / stride)` columns, clamped to
//! `[1, grid]`; it is stored in [`DetectionTargets::valid_extent`].
//!
//! # Assignment (contract §2)
//!
//! One centre cell per box: `row = floor(cy)`, `column = floor(cx)`, clipped to the valid extent
//! and counted in [`DetectionTargets::clipped`]. The raw centre comes from the box centre; the
//! offset target is `(cx - column, cy - row)`, which leaves `[0, 1)` only when the cell was
//! clipped, so a clipped box is visible in the targets instead of being silently moved.
//!
//! Same-kind collisions resolve deterministically: a cell keeps the box whose centre is closest to
//! the cell centre `(column + 0.5, row + 0.5)`, and a later box replaces an earlier one **only if**
//! its distance is strictly smaller, so an exact tie keeps the earlier box. The outcome is
//! therefore `(minimum distance, earliest on ties)`, independent of evaluation order, and every
//! contested cell is counted in [`DetectionTargets::collisions`]. Cross-kind cells never collide:
//! the two channel pairs are independent.
//!
//! Two deliberate departures from the historical code are recorded here and in
//!
//! * collision resolution uses centre distance (contract §2) where the historical code keeps the
//!   larger area;
//! * every loss term is normalised per kind, `max(P_k, 1)` for the heat term and `max(2 P_k, 1)`
//!   for the regression means, where `P_k` is that kind's positive count. The historical code
//!   divides both kinds by the pooled positive count, which scales one kind's heat term by the
//!   other kind's label count; per-kind normalisation keeps `object_weight` / `text_weight`
//!   meaningful and makes an empty image cost exactly the all-negative focal term.
//!
//! # Loss (historical design)
//!
//! For kind `k` with centre logit `x`, heat target `h in {0,1}`, `p = sigmoid(x)`,
//! `P_k = sum h` over that kind's cells, `n_k = max(P_k, 1)`, `beta = SMOOTH_L1_BETA`:
//!
//! ```text
//! focal_k  = [ sum_{h=1} alpha (1-p)^gamma (-log p)
//!            + sum_{h=0} (1-alpha) p^gamma (-log(1-p)) ] / n_k
//! size_k   = mean over 2 P_k of smooth_l1(|w|, w_target; beta), smooth_l1(|h|, h_target; beta)
//! offset_k = mean over 2 P_k of smooth_l1(dx, dx_target; beta), smooth_l1(dy, dy_target; beta)
//! total    = object_weight * focal_0 + text_weight * focal_1
//!          + size_weight   * (object_weight * size_0   + text_weight * size_1)
//!          + offset_weight * (object_weight * offset_0 + text_weight * offset_1)
//! ```
//!
//! with `smooth_l1(d) = 0.5 d^2 / beta` for `|d| < beta` and `|d| - 0.5 beta` otherwise.
//!
//! `-log p` and `-log(1-p)` are evaluated as `-log_sigmoid(x)` and `-log_sigmoid(-x)`, which are
//! finite for every finite logit, so the loss contains no epsilon and no clamp - the historical
//! `probability.clamp(1e-6, 1-1e-6)` becomes unnecessary once the log is taken in logit space.
//! `alpha` and `gamma` are config fields, never hard-coded: the historical code used `gamma = 2`
//! with the positive and negative terms weighted equally (i.e. `alpha = 0.5` up to a factor 2),
//! while [`DetectionConfig::default`] uses the standard `alpha = 0.25`. `beta = 1.0` is
//! `torch.nn.functional.smooth_l1_loss`'s default, which is what the historical code relied on.
//!
//! # Metrics (contract §3)
//!
//! [`evaluate`] reports precision, recall, F1 and standard 11-point interpolated mAP at a declared
//! IoU with greedy matching by descending score, per kind and pooled. A box predicted from a raw
//! logit only exists above a confidence threshold, and that threshold is a **selection**
//! parameter: [`decode`] uses [`DEFAULT_CONFIDENCE`] (the reference's `conf=0.3`) and
//! [`decode_with_confidence`] exists so a training run can pick one on validation. [`evaluate`]
//! never chooses a threshold - it scores what it is given - so detection quality can never be
//! tuned through it on data called "test".
use crate::preprocess::{CANVAS, Geometry as PreprocessGeometry};
use burn::tensor::{ElementConversion, Tensor, TensorData, activation, backend::Backend};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Raw output channels: object/text centre, width, height, cx, cy.
///
/// Must equal `neck::HEAD_CHANNELS`; it is restated because `lib.rs` does not yet declare
/// `pub mod neck;` and this module has to compile on its own.
pub const RAW_CHANNELS: usize = 10;
/// Independent kinds: `0` object, `1` text. The channel pairs never interact.
pub const KINDS: usize = 2;
/// Reference candidate cap for objects (`N_OBJ`, `reference.py:414`).
pub const OBJECT_CANDIDATE_LIMIT: usize = 64;
/// Reference candidate cap for text regions (`N_TXT`, `reference.py:414`).
pub const TEXT_CANDIDATE_LIMIT: usize = 32;
/// Reference default confidence threshold, `detect(conf=0.3, text_conf=0.3)`.
///
/// A *selection* value: the historical default, not a tuned operating point. Choose the operating
/// threshold on validation data with [`decode_with_confidence`].
pub const DEFAULT_CONFIDENCE: f32 = 0.3;
/// `torch.nn.functional.smooth_l1_loss` default transition point, inherited by the historical
/// `detection_loss`.
pub const SMOOTH_L1_BETA: f32 = 1.0;
/// Number of recall points in the standard 11-point interpolated average precision.
pub const ELEVEN_POINT_STEPS: usize = 11;
/// Tolerance, in canvas fractions, for edge tests against the canvas and the image area.
///
/// 1e-4 of a canvas is 0.05 canvas pixels, i.e. 0.006 grid cells at a 64 grid: enough to absorb
/// the `f32` rounding of `source * (rounded_width / source_width)`, far too small to hide a box
/// that genuinely leaves the image. Annotations on the border are legal; annotations off the image
/// are a typed error.
pub const EDGE_TOLERANCE: f32 = 1e-4;
/// Tolerance, in source pixels, for the box-against-source-image edge test.
pub const PIXEL_TOLERANCE: f32 = 1e-3;

/// Semantic errors of detection supervision. Every failure mode is typed; nothing panics and no
/// coordinate is clamped silently.
#[derive(Debug, thiserror::Error)]
pub enum DetectionError {
    #[error("detection config `{field}`: {problem}")]
    /// The detection configuration is internally inconsistent, such as a class count that disagrees with the encoders.
    Config {
        /// Field name.
        field: &'static str,
        /// What is wrong with it.
        problem: String,
    },
    #[error("detection grid {grid}: must be a non-zero divisor of the {CANVAS} canvas")]
    /// A grid coordinate falls outside the stride-8 feature map.
    Grid {
        /// The rejected grid size.
        grid: usize,
    },
    #[error("detection grid {grid}: valid-extent computation overflowed")]
    /// A feature-map extent exceeds what the grid encoding supports.
    GridOverflow {
        /// The grid size that overflowed.
        grid: usize,
    },
    #[error("letterbox geometry: {0}")]
    /// The preprocessing geometry cannot map a coordinate back to the original image.
    Geometry(String),
    #[error("detection box {index}: {problem}")]
    /// A box is outside the image, inverted, or has zero area where area is required.
    Box {
        /// Index of the box in the caller's slice.
        index: usize,
        /// What is wrong with it.
        problem: String,
    },
    #[error("detection tensor {context}: expected {expected:?}, found {found:?}")]
    /// A tensor has a shape the detection contract does not allow.
    Shape {
        /// What was being checked.
        context: &'static str,
        /// Required shape.
        expected: Vec<usize>,
        /// Actual shape.
        found: Vec<usize>,
    },
    #[error("detection tensor read failed: {0}")]
    /// A prediction tensor could not be read back into host values.
    Data(String),
}

/// Result of a detection operation.
pub type DetectionResult<T> = std::result::Result<T, DetectionError>;

fn config_error(field: &'static str, problem: impl Into<String>) -> DetectionError {
    DetectionError::Config {
        field,
        problem: problem.into(),
    }
}

/// Which channel pair a box belongs to. `Object = 0`, `Text = 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BoxKind {
    /// UI control.
    Object,
    /// Text region.
    Text,
}

impl BoxKind {
    /// Both kinds in channel order.
    pub const ALL: [BoxKind; 2] = [BoxKind::Object, BoxKind::Text];

    /// Channel-pair index: `0` object, `1` text.
    pub fn index(self) -> usize {
        match self {
            BoxKind::Object => 0,
            BoxKind::Text => 1,
        }
    }

    /// Centre-logit channel of this kind.
    pub fn centre_channel(self) -> usize {
        self.index()
    }

    /// `[width, height]` channels of this kind: `[2+2k, 3+2k]`.
    pub fn size_channels(self) -> [usize; 2] {
        [2 + 2 * self.index(), 3 + 2 * self.index()]
    }

    /// `[dx, dy]` channels of this kind: `[6+2k, 7+2k]`.
    pub fn offset_channels(self) -> [usize; 2] {
        [6 + 2 * self.index(), 7 + 2 * self.index()]
    }

    /// Name used in report labels.
    pub fn name(self) -> &'static str {
        match self {
            BoxKind::Object => "object",
            BoxKind::Text => "text",
        }
    }
}

/// Loss weights, focal parameters, and the IoU used by inference-time NMS.
///
/// There is deliberately no confidence threshold here. A threshold decides which predictions
/// exist, so it is a *selection* parameter that must be chosen on validation data; a fixed field in
/// a loss config would invite choosing it on test. See [`decode_with_confidence`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectionConfig {
    /// Weight of the object heatmap term and of the object regression means.
    pub object_weight: f32,
    /// Weight of the text heatmap term and of the text regression means.
    pub text_weight: f32,
    /// Weight of the smooth-L1 width/height term.
    pub size_weight: f32,
    /// Weight of the smooth-L1 centre-offset term.
    pub offset_weight: f32,
    /// Sigmoid focal positive weight `alpha`; the negative term uses `1 - alpha`.
    pub focal_alpha: f32,
    /// Sigmoid focal focusing exponent `gamma`.
    pub focal_gamma: f32,
    /// IoU used by [`decode`]'s greedy NMS and as the documented reporting point.
    pub iou_threshold: f32,
}

impl Default for DetectionConfig {
    /// Unit loss weights, the standard sigmoid-focal `alpha = 0.25` / `gamma = 2`, and the
    /// contract's declared reporting IoU of 0.5.
    ///
    /// The historical `detection_loss` hard-codes `gamma = 2` and weights the positive and negative
    /// terms equally (`alpha = 0.5` up to a uniform factor of 2). `alpha = 0.25` is the standard
    /// focal value. Both are config fields, so neither is a hidden constant.
    fn default() -> Self {
        Self {
            object_weight: 1.0,
            text_weight: 1.0,
            size_weight: 1.0,
            offset_weight: 1.0,
            focal_alpha: 0.25,
            focal_gamma: 2.0,
            iou_threshold: 0.5,
        }
    }
}

impl DetectionConfig {
    fn check_weight(field: &'static str, value: f32) -> DetectionResult<()> {
        if !value.is_finite() || value < 0.0 {
            return Err(config_error(
                field,
                format!("{value} must be finite and non-negative"),
            ));
        }
        Ok(())
    }

    /// Fail closed on every field that would otherwise propagate a NaN into a loss or a decode.
    pub fn validate(&self) -> DetectionResult<()> {
        Self::check_weight("object_weight", self.object_weight)?;
        Self::check_weight("text_weight", self.text_weight)?;
        Self::check_weight("size_weight", self.size_weight)?;
        Self::check_weight("offset_weight", self.offset_weight)?;
        if !self.focal_alpha.is_finite() || !(0.0..=1.0).contains(&self.focal_alpha) {
            return Err(config_error(
                "focal_alpha",
                format!("{} must lie in [0, 1]", self.focal_alpha),
            ));
        }
        if !self.focal_gamma.is_finite() || self.focal_gamma < 0.0 {
            return Err(config_error(
                "focal_gamma",
                format!("{} must be finite and non-negative", self.focal_gamma),
            ));
        }
        if !self.iou_threshold.is_finite()
            || !(self.iou_threshold > 0.0 && self.iou_threshold <= 1.0)
        {
            return Err(config_error(
                "iou_threshold",
                format!("{} must lie in (0, 1]", self.iou_threshold),
            ));
        }
        Ok(())
    }
}

/// One annotated box in canvas fractions `[x0, y0, x1, y1]` on the 512 letterbox canvas, with its
/// kind.
///
/// This is the unit [`DetectedBox`] reports, so truth and prediction are directly comparable and
/// [`evaluate`] needs no unit conversion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoxTarget {
    /// Canvas-fraction `[x0, y0, x1, y1]` with `0 <= x0 < x1 <= 1` and `0 <= y0 < y1 <= 1`.
    pub canvas_box: [f32; 4],
    /// Channel pair the box belongs to.
    pub kind: BoxKind,
}

impl BoxTarget {
    /// Convert an original-image pixel box into canvas fractions under the letterbox geometry.
    ///
    /// `x -> x * geom.width / geom.source_width / CANVAS`, i.e. the reference's own resize to the
    /// rounded extent `(geom.width, geom.height)` pasted at the top-left of the canvas. A box that
    /// is not inside the source image is a typed error, as in the historical encoder.
    pub fn from_pixels(
        box_pixels: [f32; 4],
        kind: BoxKind,
        geom: &PreprocessGeometry,
    ) -> DetectionResult<Self> {
        let frame = LetterboxFrame::new(geom)?;
        let canvas_box = frame.pixels_to_canvas(box_pixels, 0)?;
        Ok(Self { canvas_box, kind })
    }

    /// Build an axis-aligned box from a canvas-fraction centre and size.
    ///
    /// Unvalidated until it reaches [`encode_targets`], which is the only place that needs it valid.
    pub fn from_centre(centre: [f32; 2], size: [f32; 2], kind: BoxKind) -> Self {
        Self {
            canvas_box: [
                centre[0] - size[0] / 2.0,
                centre[1] - size[1] / 2.0,
                centre[0] + size[0] / 2.0,
                centre[1] + size[1] / 2.0,
            ],
            kind,
        }
    }
}

/// A validated box in stride-8 grid units, with the centre cell the assignment uses.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridBox {
    /// `(cx, cy)` in grid units, before cell clipping.
    pub centre: [f32; 2],
    /// `(w, h)` in grid units, always strictly positive.
    pub size: [f32; 2],
    /// Centre-cell row, clipped to the valid extent.
    pub row: usize,
    /// Centre-cell column, clipped to the valid extent.
    pub column: usize,
    /// `(cx - column, cy - row)` in grid units; outside `[0, 1)` only when the cell was clipped.
    pub offset: [f32; 2],
    /// True when `floor(cx)` or `floor(cy)` lay outside the valid extent and was clipped.
    pub clipped: bool,
}

/// The letterbox frame and the grid geometry it implies.
#[derive(Debug, Clone, Copy)]
struct LetterboxFrame {
    /// Source image extent in pixels.
    source: [usize; 2],
    /// Letterboxed canvas extent in pixels.
    canvas: [usize; 2],
    /// Grid side; `0` for a frame that only converts pixels to canvas fractions.
    grid: usize,
    /// Canvas pixels per grid cell, `CANVAS / grid`.
    stride: usize,
    /// `[rows, columns]` of the valid extent.
    valid: [usize; 2],
}

impl LetterboxFrame {
    /// Validate the geometry the letterbox produced.
    ///
    /// `preprocess::geometry` already guarantees these invariants; re-checking them here keeps this
    /// module's failure modes typed even when a caller builds `Geometry` by hand.
    fn new(geom: &PreprocessGeometry) -> DetectionResult<Self> {
        if geom.source_width == 0 || geom.source_height == 0 || geom.width == 0 || geom.height == 0
        {
            return Err(DetectionError::Geometry(format!(
                "zero extent: source {}x{}, letterboxed {}x{}",
                geom.source_width, geom.source_height, geom.width, geom.height
            )));
        }
        if geom.width > CANVAS || geom.height > CANVAS {
            return Err(DetectionError::Geometry(format!(
                "letterboxed extent {}x{} exceeds the {CANVAS} canvas",
                geom.width, geom.height
            )));
        }
        if !geom.ratio.is_finite() || geom.ratio <= 0.0 {
            return Err(DetectionError::Geometry(format!(
                "ratio {} must be finite and positive",
                geom.ratio
            )));
        }
        Ok(Self {
            source: [geom.source_width, geom.source_height],
            canvas: [geom.width, geom.height],
            grid: 0,
            stride: 0,
            valid: [0, 0],
        })
    }

    /// Fix the grid and derive the stride and the valid extent.
    fn with_grid(mut self, grid: usize) -> DetectionResult<Self> {
        if grid == 0 || !CANVAS.is_multiple_of(grid) {
            return Err(DetectionError::Grid { grid });
        }
        self.grid = grid;
        self.stride = CANVAS / grid;
        self.valid = self.extent()?;
        Ok(self)
    }

    /// Valid extent in cells: the reference's `ceil(extent / stride)` mask rule (`reference.py:552`),
    /// clamped to `[1, grid]` so a rounding artefact can never address a cell outside the tensor.
    fn extent(&self) -> DetectionResult<[usize; 2]> {
        let cells = |pixels: usize| -> DetectionResult<usize> {
            pixels
                .checked_mul(self.grid)
                .map(|scaled| scaled.div_ceil(CANVAS).clamp(1, self.grid))
                .ok_or(DetectionError::GridOverflow { grid: self.grid })
        };
        Ok([cells(self.canvas[1])?, cells(self.canvas[0])?])
    }

    /// The image area in canvas fractions, from the valid extent.
    fn area(&self) -> [f32; 2] {
        [
            (self.valid[1] * self.stride) as f32 / CANVAS as f32,
            (self.valid[0] * self.stride) as f32 / CANVAS as f32,
        ]
    }

    /// Source pixels -> canvas fractions, validated against the source image.
    fn pixels_to_canvas(&self, pixels: [f32; 4], index: usize) -> DetectionResult<[f32; 4]> {
        if !pixels.iter().all(|value| value.is_finite()) {
            return Err(DetectionError::Box {
                index,
                problem: format!("non-finite pixel coordinates {pixels:?}"),
            });
        }
        if pixels[2] <= pixels[0] || pixels[3] <= pixels[1] {
            return Err(DetectionError::Box {
                index,
                problem: format!("empty box {pixels:?}: x1 > x0 and y1 > y0 are required"),
            });
        }
        if pixels[0] < -PIXEL_TOLERANCE
            || pixels[1] < -PIXEL_TOLERANCE
            || pixels[2] > self.source[0] as f32 + PIXEL_TOLERANCE
            || pixels[3] > self.source[1] as f32 + PIXEL_TOLERANCE
        {
            return Err(DetectionError::Box {
                index,
                problem: format!(
                    "pixel box {pixels:?} leaves the {}x{} source image",
                    self.source[0], self.source[1]
                ),
            });
        }
        let scale = [
            self.canvas[0] as f32 / self.source[0] as f32 / CANVAS as f32,
            self.canvas[1] as f32 / self.source[1] as f32 / CANVAS as f32,
        ];
        Ok([
            pixels[0] * scale[0],
            pixels[1] * scale[1],
            pixels[2] * scale[0],
            pixels[3] * scale[1],
        ])
    }

    /// Canvas fractions -> grid units, with the centre cell clipped to the valid extent.
    fn grid_box(&self, canvas_box: [f32; 4], index: usize) -> DetectionResult<GridBox> {
        if self.grid == 0 {
            return Err(DetectionError::Grid { grid: 0 });
        }
        if !canvas_box.iter().all(|value| value.is_finite()) {
            return Err(DetectionError::Box {
                index,
                problem: format!("non-finite canvas coordinates {canvas_box:?}"),
            });
        }
        if canvas_box[2] <= canvas_box[0] || canvas_box[3] <= canvas_box[1] {
            return Err(DetectionError::Box {
                index,
                problem: format!("empty canvas box {canvas_box:?}"),
            });
        }
        let canvas_edge = 1.0 + EDGE_TOLERANCE;
        if canvas_box[0] < -EDGE_TOLERANCE
            || canvas_box[1] < -EDGE_TOLERANCE
            || canvas_box[2] > canvas_edge
            || canvas_box[3] > canvas_edge
        {
            return Err(DetectionError::Box {
                index,
                problem: format!("canvas box {canvas_box:?} leaves the canvas"),
            });
        }
        let area = self.area();
        // The image area is where the letterbox actually put content. A box may straddle the border
        // (real annotations do, because the resize rounds), but a box with no overlap at all is a
        // labels bug and must be a typed error rather than a silently relocated positive. Only the
        // centre *cell* is clipped, and that clip is recorded in `GridBox::clipped` and in the
        // offset target.
        if canvas_box[0] >= area[0] + EDGE_TOLERANCE || canvas_box[1] >= area[1] + EDGE_TOLERANCE {
            return Err(DetectionError::Box {
                index,
                problem: format!(
                    "canvas box {canvas_box:?} has no overlap with the letterboxed image area {area:?}"
                ),
            });
        }
        let extent = self.grid as f32;
        let scaled = [
            canvas_box[0] * extent,
            canvas_box[1] * extent,
            canvas_box[2] * extent,
            canvas_box[3] * extent,
        ];
        if scaled[2] <= scaled[0] || scaled[3] <= scaled[1] {
            return Err(DetectionError::Box {
                index,
                problem: format!("canvas box {canvas_box:?} collapses to zero grid extent"),
            });
        }
        let centre = [(scaled[0] + scaled[2]) / 2.0, (scaled[1] + scaled[3]) / 2.0];
        let size = [scaled[2] - scaled[0], scaled[3] - scaled[1]];
        let raw = [
            (centre[1].floor().max(0.0) as usize).min(self.grid),
            (centre[0].floor().max(0.0) as usize).min(self.grid),
        ];
        let row = raw[0].min(self.valid[0] - 1);
        let column = raw[1].min(self.valid[1] - 1);
        Ok(GridBox {
            centre,
            size,
            row,
            column,
            offset: [centre[0] - column as f32, centre[1] - row as f32],
            clipped: row != raw[0] || column != raw[1],
        })
    }
}

/// original-pixel `[x0,y0,x1,y1]` boxes -> stride-8 grid units under the letterbox geometry.
///
/// `grid` must be a non-zero divisor of the 512 canvas so that `stride = CANVAS / grid` is
/// integral. Each box is validated (finite, `x1 > x0`, `y1 > y0`, inside the source image) and
/// converted through the reference's own resize ratio; the centre cell is clipped to the valid
/// extent and flagged in [`GridBox::clipped`]. A non-finite, empty or off-image box is a typed
/// error, never a panic and never a silent clamp.
pub fn boxes_to_grid(
    boxes: &[[f32; 4]],
    geom: &PreprocessGeometry,
    grid: usize,
) -> DetectionResult<Vec<GridBox>> {
    let frame = LetterboxFrame::new(geom)?.with_grid(grid)?;
    boxes
        .iter()
        .enumerate()
        .map(|(index, box_pixels)| {
            let canvas = frame.pixels_to_canvas(*box_pixels, index)?;
            frame.grid_box(canvas, index)
        })
        .collect()
}

/// The input annotation that owns one original dense positive cell.
/// Source indices address the caller's unchanged box slice, not proposal ranks.
#[derive(Clone, Debug, Serialize)]
pub struct PositiveAssignment {
    /// Input box index before collision resolution.
    pub source: usize,
    /// Independent object or text branch.
    pub kind: BoxKind,
    /// Original row and column.
    pub cell: [usize; 2],
}

/// Everything the loss needs, in `[1, 2, H, W]` (heat) and `[1, 4, H, W]` (regression) layout.
///
/// `width_height` channels are `[object w, object h, text w, text h]`, i.e. raw channels `2..6`, and
/// `offsets` channels are `[object dx, object dy, text dx, text dy]`, i.e. raw channels `6..10`.
/// The order is identical to the raw head, so the loss narrows prediction and target with the same
/// index.
#[derive(Debug)]
pub struct DetectionTargets<C: Backend> {
    /// Winners after deterministic same-cell collision resolution, in kind/cell order.
    pub assignments: Vec<PositiveAssignment>,
    /// Flat row-major cell indices `row * W + column` of the object positives, ascending.
    pub object_centres: Vec<usize>,
    /// Flat row-major cell indices `row * W + column` of the text positives, ascending.
    pub text_centres: Vec<usize>,
    /// `[1, 4, H, W]` widths and heights in grid units at positive cells, zero elsewhere.
    pub width_height: Tensor<C, 4>,
    /// `[1, 4, H, W]` centre offsets in grid units at positive cells, zero elsewhere.
    pub offsets: Tensor<C, 4>,
    /// `[1, 2, H, W]` `1.0` at a positive centre of that kind, `0.0` elsewhere.
    pub positive_mask: Tensor<C, 4>,
    /// `[H, W]` grid extent the targets were built for.
    pub grid: [usize; 2],
    /// `[rows, columns]` valid extent implied by the letterbox geometry.
    pub valid_extent: [usize; 2],
    /// Number of boxes whose centre cell had to be clipped to the valid extent.
    pub clipped: usize,
    /// Number of same-kind centre-cell collisions, i.e. boxes dropped by resolution.
    ///
    /// The historical `encode_detection_targets` returns the same count and requires the caller to
    /// retain it in run metadata. It is training-data quality evidence, not a loss term.
    pub collisions: usize,
}

impl<C: Backend> DetectionTargets<C> {
    /// Positive cells of one kind, ascending, in flat row-major order.
    pub fn centres(&self, kind: BoxKind) -> &[usize] {
        match kind {
            BoxKind::Object => &self.object_centres,
            BoxKind::Text => &self.text_centres,
        }
    }

    /// Positive count of one kind.
    pub fn positives(&self, kind: BoxKind) -> usize {
        self.centres(kind).len()
    }

    /// Positive count across both kinds.
    pub fn total_positives(&self) -> usize {
        self.object_centres.len() + self.text_centres.len()
    }
}

/// The candidate that won one centre cell, plus the distance used to decide.
#[derive(Debug, Clone, Copy)]
struct Contest {
    source: usize,
    distance: f32,
    kind: BoxKind,
    grid_box: GridBox,
}

/// Which cells receive a positive target for one annotated box.
///
/// The original Mirage assignment is [`AssignmentPolicy::default`]: exactly the
/// box centre cell. It is the historical design and every maintained path uses it
/// unless a config asks otherwise, so a radius of zero must be bit-identical to
/// the original encoder.
///
/// A non-zero radius additionally supervises the cells `radius` steps around the
/// centre with the *same* geometry and confidence target. The decoder is
/// unchanged: it still peaks, thresholds, suppresses and caps exactly as before.
/// The intervention therefore changes only which cells are asked to predict a
/// box, not how a box is selected or how a box is decoded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssignmentPolicy {
    /// Chebyshev radius around the centre cell. Zero is the original assignment.
    pub positive_radius: usize,
}

impl AssignmentPolicy {
    /// Largest accepted radius. Four steps is the full stride-8 footprint of an
    /// 8x8-cell neighbourhood; larger radii would assign a positive to most of a
    /// 64x64 grid for one box and make the denominator meaningless.
    pub const MAX_RADIUS: usize = 4;
    fn offsets(&self) -> Vec<(isize, isize)> {
        let r = self.positive_radius.min(Self::MAX_RADIUS) as isize;
        let mut out = Vec::new();
        for dy in -r..=r {
            for dx in -r..=r {
                out.push((dy, dx));
            }
        }
        out
    }
}

/// Encode canvas-fraction boxes into heat/regression targets for a `grid x grid` raw head.
///
/// `geom` supplies the letterboxed image area, which bounds the valid extent; `grid` must divide
/// the 512 canvas. Empty `boxes` is legal and produces zero positives plus all-zero regression
/// tensors, which is exactly what an empty-label image looks like.
pub fn encode_targets<C: Backend>(
    boxes: &[BoxTarget],
    geom: &PreprocessGeometry,
    grid: usize,
    device: &C::Device,
) -> DetectionResult<DetectionTargets<C>> {
    encode_targets_with(boxes, geom, grid, device, AssignmentPolicy::default())
}

/// [`encode_targets`] with an explicit positive-assignment policy.
///
/// `AssignmentPolicy::default()` produces exactly the same tensors as
/// [`encode_targets`]. A non-zero radius also proposes neighbouring cells. All
/// proposals use the same nearest-cell-centre collision rule. A neighbour from
/// another box can therefore replace a box at its original centre cell.
pub fn encode_targets_with<C: Backend>(
    boxes: &[BoxTarget],
    geom: &PreprocessGeometry,
    grid: usize,
    device: &C::Device,
    policy: AssignmentPolicy,
) -> DetectionResult<DetectionTargets<C>> {
    let frame = LetterboxFrame::new(geom)?.with_grid(grid)?;
    let [height, width] = [grid, grid];
    let mut heat = vec![0.0f32; KINDS * height * width];
    let mut width_height = vec![0.0f32; 2 * KINDS * height * width];
    let mut offsets = vec![0.0f32; 2 * KINDS * height * width];
    // Keyed by (kind, row, column) so iteration is ascending and the encoding is reproducible.
    let mut selected: BTreeMap<(usize, usize, usize), Contest> = BTreeMap::new();
    let mut collisions = 0usize;
    let mut clipped = 0usize;
    let offsets_by_radius = policy.offsets();
    for (index, target) in boxes.iter().enumerate() {
        let grid_box = frame.grid_box(target.canvas_box, index)?;
        clipped += usize::from(grid_box.clipped);
        let distance = ((grid_box.centre[0] - (grid_box.column as f32 + 0.5)).powi(2)
            + (grid_box.centre[1] - (grid_box.row as f32 + 0.5)).powi(2))
        .sqrt();
        for (dy, dx) in &offsets_by_radius {
            let row = grid_box.row as isize + dy;
            let column = grid_box.column as isize + dx;
            if row < 0 || column < 0 || row as usize >= grid || column as usize >= grid {
                continue;
            }
            let (row, column) = (row as usize, column as usize);
            let key = (target.kind.index(), row, column);
            // The centre keeps its original distance. A neighbour's distance is its
            // own centre separation, so a real centre box always wins a collision
            // against an assigned neighbour and the original winner is preserved.
            let distance = if *dy == 0 && *dx == 0 {
                distance
            } else {
                ((grid_box.centre[0] - (column as f32 + 0.5)).powi(2)
                    + (grid_box.centre[1] - (row as f32 + 0.5)).powi(2))
                .sqrt()
            };
            let contest = Contest {
                source: index,
                distance,
                kind: target.kind,
                grid_box,
            };
            match selected.get(&key) {
                // A later box replaces the earlier one only when it is strictly closer; a tie keeps
                // the earlier box, so the outcome is (minimum distance, earliest on ties).
                Some(existing) if distance >= existing.distance => collisions += 1,
                Some(_) => {
                    collisions += 1;
                    selected.insert(key, contest);
                }
                None => {
                    selected.insert(key, contest);
                }
            }
        }
    }
    let flat =
        |row: usize, column: usize, channel: usize| channel * height * width + row * width + column;
    let mut assignments = Vec::with_capacity(selected.len());
    let mut object_centres = Vec::with_capacity(selected.len());
    let mut text_centres = Vec::with_capacity(selected.len());
    for ((_kind, row, column), contest) in &selected {
        assignments.push(PositiveAssignment {
            source: contest.source,
            kind: contest.kind,
            cell: [*row, *column],
        });
        let grid_box = contest.grid_box;
        let base = 2 * contest.kind.index();
        heat[flat(*row, *column, contest.kind.index())] = 1.0;
        width_height[flat(*row, *column, base)] = grid_box.size[0];
        width_height[flat(*row, *column, base + 1)] = grid_box.size[1];
        offsets[flat(*row, *column, base)] = grid_box.offset[0];
        offsets[flat(*row, *column, base + 1)] = grid_box.offset[1];
        match contest.kind {
            BoxKind::Object => object_centres.push(*row * width + *column),
            BoxKind::Text => text_centres.push(*row * width + *column),
        }
    }
    Ok(DetectionTargets {
        assignments,
        object_centres,
        text_centres,
        width_height: Tensor::from_data(
            TensorData::new(width_height, [1, 2 * KINDS, height, width]),
            device,
        ),
        offsets: Tensor::from_data(
            TensorData::new(offsets, [1, 2 * KINDS, height, width]),
            device,
        ),
        positive_mask: Tensor::from_data(TensorData::new(heat, [1, KINDS, height, width]), device),
        grid: [height, width],
        valid_extent: frame.valid,
        clipped,
        collisions,
    })
}

/// The individual loss terms, reported alongside the differentiable scalar.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetectionLossParts {
    /// `focal + size + offset`, the value of the returned scalar.
    pub total: f64,
    /// Weighted focal heatmap term.
    pub focal: f64,
    /// Unweighted object focal term.
    pub object_focal: f64,
    /// Unweighted text focal term.
    pub text_focal: f64,
    /// Weighted smooth-L1 size term.
    pub size: f64,
    /// Weighted smooth-L1 offset term.
    pub offset: f64,
    /// Unweighted object size mean.
    pub object_size: f64,
    /// Unweighted object offset mean.
    pub object_offset: f64,
    /// Unweighted text size mean.
    pub text_size: f64,
    /// Unweighted text offset mean.
    pub text_offset: f64,
    /// Positive count across both kinds.
    pub positives: usize,
    /// Object positives.
    pub object_positives: usize,
    /// Text positives.
    pub text_positives: usize,
    /// Same-kind centre-cell collisions the targets recorded.
    pub collisions: usize,
}

fn read_scalar<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> DetectionResult<f64> {
    let value: f32 = tensor
        .try_into_scalar()
        .map_err(|error| DetectionError::Data(format!("{error:?}")))?
        .elem();
    Ok(f64::from(value))
}

/// Whole-tensor CPU read, converted to `f32` so the result does not depend on `C::FloatElem`.
fn read_values<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> DetectionResult<Vec<f32>> {
    tensor
        .try_into_data()
        .map_err(|error| DetectionError::Data(format!("{error:?}")))?
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|error| DetectionError::Data(format!("{error:?}")))
}

fn check_raw<C: Backend>(raw: &Tensor<C, 4>, grid: [usize; 2]) -> DetectionResult<()> {
    let dims = raw.dims();
    if grid[0] != grid[1] {
        return Err(DetectionError::Shape {
            context: "stride-8 grid extent (H must equal W)",
            expected: vec![grid[0], grid[0]],
            found: grid.to_vec(),
        });
    }
    let expected = [1, grid[0], grid[1], RAW_CHANNELS];
    if dims != expected {
        return Err(DetectionError::Shape {
            context: "raw detection output",
            expected: expected.to_vec(),
            found: dims.to_vec(),
        });
    }
    Ok(())
}

/// Sigmoid focal heatmap loss for one kind, normalised by `max(P_k, 1)`.
///
/// `-log(p)` and `-log(1-p)` are `-log_sigmoid(x)` and `-log_sigmoid(-x)`, finite for every finite
/// logit, so no epsilon and no clamp is needed. A kind with no positives contributes exactly the
/// all-negative term: that is what teaches "nothing here", and it is why an empty image still has a
/// gradient.
fn focal_kind<C: Backend>(
    logits: Tensor<C, 4>,
    heat: Tensor<C, 4>,
    positives: usize,
    cfg: &DetectionConfig,
    known_negatives: Option<(Tensor<C, 4>, usize)>,
) -> Tensor<C, 1> {
    let probability = activation::sigmoid(logits.clone());
    let log_positive = activation::log_sigmoid(logits.clone()).neg();
    let log_negative = activation::log_sigmoid(logits.neg()).neg();
    let positive_weight = probability
        .clone()
        .neg()
        .add_scalar(1.0)
        .powf_scalar(cfg.focal_gamma)
        .mul_scalar(cfg.focal_alpha);
    let negative_weight = probability
        .powf_scalar(cfg.focal_gamma)
        .mul_scalar(1.0 - cfg.focal_alpha);
    let negative_heat = heat.clone().neg().add_scalar(1.0);
    let positive_term = positive_weight.mul(log_positive) * heat;
    let negative_term = negative_weight.mul(log_negative) * negative_heat;
    if let Some((scope, negatives)) = known_negatives {
        positive_term.sum().div_scalar(positives.max(1) as f32)
            + (negative_term * scope)
                .sum()
                .div_scalar(negatives.max(1) as f32)
    } else {
        (positive_term + negative_term)
            .sum()
            .div_scalar(positives.max(1) as f32)
    }
}

/// Smooth-L1 mean over two regression channels, masked to one kind's positive cells.
///
/// `mask` is `[1, H, W, 1]` and broadcasts over the two channels, so the products at negative cells
/// are exactly zero and their gradients are exactly zero.
fn smooth_l1_kind<C: Backend>(
    difference: Tensor<C, 4>,
    mask: Tensor<C, 4>,
    positives: usize,
) -> Tensor<C, 1> {
    let quadratic = difference
        .clone()
        .mul(difference.clone())
        .mul_scalar(0.5 / SMOOTH_L1_BETA);
    let linear = difference.clone().sub_scalar(0.5 * SMOOTH_L1_BETA);
    // `mask_where(condition, value)` returns `value` where the condition holds, so the small-|d|
    // branch (`quadratic`) must be the replacement and the linear branch the default.
    let elements = linear.mask_where(difference.lower_elem(SMOOTH_L1_BETA), quadratic);
    // Two values per positive, and exactly zero for a kind with no positives.
    let denominator = (2 * positives).max(1) as f32;
    (elements * mask).sum().div_scalar(denominator)
}

/// The weighted detection loss and its parts.
///
/// This is a **historical design, not the public model's objective**: see the module
/// documentation. `raw` must be the frozen `[1, H, W, 10]` contract at `targets.grid`; anything
/// else is a typed error.
pub fn detection_loss<C: Backend>(
    raw: Tensor<C, 4>,
    targets: &DetectionTargets<C>,
    cfg: &DetectionConfig,
) -> DetectionResult<(Tensor<C, 1>, DetectionLossParts)> {
    detection_loss_inner(raw, targets, cfg, None)
}

fn detection_loss_inner<C: Backend>(
    raw: Tensor<C, 4>,
    targets: &DetectionTargets<C>,
    cfg: &DetectionConfig,
    negatives: Option<[(Tensor<C, 4>, usize); 2]>,
) -> DetectionResult<(Tensor<C, 1>, DetectionLossParts)> {
    cfg.validate()?;
    check_raw(&raw, targets.grid)?;
    let size_target = targets.width_height.clone().permute([0, 2, 3, 1]);
    let offset_target = targets.offsets.clone().permute([0, 2, 3, 1]);
    let size_difference = (raw.clone().narrow(3, 2, 4).abs() - size_target).abs();
    let offset_difference = (raw.clone().narrow(3, 6, 4) - offset_target).abs();
    // [1, H, W, 1] per kind: the same mask broadcasts over both of that kind's regression channels.
    let object_mask = targets
        .positive_mask
        .clone()
        .narrow(1, BoxKind::Object.index(), 1)
        .permute([0, 2, 3, 1]);
    let text_mask = targets
        .positive_mask
        .clone()
        .narrow(1, BoxKind::Text.index(), 1)
        .permute([0, 2, 3, 1]);
    let object_positives = targets.positives(BoxKind::Object);
    let text_positives = targets.positives(BoxKind::Text);
    let object_focal = focal_kind(
        raw.clone().narrow(3, BoxKind::Object.centre_channel(), 1),
        object_mask.clone(),
        object_positives,
        cfg,
        negatives.as_ref().map(|n| n[0].clone()),
    );
    let text_focal = focal_kind(
        raw.clone().narrow(3, BoxKind::Text.centre_channel(), 1),
        text_mask.clone(),
        text_positives,
        cfg,
        negatives.as_ref().map(|n| n[1].clone()),
    );
    let object_size = smooth_l1_kind(
        size_difference
            .clone()
            .narrow(3, 2 * BoxKind::Object.index(), 2),
        object_mask.clone(),
        object_positives,
    );
    let text_size = smooth_l1_kind(
        size_difference.narrow(3, 2 * BoxKind::Text.index(), 2),
        text_mask.clone(),
        text_positives,
    );
    let object_offset = smooth_l1_kind(
        offset_difference
            .clone()
            .narrow(3, 2 * BoxKind::Object.index(), 2),
        object_mask,
        object_positives,
    );
    let text_offset = smooth_l1_kind(
        offset_difference.narrow(3, 2 * BoxKind::Text.index(), 2),
        text_mask,
        text_positives,
    );
    let weighted_focal = object_focal.clone().mul_scalar(cfg.object_weight)
        + text_focal.clone().mul_scalar(cfg.text_weight);
    let weighted_size = (object_size.clone().mul_scalar(cfg.object_weight)
        + text_size.clone().mul_scalar(cfg.text_weight))
    .mul_scalar(cfg.size_weight);
    let weighted_offset = (object_offset.clone().mul_scalar(cfg.object_weight)
        + text_offset.clone().mul_scalar(cfg.text_weight))
    .mul_scalar(cfg.offset_weight);
    let total = weighted_focal.clone() + weighted_size.clone() + weighted_offset.clone();
    let parts = DetectionLossParts {
        total: read_scalar(total.clone())?,
        focal: read_scalar(weighted_focal)?,
        object_focal: read_scalar(object_focal)?,
        text_focal: read_scalar(text_focal)?,
        size: read_scalar(weighted_size)?,
        offset: read_scalar(weighted_offset)?,
        object_size: read_scalar(object_size)?,
        object_offset: read_scalar(object_offset)?,
        text_size: read_scalar(text_size)?,
        text_offset: read_scalar(text_offset)?,
        positives: targets.total_positives(),
        object_positives,
        text_positives,
        collisions: targets.collisions,
    };
    Ok((total, parts))
}

/// One decoded candidate: canvas-fraction box, sigmoid score, kind and originating cell.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetectedBox {
    /// Canvas-fraction `[x0, y0, x1, y1]`, the same unit as [`BoxTarget::canvas_box`].
    pub canvas_box: [f32; 4],
    /// Sigmoid of the centre logit at `cell`.
    pub score: f32,
    /// Channel pair the candidate came from.
    pub kind: BoxKind,
    /// `[row, column]` of the peak cell.
    pub cell: [usize; 2],
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// Decode the frozen raw contract into candidates at [`DEFAULT_CONFIDENCE`].
///
/// Selection only: sigmoid, a 3x3 local-maximum test, the confidence threshold, score-descending
/// order, greedy NMS at [`DetectionConfig::iou_threshold`] and the reference's 64/32 caps. None of
/// this is differentiable and none of it appears in the loss. The confidence threshold is a
/// selection parameter: choose the operating point on validation with [`decode_with_confidence`],
/// never on test.
pub fn decode<C: Backend>(
    raw: Tensor<C, 4>,
    cfg: &DetectionConfig,
) -> DetectionResult<Vec<DetectedBox>> {
    cfg.validate()?;
    decode_with_confidence(raw, DEFAULT_CONFIDENCE, cfg.iou_threshold)
}

/// [`decode`] with an explicit confidence threshold and NMS IoU.
///
/// The threshold decides which candidates exist at all, so it is the operating point of every
/// metric computed over the result and must be selected on validation data.
pub fn decode_with_confidence<C: Backend>(
    raw: Tensor<C, 4>,
    confidence: f32,
    nms_iou: f32,
) -> DetectionResult<Vec<DetectedBox>> {
    decode_selected(raw, confidence, nms_iou, None, None)
}

/// Object-only decoding with valid source cells masked before peak extraction and NMS.
/// `valid` is [rows, columns] at the stride-8 grid (ceil of effective image extent / 8).
/// Preserves the reference decoder above for general object/text use.
pub fn decode_objects<C: Backend>(
    raw: Tensor<C, 4>,
    confidence: f32,
    nms_iou: f32,
    valid: [usize; 2],
) -> DetectionResult<Vec<DetectedBox>> {
    decode_selected(raw, confidence, nms_iou, Some(valid), Some(BoxKind::Object))
}
/// Decode text proposals after masking padded cells, before peak extraction and NMS.
/// `valid` is `[rows, columns]` in the stride-8 source grid.
pub fn decode_text<C: Backend>(
    raw: Tensor<C, 4>,
    confidence: f32,
    nms_iou: f32,
    valid: [usize; 2],
) -> DetectionResult<Vec<DetectedBox>> {
    decode_selected(raw, confidence, nms_iou, Some(valid), Some(BoxKind::Text))
}

fn record_decode_time(
    profile: &mut std::collections::BTreeMap<String, f64>,
    stage: &str,
    started: crate::clock::Instant,
) {
    *profile.entry(stage.into()).or_default() += started.elapsed().as_secs_f64();
}

pub(crate) fn decode_text_profiled<C: Backend>(
    raw: Tensor<C, 4>,
    confidence: f32,
    nms_iou: f32,
    valid: [usize; 2],
    profile: &mut std::collections::BTreeMap<String, f64>,
) -> DetectionResult<Vec<DetectedBox>> {
    decode_selected_profiled(
        raw,
        confidence,
        nms_iou,
        Some(valid),
        Some(BoxKind::Text),
        profile,
    )
}

fn decode_selected<C: Backend>(
    raw: Tensor<C, 4>,
    confidence: f32,
    nms_iou: f32,
    valid: Option<[usize; 2]>,
    selected_kind: Option<BoxKind>,
) -> DetectionResult<Vec<DetectedBox>> {
    decode_selected_profiled(
        raw,
        confidence,
        nms_iou,
        valid,
        selected_kind,
        &mut Default::default(),
    )
}

fn decode_selected_profiled<C: Backend>(
    raw: Tensor<C, 4>,
    confidence: f32,
    nms_iou: f32,
    valid: Option<[usize; 2]>,
    selected_kind: Option<BoxKind>,
    profile: &mut std::collections::BTreeMap<String, f64>,
) -> DetectionResult<Vec<DetectedBox>> {
    decode_geometry(
        raw,
        confidence,
        nms_iou,
        valid,
        selected_kind,
        profile,
        None,
        true,
    )
}

/// Original semantic-pipeline decoding: test peaks on the complete heat map,
/// exclude padded centre cells, and clip geometry before NMS.
/// `extent` is `[height,width]` in canvas fractions.
pub fn decode_grounded<C: Backend>(
    raw: Tensor<C, 4>,
    confidence: f32,
    nms_iou: f32,
    extent: [f32; 2],
    kind: BoxKind,
) -> DetectionResult<Vec<DetectedBox>> {
    if extent.iter().any(|v| !v.is_finite() || *v <= 0. || *v > 1.) {
        return Err(config_error("extent", "invalid canvas extent"));
    }
    let grid = raw.dims()[1];
    let valid = [
        (extent[0] * grid as f32).ceil() as usize,
        (extent[1] * grid as f32).ceil() as usize,
    ];
    decode_geometry(
        raw,
        confidence,
        nms_iou,
        Some(valid),
        Some(kind),
        &mut Default::default(),
        Some(extent),
        true,
    )
}

/// Inspect original grounded decoding after NMS and before the deployed cap.
///
/// This diagnostic uses the same peak, threshold, geometry and suppression rules
/// as [`decode_grounded`]. It returns all NMS survivors in score order, so a
/// caller can measure suppression and proposal-budget losses separately. It is
/// not the deployed proposal policy.
///
/// # Errors
/// Rejects the same invalid shapes, thresholds and extents as [`decode_grounded`].
pub fn decode_grounded_before_cap<C: Backend>(
    raw: Tensor<C, 4>,
    confidence: f32,
    nms_iou: f32,
    extent: [f32; 2],
    kind: BoxKind,
) -> DetectionResult<Vec<DetectedBox>> {
    if extent.iter().any(|v| !v.is_finite() || *v <= 0. || *v > 1.) {
        return Err(config_error("extent", "invalid canvas extent"));
    }
    let grid = raw.dims()[1];
    let valid = [
        (extent[0] * grid as f32).ceil() as usize,
        (extent[1] * grid as f32).ceil() as usize,
    ];
    decode_geometry(
        raw,
        confidence,
        nms_iou,
        Some(valid),
        Some(kind),
        &mut Default::default(),
        Some(extent),
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_geometry<C: Backend>(
    raw: Tensor<C, 4>,
    confidence: f32,
    nms_iou: f32,
    valid: Option<[usize; 2]>,
    selected_kind: Option<BoxKind>,
    profile: &mut std::collections::BTreeMap<String, f64>,
    clip: Option<[f32; 2]>,
    apply_cap: bool,
) -> DetectionResult<Vec<DetectedBox>> {
    let started = crate::clock::Instant::now();
    let dims = raw.dims();
    if dims[0] != 1 || dims[3] != RAW_CHANNELS || dims[1] == 0 || dims[1] != dims[2] {
        return Err(DetectionError::Shape {
            context: "raw detection output [1, H, W, 10] with H == W > 0",
            expected: vec![1, dims[1], dims[1], RAW_CHANNELS],
            found: dims.to_vec(),
        });
    }
    if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
        return Err(config_error(
            "confidence",
            format!("{confidence} must lie in [0, 1]"),
        ));
    }
    if !nms_iou.is_finite() || !(0.0..=1.0).contains(&nms_iou) {
        return Err(config_error(
            "nms_iou",
            format!("{nms_iou} must lie in [0, 1]"),
        ));
    }
    let grid = dims[1];
    let values = read_values(raw)?;
    if let Some(v) = valid
        && v.iter().any(|n| *n == 0 || *n > grid)
    {
        return Err(config_error("valid", "invalid source grid extent"));
    }
    let mut decoded = Vec::new();
    for kind in BoxKind::ALL {
        if selected_kind.is_some_and(|selected| selected != kind) {
            continue;
        }
        let heat: Vec<f32> = (0..grid * grid)
            .map(|flat| {
                if clip.is_none()
                    && valid.is_some_and(|v| flat / grid >= v[0] || flat % grid >= v[1])
                {
                    f32::NEG_INFINITY
                } else {
                    sigmoid(values[flat * RAW_CHANNELS + kind.centre_channel()])
                }
            })
            .collect();
        record_decode_time(profile, "proposal_generation", started);
        let started = crate::clock::Instant::now();
        let mut peaks: Vec<(usize, f32)> = Vec::new();
        for row in 0..grid {
            for column in 0..grid {
                let flat = row * grid + column;
                let score = heat[flat];
                if score >= confidence
                    && is_peak(&heat, grid, row, column)
                    && !valid.is_some_and(|v| row >= v[0] || column >= v[1])
                {
                    peaks.push((flat, score));
                }
            }
        }
        // Score descending, then cell ascending, so tied scores still decode deterministically.
        peaks.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        let limit = match kind {
            BoxKind::Object => OBJECT_CANDIDATE_LIMIT,
            BoxKind::Text => TEXT_CANDIDATE_LIMIT,
        };
        record_decode_time(profile, "confidence_peak_filtering", started);
        let started = crate::clock::Instant::now();
        let mut kept: Vec<DetectedBox> = Vec::new();
        for (flat, score) in peaks {
            let mut candidate = DetectedBox {
                canvas_box: decode_box(&values, grid, flat / grid, flat % grid, kind),
                score,
                kind,
                cell: [flat / grid, flat % grid],
            };
            if let Some(extent) = clip {
                for (i, v) in candidate.canvas_box.iter_mut().enumerate() {
                    *v = v.clamp(0., extent[if i % 2 == 0 { 1 } else { 0 }]);
                }
            }
            if kept.iter().any(|other| {
                intersection_over_union(candidate.canvas_box, other.canvas_box) > nms_iou
            }) {
                continue;
            }
            kept.push(candidate);
            if apply_cap && kept.len() >= limit {
                break;
            }
        }
        record_decode_time(profile, "nms", started);
        decoded.extend(kept);
    }
    Ok(decoded)
}

/// Reference peak test: `heat == F.max_pool2d(heat, 3, 1, 1)`, i.e. a cell must be at least as
/// large as every in-bounds neighbour. The reference pads with `-inf` and every heat value is
/// non-negative, so clipping the window is exact; a plateau makes every cell of the plateau a peak,
/// exactly as the reference does.
fn is_peak(heat: &[f32], grid: usize, row: usize, column: usize) -> bool {
    let score = heat[row * grid + column];
    for delta_row in -1..=1i32 {
        for delta_column in -1..=1i32 {
            let neighbour_row = row as i32 + delta_row;
            let neighbour_column = column as i32 + delta_column;
            if neighbour_row < 0
                || neighbour_column < 0
                || neighbour_row >= grid as i32
                || neighbour_column >= grid as i32
            {
                continue;
            }
            if heat[neighbour_row as usize * grid + neighbour_column as usize] > score {
                return false;
            }
        }
    }
    true
}

/// The reference's box arithmetic (`reference.py:676`), divided by the grid extent.
fn decode_box(values: &[f32], grid: usize, row: usize, column: usize, kind: BoxKind) -> [f32; 4] {
    let base = (row * grid + column) * RAW_CHANNELS;
    let [width_channel, height_channel] = kind.size_channels();
    let [x_channel, y_channel] = kind.offset_channels();
    let width = values[base + width_channel].abs();
    let height = values[base + height_channel].abs();
    let centre_x = column as f32 + values[base + x_channel];
    let centre_y = row as f32 + values[base + y_channel];
    let extent = grid as f32;
    [
        (centre_x - width / 2.0) / extent,
        (centre_y - height / 2.0) / extent,
        (centre_x + width / 2.0) / extent,
        (centre_y + height / 2.0) / extent,
    ]
}

/// Intersection over union of two `[x0, y0, x1, y1]` boxes in the same unit.
///
/// Returns `0.0` for a degenerate or non-finite union, so a zero-area prediction can never match.
pub fn intersection_over_union(left: [f32; 4], right: [f32; 4]) -> f32 {
    if !left
        .iter()
        .chain(right.iter())
        .all(|value| value.is_finite())
    {
        return 0.0;
    }
    let intersection_width = (left[2].min(right[2]) - left[0].max(right[0])).max(0.0);
    let intersection_height = (left[3].min(right[3]) - left[1].max(right[1])).max(0.0);
    let intersection = intersection_width * intersection_height;
    let left_area = (left[2] - left[0]).max(0.0) * (left[3] - left[1]).max(0.0);
    let right_area = (right[2] - right[0]).max(0.0) * (right[3] - right[1]).max(0.0);
    let union = left_area + right_area - intersection;
    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

/// Per-kind metrics at one IoU with greedy score-descending matching.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KindMetrics {
    /// Ground-truth boxes of this kind.
    pub truth: usize,
    /// Predictions of this kind.
    pub predicted: usize,
    /// Matched predictions.
    pub true_positives: usize,
    /// Unmatched predictions.
    pub false_positives: usize,
    /// Unmatched truth boxes.
    pub false_negatives: usize,
    /// `tp / (tp + fp)`, `0.0` when there are no predictions.
    pub precision: f64,
    /// `tp / (tp + fn)`, `0.0` when there is no truth.
    pub recall: f64,
    /// Harmonic mean of precision and recall, `0.0` when both are zero.
    pub f1: f64,
    /// 11-point interpolated average precision; `0.0` when this kind has no truth boxes.
    pub average_precision: f64,
}

/// Detection metrics for both kinds, pooled and per kind, at a declared IoU.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetectionMetrics {
    /// The IoU actually used: the requested value, or the closest valid one.
    pub iou_threshold: f32,
    /// Pooled matched predictions.
    pub true_positives: usize,
    /// Pooled unmatched predictions.
    pub false_positives: usize,
    /// Pooled unmatched truth boxes.
    pub false_negatives: usize,
    /// Pooled precision.
    pub precision: f64,
    /// Pooled recall.
    pub recall: f64,
    /// Pooled F1.
    pub f1: f64,
    /// Mean of `average_precision` over the kinds that have truth boxes; `0.0` if none does.
    pub mean_average_precision: f64,
    /// Object metrics.
    pub object: KindMetrics,
    /// Text metrics.
    pub text: KindMetrics,
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn harmonic_mean(precision: f64, recall: f64) -> f64 {
    if precision + recall <= 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

fn kind_metrics(
    predicted: &[DetectedBox],
    truth: &[DetectedBox],
    kind: BoxKind,
    iou_threshold: f32,
) -> KindMetrics {
    let mut predictions: Vec<&DetectedBox> = predicted
        .iter()
        .filter(|candidate| candidate.kind == kind)
        .collect();
    predictions.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.cell.cmp(&right.cell))
    });
    let targets: Vec<&DetectedBox> = truth
        .iter()
        .filter(|candidate| candidate.kind == kind)
        .collect();
    let mut matched = vec![false; targets.len()];
    let mut true_positives = 0usize;
    let mut false_positives = 0usize;
    let mut precisions = Vec::with_capacity(predictions.len());
    let mut recalls = Vec::with_capacity(predictions.len());
    for prediction in &predictions {
        let mut best: Option<(usize, f32)> = None;
        for (index, target) in targets.iter().enumerate() {
            if matched[index] {
                continue;
            }
            let overlap = intersection_over_union(prediction.canvas_box, target.canvas_box);
            if overlap < iou_threshold {
                continue;
            }
            if best.is_none_or(|(_, previous)| overlap > previous) {
                best = Some((index, overlap));
            }
        }
        match best {
            Some((index, _)) => {
                matched[index] = true;
                true_positives += 1;
            }
            None => false_positives += 1,
        }
        precisions.push(ratio(true_positives, true_positives + false_positives));
        recalls.push(ratio(true_positives, targets.len()));
    }
    let false_negatives = targets.len() - true_positives;
    let precision = ratio(true_positives, true_positives + false_positives);
    let recall = ratio(true_positives, targets.len());
    let average_precision = if targets.is_empty() {
        0.0
    } else {
        eleven_point(&precisions, &recalls)
    };
    KindMetrics {
        truth: targets.len(),
        predicted: predictions.len(),
        true_positives,
        false_positives,
        false_negatives,
        precision,
        recall,
        f1: harmonic_mean(precision, recall),
        average_precision,
    }
}

/// Standard 11-point interpolated average precision.
///
/// For each `r in {0.0, 0.1, ..., 1.0}` the interpolated precision is the maximum precision at any
/// rank whose recall is at least `r`, and zero when no rank reaches `r`; the AP is the mean of the
/// eleven values.
fn eleven_point(precisions: &[f64], recalls: &[f64]) -> f64 {
    let mut sum = 0.0;
    for step in 0..ELEVEN_POINT_STEPS {
        let level = step as f64 / (ELEVEN_POINT_STEPS - 1) as f64;
        let mut best: f64 = 0.0;
        for (precision, recall) in precisions.iter().zip(recalls) {
            if *recall >= level {
                best = best.max(*precision);
            }
        }
        sum += best;
    }
    sum / ELEVEN_POINT_STEPS as f64
}

/// Precision, recall, F1 and 11-point mAP at `iou_threshold`, per kind and pooled.
///
/// Greedy matching in descending score order: each prediction takes the highest-IoU unmatched truth
/// box **of its own kind** above the threshold, or counts as a false positive. Cross-kind pairs
/// never match. Nothing here selects a confidence threshold - the predictions arrive already
/// thresholded - so no metric can be tuned on data called "test" through this function.
///
/// A requested threshold outside `(0, 1]` cannot express an IoU requirement. It is clamped into
/// `[f32::MIN_POSITIVE, 1.0]` and [`DetectionMetrics::iou_threshold`] reports the value actually
/// used, so the substitution is visible to the caller instead of silent.
pub fn evaluate(
    predicted: &[DetectedBox],
    truth: &[DetectedBox],
    iou_threshold: f32,
) -> DetectionMetrics {
    let threshold = if iou_threshold.is_finite() {
        iou_threshold.clamp(f32::MIN_POSITIVE, 1.0)
    } else {
        1.0
    };
    let object = kind_metrics(predicted, truth, BoxKind::Object, threshold);
    let text = kind_metrics(predicted, truth, BoxKind::Text, threshold);
    let true_positives = object.true_positives + text.true_positives;
    let false_positives = object.false_positives + text.false_positives;
    let false_negatives = object.false_negatives + text.false_negatives;
    let precision = ratio(true_positives, true_positives + false_positives);
    let recall = ratio(true_positives, true_positives + false_negatives);
    let mut averaged = Vec::new();
    if object.truth > 0 {
        averaged.push(object.average_precision);
    }
    if text.truth > 0 {
        averaged.push(text.average_precision);
    }
    let mean_average_precision = if averaged.is_empty() {
        0.0
    } else {
        averaged.iter().sum::<f64>() / averaged.len() as f64
    };
    DetectionMetrics {
        iou_threshold: threshold,
        true_positives,
        false_positives,
        false_negatives,
        precision,
        recall,
        f1: harmonic_mean(precision, recall),
        mean_average_precision,
        object,
        text,
    }
}

/// Partial-annotation-safe original proposal-head loss. This is a Paramend
/// research objective, not a reconstruction of unpublished Mirage training.
///
/// `known_negatives[k]` contains unique flat row-major cells independently known
/// to contain no centre of kind `k`. Empty lists mean all unlabelled cells are
/// unknown, including padding. Category-complete COCO labels do not justify
/// class-agnostic negatives. Crowd/ignore regions must be excluded by the caller.
/// Positive centres use the existing deterministic collision policy. Keep target
/// input order and publisher identity externally; `targets.collisions` reports
/// unrepresentable same-kind assignments. No proposal selection is differentiated.
///
/// Each kind uses a mean positive focal term plus a mean known-negative focal
/// term. Regression uses the existing positive-instance mean. Average these
/// image losses across images, not across pooled scene instances. All-unknown
/// images yield zero; missing annotations never become negative labels.
///
/// # Errors
/// Returns a typed error for duplicate, positive, padded or out-of-range negative
/// cells, invalid config or incompatible raw dimensions. Finite raw values are
/// required. Nonfinite input fails before loss construction.
pub fn scoped_detection_loss<C: Backend>(
    raw: Tensor<C, 4>,
    targets: &DetectionTargets<C>,
    cfg: &DetectionConfig,
    known_negatives: &[Vec<usize>; 2],
) -> DetectionResult<(Tensor<C, 1>, DetectionLossParts)> {
    cfg.validate()?;
    check_raw(&raw, targets.grid)?;
    if read_values(raw.clone())?.iter().any(|v| !v.is_finite()) {
        return Err(DetectionError::Data(
            "nonfinite scoped detection input".into(),
        ));
    }
    let [h, w] = targets.grid;
    if targets.positive_mask.dims() != [1, 2, h, w]
        || targets.width_height.dims() != [1, 4, h, w]
        || targets.offsets.dims() != [1, 4, h, w]
        || targets
            .valid_extent
            .iter()
            .enumerate()
            .any(|(i, n)| *n == 0 || *n > targets.grid[i])
    {
        return Err(config_error("targets", "invalid scoped target dimensions"));
    }
    let mut cells = std::collections::BTreeSet::new();
    // A source may own several cells once multi-cell assignment is enabled, so the
    // check is that every source is in range and every cell is unique and is a
    // declared positive of its kind. The original centre-cell encoder produces
    // exactly one cell per source and therefore satisfies this unchanged.
    if targets.assignments.len() != targets.total_positives()
        || targets.assignments.iter().any(|a| {
            a.source >= targets.total_positives().saturating_add(targets.collisions)
                || a.cell[0] >= h
                || a.cell[1] >= w
                || !cells.insert((a.kind.index(), a.cell))
                || !targets
                    .centres(a.kind)
                    .contains(&(a.cell[0] * w + a.cell[1]))
        })
    {
        return Err(config_error(
            "targets",
            "positive source assignment differs",
        ));
    }
    let positive_values = read_values(targets.positive_mask.clone())?;
    for kind in BoxKind::ALL {
        let cells = targets.centres(kind);
        let mut expected = vec![0.; h * w];
        for &cell in cells {
            if cell >= h * w
                || cell / w >= targets.valid_extent[0]
                || cell % w >= targets.valid_extent[1]
                || expected[cell] != 0.
            {
                return Err(config_error(
                    "targets",
                    "invalid or duplicate positive centre",
                ));
            }
            expected[cell] = 1.;
        }
        if positive_values[kind.index() * h * w..(kind.index() + 1) * h * w] != expected {
            return Err(config_error(
                "targets",
                "positive mask and instance identity differ",
            ));
        }
    }
    if read_values(targets.width_height.clone())?
        .iter()
        .chain(read_values(targets.offsets.clone())?.iter())
        .any(|v| !v.is_finite())
    {
        return Err(config_error("targets", "nonfinite scoped target geometry"));
    }
    let mut masks = Vec::new();
    for kind in BoxKind::ALL {
        let cells = &known_negatives[kind.index()];
        let mut scope = vec![0.; h * w];
        for &cell in cells {
            if cell >= h * w
                || cell / w >= targets.valid_extent[0]
                || cell % w >= targets.valid_extent[1]
                || targets.centres(kind).contains(&cell)
                || scope[cell] != 0.
            {
                return Err(config_error(
                    "known_negatives",
                    "duplicate, positive, padded or invalid cell",
                ));
            }
            scope[cell] = 1.;
        }
        masks.push((
            Tensor::from_data(TensorData::new(scope, [1, h, w, 1]), &raw.device()),
            cells.len(),
        ));
    }
    let negatives = [masks.remove(0), masks.remove(0)];
    detection_loss_inner(raw, targets, cfg, Some(negatives))
}

/// One original dense proposal before confidence filtering, NMS or budgets.
#[derive(Clone, Debug, Serialize)]
pub struct DenseCandidate {
    /// Original stride-grid centre cell.
    pub cell: [usize; 2],
    /// Sigmoid centre score.
    pub score: f32,
    /// Geometry clipped to the valid image, in canvas fractions.
    pub canvas_box: [f32; 4],
    /// Original 3x3 peak test on the complete heat map, including padding.
    pub peak: bool,
    /// Centre lies in the valid image grid.
    pub valid: bool,
}
/// Inspect every original proposal cell with the same geometry and local-peak
/// functions used by deployed decoding. No threshold, NMS or cap is applied.
/// `extent` is valid `[height,width]` in canvas fractions. Results use row-major
/// cell order. Raw candidate coverage is not deployed recall or precision.
///
/// # Errors
/// Rejects invalid dimensions, nonfinite values and invalid image extents.
pub fn dense_candidates<C: Backend>(
    raw: Tensor<C, 4>,
    extent: [f32; 2],
    kind: BoxKind,
) -> DetectionResult<Vec<DenseCandidate>> {
    let dims = raw.dims();
    let grid = dims[1];
    if dims[0] != 1 || grid == 0 || dims[2] != grid || dims[3] != 10 {
        return Err(config_error("raw", "invalid dense proposal dimensions"));
    }
    if extent.iter().any(|v| !v.is_finite() || *v <= 0. || *v > 1.) {
        return Err(config_error("extent", "invalid dense proposal extent"));
    }
    let values = read_values(raw)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(config_error("raw", "nonfinite dense proposal"));
    }
    let heat: Vec<_> = (0..grid * grid)
        .map(|i| sigmoid(values[i * 10 + kind.centre_channel()]))
        .collect();
    let valid = [
        (extent[0] * grid as f32).ceil() as usize,
        (extent[1] * grid as f32).ceil() as usize,
    ];
    Ok((0..grid * grid)
        .map(|i| {
            let (row, col) = (i / grid, i % grid);
            let mut bbox = decode_box(&values, grid, row, col, kind);
            for (j, v) in bbox.iter_mut().enumerate() {
                *v = v.clamp(0., extent[if j % 2 == 0 { 1 } else { 0 }]);
            }
            DenseCandidate {
                cell: [row, col],
                score: heat[i],
                canvas_box: bbox,
                peak: is_peak(&heat, grid, row, col),
                valid: row < valid[0] && col < valid[1],
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, NdArray};

    /// The forward and metric paths are backend-free numerics; `NdArray<f32>` is the CPU reference.
    type B = NdArray<f32>;
    /// Gradients only exist on an autodiff backend.
    type A = Autodiff<NdArray<f32>>;

    /// A square, full-canvas letterbox: the valid extent equals the grid at any grid size.
    fn square() -> PreprocessGeometry {
        PreprocessGeometry {
            source_width: 512,
            source_height: 512,
            width: 512,
            height: 512,
            ratio: 1.0,
        }
    }

    /// A 640x480 image: 512x384 on the canvas, so 48 of 64 rows are inside the image area.
    fn wide() -> PreprocessGeometry {
        PreprocessGeometry {
            source_width: 640,
            source_height: 480,
            width: 512,
            height: 384,
            ratio: 512.0 / 640.0,
        }
    }

    /// A 390x844 image: 237x512 on the canvas, so 30 of 64 columns are inside the image area.
    fn tall() -> PreprocessGeometry {
        PreprocessGeometry {
            source_width: 390,
            source_height: 844,
            width: 237,
            height: 512,
            ratio: 512.0 / 844.0,
        }
    }

    fn read<const D: usize>(tensor: Tensor<B, D>) -> Vec<f32> {
        read_values(tensor).unwrap_or_else(|error| panic!("tensor read: {error}"))
    }

    fn scalar(tensor: Tensor<B, 1>) -> f64 {
        read_scalar(tensor).unwrap_or_else(|error| panic!("scalar read: {error}"))
    }

    fn raw_from(values: Vec<f32>, grid: usize) -> Tensor<B, 4> {
        let device = Default::default();
        Tensor::from_data(
            TensorData::new(values, [1, grid, grid, RAW_CHANNELS]),
            &device,
        )
    }

    /// A radius of zero must reproduce the original centre-cell encoder exactly.
    ///
    /// The multi-cell path is additive, so a silent change to the original
    /// assignment would show up here as a bit difference rather than as a
    /// quietly different loss curve.
    #[test]
    fn zero_radius_assignment_is_bit_identical_to_the_original() -> DetectionResult<()> {
        let device: burn::tensor::Device<B> = Default::default();
        let geometry = wide();
        let boxes = vec![
            BoxTarget {
                canvas_box: [0.05, 0.10, 0.35, 0.42],
                kind: BoxKind::Object,
            },
            BoxTarget {
                canvas_box: [0.40, 0.20, 0.62, 0.30],
                kind: BoxKind::Text,
            },
            BoxTarget {
                canvas_box: [0.10, 0.15, 0.14, 0.20],
                kind: BoxKind::Object,
            },
        ];
        let original: DetectionTargets<B> = encode_targets(&boxes, &geometry, 64, &device)?;
        let explicit: DetectionTargets<B> = encode_targets_with(
            &boxes,
            &geometry,
            64,
            &device,
            AssignmentPolicy { positive_radius: 0 },
        )?;
        assert_eq!(original.assignments.len(), explicit.assignments.len());
        assert_eq!(original.collisions, explicit.collisions);
        assert_eq!(original.clipped, explicit.clipped);
        for (a, b) in original.assignments.iter().zip(&explicit.assignments) {
            assert_eq!(a.source, b.source);
            assert_eq!(a.cell, b.cell);
            assert_eq!(a.kind, b.kind);
        }
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same(
            &read(original.width_height.clone()),
            &read(explicit.width_height.clone())
        ));
        assert!(same(
            &read(original.offsets.clone()),
            &read(explicit.offsets.clone())
        ));
        assert!(same(
            &read(original.positive_mask.clone()),
            &read(explicit.positive_mask.clone())
        ));
        Ok(())
    }

    /// A radius of one adds the eight neighbours and keeps the original centre.
    #[test]
    fn radius_one_keeps_the_centre_and_adds_neighbours() -> DetectionResult<()> {
        let device: burn::tensor::Device<B> = Default::default();
        let geometry = wide();
        let boxes = vec![BoxTarget {
            canvas_box: [0.20, 0.20, 0.40, 0.36],
            kind: BoxKind::Object,
        }];
        let centre: DetectionTargets<B> = encode_targets(&boxes, &geometry, 64, &device)?;
        let radius: DetectionTargets<B> = encode_targets_with(
            &boxes,
            &geometry,
            64,
            &device,
            AssignmentPolicy { positive_radius: 1 },
        )?;
        assert_eq!(centre.positives(BoxKind::Object), 1);
        assert_eq!(radius.positives(BoxKind::Object), 9);
        // The centre cell must still be a positive, at the same geometry.
        let original_cell = centre.assignments[0].cell;
        let kept = radius
            .assignments
            .iter()
            .find(|a| a.cell == original_cell)
            .ok_or_else(|| config_error("targets", "centre cell dropped"))?;
        assert_eq!(kept.source, 0);
        Ok(())
    }

    #[test]
    fn grounded_peaks_use_reference_padding_order() -> DetectionResult<()> {
        let mut v = vec![-10.; 4 * 4 * RAW_CHANNELS];
        v[RAW_CHANNELS] = 8.;
        v[2 * RAW_CHANNELS] = 9.;
        let raw = raw_from(v, 4);
        assert!(decode_grounded(raw.clone(), 0.9, 0.5, [1., 0.5], BoxKind::Object)?.is_empty());
        assert_eq!(decode_objects(raw, 0.9, 0.5, [4, 2])?.len(), 1);
        Ok(())
    }

    #[test]
    fn grounded_geometry_is_clipped_to_image_before_output() -> DetectionResult<()> {
        let mut v = vec![-10.; 4 * 4 * RAW_CHANNELS];
        v[RAW_CHANNELS] = 8.;
        v[RAW_CHANNELS + 2] = 100.;
        v[RAW_CHANNELS + 3] = 100.;
        let result = decode_grounded(raw_from(v, 4), 0.9, 0.5, [1., 0.5], BoxKind::Object)?;
        assert_eq!(result[0].canvas_box, [0., 0., 0.5, 1.]);
        Ok(())
    }

    #[test]
    fn grounded_diagnostic_separates_nms_from_each_kind_cap() -> DetectionResult<()> {
        let grid = 9;
        let mut values = vec![0.; grid * grid * RAW_CHANNELS];
        // An equal-score plateau is a peak at every site. Small disjoint boxes
        // survive NMS, so any remaining loss comes only from the deployed cap.
        for flat in 0..grid * grid {
            for kind in BoxKind::ALL {
                values[flat * RAW_CHANNELS + kind.centre_channel()] = 8.;
                for channel in kind.size_channels() {
                    values[flat * RAW_CHANNELS + channel] = 0.25;
                }
                for channel in kind.offset_channels() {
                    values[flat * RAW_CHANNELS + channel] = 0.5;
                }
            }
        }
        let raw = raw_from(values, grid);
        for (kind, cap) in [(BoxKind::Object, 64), (BoxKind::Text, 32)] {
            let before = decode_grounded_before_cap(raw.clone(), 0.9, 0.5, [1., 1.], kind)?;
            let deployed = decode_grounded(raw.clone(), 0.9, 0.5, [1., 1.], kind)?;
            assert_eq!(before.len(), 81);
            assert_eq!(deployed.len(), cap);
            for (a, b) in before.iter().take(cap).zip(deployed) {
                assert_eq!(a.cell, b.cell);
                assert_eq!(a.canvas_box, b.canvas_box);
                assert_eq!(a.score, b.score);
            }
        }
        assert!(decode_grounded_before_cap(raw, 0.9, 0.5, [0., 1.], BoxKind::Object).is_err());
        Ok(())
    }

    /// The frozen contract shape with every centre logit pushed far below the decode threshold, so a
    /// decode of an otherwise untouched tensor is empty unless a test raises a specific cell.
    fn quiet_raw(grid: usize) -> Tensor<B, 4> {
        let mut values = vec![0.0f32; grid * grid * RAW_CHANNELS];
        for flat in 0..grid * grid {
            for kind in BoxKind::ALL {
                values[flat * RAW_CHANNELS + kind.centre_channel()] = -12.0;
            }
        }
        raw_from(values, grid)
    }

    fn mask_cells(targets: &DetectionTargets<B>, grid: usize) -> Vec<(BoxKind, usize, usize)> {
        let mask = read(targets.positive_mask.clone());
        assert_eq!(mask.len(), KINDS * grid * grid, "positive mask extent");
        let mut cells = Vec::new();
        for kind in BoxKind::ALL {
            for row in 0..grid {
                for column in 0..grid {
                    if mask[kind.index() * grid * grid + row * grid + column] > 0.5 {
                        cells.push((kind, row, column));
                    }
                }
            }
        }
        cells
    }

    fn box_(canvas_box: [f32; 4], kind: BoxKind) -> BoxTarget {
        BoxTarget { canvas_box, kind }
    }

    #[test]
    fn text_padding_is_masked_before_peak_selection() -> DetectionResult<()> {
        let mut values = vec![0.2; 2 * 2 * RAW_CHANNELS];
        for row in values.chunks_exact_mut(RAW_CHANNELS) {
            row[0] = -10.;
            row[1] = -10.;
        }
        values[1] = 2.;
        values[RAW_CHANNELS + 1] = 8.;
        let decoded = decode_text(raw_from(values, 2), 0.5, 0.5, [1, 1])?;
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].kind, BoxKind::Text);
        assert_eq!(decoded[0].cell, [0, 0]);
        Ok(())
    }

    #[test]
    fn empty_targets_give_a_finite_loss_and_zero_positives() {
        let device = Default::default();
        let targets = encode_targets::<B>(&[], &square(), 8, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(targets.total_positives(), 0);
        assert_eq!(targets.object_centres, Vec::<usize>::new());
        assert_eq!(targets.text_centres, Vec::<usize>::new());
        assert_eq!(targets.collisions, 0);
        assert_eq!(targets.clipped, 0);
        assert_eq!(targets.valid_extent, [8, 8]);
        let zeros = Tensor::<B, 4>::zeros([1, 8, 8, RAW_CHANNELS], &device);
        let (loss, parts) = detection_loss(zeros, &targets, &DetectionConfig::default())
            .unwrap_or_else(|error| panic!("loss: {error}"));
        let value = scalar(loss);
        assert!(value.is_finite(), "loss {value} must be finite");
        assert!(value > 0.0, "an all-negative heatmap still costs something");
        // No positives means no regression term at all: the heat term is the all-negative sum.
        assert_eq!(parts.size, 0.0);
        assert_eq!(parts.offset, 0.0);
        assert_eq!(parts.positives, 0);
        assert!((parts.total - value).abs() <= 1e-12);
        // 2 kinds * 64 cells * (1 - 0.25) * 0.5^2 * ln 2, and nothing else.
        let expected = 2.0 * 64.0 * 0.75 * 0.25 * std::f64::consts::LN_2;
        assert!(
            (value - expected).abs() < 1e-5,
            "all-negative focal value {value} vs hand value {expected}"
        );
    }

    #[test]
    fn one_box_yields_exactly_one_positive() {
        let device = Default::default();
        // On an 8 grid: 0.25 * 8 = 2.0 and 0.375 * 8 = 3.0, so the centre is cell (2, 2).
        let targets = encode_targets::<B>(
            &[box_([0.25, 0.25, 0.375, 0.375], BoxKind::Object)],
            &square(),
            8,
            &device,
        )
        .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(targets.object_centres, vec![2 * 8 + 2]);
        assert_eq!(targets.text_centres, Vec::<usize>::new());
        assert_eq!(targets.total_positives(), 1);
        assert_eq!(targets.clipped, 0);
        assert_eq!(targets.collisions, 0);
        assert_eq!(mask_cells(&targets, 8), vec![(BoxKind::Object, 2, 2)]);
        // The box is 1x1 grid units centred at 2.5, so the offset target is (0.5, 0.5).
        let width_height = read(targets.width_height.clone());
        assert!((width_height[2 * 8 + 2] - 1.0).abs() < 1e-6);
        assert!((width_height[8 * 8 + 2 * 8 + 2] - 1.0).abs() < 1e-6);
        let offsets = read(targets.offsets.clone());
        assert!((offsets[2 * 8 + 2] - 0.5).abs() < 1e-6);
        assert!((offsets[8 * 8 + 2 * 8 + 2] - 0.5).abs() < 1e-6);
        // Every other cell of every channel stays zero: 1 + 1 + 0.5 + 0.5 survives.
        let magnitude: f32 = width_height
            .iter()
            .chain(offsets.iter())
            .map(|value| value.abs())
            .sum();
        assert!(
            (magnitude - 3.0).abs() < 1e-5,
            "unexpected non-zero targets: {magnitude}"
        );
    }

    #[test]
    fn two_non_overlapping_boxes_assign_two_cells() {
        let device = Default::default();
        let boxes = [
            box_([0.0, 0.0, 0.125, 0.125], BoxKind::Object),
            box_([0.5, 0.5, 0.75, 0.75], BoxKind::Object),
        ];
        let targets = encode_targets::<B>(&boxes, &square(), 8, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        // [0,0,1,1] is centred at 0.5 -> cell (0, 0); [4,4,6,6] is centred at 5 -> cell (5, 5).
        assert_eq!(targets.object_centres, vec![0, 5 * 8 + 5]);
        assert_eq!(targets.collisions, 0);
        assert_eq!(
            mask_cells(&targets, 8),
            vec![(BoxKind::Object, 0, 0), (BoxKind::Object, 5, 5)]
        );
        // Ascending flat indices, so `centres` is directly usable as a positive index list.
        assert!(
            targets
                .object_centres
                .windows(2)
                .all(|pair| pair[0] < pair[1])
        );
    }

    #[test]
    fn same_cell_collision_resolves_deterministically() {
        let device = Default::default();
        // Both boxes land in cell (1, 1) of the 8 grid; the second is centred exactly on the cell
        // centre (1.5, 1.5), so it is strictly closer and wins.
        let farther = box_([0.125, 0.125, 0.1875, 0.1875], BoxKind::Object);
        let nearer = box_([0.15625, 0.15625, 0.21875, 0.21875], BoxKind::Object);
        let forward = encode_targets::<B>(&[farther, nearer], &square(), 8, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(forward.object_centres, vec![8 + 1]);
        assert_eq!(forward.collisions, 1);
        // The nearer box is 0.5x0.5 grid units centred on the cell centre: offset (0.5, 0.5).
        let offsets = read(forward.offsets.clone());
        assert!((offsets[8 + 1] - 0.5).abs() < 1e-6);
        assert!((offsets[8 * 8 + 8 + 1] - 0.5).abs() < 1e-6);
        // Reversing the input keeps the same winner, so the result is order independent.
        let reversed = encode_targets::<B>(&[nearer, farther], &square(), 8, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(reversed.object_centres, forward.object_centres);
        assert_eq!(reversed.collisions, 1);
        let reversed_offsets = read(reversed.offsets.clone());
        assert!((reversed_offsets[8 + 1] - offsets[8 + 1]).abs() < 1e-6);
        // An exact tie keeps the earlier box: identical duplicates must not both survive.
        let tied = encode_targets::<B>(&[farther, farther], &square(), 8, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(tied.object_centres, vec![8 + 1]);
        assert_eq!(tied.collisions, 1);
        let tied_offsets = read(tied.offsets.clone());
        assert!((tied_offsets[8 + 1] - 0.25).abs() < 1e-6);
        assert_eq!(mask_cells(&tied, 8), vec![(BoxKind::Object, 1, 1)]);
    }

    #[test]
    fn cross_kind_same_cell_produces_two_positives() {
        let device = Default::default();
        let canvas = [0.15625, 0.15625, 0.21875, 0.21875];
        let boxes = [box_(canvas, BoxKind::Object), box_(canvas, BoxKind::Text)];
        let targets = encode_targets::<B>(&boxes, &square(), 8, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(targets.object_centres, vec![8 + 1]);
        assert_eq!(targets.text_centres, vec![8 + 1]);
        assert_eq!(targets.total_positives(), 2);
        assert_eq!(targets.collisions, 0, "cross-kind cells never collide");
        assert_eq!(
            mask_cells(&targets, 8),
            vec![(BoxKind::Object, 1, 1), (BoxKind::Text, 1, 1)]
        );
        // Both kinds carry the same geometry in their own channel pair.
        let width_height = read(targets.width_height.clone());
        for channel in 0..4 {
            assert!(
                (width_height[channel * 64 + 8 + 1] - 0.5).abs() < 1e-6,
                "channel {channel}"
            );
        }
    }

    #[test]
    fn boundary_boxes_clamp_to_the_valid_extent() {
        // A 512x384 letterbox: rows 48..64 are padding, so the valid extent is 48 rows.
        let geom = wide();
        let device = Default::default();
        let frame = LetterboxFrame::new(&geom)
            .and_then(|frame| frame.with_grid(64))
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(frame.valid, [48, 64]);
        // A box on the bottom image edge whose centre lands just inside the padding row: canvas y
        // centre 0.75005 = 48.0032 grid units, so `floor` is 48 and the cell is clipped to 47.
        let targets = encode_targets::<B>(
            &[box_([0.4, 0.7499, 0.5, 0.7502], BoxKind::Object)],
            &geom,
            64,
            &device,
        )
        .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(targets.valid_extent, [48, 64]);
        assert_eq!(targets.object_centres, vec![47 * 64 + 28]);
        assert_eq!(targets.clipped, 1);
        // The offset records the clip, so the moved cell is visible rather than silent: the y offset
        // is 48.0032 - 47 = 1.0032, i.e. outside [0, 1), which is exactly the evidence of a clip.
        let offsets = read(targets.offsets.clone());
        assert!((offsets[47 * 64 + 28] - 0.8).abs() < 1e-4, "{offsets:?}");
        assert!(
            (offsets[64 * 64 + 47 * 64 + 28] - 1.0032).abs() < 1e-4,
            "{offsets:?}"
        );
        // The pixel path cannot express the clipping box: canvas y 0.7502 lies in the padding, and
        // the 480-px source stops at canvas y 0.75. The deepest legal annotation is flush with the
        // source bottom edge: pixels y 448..480 -> canvas y 358.4..384 -> grid y 44.8..48, centre
        // 46.4, so cell 46 with offset 0.4 and no clip.
        let pixels = [256.0, 448.0, 320.0, 480.0];
        let grid_boxes =
            boxes_to_grid(&[pixels], &geom, 64).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(grid_boxes.len(), 1);
        assert_eq!([grid_boxes[0].row, grid_boxes[0].column], [46, 28]);
        assert!(!grid_boxes[0].clipped);
        assert!(
            (grid_boxes[0].offset[0] - 0.8).abs() < 1e-5,
            "{grid_boxes:?}"
        );
        assert!(
            (grid_boxes[0].offset[1] - 0.4).abs() < 1e-5,
            "{grid_boxes:?}"
        );
        // The canvas-fraction path reproduces that cell from the equivalent fractions.
        let flush = encode_targets::<B>(
            &[box_([0.4, 0.7, 0.5, 0.75], BoxKind::Object)],
            &geom,
            64,
            &device,
        )
        .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(flush.object_centres, vec![46 * 64 + 28]);
        assert_eq!(flush.clipped, 0);
        // Interior boxes are never clipped.
        let interior = encode_targets::<B>(
            &[box_([0.5, 0.5, 0.5625, 0.5625], BoxKind::Object)],
            &geom,
            64,
            &device,
        )
        .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(interior.clipped, 0);
        assert_eq!(interior.object_centres, vec![34 * 64 + 34]);
        // A box entirely in the padding has no image content to anchor to: typed error.
        let padding = encode_targets::<B>(
            &[box_([0.4, 0.8, 0.5, 0.9], BoxKind::Object)],
            &geom,
            64,
            &device,
        );
        assert!(matches!(padding, Err(DetectionError::Box { .. })));
        // A box whose top edge is still in the padding but which reaches the image also fails,
        // because it has no overlap at all with the image area.
        let above = encode_targets::<B>(
            &[box_([0.4, 0.9, 0.5, 0.95], BoxKind::Object)],
            &geom,
            64,
            &device,
        );
        assert!(matches!(above, Err(DetectionError::Box { .. })));
        // A box leaving the canvas is a typed error, not a clamp.
        let outside = encode_targets::<B>(
            &[box_([0.9, 0.1, 1.1, 0.2], BoxKind::Object)],
            &geom,
            64,
            &device,
        );
        assert!(matches!(outside, Err(DetectionError::Box { .. })));
        // A box the letterbox pushes past the source edge is rejected by the pixel path.
        assert!(matches!(
            boxes_to_grid(&[[600.0, 10.0, 700.0, 20.0]], &geom, 64),
            Err(DetectionError::Box { .. })
        ));
    }

    #[test]
    fn invalid_box_is_a_typed_error() {
        let device = Default::default();
        for (canvas, label) in [
            ([0.5, 0.5, 0.5, 0.75], "zero width"),
            ([0.5, 0.75, 0.25, 0.5], "inverted x"),
            ([0.5, 0.5, 0.75, 0.5], "zero height"),
            ([f32::NAN, 0.0, 0.25, 0.25], "nan"),
            ([-0.25, 0.0, 0.25, 0.25], "negative"),
        ] {
            let outcome =
                encode_targets::<B>(&[box_(canvas, BoxKind::Object)], &square(), 8, &device);
            assert!(
                matches!(outcome, Err(DetectionError::Box { index: 0, .. })),
                "{label} must be a typed box error"
            );
        }
        // Invalid dimensions: zero grid, non-divisor grid, zero letterbox extent, bad ratio.
        assert!(matches!(
            encode_targets::<B>(&[], &square(), 0, &device),
            Err(DetectionError::Grid { grid: 0 })
        ));
        assert!(matches!(
            encode_targets::<B>(&[], &square(), 7, &device),
            Err(DetectionError::Grid { grid: 7 })
        ));
        assert!(matches!(
            boxes_to_grid(&[[0.0, 0.0, 1.0, 1.0]], &square(), 7),
            Err(DetectionError::Grid { grid: 7 })
        ));
        let zero_extent = PreprocessGeometry {
            source_width: 512,
            source_height: 512,
            width: 0,
            height: 512,
            ratio: 1.0,
        };
        assert!(matches!(
            encode_targets::<B>(&[], &zero_extent, 8, &device),
            Err(DetectionError::Geometry(_))
        ));
        let bad_ratio = PreprocessGeometry {
            source_width: 512,
            source_height: 512,
            width: 512,
            height: 512,
            ratio: f64::NAN,
        };
        assert!(matches!(
            encode_targets::<B>(&[], &bad_ratio, 8, &device),
            Err(DetectionError::Geometry(_))
        ));
        let oversized = PreprocessGeometry {
            source_width: 512,
            source_height: 512,
            width: 1024,
            height: 512,
            ratio: 1.0,
        };
        assert!(matches!(
            encode_targets::<B>(&[], &oversized, 8, &device),
            Err(DetectionError::Geometry(_))
        ));
        assert!(matches!(
            boxes_to_grid(&[[0.0, 0.0, 0.0, 1.0]], &square(), 8),
            Err(DetectionError::Box { index: 0, .. })
        ));
        assert!(matches!(
            BoxTarget::from_pixels([0.0, 0.0, 0.0, 10.0], BoxKind::Object, &square()),
            Err(DetectionError::Box { index: 0, .. })
        ));
    }

    #[test]
    fn pixel_and_canvas_paths_agree_under_a_tall_letterbox() {
        // 390x844 letterboxed to 237x512: the resize ratio is not the letterbox ratio because both
        // sides are rounded independently, which is exactly the case a naive scale gets wrong.
        let geom = tall();
        let device = Default::default();
        let pixels = [
            [10.0f32, 100.0, 200.0, 300.0],
            [0.0, 0.0, 390.0, 844.0],
            [100.0, 400.0, 140.0, 460.0],
        ];
        let grid_boxes =
            boxes_to_grid(&pixels, &geom, 64).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(grid_boxes.len(), pixels.len());
        for (index, pixel_box) in pixels.iter().enumerate() {
            let target = BoxTarget::from_pixels(*pixel_box, BoxKind::Object, &geom)
                .unwrap_or_else(|error| panic!("{error}"));
            let targets = encode_targets::<B>(&[target], &geom, 64, &device)
                .unwrap_or_else(|error| panic!("{error}"));
            let grid_box = grid_boxes[index];
            assert_eq!(
                targets.object_centres,
                vec![grid_box.row * 64 + grid_box.column],
                "box {index}"
            );
        }
        // The whole image covers the whole valid extent: 64 rows and ceil(237 / 8) = 30 columns.
        let whole = BoxTarget::from_pixels([0.0, 0.0, 390.0, 844.0], BoxKind::Object, &geom)
            .unwrap_or_else(|error| panic!("{error}"));
        let targets = encode_targets::<B>(&[whole], &geom, 64, &device)
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(targets.valid_extent, [64, 30]);
        assert_eq!(targets.object_centres, vec![32 * 64 + 14]);
        assert_eq!(targets.clipped, 0);
    }

    /// Independent `f64` re-implementation of the documented loss, straight from the formula.
    fn reference_loss(
        raw: &[f32],
        targets: &DetectionTargets<B>,
        grid: usize,
        cfg: &DetectionConfig,
    ) -> f64 {
        let mask = read(targets.positive_mask.clone());
        let width_height = read(targets.width_height.clone());
        let offsets = read(targets.offsets.clone());
        let mut total = 0.0f64;
        for kind in BoxKind::ALL {
            let channel = kind.index();
            let positives = (0..grid * grid)
                .filter(|flat| mask[channel * grid * grid + flat] > 0.5)
                .count();
            let mut focal = 0.0f64;
            for flat in 0..grid * grid {
                let logit = f64::from(raw[flat * RAW_CHANNELS + channel]);
                let probability = 1.0 / (1.0 + (-logit).exp());
                let log_positive = -((-logit).exp()).ln_1p();
                let log_negative = -(logit.exp()).ln_1p();
                let heat = f64::from(mask[channel * grid * grid + flat]);
                let alpha = f64::from(cfg.focal_alpha);
                let gamma = f64::from(cfg.focal_gamma);
                focal += heat * alpha * (1.0 - probability).powf(gamma) * -log_positive;
                focal += (1.0 - heat) * (1.0 - alpha) * probability.powf(gamma) * -log_negative;
            }
            let mut size = 0.0f64;
            let mut offset = 0.0f64;
            for flat in 0..grid * grid {
                if mask[channel * grid * grid + flat] <= 0.5 {
                    continue;
                }
                for component in 0..2 {
                    let predicted =
                        f64::from(raw[flat * RAW_CHANNELS + 2 + 2 * channel + component]).abs();
                    let expected =
                        f64::from(width_height[(2 * channel + component) * grid * grid + flat]);
                    size += smooth_l1(predicted, expected);
                    let predicted_offset =
                        f64::from(raw[flat * RAW_CHANNELS + 6 + 2 * channel + component]);
                    let expected_offset =
                        f64::from(offsets[(2 * channel + component) * grid * grid + flat]);
                    offset += smooth_l1(predicted_offset, expected_offset);
                }
            }
            let heat_count = positives.max(1) as f64;
            let element_count = (2 * positives).max(1) as f64;
            let weight = match kind {
                BoxKind::Object => f64::from(cfg.object_weight),
                BoxKind::Text => f64::from(cfg.text_weight),
            };
            total += weight
                * (focal / heat_count
                    + f64::from(cfg.size_weight) * size / element_count
                    + f64::from(cfg.offset_weight) * offset / element_count);
        }
        total
    }

    fn smooth_l1(predicted: f64, expected: f64) -> f64 {
        let beta = f64::from(SMOOTH_L1_BETA);
        let difference = (predicted - expected).abs();
        if difference < beta {
            0.5 * difference * difference / beta
        } else {
            difference - 0.5 * beta
        }
    }

    #[test]
    fn hand_computed_single_box_loss_matches_the_hand_value() {
        // Grid 2, square letterbox, all-zero raw logits, one object box in cell (0, 0) and no text
        // box at all, so the empty-kind path is part of the hand value.
        // With alpha = 0.25, gamma = 2, beta = 1, P_object = 1, P_text = 0, ln2 =
        // 0.6931471805599453:
        //   p = 0.5, box size 0.5 x 0.5 grid units, centre (0.5, 0.5) in cell (0, 0)
        //   object focal = 0.25 * 0.25 * ln2 + 3 * 0.75 * 0.25 * ln2 = 0.4332169878499658
        //   text focal   = 4 * 0.75 * 0.25 * ln2                     = 0.5198603854199589
        //   size mean    = [smooth_l1(0, .5) + smooth_l1(0, .5)] / 2  = 0.125
        //   offset mean  = [smooth_l1(0, .5) + smooth_l1(0, .5)] / 2  = 0.125
        //     (smooth_l1(d) = 0.5 d^2 for |d| < 1, so smooth_l1(0.5) = 0.125)
        //   total        = 0.9530773732699247 + 0.125 + 0.125 = 1.2030773732699247
        let device = Default::default();
        let targets = encode_targets::<B>(
            &[box_([0.125, 0.125, 0.375, 0.375], BoxKind::Object)],
            &square(),
            2,
            &device,
        )
        .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(targets.object_centres, vec![0]);
        assert_eq!(targets.text_centres, Vec::<usize>::new());
        let cfg = DetectionConfig::default();
        let zeros = Tensor::<B, 4>::zeros([1, 2, 2, RAW_CHANNELS], &device);
        let (loss, parts) =
            detection_loss(zeros, &targets, &cfg).unwrap_or_else(|error| panic!("loss: {error}"));
        let value = scalar(loss);
        let expected = 1.203_077_373_269_924_7f64;
        assert!(
            (value - expected).abs() <= 1e-6,
            "loss {value} differs from the hand value {expected} by {}",
            (value - expected).abs()
        );
        assert!((parts.total - expected).abs() <= 1e-6);
        assert!(
            (parts.focal - 0.953_077_373_269_924_7).abs() <= 1e-6,
            "{parts:?}"
        );
        assert!((parts.size - 0.125).abs() <= 1e-6, "{parts:?}");
        assert!((parts.offset - 0.125).abs() <= 1e-6, "{parts:?}");
        assert!(
            (parts.object_focal - 0.433_216_987_849_965_8).abs() <= 1e-6,
            "{parts:?}"
        );
        assert!(
            (parts.text_focal - 0.519_860_385_419_958_9).abs() <= 1e-6,
            "{parts:?}"
        );
        assert_eq!(parts.positives, 1);
    }

    #[test]
    fn hand_computed_two_box_loss_matches_the_closed_form() {
        // Grid 2, square letterbox, all-zero raw logits, one object box on cell (0, 0) and one text
        // box on cell (1, 1), so each kind has exactly one positive of its four cells and every term
        // is closed-form.
        //
        // On the 2 grid a canvas box [0.0, 0.0, 0.25, 0.25] is [0, 0, 0.5, 0.5] grid units: centre
        // (0.25, 0.25) -> cell (0, 0), size 0.5 x 0.5, offset (0.25, 0.25). With alpha = 0.25,
        // gamma = 2, beta = 1, p = 0.5, ln2 = 0.6931471805599453:
        //   focal (per kind, 1 positive of 4 cells)
        //     = [0.25 * 0.25 * ln2 + 3 * 0.75 * 0.25 * ln2] / 1     = 0.4332169878499658
        //   size   = [smooth_l1(0.5) + smooth_l1(0.5)] / 2          = 0.125
        //   offset = [smooth_l1(0.25) + smooth_l1(0.25)] / 2        = 0.03125
        //   total  = (0.4332169878499658 + 0.125 + 0.03125) * 2     = 1.1789339756999316
        let device = Default::default();
        let boxes = [
            box_([0.0, 0.0, 0.25, 0.25], BoxKind::Object),
            box_([0.5, 0.5, 0.75, 0.75], BoxKind::Text),
        ];
        let targets = encode_targets::<B>(&boxes, &square(), 2, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(targets.object_centres, vec![0]);
        assert_eq!(targets.text_centres, vec![3]);
        assert_eq!(targets.collisions, 0);
        let cfg = DetectionConfig::default();
        let zeros = Tensor::<B, 4>::zeros([1, 2, 2, RAW_CHANNELS], &device);
        let (loss, parts) =
            detection_loss(zeros, &targets, &cfg).unwrap_or_else(|error| panic!("loss: {error}"));
        let value = scalar(loss);
        let expected = 1.178_933_975_699_931_6f64;
        assert!(
            (value - expected).abs() <= 1e-6,
            "two-box loss {value} differs from the closed form {expected} by {}",
            (value - expected).abs()
        );
        // Each part is checked separately, so a cancellation between terms cannot hide an error.
        assert!(
            (parts.object_focal - 0.433_216_987_849_965_8).abs() <= 1e-6,
            "{parts:?}"
        );
        assert!(
            (parts.text_focal - 0.433_216_987_849_965_8).abs() <= 1e-6,
            "{parts:?}"
        );
        assert!((parts.size - 0.25).abs() <= 1e-6, "{parts:?}");
        assert!((parts.offset - 0.0625).abs() <= 1e-6, "{parts:?}");
        assert!(
            (parts.focal - 0.866_433_975_699_931_5).abs() <= 1e-6,
            "{parts:?}"
        );
        assert_eq!(parts.positives, 2);
        assert_eq!(parts.object_positives, 1);
        assert_eq!(parts.text_positives, 1);
    }

    #[test]
    fn two_box_loss_matches_an_independent_f64_evaluation() {
        let device = Default::default();
        let grid = 4;
        // One object box centred in cell (0, 0) and one text box centred in cell (2, 3).
        let boxes = [
            box_([0.0, 0.0, 0.0625, 0.0625], BoxKind::Object),
            box_([0.546875, 0.3125, 0.671875, 0.4375], BoxKind::Text),
        ];
        let targets = encode_targets::<B>(&boxes, &square(), grid, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(targets.object_centres, vec![0]);
        // The text box centre is (0.609375, 0.375) canvas = (2.4375, 1.5) grid units -> cell (1, 2).
        assert_eq!(targets.text_centres, vec![grid + 2]);
        // A fixed, non-trivial field: distinct values on every channel and cell.
        let mut values = Vec::with_capacity(grid * grid * RAW_CHANNELS);
        for flat in 0..grid * grid {
            for channel in 0..RAW_CHANNELS {
                values.push(((flat * 7 + channel * 3) as f32 * 0.11).sin() * 0.6);
            }
        }
        let cfg = DetectionConfig::default();
        let (loss, parts) = detection_loss(raw_from(values.clone(), grid), &targets, &cfg)
            .unwrap_or_else(|error| panic!("loss: {error}"));
        let value = scalar(loss);
        let expected = reference_loss(&values, &targets, grid, &cfg);
        assert!(
            (value - expected).abs() <= 1e-6,
            "loss {value} differs from the independent value {expected} by {}",
            (value - expected).abs()
        );
        assert!((parts.total - expected).abs() <= 1e-6);
        // The reported parts recompose into the total.
        assert!(
            (parts.focal + parts.size + parts.offset - parts.total).abs() <= 1e-5,
            "{parts:?}"
        );
        assert_eq!(parts.positives, 2);
        assert!(parts.size > 0.0 && parts.offset > 0.0);
        // Weights are honoured: doubling the text weight adds exactly the text share.
        let doubled = DetectionConfig {
            text_weight: 2.0,
            ..cfg
        };
        let (_, weighted) = detection_loss(raw_from(values, grid), &targets, &doubled)
            .unwrap_or_else(|error| panic!("loss: {error}"));
        let text_share = 1.0 - parts.object_focal / parts.focal;
        assert!(text_share > 0.0 && text_share < 1.0, "{text_share}");
        assert!(
            (weighted.focal - parts.focal * (1.0 + text_share)).abs() <= 1e-5,
            "{weighted:?} vs {parts:?}"
        );
    }

    #[test]
    fn loss_is_finite_and_gradients_reach_positives_only() {
        let device = Default::default();
        let grid = 8;
        // Two boxes of different kinds on the frozen [1,8,8,10] contract shape.
        let boxes = [
            box_([0.0625, 0.0625, 0.1875, 0.1875], BoxKind::Object),
            box_([0.4375, 0.5625, 0.5625, 0.6875], BoxKind::Text),
        ];
        let targets = encode_targets::<A>(&boxes, &square(), grid, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(targets.object_centres, vec![8 + 1]);
        assert_eq!(targets.text_centres, vec![5 * 8 + 4]);
        let mut values = vec![0.0f32; grid * grid * RAW_CHANNELS];
        for flat in 0..grid * grid {
            for channel in 0..RAW_CHANNELS {
                values[flat * RAW_CHANNELS + channel] =
                    ((flat * 5 + channel) as f32 * 0.07).cos() * 0.4;
            }
        }
        let raw = Tensor::<A, 4>::from_data(
            TensorData::new(values, [1, grid, grid, RAW_CHANNELS]),
            &device,
        )
        .require_grad();
        let cfg = DetectionConfig::default();
        let (loss, parts) = detection_loss(raw.clone(), &targets, &cfg)
            .unwrap_or_else(|error| panic!("loss: {error}"));
        assert!(parts.total.is_finite(), "{parts:?}");
        let gradients = loss.backward();
        let gradient = read_values(
            raw.grad(&gradients)
                .unwrap_or_else(|| panic!("no gradient reached the raw output")),
        )
        .unwrap_or_else(|error| panic!("gradient read: {error}"));
        assert_eq!(gradient.len(), grid * grid * RAW_CHANNELS);
        assert!(
            gradient.iter().all(|value| value.is_finite()),
            "every gradient entry must be finite"
        );
        let positives: Vec<usize> = targets
            .object_centres
            .iter()
            .chain(&targets.text_centres)
            .copied()
            .collect();
        for kind in BoxKind::ALL {
            let owned = targets.centres(kind).to_vec();
            let other = match kind {
                BoxKind::Object => BoxKind::Text,
                BoxKind::Text => BoxKind::Object,
            };
            // Regression channels: nonzero at this kind's positives, exactly zero everywhere else.
            for flat in 0..grid * grid {
                let is_positive = owned.contains(&flat);
                for channel in kind
                    .size_channels()
                    .into_iter()
                    .chain(kind.offset_channels())
                {
                    let value = gradient[flat * RAW_CHANNELS + channel];
                    if is_positive {
                        assert!(
                            value != 0.0,
                            "{} channel {channel} at positive cell {flat} has no gradient",
                            kind.name()
                        );
                    } else {
                        assert_eq!(
                            value,
                            0.0,
                            "{} channel {channel} at negative cell {flat} must not move",
                            kind.name()
                        );
                    }
                }
                // The other kind's regression channels never move at this kind's positives.
                if is_positive {
                    for channel in other
                        .size_channels()
                        .into_iter()
                        .chain(other.offset_channels())
                    {
                        assert_eq!(
                            gradient[flat * RAW_CHANNELS + channel],
                            0.0,
                            "a {} positive must not move {} channel {channel}",
                            kind.name(),
                            other.name()
                        );
                    }
                }
            }
            // Centre channels: nonzero at the positives, with the sign that raises the logit.
            for flat in targets.centres(kind) {
                let value = gradient[flat * RAW_CHANNELS + kind.centre_channel()];
                assert!(
                    value < 0.0,
                    "{} positive centre gradient {value} must be negative",
                    kind.name()
                );
            }
            // Centre channels also move at negatives, with the opposite sign: the focal negative
            // term is what teaches the model to say "nothing here". A centre head that could not
            // learn from empty cells would not be a heatmap loss.
            let negative = (0..grid * grid)
                .find(|flat| !positives.contains(flat))
                .unwrap_or_else(|| panic!("no negative cell"));
            assert!(
                gradient[negative * RAW_CHANNELS + kind.centre_channel()] > 0.0,
                "{} negative centre gradient must be positive",
                kind.name()
            );
        }
        // With alpha = 1 the negative term carries zero weight, so centre gradients at negatives are
        // exactly zero: the requested "zero on negatives" property holds at alpha = 1, and at the
        // default alpha it deliberately does not, because the negative term is the heatmap signal.
        let raw = Tensor::<A, 4>::from_data(
            TensorData::new(
                vec![0.25f32; grid * grid * RAW_CHANNELS],
                [1, grid, grid, RAW_CHANNELS],
            ),
            &device,
        )
        .require_grad();
        let (loss, _) = detection_loss(
            raw.clone(),
            &targets,
            &DetectionConfig {
                focal_alpha: 1.0,
                ..DetectionConfig::default()
            },
        )
        .unwrap_or_else(|error| panic!("loss: {error}"));
        let gradients = loss.backward();
        let gradient = read_values(
            raw.grad(&gradients)
                .unwrap_or_else(|| panic!("no gradient reached the raw output")),
        )
        .unwrap_or_else(|error| panic!("gradient read: {error}"));
        for kind in BoxKind::ALL {
            for flat in 0..grid * grid {
                if targets.centres(kind).contains(&flat) {
                    continue;
                }
                assert_eq!(
                    gradient[flat * RAW_CHANNELS + kind.centre_channel()],
                    0.0,
                    "alpha = 1 must zero the {} negative centre gradient at {flat}",
                    kind.name()
                );
            }
        }
    }

    #[test]
    fn decode_reproduces_the_encoded_box() {
        let device = Default::default();
        let grid = 8;
        let target = box_([0.25, 0.125, 0.5, 0.375], BoxKind::Object);
        let targets = encode_targets::<B>(&[target], &square(), grid, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        let width_height = read(targets.width_height.clone());
        let offsets = read(targets.offsets.clone());
        let flat = targets.object_centres[0];
        let [row, column] = [flat / grid, flat % grid];
        let mut values = vec![0.0f32; grid * grid * RAW_CHANNELS];
        for index in 0..grid * grid {
            values[index * RAW_CHANNELS] = -12.0;
            values[index * RAW_CHANNELS + 1] = -12.0;
        }
        // A strong object centre logit so the candidate survives the default threshold.
        values[flat * RAW_CHANNELS] = 12.0;
        for component in 0..2 {
            values[flat * RAW_CHANNELS + 2 + component] =
                width_height[component * grid * grid + flat];
            values[flat * RAW_CHANNELS + 6 + component] = offsets[component * grid * grid + flat];
        }
        let decoded = decode::<B>(raw_from(values, grid), &DetectionConfig::default())
            .unwrap_or_else(|error| panic!("decode: {error}"));
        assert_eq!(decoded.len(), 1, "{decoded:?}");
        assert_eq!(decoded[0].kind, BoxKind::Object);
        assert_eq!(decoded[0].cell, [row, column]);
        for (component, expected) in target.canvas_box.iter().enumerate() {
            assert!(
                (decoded[0].canvas_box[component] - expected).abs() < 1e-6,
                "component {component}: {} vs {expected}",
                decoded[0].canvas_box[component]
            );
        }
        assert!(decoded[0].score > 0.99);
        // All-negative raw decodes to nothing at the default threshold.
        let quiet = decode::<B>(quiet_raw(grid), &DetectionConfig::default())
            .unwrap_or_else(|error| panic!("decode: {error}"));
        assert!(quiet.is_empty());
        // A low threshold makes a uniform 0.5 heat a candidate everywhere; the caps bound the result.
        let dense = decode_with_confidence(
            Tensor::<B, 4>::zeros([1, grid, grid, RAW_CHANNELS], &device),
            0.1,
            0.5,
        )
        .unwrap_or_else(|error| panic!("decode: {error}"));
        assert!(!dense.is_empty());
        assert!(dense.len() <= OBJECT_CANDIDATE_LIMIT + TEXT_CANDIDATE_LIMIT);
        // Non-square or mis-shaped raw grids are typed errors, never reinterpreted.
        assert!(matches!(
            decode::<B>(
                Tensor::<B, 4>::zeros([1, 4, 8, RAW_CHANNELS], &device),
                &DetectionConfig::default()
            ),
            Err(DetectionError::Shape { .. })
        ));
        assert!(matches!(
            decode::<B>(
                Tensor::<B, 4>::zeros([1, 8, 8, RAW_CHANNELS - 1], &device),
                &DetectionConfig::default()
            ),
            Err(DetectionError::Shape { .. })
        ));
        assert!(matches!(
            decode::<B>(
                Tensor::<B, 4>::zeros([1, 8, 8, RAW_CHANNELS], &device),
                &DetectionConfig {
                    iou_threshold: 2.0,
                    ..DetectionConfig::default()
                }
            ),
            Err(DetectionError::Config { .. })
        ));
    }

    #[test]
    fn regression_terms_behave_like_smooth_l1() {
        let device = Default::default();
        let grid = 8;
        // [1, 1, 3, 3] on the 8 grid: centre (2, 2) is a cell corner, so the offset target is
        // exactly (0, 0) and the size target is exactly (2, 2).
        let targets = encode_targets::<B>(
            &[box_([0.125, 0.125, 0.375, 0.375], BoxKind::Object)],
            &square(),
            grid,
            &device,
        )
        .unwrap_or_else(|error| panic!("encode: {error}"));
        assert_eq!(targets.object_centres, vec![2 * 8 + 2]);
        let mut perfect = vec![0.0f32; grid * grid * RAW_CHANNELS];
        perfect[(2 * 8 + 2) * RAW_CHANNELS + 2] = 2.0;
        perfect[(2 * 8 + 2) * RAW_CHANNELS + 3] = 2.0;
        let (_, fine) = detection_loss(
            raw_from(perfect, grid),
            &targets,
            &DetectionConfig::default(),
        )
        .unwrap_or_else(|error| panic!("loss: {error}"));
        assert_eq!(fine.size, 0.0);
        assert_eq!(fine.offset, 0.0);
        assert!(fine.focal > 0.0);
        // A one-unit size error sits exactly on the quadratic/linear boundary: 0.5 per channel.
        let mut wrong = vec![0.0f32; grid * grid * RAW_CHANNELS];
        wrong[(2 * 8 + 2) * RAW_CHANNELS + 2] = 3.0;
        wrong[(2 * 8 + 2) * RAW_CHANNELS + 3] = 3.0;
        let (_, error) = detection_loss(
            raw_from(wrong.clone(), grid),
            &targets,
            &DetectionConfig::default(),
        )
        .unwrap_or_else(|error| panic!("loss: {error}"));
        assert!((error.size - 0.5).abs() < 1e-6, "{error:?}");
        // Linear beyond beta: d = 3 gives 3 - 0.5 = 2.5 per channel.
        wrong[(2 * 8 + 2) * RAW_CHANNELS + 2] = 5.0;
        wrong[(2 * 8 + 2) * RAW_CHANNELS + 3] = 5.0;
        let (_, far) = detection_loss(raw_from(wrong, grid), &targets, &DetectionConfig::default())
            .unwrap_or_else(|error| panic!("loss: {error}"));
        assert!((far.size - 2.5).abs() < 1e-6, "{far:?}");
        assert!(far.size.is_finite());
        // A nonzero offset error costs the offset term only.
        let mut shifted = vec![0.0f32; grid * grid * RAW_CHANNELS];
        shifted[(2 * 8 + 2) * RAW_CHANNELS + 2] = 2.0;
        shifted[(2 * 8 + 2) * RAW_CHANNELS + 3] = 2.0;
        shifted[(2 * 8 + 2) * RAW_CHANNELS + 6] = 0.5;
        let (_, shift) = detection_loss(
            raw_from(shifted, grid),
            &targets,
            &DetectionConfig::default(),
        )
        .unwrap_or_else(|error| panic!("loss: {error}"));
        assert_eq!(shift.size, 0.0);
        assert!((shift.offset - 0.0625).abs() < 1e-6, "{shift:?}");
    }

    fn detected(canvas_box: [f32; 4], score: f32, kind: BoxKind) -> DetectedBox {
        DetectedBox {
            canvas_box,
            score,
            kind,
            cell: [0, 0],
        }
    }

    #[test]
    fn evaluate_on_a_perfect_prediction_gives_unit_scores() {
        let truth = [
            detected([0.1, 0.1, 0.2, 0.2], 1.0, BoxKind::Object),
            detected([0.5, 0.5, 0.6, 0.7], 1.0, BoxKind::Text),
        ];
        let metrics = evaluate(&truth, &truth, 0.5);
        assert_eq!(metrics.true_positives, 2);
        assert_eq!(metrics.false_positives, 0);
        assert_eq!(metrics.false_negatives, 0);
        assert_eq!(metrics.precision, 1.0);
        assert_eq!(metrics.recall, 1.0);
        assert_eq!(metrics.f1, 1.0);
        assert_eq!(metrics.mean_average_precision, 1.0);
        assert_eq!(metrics.object.average_precision, 1.0);
        assert_eq!(metrics.text.average_precision, 1.0);
        assert_eq!(metrics.iou_threshold, 0.5);
        // A cross-kind pair with identical geometry never matches.
        let cross = evaluate(
            &[detected([0.1, 0.1, 0.2, 0.2], 0.9, BoxKind::Text)],
            &truth[..1],
            0.5,
        );
        assert_eq!(cross.true_positives, 0);
        assert_eq!(cross.false_positives, 1);
        assert_eq!(cross.false_negatives, 1);
        assert_eq!(cross.precision, 0.0);
        assert_eq!(cross.mean_average_precision, 0.0);
    }

    #[test]
    fn evaluate_on_a_disjoint_prediction_gives_zero() {
        let truth = [detected([0.1, 0.1, 0.2, 0.2], 1.0, BoxKind::Object)];
        let predicted = [detected([0.6, 0.6, 0.8, 0.8], 0.9, BoxKind::Object)];
        assert_eq!(
            intersection_over_union(truth[0].canvas_box, predicted[0].canvas_box),
            0.0
        );
        let metrics = evaluate(&predicted, &truth, 0.5);
        assert_eq!(metrics.true_positives, 0);
        assert_eq!(metrics.false_positives, 1);
        assert_eq!(metrics.false_negatives, 1);
        assert_eq!(metrics.precision, 0.0);
        assert_eq!(metrics.recall, 0.0);
        assert_eq!(metrics.f1, 0.0);
        assert_eq!(metrics.mean_average_precision, 0.0);
        // Disjoint boxes cannot match at any IoU requirement, even the loosest legal one.
        assert_eq!(evaluate(&predicted, &truth, 1e-6).true_positives, 0);
        // An empty prediction is zero precision, zero recall, zero mAP.
        let empty = evaluate(&[], &truth, 0.5);
        assert_eq!(empty.precision, 0.0);
        assert_eq!(empty.recall, 0.0);
        assert_eq!(empty.false_negatives, 1);
        assert_eq!(empty.mean_average_precision, 0.0);
        // No truth and no prediction at all: everything is zero and nothing divides by zero.
        let nothing = evaluate(&[], &[], 0.5);
        assert_eq!(nothing.precision, 0.0);
        assert_eq!(nothing.recall, 0.0);
        assert_eq!(nothing.f1, 0.0);
        assert_eq!(nothing.mean_average_precision, 0.0);
        // A zero-area box has zero IoU with everything.
        assert_eq!(
            intersection_over_union([0.1, 0.1, 0.1, 0.2], [0.0, 0.0, 1.0, 1.0]),
            0.0
        );
    }

    #[test]
    fn mean_average_precision_matches_a_hand_computed_three_box_ranking() {
        let truth = [
            detected([0.0, 0.0, 0.1, 0.1], 1.0, BoxKind::Object),
            detected([0.3, 0.3, 0.4, 0.4], 1.0, BoxKind::Object),
            detected([0.6, 0.6, 0.7, 0.7], 1.0, BoxKind::Object),
        ];
        // Ranks 1 and 2 match, rank 3 is a false positive, truth box 3 is never found:
        //   rank 1: tp=1 fp=0 -> p=1.0   r=1/3
        //   rank 2: tp=2 fp=0 -> p=1.0   r=2/3
        //   rank 3: tp=2 fp=1 -> p=2/3   r=2/3
        // 11-point interpolation: recall 0.0 .. 0.6 is reached with max precision 1.0; recall
        // 0.7 .. 1.0 is never reached. AP = 7 / 11.
        let predicted = [
            detected([0.0, 0.0, 0.1, 0.1], 0.9, BoxKind::Object),
            detected([0.3, 0.3, 0.4, 0.4], 0.8, BoxKind::Object),
            detected([0.9, 0.9, 0.95, 0.95], 0.7, BoxKind::Object),
        ];
        let metrics = evaluate(&predicted, &truth, 0.5);
        assert_eq!(metrics.object.truth, 3);
        assert_eq!(metrics.object.predicted, 3);
        assert_eq!(metrics.object.true_positives, 2);
        assert_eq!(metrics.object.false_positives, 1);
        assert_eq!(metrics.object.false_negatives, 1);
        assert!((metrics.object.precision - 2.0 / 3.0).abs() < 1e-12);
        assert!((metrics.object.recall - 2.0 / 3.0).abs() < 1e-12);
        assert!((metrics.object.f1 - 2.0 / 3.0).abs() < 1e-12);
        assert!(
            (metrics.object.average_precision - 7.0 / 11.0).abs() < 1e-12,
            "{}",
            metrics.object.average_precision
        );
        // Only the object kind has truth, so the mean over kinds is the object AP.
        assert!((metrics.mean_average_precision - 7.0 / 11.0).abs() < 1e-12);
        assert_eq!(metrics.text.truth, 0);
        assert_eq!(metrics.text.average_precision, 0.0);
        // Adding a text pair averages two kinds instead of one.
        let mut predicted = predicted.to_vec();
        predicted.push(detected([0.2, 0.2, 0.3, 0.3], 0.95, BoxKind::Text));
        let mut truth = truth.to_vec();
        truth.push(detected([0.2, 0.2, 0.3, 0.3], 1.0, BoxKind::Text));
        let with_text = evaluate(&predicted, &truth, 0.5);
        assert_eq!(with_text.text.average_precision, 1.0);
        assert_eq!(with_text.text.true_positives, 1);
        assert!((with_text.mean_average_precision - (7.0 / 11.0 + 1.0) / 2.0).abs() < 1e-12);
    }

    #[test]
    fn config_and_shape_failures_are_typed() {
        let device = Default::default();
        let targets = encode_targets::<B>(&[], &square(), 8, &device)
            .unwrap_or_else(|error| panic!("encode: {error}"));
        for broken in [
            DetectionConfig {
                object_weight: -1.0,
                ..DetectionConfig::default()
            },
            DetectionConfig {
                text_weight: f32::NAN,
                ..DetectionConfig::default()
            },
            DetectionConfig {
                focal_alpha: 1.5,
                ..DetectionConfig::default()
            },
            DetectionConfig {
                focal_gamma: -2.0,
                ..DetectionConfig::default()
            },
            DetectionConfig {
                iou_threshold: 0.0,
                ..DetectionConfig::default()
            },
        ] {
            assert!(matches!(
                detection_loss(quiet_raw(8), &targets, &broken),
                Err(DetectionError::Config { .. })
            ));
            assert!(broken.validate().is_err());
        }
        assert!(DetectionConfig::default().validate().is_ok());
        assert!(matches!(
            detection_loss(
                Tensor::<B, 4>::zeros([1, 8, 8, RAW_CHANNELS + 1], &device),
                &targets,
                &DetectionConfig::default()
            ),
            Err(DetectionError::Shape { .. })
        ));
        assert!(matches!(
            detection_loss(
                Tensor::<B, 4>::zeros([1, 4, 8, RAW_CHANNELS], &device),
                &targets,
                &DetectionConfig::default()
            ),
            Err(DetectionError::Shape { .. })
        ));
        // Focal alpha and gamma are honoured, not decorative. On an empty image with all-zero
        // logits only the negative term contributes, at p = 0.5, so the heat term is exactly
        // `2 * 64 * (1 - alpha) * p^gamma * ln 2`: gamma = 0 multiplies it by 4 and alpha = 0.5 by
        // 2/3.
        let zeros = || Tensor::<B, 4>::zeros([1, 8, 8, RAW_CHANNELS], &device);
        let (_, focused) = detection_loss(zeros(), &targets, &DetectionConfig::default())
            .unwrap_or_else(|error| panic!("loss: {error}"));
        let (_, flat_focus) = detection_loss(
            zeros(),
            &targets,
            &DetectionConfig {
                focal_gamma: 0.0,
                ..DetectionConfig::default()
            },
        )
        .unwrap_or_else(|error| panic!("loss: {error}"));
        assert!(
            (flat_focus.focal - focused.focal * 4.0).abs() < 1e-5,
            "gamma = 0 must remove the p^2 focusing: {flat_focus:?} vs {focused:?}"
        );
        let (_, balanced) = detection_loss(
            zeros(),
            &targets,
            &DetectionConfig {
                focal_alpha: 0.5,
                ..DetectionConfig::default()
            },
        )
        .unwrap_or_else(|error| panic!("loss: {error}"));
        assert!(
            (balanced.focal - focused.focal * (0.5 / 0.75)).abs() < 1e-5,
            "{balanced:?} vs {focused:?}"
        );
    }
}

#[cfg(test)]
mod valid_object_tests {
    use super::*;
    use burn::{backend::NdArray, tensor::TensorData};
    #[test]
    fn padded_peak_cannot_suppress_a_valid_neighbour_and_text_is_preserved() -> DetectionResult<()>
    {
        let mut v = vec![-10.; 4 * 4 * 10];
        // Adjacent valid and padded peaks. Padded one is larger; mask before the max test.
        for (y, x, score) in [(1, 1, 3.), (1, 2, 5.)] {
            let b = (y * 4 + x) * 10;
            v[b] = score;
            v[b + 2] = 1.;
            v[b + 3] = 1.;
            v[b + 6] = 0.5;
            v[b + 7] = 0.5;
        }
        v[(2 * 4 + 1) * 10 + 1] = 6.;
        let raw = Tensor::<NdArray<f32>, 4>::from_data(
            TensorData::new(v, [1, 4, 4, 10]),
            &Default::default(),
        );
        let old = decode_with_confidence(raw.clone(), 0.5, 0.5)?;
        assert!(old.iter().any(|b| b.kind == BoxKind::Text));
        assert!(
            !old.iter()
                .any(|b| b.kind == BoxKind::Object && b.cell == [1, 1])
        );
        let corrected = decode_objects(raw, 0.5, 0.5, [4, 2])?;
        assert_eq!(corrected.len(), 1);
        assert_eq!(corrected[0].cell, [1, 1]);
        assert_eq!(corrected[0].kind, BoxKind::Object);
        Ok(())
    }
}
