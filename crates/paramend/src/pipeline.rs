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
//! Typed end-to-end inference: decoded RGB bytes in, structured detections out.
//!
//! This is the module most callers want. It owns the coordinate contract, so every
//! [`Detection`] it returns already carries a box in ORIGINAL-image pixels.
//!
//! ```no_run
//! use burn::backend::NdArray;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! type B = NdArray<f32>;
//!
//! # let rgb_bytes: &[u8] = &[0u8; 3 * 64 * 64];
//! # let image_size = [64usize, 64usize];
//! let detector = paramend::Detector::<B>::from_checkpoint(
//!     std::path::Path::new("mirage.safetensors"),
//!     Default::default(),
//! )?;
//! let inference = detector.infer(rgb_bytes, image_size, &paramend::InferConfig::default())?;
//! for detection in &inference.detections {
//!     // `bbox_xyxy_original` is half-open in ORIGINAL-image pixels.
//!     println!("{:?} {:.3}", detection.bbox_xyxy_original, detection.confidence);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Why the coordinate contract lives here
//!
//! Preprocessing letterboxes at the TOP-LEFT and pads without centring, so the inverse map from
//! canvas back to the original image is a scale plus an OFFSET, not a scale alone. Getting that
//! wrong shifts every box by the pad amount, which is the single easiest mistake to make in this
//! pipeline and the one hardest to notice from a metric that still looks plausible. The geometry
//! is carried by the value that produced it rather than recomputed by the caller.
//!
//! # Costs and limits
//!
//! [`Detector::infer`] refuses an autodiff backend. On a backend that records a forward graph,
//! retaining it across calls grows memory without bound; this was measured as zero RSS growth
//! over 128 calls on the plain CPU backend.
//!
//! The crate has no image-decoding dependency by design. This takes already-decoded bytes, so a
//! caller decides how to handle PNG, JPEG or a camera frame, and the library stays usable from a
//! test, a service or a browser without pulling a decoder.
//!
//! # Where this sits
//!
//! Every model operation below already existed and is called, not reimplemented:
//!
//! ```text
//! rgb u8 [H0*W0*3] + [W0,H0]
//!   -> letterbox_at(canvas)                        = NCHW f32 [1,3,canvas,canvas]
//!   -> Encoder::forward_dense(x, extent_h, extent_w) = (E, S16, S8)
//!   -> spatial_mask(canvas, canvas, extent_h, extent_w, {16,8})
//!   -> neck::neck(E, S16, S8, m16, m8, &params)     = D [1,128,canvas/8,canvas/8]
//!   -> neck::head(D, &params)                       = raw [1,canvas/8,canvas/8,10]
//!   -> decode_with_confidence(raw, conf, nms_iou)   = Vec<DetectedBox>
//!   -> Frame::restore(canvas_box)                   = original-image pixels
//! ```
//!
//! The one thing this module adds is the *boundary*: a decode-free entry point that accepts
//! pixels rather than a path, and the typed box that carries both coordinate systems. The
//! crate keeps no image dependency; decoding belongs at the edge, in whatever caller has one
//! (the inference example is such a caller and carries its own PNG decoder).
//!
//! # Coordinate contract
//!
//! There are four coordinate systems in the chain and exactly one of them is ambiguous if it
//! is left unnamed, so every one is named here, in one place.
//!
//! 1. **Original image pixels** — `[x0, y0, x1, y1]` in the decoded source, `x` in
//!    `[0, W0]`, `y` in `[0, H0]`. Continuous, not pixel-index-inclusive: `x1 = W0` is the
//!    right edge, and a half-open pixel box `[0,0,W0,H0]` is the whole image. This is the
//!    unit of the corpus annotations (`object_boxes_px`, `text_boxes_px`).
//! 2. **Letterbox canvas pixels** — `[x0, y0, x1, y1]` in `[0, canvas]`, after the resize and
//!    the paste. `Detection::bbox_xyxy_canvas_px`.
//! 3. **Canvas fractions** — the same box divided by the canvas side, `[0, 1]` over the
//!    *canvas*, including any padding band. This is the unit the raw head emits and the only
//!    unit [`DetectedBox::canvas_box`] has ever used. `Detection::bbox_xyxy`.
//! 4. **Grid cells** — canvas fractions times `canvas / 8`; internal to the head.
//!
//! The forward map (2 from 1) is `preprocess::geometry` + `preprocess::letterbox`:
//!
//! ```text
//! ratio  = canvas / max(W0, H0)
//! extent = [max(1, python_round(W0 * ratio)), max(1, python_round(H0 * ratio))]
//! scale  = extent / [W0, H0]                 # canvas pixels per source pixel, per axis
//! pad    = [0, 0]                            # see below: structurally zero
//! canvas_px[i] = px[i] * scale[i] + pad[i]   # scale[0] for x, scale[1] for y
//! fraction[i]  = canvas_px[i] / canvas
//! ```
//!
//! and the inverse (1 from 3), which is the whole point of this module:
//!
//! ```text
//! canvas_px[i] = fraction[i] * canvas
//! px[i]        = (canvas_px[i] - pad[i]) / scale[i]
//! ```
//!
//! then clamped per axis to `[0, W0]` and `[0, H0]`.
//!
//! ## `pad` is zero, and that is not an assumption
//!
//! The reference (`reference.py:540`, reproduced by `preprocess::assemble` at
//! `crates/paramend/src/preprocess.rs:346-353`) pastes the resized image at the **top-left**
//! of the canvas: `canvas[:h, :w] = rs`. There is no centring offset anywhere in the reference,
//! so `pad = [0, 0]` for every source shape and the padding band is always on the right and/or
//! bottom. This contradicts the usual "letterbox = centred" intuition and it is the single
//! easiest thing to get wrong in the inverse, so `pad` is nevertheless a carried field of
//! [`Frame`] rather than a term that was optimised away: the contract is
//! `(x - pad) / scale`, the value happens to be zero, and
//! `negative_control_centred_pad_is_rejected` in this module's tests proves that guessing
//! otherwise is rejected rather than accepted with a plausible-looking box.
//!
//! ## Rounding is Python's, and it is observable
//!
//! `extent` comes from `preprocess::python_round`, i.e. round-half-to-**even**, not
//! `f64::round`'s round-half-away-from-zero. For a 64x43 source at canvas 96 the height is
//! `python_round(43 * 1.5) = python_round(64.5) = 64`, where `f64::round` gives 65. That one
//! pixel is a real 1.5 % scale error on the returned box, so [`Frame::new`] calls
//! `python_round` and `bankers_rounding_is_used_not_half_up` pins it.
//!
//! ## What the resampler's half-pixel convention does *not* affect
//!
//! `preprocess::resize_rgb` is a port of Pillow's two-pass 8bpc resampler, which samples
//! source *pixel centres* at `(i + 0.5) * scale` and feeds them through truncated fixed-point
//! weights. Annotation boxes are **not** resampled that way: `BoxTarget::from_pixels`
//! (`crates/paramend/src/detection.rs:484-520`) scales box coordinates linearly by
//! `extent / source`, with no `+0.5` and no rounding to pixel centres. This module matches the
//! annotation convention, not the resampler's sampling convention, because a box is a region of
//! the continuous image and not a set of samples. `forward_matches_box_target_at_the_reference_canvas`
//! pins that against `BoxTarget::from_pixels` itself rather than against a restatement of it.
//!
//! ## Clamping, and boxes that only exist in the padding
//!
//! The raw head is unconstrained: `decode_box` computes `centre ± |size|/2` and does not clip,
//! so a candidate can leave `[0, 1]` or land entirely in the padding band. This module keeps
//! the decoded fraction verbatim in [`Detection::bbox_xyxy`] (the low-level box, useful when
//! diagnosing the head) and clamps only the original-image box, which is the high-level
//! answer a caller acts on:
//!
//! * `Detection::bbox_xyxy_original` is clamped to `[0, W0] x [0, H0]`;
//! * `Detection::clipped` says whether clamping moved a coordinate, so a caller can tell a box
//!   that merely touches an edge from one the head pushed outside the image;
//! * `Detection::in_padding` says the box does not overlap the image area at all (see
//!   [`Frame::image_area`]); such a candidate is a pure artefact of the padding band and, after
//!   clamping, has zero area in original pixels. It is reported, not dropped: silently removing
//!   detections is a policy this layer does not own.
//!
//! A box whose size is zero in the canvas (the head emits `|w| = 0`) also survives decoding.
//! Its area is zero, `intersection_over_union` returns `0.0` for it by construction, and the
//! original-pixel box is degenerate rather than invalid; [`Detection`] has no `Option` and does
//! not invent a minimum size.
//!
//! ## Aspect ratio preservation
//!
//! `scale[0]` and `scale[1]` are computed per axis from the *rounded* extent, so they can
//! differ by up to `1/extent` — at canvas 512 that is 0.2 %. The forward and inverse use the
//! same per-axis pair, so the round trip is exact to `f32` regardless; the residual scale
//! anisotropy is the letterbox's, not this module's, and is reported in [`Frame::scale`].
//!
//! # What this module deliberately does not do
//!
//! No file reading, no image decoding, no network, no tensor-to-disk cache, no threshold
//! selection and no metrics. `confidence` and `nms_iou` are declared inputs ([`InferConfig`]),
//! never chosen here; scoring a run is `detection::evaluate`'s job and it is called by the
//! caller with the boxes this module returns.

use crate::detection::{
    BoxKind, DetectedBox, DetectionError, decode_with_confidence, intersection_over_union,
};
use crate::encoder::{Encoder, spatial_mask};
use crate::neck::{self, NeckParams};
use crate::preprocess::{self, PADDING, python_round, resize_rgb};
use burn::tensor::{Tensor, TensorData, backend::Backend};
use serde::Serialize;
use std::path::Path;

/// Smallest canvas the encoder accepts (`[1,3,H,H]` with `H` a positive multiple of 32).
pub const MIN_CANVAS: usize = 32;
/// Largest canvas this module will letterbox to. The encoder has no such bound; this one
/// exists so a mistyped `--canvas 5120` fails with a typed error instead of allocating.
pub const MAX_CANVAS: usize = 4096;
/// Encoder stride of the raw head: the head grid is `canvas / 8` cells per side.
pub const HEAD_STRIDE: usize = 8;

/// A typed failure of the end-to-end path. Every variant names the thing that was wrong.
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    /// A field of [`InferConfig`] is outside its domain.
    #[error("inference config `{field}`: {problem}")]
    Config {
        /// The offending field.
        field: &'static str,
        /// Why it was rejected.
        problem: String,
    },
    /// The caller's pixel buffer does not describe the dimensions it declared.
    #[error("image {width}x{height}: {problem}")]
    Image {
        /// Declared width.
        width: usize,
        /// Declared height.
        height: usize,
        /// What is inconsistent.
        problem: String,
    },
    /// The letterbox geometry cannot be built for this image/canvas pair.
    ///
    /// The field is `image` and not `source`: thiserror treats a field literally named
    /// `source` as the error's cause, which is not what a pair of dimensions is.
    #[error("letterbox geometry for {image:?} at canvas {canvas}: {problem}")]
    Geometry {
        /// Source extent, `[width, height]`.
        image: [usize; 2],
        /// Requested canvas side.
        canvas: usize,
        /// Why it was rejected.
        problem: String,
    },
    /// A tensor came back with a shape the chain does not define.
    #[error("tensor `{context}`: expected {expected:?}, found {found:?}")]
    Shape {
        /// What was being checked.
        context: &'static str,
        /// Required shape.
        expected: Vec<usize>,
        /// Actual shape.
        found: Vec<usize>,
    },
    /// A tensor read-back failed.
    #[error("tensor read `{context}`: {problem}")]
    Data {
        /// What was being read.
        context: &'static str,
        /// The backend's message.
        problem: String,
    },
    /// The encoder could not be loaded or run.
    #[error("encoder: {0}")]
    Encoder(#[from] anyhow::Error),
    /// The neck or raw head rejected its inputs.
    #[error("neck/head: {0}")]
    Neck(#[from] neck::NeckError),
    /// Decoding rejected the head output.
    #[error("decode: {0}")]
    Detection(#[from] DetectionError),
}

/// Result of an end-to-end inference.
pub type PipelineResult<T> = std::result::Result<T, PipelineError>;

/// The letterbox frame for one source at one canvas: everything needed to invert it.
///
/// All fields are public because the frame *is* the coordinate contract: a caller that
/// records `{source, canvas, extent, ratio, pad}` alongside a prediction can restore it later
/// without re-running any code.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Frame {
    /// Source extent, `[width, height]`, in decoded image pixels.
    pub source: [usize; 2],
    /// Square canvas side the model ran at.
    pub canvas: usize,
    /// Letterboxed extent, `[width, height]`, in canvas pixels: the region the resized image
    /// occupies, measured from the top-left corner.
    pub extent: [usize; 2],
    /// `canvas / max(source)`, the reference's `CANVAS / max(W0, H0)`.
    pub ratio: f64,
    /// Canvas-pixel offset of the image's top-left corner. Structurally `[0, 0]`; see the
    /// module docs for why it is a field anyway.
    pub pad: [f64; 2],
}

impl Frame {
    /// Build the reference letterbox frame for `source` at `canvas`.
    ///
    /// Reproduces `preprocess::geometry` with `CANVAS` replaced by `canvas`, using that
    /// module's own [`python_round`] so the half-to-even tie rule is the library's and not a
    /// second implementation of it. At `canvas == preprocess::CANVAS` the resulting frame is
    /// indistinguishable from `preprocess::geometry`'s; the test
    /// `letterbox_at_the_reference_canvas_is_bit_identical_to_the_library` proves the whole
    /// preprocessing output is too.
    pub fn new(source: [usize; 2], canvas: usize) -> PipelineResult<Self> {
        let [width, height] = source;
        let geometry = |problem: String| PipelineError::Geometry {
            image: source,
            canvas,
            problem,
        };
        if !(MIN_CANVAS..=MAX_CANVAS).contains(&canvas) || !canvas.is_multiple_of(MIN_CANVAS) {
            return Err(geometry(format!(
                "canvas must be a multiple of {MIN_CANVAS} in [{MIN_CANVAS}, {MAX_CANVAS}]"
            )));
        }
        if width == 0 || height == 0 {
            return Err(geometry("empty source image".to_owned()));
        }
        if width > 1 << 20 || height > 1 << 20 {
            return Err(geometry(format!(
                "implausible source image {width}x{height}"
            )));
        }
        let ratio = canvas as f64 / width.max(height) as f64;
        let extent = [
            extent_axis(width, ratio).map_err(geometry)?.max(1),
            extent_axis(height, ratio).map_err(geometry)?.max(1),
        ];
        if extent[0].max(extent[1]) != canvas {
            return Err(geometry(format!(
                "resize extent {extent:?} does not fill the canvas side {canvas}"
            )));
        }
        Ok(Self {
            source,
            canvas,
            extent,
            ratio,
            // `preprocess::assemble` writes `canvas[:h, :w] = rs`: top-left, no centring.
            pad: [0.0, 0.0],
        })
    }

    /// Canvas pixels per source pixel, per axis: `extent / source`.
    ///
    /// This is the `scale` of `px = (canvas_px - pad) / scale`.
    pub fn scale(&self) -> [f64; 2] {
        [
            self.extent[0] as f64 / self.source[0] as f64,
            self.extent[1] as f64 / self.source[1] as f64,
        ]
    }

    /// Original-image pixels -> canvas fractions. The forward map, i.e. the one the truth
    /// pipeline applies to annotations (`BoxTarget::from_pixels`).
    pub fn forward(&self, pixels: [f32; 4]) -> [f32; 4] {
        let scale = self.scale();
        let canvas = self.canvas as f64;
        let axis = |index: usize| -> f32 {
            let source = f64::from(pixels[index]);
            let px = source * scale[index % 2] + self.pad[index % 2];
            (px / canvas) as f32
        };
        [axis(0), axis(1), axis(2), axis(3)]
    }

    /// Canvas fractions -> original-image pixels, unclamped.
    ///
    /// `px = (fraction * canvas - pad) / scale`, per axis. Exposed unclamped so a caller can
    /// see how far outside the image the head went; [`Self::restore`] is the clamped form and
    /// is what [`Detection::bbox_xyxy_original`] uses.
    pub fn restore_unclamped(&self, fraction: [f32; 4]) -> [f32; 4] {
        let scale = self.scale();
        let canvas = self.canvas as f64;
        let axis = |index: usize| -> f32 {
            let canvas_px = f64::from(fraction[index]) * canvas;
            ((canvas_px - self.pad[index % 2]) / scale[index % 2]) as f32
        };
        [axis(0), axis(1), axis(2), axis(3)]
    }

    /// Canvas fractions -> original-image pixels, clamped to the image.
    ///
    /// Clamping is per coordinate, so a box that straddles the border keeps its inside part and
    /// a box entirely outside collapses onto the border instead of inverting sign. Use
    /// [`Self::restore_unclamped`] when the unclamped value matters.
    pub fn restore(&self, fraction: [f32; 4]) -> [f32; 4] {
        let raw = self.restore_unclamped(fraction);
        let width = self.source[0] as f32;
        let height = self.source[1] as f32;
        [
            raw[0].clamp(0.0, width),
            raw[1].clamp(0.0, height),
            raw[2].clamp(0.0, width),
            raw[3].clamp(0.0, height),
        ]
    }

    /// The canvas region the resized image occupies, as fractions: `[0, 0, ew/canvas, eh/canvas]`.
    ///
    /// The rest of the canvas is padding (`PADDING`, i.e. `0.0` before normalization).
    pub fn image_area(&self) -> [f32; 4] {
        let canvas = self.canvas as f32;
        [
            0.0,
            0.0,
            self.extent[0] as f32 / canvas,
            self.extent[1] as f32 / canvas,
        ]
    }

    /// `true` when a canvas-fraction box has no overlap at all with the image area.
    pub fn in_padding(&self, fraction: [f32; 4]) -> bool {
        let area = self.image_area();
        fraction[2] <= area[0]
            || fraction[3] <= area[1]
            || fraction[0] >= area[2]
            || fraction[1] >= area[3]
    }

    /// Round-trip self-check of the coordinate algebra: `restore(forward(box)) == box`.
    ///
    /// # What this check can and cannot prove
    ///
    /// Let `scale` and `pad` be shared by both directions, as they are here. Then
    /// `restore(forward(x)) = ((x*scale + p) - p)/scale = x` **identically**, for every `p` and
    /// every `scale`. A self-round-trip therefore proves that `forward` and `restore` are
    /// mutual inverses *of each other*; it cannot prove that either one agrees with the
    /// reference, and neither a wrong `pad` nor a wrong `scale` shows up in it. Both were
    /// measured: `negative_control_centred_pad_is_rejected` builds a frame padded 128 canvas px
    /// from the top and this function returns `9.5e-07 px` for it while the frame is wrong by
    /// 32 source px, and `bankers_rounding_is_used_not_half_up` shows the same for a frame whose
    /// extent is off by one.
    ///
    /// Two checks that do bind against reality exist and are the ones a caller should rely on:
    /// [`Preprocessed::verify_frame`] observes where the content sits inside the letterboxed
    /// tensor, and this module's tests compare `forward` against
    /// `detection::BoxTarget::from_pixels` — the library's own truth-side conversion — which
    /// does not share a variable with `restore` and so cannot cancel.
    ///
    /// Kept because a *non-shared* bug (a transposed axis, a floor/ceil on one side only) is
    /// exactly what a round trip does catch, and it costs nothing.
    ///
    /// `tolerance` is in source pixels. The fraction is carried as `f32`, whose relative
    /// precision is `2^-24`, and it is multiplied back up by the source extent, so the round
    /// trip of a coordinate `x` carries about `x * 2^-23` of error: 2.4e-4 px at `x = 2048`.
    /// The 1e-3 px this repository's `PIXEL_TOLERANCE` uses is enough for every source up to
    /// 4096 px and leaves a 4x margin at that size.
    pub fn verify_inverse(&self, tolerance: f32) -> PipelineResult<f32> {
        let [width, height] = [self.source[0] as f32, self.source[1] as f32];
        let probes = [
            [0.0, 0.0, width, height],
            [0.0, 0.0, width / 2.0, height / 2.0],
            [width / 4.0, height / 3.0, width / 2.0, height / 2.0],
            [width - 1.0, 0.0, width, 1.0],
            [0.0, height - 1.0, 1.0, height],
            [width / 7.0, height / 11.0, width / 5.0, height / 3.0],
        ];
        let mut worst = 0.0f32;
        let mut worst_probe = probes[0];
        for probe in probes {
            let round_trip = self.restore(self.forward(probe));
            for index in 0..4 {
                let error = (round_trip[index] - probe[index]).abs();
                if error > worst {
                    worst = error;
                    worst_probe = probe;
                }
            }
        }
        if !worst.is_finite() || worst > tolerance {
            let (extent, pad) = (self.extent, self.pad);
            return Err(PipelineError::Geometry {
                image: self.source,
                canvas: self.canvas,
                problem: format!(
                    "coordinate restoration is not the inverse of the forward map: \
                     max error {worst} px on probe {worst_probe:?}, tolerance {tolerance} px \
                     (extent {extent:?}, pad {pad:?})"
                ),
            });
        }
        Ok(worst)
    }

    /// Check `restore` against a *forward map it does not own*: the caller's.
    ///
    /// `forward_map` is the truth-side conversion, typically
    /// `detection::BoxTarget::from_pixels` at the reference canvas. Every probe is pushed
    /// through it and the result is pulled back with [`Self::restore`]; a wrong `pad` or
    /// `scale` in this frame moves the answer and is reported. This is the binding form of
    /// [`Self::verify_inverse`], whose own two directions cancel.
    ///
    /// Returns the maximum absolute error in source pixels, or an error naming the worst probe
    /// when it exceeds `tolerance`.
    pub fn verify_against<F>(&self, forward_map: F, tolerance: f32) -> PipelineResult<f32>
    where
        F: Fn([f32; 4]) -> [f32; 4],
    {
        let [width, height] = [self.source[0] as f32, self.source[1] as f32];
        let probes = [
            [0.0, 0.0, width, height],
            [0.0, 0.0, width / 2.0, height / 2.0],
            [width / 4.0, height / 3.0, width / 2.0, height / 2.0],
            [width - 1.0, 0.0, width, 1.0],
            [0.0, height - 1.0, 1.0, height],
            [width / 7.0, height / 11.0, width / 5.0, height / 3.0],
        ];
        let mut worst = 0.0f32;
        let mut worst_probe = probes[0];
        for probe in probes {
            let restored = self.restore(forward_map(probe));
            for index in 0..4 {
                let error = (restored[index] - probe[index]).abs();
                if error > worst {
                    worst = error;
                    worst_probe = probe;
                }
            }
        }
        if !worst.is_finite() || worst > tolerance {
            let (extent, pad) = (self.extent, self.pad);
            return Err(PipelineError::Geometry {
                image: self.source,
                canvas: self.canvas,
                problem: format!(
                    "restoration disagrees with the forward map: max error {worst} px on probe \
                     {worst_probe:?}, tolerance {tolerance} px (extent {extent:?}, pad {pad:?})"
                ),
            });
        }
        Ok(worst)
    }
}

/// `python_round(source * ratio)` as an unsigned extent.
fn extent_axis(source: usize, ratio: f64) -> std::result::Result<usize, String> {
    let scaled = source as f64 * ratio;
    let rounded = python_round(scaled).map_err(|error| format!("{error}"))?;
    usize::try_from(rounded).map_err(|_| format!("extent {rounded} for {source} at ratio {ratio}"))
}

/// One letterboxed sample: the model input and the frame that produced it.
#[derive(Debug, Clone, Serialize)]
pub struct Preprocessed {
    /// Normalized NCHW data, shape [`Self::shape`].
    pub data: Vec<f32>,
    /// Always `[1, 3, canvas, canvas]`.
    pub shape: [usize; 4],
    /// The frame, needed to invert any box the model emits.
    pub frame: Frame,
}

impl Preprocessed {
    /// Measure where the image content actually is inside the tensor, as a canvas-pixel offset.
    ///
    /// Returns `[left, top]` — the first column and first row that hold a non-`PADDING` sample,
    /// in canvas pixels — or an error when the tensor is entirely padding or entirely content
    /// (neither can describe a letterboxed image of a positive extent).
    ///
    /// This is an *observation*, not a recomputation of [`Frame::pad`]: it reads the tensor.
    /// That is what makes it able to disagree with the frame, which is the whole point.
    ///
    /// It is not a general-purpose content detector. A source whose resampled first row happens
    /// to normalize to exactly `PADDING` (a mid-grey byte 127 or 128 could, in principle) would
    /// be measured as starting one row later than it does; the measured offset is therefore a
    /// *lower* bound on the true pad and the check below compares it to the frame's pad with
    /// that asymmetry stated rather than hidden. For every corpus image and every demo image in
    /// measured offset is exactly `[0, 0]` for them.
    pub fn measure_content_origin(&self) -> PipelineResult<[usize; 2]> {
        let canvas = self.frame.canvas;
        if self.shape != [1, 3, canvas, canvas] {
            return Err(PipelineError::Shape {
                context: "letterboxed tensor",
                expected: vec![1, 3, canvas, canvas],
                found: self.shape.to_vec(),
            });
        }
        let plane = canvas * canvas;
        if self.data.len() != 3 * plane {
            return Err(PipelineError::Data {
                context: "letterboxed tensor",
                problem: format!("{} elements, {} expected", self.data.len(), 3 * plane),
            });
        }
        // A canvas column is "content" when any channel at any row is not PADDING.
        let column_is_content = |x: usize| {
            (0..3).any(|channel| {
                (0..canvas).any(|y| self.data[channel * plane + y * canvas + x] != PADDING)
            })
        };
        let row_is_content = |y: usize| {
            (0..3).any(|channel| {
                (0..canvas).any(|x| self.data[channel * plane + y * canvas + x] != PADDING)
            })
        };
        let left = (0..canvas).find(|x| column_is_content(*x));
        let top = (0..canvas).find(|y| row_is_content(*y));
        match (left, top) {
            (Some(left), Some(top)) => Ok([left, top]),
            (None, _) | (_, None) => Err(PipelineError::Data {
                context: "letterbox content origin",
                problem: format!(
                    "the {canvas}x{canvas} tensor is entirely {PADDING}: it cannot be a \
                     letterboxed image"
                ),
            }),
        }
    }

    /// Observe the tensor and check the frame's `pad` and `extent` both agree with it.
    ///
    /// The two claims under test, both read off the tensor rather than recomputed:
    ///
    /// 1. **`pad`** — the first content column and row equal `frame.pad`. This is the check
    ///    [`Frame::verify_inverse`] structurally cannot make, because a self-round-trip cancels
    ///    any consistent pad (see that method's docs). A frame that claims a 128-pixel top pad
    ///    on a top-left-pasted tensor is rejected here and nowhere else.
    /// 2. **`extent`** — no content appears at or beyond `pad + extent` on either axis. A frame
    ///    that understates the extent leaves unexplained content past it.
    ///
    /// One sub-claim is deliberately *not* made: that content fills the declared extent right up
    /// to its last pixel. `resize_rgb` can legitimately produce `PADDING` for an interior sample,
    /// so an extent that is one pixel too large is not detectable from the tensor alone. That
    /// case is caught against `preprocess::geometry` instead
    /// (`extent_and_scale_for_the_nine_geometry_cases`).
    pub fn verify_frame(&self) -> PipelineResult<[usize; 2]> {
        let measured = self.measure_content_origin()?;
        let [pad_x, pad_y] = self.frame.pad;
        // `pad` is f64 and the observation is an integer; the reference's pad is either exactly
        // 0 or would be an integer offset, so an integer comparison is the honest one and a
        // fractional pad is rejected rather than rounded into agreement.
        let claimed = [pad_x.round() as i64, pad_y.round() as i64];
        if (pad_x - claimed[0] as f64).abs() > f64::EPSILON
            || (pad_y - claimed[1] as f64).abs() > f64::EPSILON
        {
            return Err(PipelineError::Data {
                context: "letterbox pad",
                problem: format!(
                    "the frame claims a fractional pad {:?}, but a letterbox offset is an \
                     integer number of canvas pixels",
                    self.frame.pad
                ),
            });
        }
        if measured[0] != claimed[0] as usize || measured[1] != claimed[1] as usize {
            return Err(PipelineError::Data {
                context: "letterbox pad",
                problem: format!(
                    "the tensor's first content pixel is at {measured:?}, the frame claims pad \
                     {:?}; the frame does not describe this tensor",
                    self.frame.pad
                ),
            });
        }
        // Nothing may appear past `pad + extent`, on either axis, in any channel.
        let canvas = self.frame.canvas;
        let plane = canvas * canvas;
        let [extent_width, extent_height] = self.frame.extent;
        let right_edge = measured[0] + extent_width;
        let bottom_edge = measured[1] + extent_height;
        for channel in 0..3 {
            for y in 0..canvas {
                for x in right_edge.min(canvas)..canvas {
                    let value = self.data[channel * plane + y * canvas + x];
                    if value != PADDING {
                        return Err(PipelineError::Data {
                            context: "letterbox right band",
                            problem: format!(
                                "({x},{y}) channel {channel} is {value}, {PADDING} expected: \
                                 content appears past pad {} + extent {extent_width}",
                                measured[0]
                            ),
                        });
                    }
                }
            }
            for y in bottom_edge.min(canvas)..canvas {
                for x in 0..canvas {
                    let value = self.data[channel * plane + y * canvas + x];
                    if value != PADDING {
                        return Err(PipelineError::Data {
                            context: "letterbox bottom band",
                            problem: format!(
                                "({x},{y}) channel {channel} is {value}, {PADDING} expected: \
                                 content appears past pad {} + extent {extent_height}",
                                measured[1]
                            ),
                        });
                    }
                }
            }
        }
        Ok(measured)
    }
}

/// `Mirage.letterbox` at an arbitrary canvas, over already-decoded RGB bytes.
///
/// The rule is the reference's with its hard-coded `CANVAS` replaced by `canvas`: compute the
/// rounded extent with `python_round`, resample with the library's Pillow port
/// (`preprocess::resize_rgb`), paste at the top-left, fill the rest with `PADDING` and emit
/// NCHW. At `canvas == 512` this is bit-identical to `preprocess::letterbox` for every source
/// shape; that is asserted, not assumed
/// (`letterbox_at_the_reference_canvas_is_bit_identical_to_the_library`).
///
/// Taking RGB rather than a `preprocess::Mode` is deliberate: the alpha-drop and grey
/// replication of `Image.convert("RGB")` are the *decoder's* business, and a caller that has
/// bytes has already made that choice.
pub fn letterbox_at(canvas: usize, rgb: &[u8], source: [usize; 2]) -> PipelineResult<Preprocessed> {
    let frame = Frame::new(source, canvas)?;
    let [width, height] = source;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| PipelineError::Image {
            width,
            height,
            problem: "pixel count overflows usize".to_owned(),
        })?;
    if rgb.len() != pixels * 3 {
        return Err(PipelineError::Image {
            width,
            height,
            problem: format!(
                "RGB buffer holds {} bytes, {} expected",
                rgb.len(),
                pixels * 3
            ),
        });
    }
    let resized =
        resize_rgb(rgb, width, height, frame.extent[0], frame.extent[1]).map_err(|error| {
            PipelineError::Geometry {
                image: source,
                canvas,
                problem: format!("resample to {:?}: {error}", frame.extent),
            }
        })?;
    // Interleaved RGB canvas at `PADDING`, top-left placement: `preprocess::assemble` with
    // `canvas` in place of the module constant, same statement order and same normalization.
    let mut interleaved = vec![PADDING; canvas * canvas * 3];
    for y in 0..frame.extent[1] {
        let destination = y * canvas * 3;
        let origin = y * frame.extent[0] * 3;
        for x in 0..frame.extent[0] * 3 {
            interleaved[destination + x] = preprocess::normalize(resized[origin + x]);
        }
    }
    let plane = canvas * canvas;
    let mut nchw = vec![PADDING; 3 * plane];
    for y in 0..canvas {
        for x in 0..canvas {
            let pixel = (y * canvas + x) * 3;
            for channel in 0..3 {
                nchw[channel * plane + y * canvas + x] = interleaved[pixel + channel];
            }
        }
    }
    Ok(Preprocessed {
        data: nchw,
        shape: [1, 3, canvas, canvas],
        frame,
    })
}

/// Declared inference parameters. Nothing here is selected by this module.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct InferConfig {
    /// Centre-score threshold passed to [`decode_with_confidence`]. A *selection* parameter:
    /// choose it on validation data, never on test.
    pub confidence: f32,
    /// NMS IoU passed to [`decode_with_confidence`].
    pub nms_iou: f32,
    /// Square canvas side to run the model at. Must be a multiple of 32.
    pub canvas: usize,
}

impl Default for InferConfig {
    /// The reference's declared operating point: `conf = 0.3` (the reference's own default),
    /// `nms_iou = 0.5` and the corpus canvas of 64.
    ///
    /// 64 is the corpus's authored canvas and not the model's native 512; it is the default
    /// because it makes the corpus path the shortest one to write. Pass
    /// `canvas = PREPROCESS_CANVAS` for the model's native geometry.
    fn default() -> Self {
        Self {
            confidence: 0.3,
            nms_iou: 0.5,
            canvas: 64,
        }
    }
}

impl InferConfig {
    /// Reject a config outside its domain before any tensor is built.
    pub fn validate(&self) -> PipelineResult<()> {
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(PipelineError::Config {
                field: "confidence",
                problem: format!("{} must lie in [0, 1]", self.confidence),
            });
        }
        if !self.nms_iou.is_finite() || !(0.0..=1.0).contains(&self.nms_iou) {
            return Err(PipelineError::Config {
                field: "nms_iou",
                problem: format!("{} must lie in [0, 1]", self.nms_iou),
            });
        }
        if !(MIN_CANVAS..=MAX_CANVAS).contains(&self.canvas)
            || !self.canvas.is_multiple_of(MIN_CANVAS)
        {
            return Err(PipelineError::Config {
                field: "canvas",
                problem: format!(
                    "{} must be a multiple of {MIN_CANVAS} in [{MIN_CANVAS}, {MAX_CANVAS}]",
                    self.canvas
                ),
            });
        }
        Ok(())
    }
}

/// One detection, in both coordinate systems, with the decode-time provenance kept.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Detection {
    /// Class index: `0` object, `1` text. Equal to [`BoxKind::index`].
    pub class_id: usize,
    /// Which half of the raw head produced it.
    pub kind: BoxKind,
    /// Sigmoid of the centre logit at [`Self::cell`].
    pub confidence: f32,
    /// `[row, column]` of the peak cell on the `canvas/8` grid.
    pub cell: [usize; 2],
    /// **Canvas-fraction** `[x0, y0, x1, y1]`, `[0, 1]` over the canvas, *unclamped*.
    ///
    /// This is [`DetectedBox::canvas_box`] verbatim. It is not in original-image pixels and it
    /// may leave `[0, 1]`; [`Self::bbox_xyxy_original`] is the original-pixel box.
    pub bbox_xyxy: [f32; 4],
    /// **Canvas-pixel** `[x0, y0, x1, y1]` in `[0, canvas]`, unclamped.
    pub bbox_xyxy_canvas_px: [f32; 4],
    /// **Original-image-pixel** `[x0, y0, x1, y1]`, clamped to `[0, W0] x [0, H0]`.
    pub bbox_xyxy_original: [f32; 4],
    /// `true` when clamping moved at least one coordinate of the original-pixel box.
    pub clipped: bool,
    /// `true` when the canvas box does not overlap the letterboxed image area at all, i.e. it
    /// came entirely from the padding band (`pad` fill, never an image pixel).
    pub in_padding: bool,
}

impl Detection {
    /// Rebuild the library's [`DetectedBox`] for this detection.
    ///
    /// Lets a caller score a run with `detection::evaluate` without this module re-describing
    /// any metric: the canvas box, score, kind and cell are exactly the decoder's.
    pub fn as_detected(&self) -> DetectedBox {
        DetectedBox {
            canvas_box: self.bbox_xyxy,
            score: self.confidence,
            kind: self.kind,
            cell: self.cell,
        }
    }

    /// IoU of two detections in canvas-fraction space, via the library's own function.
    pub fn iou(&self, other: &Self) -> f32 {
        intersection_over_union(self.bbox_xyxy, other.bbox_xyxy)
    }
}

/// The result of one end-to-end inference.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Inference {
    /// Decoded candidates in descending confidence order (the decoder's order), both kinds.
    pub detections: Vec<Detection>,
    /// Source extent `[width, height]` of the decoded image.
    pub image_size: [usize; 2],
    /// Canvas side as `[width, height]`.
    pub canvas: [usize; 2],
    /// Raw-head grid extent as `[columns, rows]`.
    pub grid: [usize; 2],
    /// The frame that maps between the two coordinate systems.
    pub frame: Frame,
}

impl Inference {
    /// Attach original-pixel boxes to decoded candidates. Pure; needs no model.
    ///
    /// Split out from [`Detector::infer`] so the whole coordinate contract can be tested on
    /// synthetic [`DetectedBox`] values without loading a 216 MB checkpoint, and so a caller
    /// that already has a `Vec<DetectedBox>` from its own decode can reuse the mapping.
    pub fn from_boxes(
        frame: Frame,
        grid: [usize; 2],
        boxes: &[DetectedBox],
        config: &InferConfig,
    ) -> PipelineResult<Self> {
        config.validate()?;
        if config.canvas != frame.canvas {
            return Err(PipelineError::Config {
                field: "canvas",
                problem: format!(
                    "config canvas {} disagrees with the frame's canvas {}",
                    config.canvas, frame.canvas
                ),
            });
        }
        let mut detections = Vec::with_capacity(boxes.len());
        for candidate in boxes {
            if !candidate.canvas_box.iter().all(|value| value.is_finite()) {
                return Err(PipelineError::Detection(DetectionError::Box {
                    index: detections.len(),
                    problem: format!("non-finite canvas box {:?}", candidate.canvas_box),
                }));
            }
            let unclamped = frame.restore_unclamped(candidate.canvas_box);
            let original = frame.restore(candidate.canvas_box);
            let clipped = (0..4).any(|index| unclamped[index] != original[index]);
            detections.push(Detection {
                class_id: candidate.kind.index(),
                kind: candidate.kind,
                confidence: candidate.score,
                cell: candidate.cell,
                bbox_xyxy: candidate.canvas_box,
                bbox_xyxy_canvas_px: candidate
                    .canvas_box
                    .map(|value| value * frame.canvas as f32),
                bbox_xyxy_original: original,
                clipped,
                in_padding: frame.in_padding(candidate.canvas_box),
            });
        }
        Ok(Self {
            detections,
            image_size: frame.source,
            canvas: [frame.canvas, frame.canvas],
            grid,
            frame,
        })
    }

    /// Total area of the original-pixel boxes, used only as a cheap sanity statistic.
    pub fn covered_area(&self) -> f32 {
        self.detections
            .iter()
            .map(|detection| {
                let [x0, y0, x1, y1] = detection.bbox_xyxy_original;
                ((x1 - x0).max(0.0)) * ((y1 - y0).max(0.0))
            })
            .sum()
    }
}

/// The model, loaded once, plus the device it lives on.
///
/// Inference is stateless: the masks and the letterbox are recomputed per call from the actual
/// source geometry, so a detector can serve images of any size and shape without a cache to
/// invalidate.
pub struct Detector<C: Backend> {
    encoder: Encoder<C>,
    neck: NeckParams<C>,
    device: C::Device,
}

impl<C: Backend> Detector<C> {
    /// Load the encoder and the neck from **one** checkpoint.
    ///
    /// The neck is read from the same file as the encoder (`NeckParams::from_checkpoint`), not
    /// from a JSON snapshot: a benchmark driver may legitimately load a trained neck snapshot,
    /// but "run the model" has to mean the checkpoint.
    pub fn from_checkpoint(path: &Path, device: C::Device) -> PipelineResult<Self> {
        let encoder = Encoder::<C>::from_checkpoint(path, &device, Default::default())?;
        let neck = NeckParams::<C>::from_checkpoint(path, &device)?;
        Ok(Self {
            encoder,
            neck,
            device,
        })
    }

    /// Build from parts that were loaded elsewhere (a driver that already holds them).
    pub fn from_parts(encoder: Encoder<C>, neck: NeckParams<C>, device: C::Device) -> Self {
        Self {
            encoder,
            neck,
            device,
        }
    }

    /// The device this detector runs on.
    pub fn device(&self) -> &C::Device {
        &self.device
    }

    /// One image: RGB bytes + source extent -> structured detections in original pixels.
    ///
    /// `rgb` is row-major, interleaved, 8 bits per channel, `image_size[0] * image_size[1] * 3`
    /// bytes, exactly what a decoder hands over. Nothing about the file it came from reaches
    /// this function.
    pub fn infer(
        &self,
        rgb: &[u8],
        image_size: [usize; 2],
        config: &InferConfig,
    ) -> PipelineResult<Inference> {
        self.infer_selected(rgb, image_size, config, false, &mut Default::default())
    }

    /// Detect text with padded source cells masked before peak extraction and NMS.
    pub fn infer_text(
        &self,
        rgb: &[u8],
        image_size: [usize; 2],
        config: &InferConfig,
    ) -> PipelineResult<Inference> {
        self.infer_selected(rgb, image_size, config, true, &mut Default::default())
    }

    /// Text inference with synchronous CPU timings. Geometry and selection equal [`Self::infer_text`].
    pub fn infer_text_profiled(
        &self,
        rgb: &[u8],
        image_size: [usize; 2],
        config: &InferConfig,
        profile: &mut crate::inference_profile::InferenceProfile,
    ) -> PipelineResult<Inference> {
        self.infer_selected(rgb, image_size, config, true, profile)
    }

    fn infer_selected(
        &self,
        rgb: &[u8],
        image_size: [usize; 2],
        config: &InferConfig,
        text_only: bool,
        profile: &mut crate::inference_profile::InferenceProfile,
    ) -> PipelineResult<Inference> {
        if C::ad_enabled() {
            return Err(PipelineError::Config {
                field: "backend",
                problem: "Detector::infer requires a non-autodiff backend; use NdArray or Wgpu without Autodiff to prevent retained graphs".to_owned(),
            });
        }
        config.validate()?;
        let started = crate::clock::Instant::now();
        let preprocessed = letterbox_at(config.canvas, rgb, image_size)?;
        profile.record("pixel_preprocessing", started);
        let frame = preprocessed.frame;
        let canvas = config.canvas;
        let grid = canvas.div_euclid(HEAD_STRIDE);
        let input = Tensor::<C, 4>::from_data(
            TensorData::new(preprocessed.data, preprocessed.shape),
            &self.device,
        );
        // The encoder's `height`/`width` arguments are the *valid* extent, which is the
        // letterboxed region, so the stem's internal masks ignore the padding band exactly as
        // the reference does. Order is `(height, width)`.
        let (extent_height, extent_width) = (frame.extent[1], frame.extent[0]);
        let started = crate::clock::Instant::now();
        let (e, s16, s8) = self
            .encoder
            .forward_dense(input, extent_height, extent_width)?;
        profile.record("shared_encoder", started);
        let started = crate::clock::Instant::now();
        let mask16 = spatial_mask::<C>(
            canvas,
            canvas,
            extent_height,
            extent_width,
            16,
            &self.device,
        );
        let mask8 = spatial_mask::<C>(canvas, canvas, extent_height, extent_width, 8, &self.device);
        let d = neck::neck(e, s16, s8, mask16, mask8, &self.neck)?;
        let raw = neck::head(d, &self.neck)?;
        profile.record("detection_neck_head", started);
        let found = raw.dims();
        let expected = [1, grid, grid, neck::HEAD_CHANNELS];
        if found != expected {
            return Err(PipelineError::Shape {
                context: "raw detection output",
                expected: expected.to_vec(),
                found: found.to_vec(),
            });
        }
        let started = crate::clock::Instant::now();
        let boxes = if text_only {
            crate::detection::decode_text_profiled(
                raw,
                config.confidence,
                config.nms_iou,
                [extent_height.div_ceil(8), extent_width.div_ceil(8)],
                &mut profile.seconds,
            )?
        } else {
            decode_with_confidence(raw, config.confidence, config.nms_iou)?
        };
        profile.record("proposal_filter_nms", started);
        let started = crate::clock::Instant::now();
        let output = Inference::from_boxes(frame, [grid, grid], &boxes, config);
        profile.record("coordinate_restoration", started);
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detection::{BoxTarget, RAW_CHANNELS};

    /// One candidate with a canvas box, in the given kind.
    fn candidate(canvas_box: [f32; 4], kind: BoxKind) -> DetectedBox {
        DetectedBox {
            canvas_box,
            score: 0.5,
            kind,
            cell: [0, 0],
        }
    }

    /// A config at `canvas` with the declared operating point.
    fn config(canvas: usize) -> InferConfig {
        InferConfig {
            confidence: 0.3,
            nms_iou: 0.5,
            canvas,
        }
    }

    /// The library's truth-side conversion at the reference canvas, as a closure.
    fn library_forward(geometry: preprocess::Geometry) -> impl Fn([f32; 4]) -> [f32; 4] {
        move |pixels| match BoxTarget::from_pixels(pixels, BoxKind::Object, &geometry) {
            Ok(target) => target.canvas_box,
            // Only reachable if a probe left the source image, which no probe does; returning
            // a sentinel box makes the failure show up as a coordinate error with a number in
            // it rather than as a panic.
            Err(_) => [f32::NAN; 4],
        }
    }

    /// Max `|restore(forward(box)) - box|` over a probe set, for an arbitrary pad.
    ///
    /// The pad is a parameter rather than the frame's own field so a test can ask the
    /// deliberately-wrong question "what if the letterbox were centred?" and measure the answer.
    fn round_trip_error_with_pad(frame: &Frame, pad: [f64; 2]) -> f64 {
        let shifted = Frame { pad, ..*frame };
        let width = frame.source[0] as f32;
        let height = frame.source[1] as f32;
        let probes = [
            [0.0, 0.0, width, height],
            [width / 8.0, height / 8.0, width / 2.0, height / 2.0],
            [width / 3.0, height / 7.0, width, height / 2.0],
        ];
        let mut worst = 0.0f64;
        for probe in probes {
            let back = shifted.restore(shifted.forward(probe));
            for index in 0..4 {
                let error = f64::from((back[index] - probe[index]).abs());
                worst = worst.max(error);
            }
        }
        worst
    }

    /// Assert that a call is rejected, and hand back the error.
    ///
    /// `expect_err` is denied crate-wide, and a bare `assert!(x.is_err())` would throw the error
    /// away — which is exactly the message a negative control needs to report its margin.
    fn must_reject<T>(result: PipelineResult<T>, what: &str) -> PipelineError {
        match result {
            Ok(_) => panic!("{what} must be rejected, but it was accepted"),
            Err(error) => error,
        }
    }

    /// The position of the `problem` string of a `PipelineError`, for asserting on a message.
    fn problem_of(error: &PipelineError) -> &str {
        match error {
            PipelineError::Geometry { problem, .. }
            | PipelineError::Config { problem, .. }
            | PipelineError::Data { problem, .. }
            | PipelineError::Image { problem, .. } => problem,
            other => panic!("no `problem` field on {other:?}"),
        }
    }

    // ---------------------------------------------------------------------------------------
    // the nine required geometry cases
    // ---------------------------------------------------------------------------------------

    /// The nine required geometry cases: landscape, portrait, square, differing aspect ratios,
    /// odd padding, an extreme ratio, and the corpus canvas.
    const CASES: [(&str, [usize; 2], usize); 9] = [
        ("landscape 128x64 @512", [128, 64], 512),
        ("portrait 64x128 @512", [64, 128], 512),
        ("square 64x64 @512", [64, 64], 512),
        ("wide 3:1 192x64 @512", [192, 64], 512),
        ("tall 1:3 64x192 @512", [64, 192], 512),
        ("corpus square 64x64 @64", [64, 64], 64),
        ("extreme 256x1 @512", [256, 1], 512),
        ("odd 37x21 @64", [37, 21], 64),
        ("asymmetric 128x32 @512", [128, 32], 512),
    ];

    #[test]
    fn case_1_landscape_extent_and_scale() -> PipelineResult<()> {
        let frame = Frame::new([128, 64], 512)?;
        assert_eq!(frame.extent, [512, 256]);
        assert_eq!(frame.scale(), [4.0, 4.0]);
        assert_eq!(frame.pad, [0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn case_2_portrait_extent_and_scale() -> PipelineResult<()> {
        let frame = Frame::new([64, 128], 512)?;
        assert_eq!(frame.extent, [256, 512]);
        assert_eq!(frame.scale(), [4.0, 4.0]);
        assert_eq!(frame.pad, [0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn case_3_square_restores_identically() -> PipelineResult<()> {
        // A square source at a square canvas is scale 1, so the forward map is `pixel / 64` and
        // the inverse is `fraction * 64`. This is the case that would hide an axis transposition
        // in `restore` while still failing nothing else, so it is asserted on the round trip and
        // on the fraction explicitly.
        let frame = Frame::new([64, 64], 64)?;
        assert_eq!(frame.extent, [64, 64]);
        assert_eq!(frame.scale(), [1.0, 1.0]);
        let pixels = [3.0f32, 7.0, 51.0, 60.0];
        assert_eq!(
            frame.forward(pixels),
            [3.0 / 64.0, 7.0 / 64.0, 51.0 / 64.0, 60.0 / 64.0],
            "the forward map at scale 1 is pixel / canvas"
        );
        // The inverse round-trips, and swaps in no axis.
        assert_eq!(frame.restore(frame.forward(pixels)), pixels);
        assert_eq!(
            frame.restore([0.0, 0.25, 0.5, 1.0]),
            [0.0, 16.0, 32.0, 64.0],
            "the inverse must not transpose the axes"
        );
        Ok(())
    }

    #[test]
    fn case_4_wide_aspect_ratio_is_anisotropic() -> PipelineResult<()> {
        // 192x64 at 512: extent 512x171, so the two axes do NOT share a scale. A single `scale`
        // would pass cases 1-3 and fail here, which is why this case exists.
        let frame = Frame::new([192, 64], 512)?;
        assert_eq!(frame.extent, [512, 171]);
        let scale = frame.scale();
        assert!(
            (scale[0] - 512.0 / 192.0).abs() < 1e-12,
            "x scale {}",
            scale[0]
        );
        assert!(
            (scale[1] - 171.0 / 64.0).abs() < 1e-12,
            "y scale {}",
            scale[1]
        );
        assert!(
            (scale[0] - scale[1]).abs() > 0.004,
            "the two axes must differ here, got {scale:?}"
        );
        // The anisotropy is the letterbox's own: 171/64 against 512/192 is 0.2 % at canvas 512.
        let anisotropy = (scale[0] / scale[1] - 1.0).abs();
        assert!(anisotropy < 0.01, "anisotropy {anisotropy} should be small");
        Ok(())
    }

    #[test]
    fn case_5_tall_aspect_ratio_is_anisotropic() -> PipelineResult<()> {
        let frame = Frame::new([64, 192], 512)?;
        assert_eq!(frame.extent, [171, 512]);
        let scale = frame.scale();
        assert!((scale[1] - 512.0 / 192.0).abs() < 1e-12);
        assert!((scale[0] - 171.0 / 64.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn case_6_corpus_canvas_is_scale_one() -> PipelineResult<()> {
        // The corpus is authored at 64x64 and run at canvas 64, so every corpus box is the
        // identity and any error in the corpus path would be a coordinate error, not a scale one.
        let frame = Frame::new([64, 64], 64)?;
        assert_eq!(frame.extent, [64, 64]);
        assert_eq!(frame.scale(), [1.0, 1.0]);
        assert_eq!(frame.image_area(), [0.0, 0.0, 1.0, 1.0]);
        Ok(())
    }

    #[test]
    fn case_7_extreme_ratio_has_a_two_pixel_extent() -> PipelineResult<()> {
        // 256x1 at 512: the height rounds to `python_round(2.0) = 2`, i.e. two canvas rows for
        // one source row. Everything below canvas row 2 is padding, which is the most extreme
        // padding band the corpus cannot produce and the head can still emit boxes into.
        let frame = Frame::new([256, 1], 512)?;
        assert_eq!(frame.extent, [512, 2]);
        assert_eq!(frame.scale(), [2.0, 2.0]);
        assert_eq!(frame.image_area(), [0.0, 0.0, 1.0, 2.0 / 512.0]);
        assert!(frame.in_padding([0.0, 0.5, 0.5, 0.6]));
        assert!(!frame.in_padding([0.0, 0.0, 0.5, 0.5]));
        Ok(())
    }

    #[test]
    fn case_8_odd_source_restores_fractional_coordinates() -> PipelineResult<()> {
        // 37x21 at canvas 64: extent 64x36, scale 1.7297 / 1.7143. Nothing is an integer, so a
        // rounding in the inverse shows up immediately.
        let frame = Frame::new([37, 21], 64)?;
        assert_eq!(frame.extent, [64, 36]);
        let probe = [1.5, 2.25, 30.75, 19.5];
        let restored = frame.restore(frame.forward(probe));
        for index in 0..4 {
            assert!(
                (restored[index] - probe[index]).abs() < 1e-4,
                "coordinate {index}: {} != {}",
                restored[index],
                probe[index]
            );
        }
        Ok(())
    }

    #[test]
    fn case_9_odd_padding_is_one_sided() -> PipelineResult<()> {
        // 128x32 at 512 fills the width and 128 of the height: 384 rows of padding, all below
        // the image, none above and none to either side. This is the shape that makes a
        // "centred" letterbox assumption fail hardest, and it is a real corpus aspect ratio.
        let frame = Frame::new([128, 32], 512)?;
        assert_eq!(frame.extent, [512, 128]);
        assert_eq!(frame.image_area(), [0.0, 0.0, 1.0, 0.25]);
        assert_eq!(frame.pad, [0.0, 0.0], "the pad is at the origin");
        assert!(
            frame.in_padding([0.1, 0.3, 0.2, 0.4]),
            "below the image is padding"
        );
        assert!(
            !frame.in_padding([0.1, 0.2, 0.2, 0.3]),
            "straddling the band edge overlaps the image"
        );
        Ok(())
    }

    #[test]
    fn all_nine_cases_agree_with_the_library_forward_map() -> PipelineResult<()> {
        // The binding test over the whole set: `BoxTarget::from_pixels` owns the truth-side
        // conversion and shares no variable with `restore`, so nothing cancels. Run at the
        // reference canvas, which is where the library has a geometry to offer.
        for (name, source, _) in CASES {
            let frame = Frame::new(source, preprocess::CANVAS)?;
            let geometry = preprocess::geometry(source)?;
            let error = frame.verify_against(library_forward(geometry), 1e-3)?;
            println!("{name}: library-forward max error {error:e} px");
        }
        Ok(())
    }

    #[test]
    fn all_nine_cases_round_trip_through_their_own_algebra() -> PipelineResult<()> {
        // Weaker than the test above by construction (see `verify_inverse`), retained because it
        // is the only check that runs at the *actual* canvas of each case.
        for (name, source, canvas) in CASES {
            let frame = Frame::new(source, canvas)?;
            let error = frame.verify_inverse(1e-3)?;
            println!("{name}: round-trip max error {error:e} px");
        }
        Ok(())
    }

    #[test]
    fn every_case_extent_is_python_round_of_source_times_ratio() -> PipelineResult<()> {
        for (name, source, canvas) in CASES {
            let frame = Frame::new(source, canvas)?;
            let ratio = canvas as f64 / source[0].max(source[1]) as f64;
            for (axis, dimension) in source.iter().enumerate() {
                let expected = python_round(*dimension as f64 * ratio).unwrap_or_default();
                assert_eq!(
                    frame.extent[axis] as i64,
                    expected.max(1),
                    "{name}: axis {axis} is not python_round(source * ratio)"
                );
            }
            assert_eq!(
                frame.extent[0].max(frame.extent[1]),
                canvas,
                "{name}: the extent must fill one canvas axis"
            );
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // the cases the brief names beyond the nine
    // ---------------------------------------------------------------------------------------

    #[test]
    fn border_touching_boxes_restore_exactly() -> PipelineResult<()> {
        // A box flush with all four edges must come back as the whole image, not one pixel
        // short: the box unit is continuous, so x1 = W0 is the right edge and is attainable.
        for canvas in [64usize, 512] {
            let frame = Frame::new([64, 64], canvas)?;
            let whole = frame.restore(frame.forward([0.0, 0.0, 64.0, 64.0]));
            for (index, expected) in [0.0f32, 0.0, 64.0, 64.0].into_iter().enumerate() {
                assert!(
                    (whole[index] - expected).abs() < 1e-4,
                    "canvas {canvas}: edge {index} restored to {} not {expected}",
                    whole[index]
                );
            }
            // A one-pixel box pressed into the bottom-right corner.
            let corner = frame.restore(frame.forward([63.0, 63.0, 64.0, 64.0]));
            for (index, expected) in [63.0f32, 63.0, 64.0, 64.0].into_iter().enumerate() {
                assert!(
                    (corner[index] - expected).abs() < 1e-4,
                    "canvas {canvas}: corner {index} restored to {} not {expected}",
                    corner[index]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn boxes_outside_the_bounds_are_clamped_and_flagged() -> PipelineResult<()> {
        // A 128x64 source at canvas 512 has extent [512, 256] and scale 4, so a canvas fraction
        // f is f * 128 source pixels on both axes.
        let frame = Frame::new([128, 64], 512)?;
        let cases: [([f32; 4], [f32; 4]); 3] = [
            // half out on the right: x1 = 1.1 -> 140.8 source px -> clamp 128
            ([0.9, 0.1, 1.1, 0.2], [115.2, 12.8, 128.0, 25.6]),
            // wholly below the image: the image occupies canvas y <= 0.5
            ([0.1, 0.9, 0.2, 1.0], [12.8, 64.0, 25.6, 64.0]),
            // a negative start: -0.05 -> -6.4 source px -> clamp 0
            ([-0.05, -0.05, 0.1, 0.1], [0.0, 0.0, 12.8, 12.8]),
        ];
        for (canvas_box, expected) in cases {
            let inference = Inference::from_boxes(
                frame,
                [64, 64],
                &[candidate(canvas_box, BoxKind::Object)],
                &config(512),
            )?;
            let detection = inference.detections[0];
            for (index, value) in detection.bbox_xyxy_original.iter().enumerate() {
                assert!(
                    (value - expected[index]).abs() < 1e-3,
                    "box {canvas_box:?} coordinate {index}: {value} != {}",
                    expected[index]
                );
            }
            assert!(
                detection.clipped,
                "box {canvas_box:?} must be flagged clipped"
            );
            // The low-level box is preserved verbatim so the diagnostic is not lost.
            assert_eq!(detection.bbox_xyxy, canvas_box);
            println!(
                "clamped {canvas_box:?} -> {:?}",
                detection.bbox_xyxy_original
            );
        }
        // A box wholly inside the image is not flagged, and carries the text class index.
        let inside = Inference::from_boxes(
            frame,
            [64, 64],
            &[candidate([0.1, 0.1, 0.2, 0.2], BoxKind::Text)],
            &config(512),
        )?;
        assert!(!inside.detections[0].clipped);
        assert!(!inside.detections[0].in_padding);
        assert_eq!(inside.detections[0].class_id, 1);
        assert_eq!(inside.detections[0].kind, BoxKind::Text);
        Ok(())
    }

    #[test]
    fn boxes_in_the_padding_band_are_flagged_and_degenerate() -> PipelineResult<()> {
        // 128x32 at 512: the width is full, the height is 128 of 512, so everything below
        // canvas y = 0.25 is padding.
        let frame = Frame::new([128, 32], 512)?;
        let boxes = [
            candidate([0.4, 0.6, 0.6, 0.8], BoxKind::Object),
            candidate([0.4, 0.2, 0.6, 0.35], BoxKind::Text),
        ];
        let inference = Inference::from_boxes(frame, [64, 64], &boxes, &config(512))?;
        let banded = inference.detections[0];
        assert!(banded.in_padding, "a box below the image is pure padding");
        assert!(banded.clipped, "restoring it must clamp");
        let [x0, y0, x1, y1] = banded.bbox_xyxy_original;
        assert_eq!((x1 - x0) * (y1 - y0), 0.0, "a padded box has zero area");
        let straddling = inference.detections[1];
        assert!(!straddling.in_padding, "a straddling box does overlap");
        assert!(straddling.clipped);
        // Its restored bottom is the image bottom, not the padded canvas extent.
        assert!((straddling.bbox_xyxy_original[3] - 32.0).abs() < 1e-4);
        // The covered area is the straddling box's alone.
        let [sx0, sy0, sx1, sy1] = straddling.bbox_xyxy_original;
        assert_eq!(inference.covered_area(), (sx1 - sx0) * (sy1 - sy0));
        Ok(())
    }

    #[test]
    fn degenerate_boxes_are_mapped_not_rejected() -> PipelineResult<()> {
        // `decode_box` emits `centre +- |size|/2`, so a zero size gives a zero-extent box: legal
        // output that can never match, which this layer must not silently drop or inflate.
        // 100x50 at canvas 512 is extent [512, 256] and scale 5.12, so fraction f is f * 100
        // source px on x and f * 50 on y.
        let frame = Frame::new([100, 50], 512)?;
        assert_eq!(frame.extent, [512, 256]);
        let inference = Inference::from_boxes(
            frame,
            [64, 64],
            &[candidate([0.25, 0.125, 0.25, 0.125], BoxKind::Object)],
            &config(512),
        )?;
        let [x0, y0, x1, y1] = inference.detections[0].bbox_xyxy_original;
        assert_eq!(x0, x1, "zero width must stay zero");
        assert_eq!(y0, y1, "zero height must stay zero");
        assert!((x0 - 25.0).abs() < 1e-3, "x {x0}");
        assert!((y0 - 12.5).abs() < 1e-3, "y {y0}");
        assert!(!inference.detections[0].in_padding);
        // Its IoU with anything is 0, via the library function.
        let other = candidate([0.25, 0.125, 0.5, 0.5], BoxKind::Object);
        let other_inference = Inference::from_boxes(frame, [64, 64], &[other], &config(512))?;
        assert_eq!(
            inference.detections[0].iou(&other_inference.detections[0]),
            0.0
        );
        Ok(())
    }

    #[test]
    fn empty_detections_produce_an_empty_inference() -> PipelineResult<()> {
        // Nothing above threshold: not an error, not a sentinel box, in every case.
        for (name, source, canvas) in CASES {
            let frame = Frame::new(source, canvas)?;
            let inference =
                Inference::from_boxes(frame, [canvas / 8, canvas / 8], &[], &config(canvas))?;
            assert!(inference.detections.is_empty(), "{name}");
            assert_eq!(inference.covered_area(), 0.0, "{name}");
            assert_eq!(inference.image_size, source, "{name}");
            assert_eq!(inference.canvas, [canvas, canvas], "{name}");
            assert_eq!(inference.grid, [canvas / 8, canvas / 8], "{name}");
        }
        Ok(())
    }

    #[test]
    fn bankers_rounding_is_used_not_half_up() -> PipelineResult<()> {
        // A 5x128 source at canvas 64: `5 * (64/128) = 2.5` exactly. Python's round gives 2
        // (half to even), `f64::round` gives 3 (half away from zero). The reference uses
        // Python's, so the extent must be [2, 64].
        let frame = Frame::new([5, 128], 64)?;
        assert_eq!(frame.extent, [2, 64], "half-to-even must choose 2, not 3");
        assert!(
            (5.0f64 * 0.5).round() as usize == 3,
            "the control: f64::round does give 3, so this case does discriminate"
        );
        // What the wrong choice costs: scale 3/5 instead of 2/5, so the right edge moves one
        // canvas pixel, which is 2.5 source pixels at the correct scale.
        let wrong = Frame {
            extent: [3, 64],
            ..frame
        };
        let shift = (wrong.forward([5.0, 0.0, 5.0, 64.0])[0]
            - frame.forward([5.0, 0.0, 5.0, 64.0])[0])
            .abs()
            * 64.0;
        assert!(
            (shift - 1.0).abs() < 1e-5,
            "the half-up extent must move the right edge by 1 canvas px, got {shift}"
        );
        // A self-round-trip cannot see it, which is the point recorded on `verify_inverse`.
        let self_error = round_trip_error_with_pad(&wrong, wrong.pad);
        assert!(
            self_error < 1e-3,
            "a self-round-trip cancels a wrong extent by construction, got {self_error}"
        );
        // The rule itself, from the library's own function.
        assert_eq!(python_round(2.5)?, 2);
        assert_eq!(python_round(3.5)?, 4);
        assert_eq!(python_round(64.5)?, 64);
        println!("half-up extent [3,64] vs correct [2,64]: right edge moves {shift} canvas px");
        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // negative controls: wrong transforms that MUST be rejected
    // ---------------------------------------------------------------------------------------

    #[test]
    fn negative_control_centred_pad_is_rejected() -> PipelineResult<()> {
        // The most likely wrong inverse: assume the letterbox centres the image, so
        // pad_y = (canvas - extent_h)/2 instead of 0. The brief's own `(x_t - pad)/scale` form
        // invites it; the reference pastes at the top-left and does not do it.
        //
        // Recorded finding: a self-round-trip cannot catch this, because `forward` adds the pad
        // and `restore` subtracts it, so any pad cancels identically. Both arms below therefore
        // bind against something external -- the tensor and the library forward map.
        let frame = Frame::new([128, 64], 512)?;
        let centred = [
            0.0,
            f64::from((frame.canvas - frame.extent[1]) as u32) / 2.0,
        ];
        assert_eq!(centred[1], 128.0, "the wrong pad is 128 canvas px");
        let wrong_source_pad = centred[1] / frame.scale()[1];
        assert!((wrong_source_pad - 32.0).abs() < 1e-9);
        let broken = Frame {
            pad: centred,
            ..frame
        };
        // Arm 0: the self round-trip is blind to it. Asserted so nobody mistakes it for a gate.
        assert!(round_trip_error_with_pad(&broken, broken.pad) < 1e-3);
        // Arm 1: the tensor refutes it. A centred pad would leave the top 128 rows as PADDING.
        let rgb = vec![255u8; 128 * 64 * 3];
        let preprocessed = letterbox_at(512, &rgb, [128, 64])?;
        assert_eq!(
            preprocessed.verify_frame()?,
            [0, 0],
            "the content starts in the top-left corner"
        );
        assert_eq!(preprocessed.data[0], preprocess::normalize(255));
        assert_ne!(preprocessed.data[0], PADDING);
        let mut lying = preprocessed.clone();
        lying.frame = broken;
        let rejection = must_reject(
            lying.verify_frame(),
            "a centred-pad frame against the tensor",
        );
        let PipelineError::Data { context, problem } = rejection else {
            panic!("expected a data rejection, got {rejection:?}");
        };
        println!("rejected centred pad against the tensor: [{context}] {problem}");
        // Arm 2: the library forward map refutes it, off by exactly 32 source px.
        let geometry = preprocess::geometry([128, 64])?;
        let rejection = must_reject(
            broken.verify_against(library_forward(geometry), 1e-3),
            "a centred pad against the library forward map",
        );
        let measured = measured_error(&rejection);
        assert!(
            (measured - 32.0).abs() < 1e-3,
            "the centred-pad margin must be 32 px, measured {measured}"
        );
        println!(
            "rejected centred pad against the library: {}",
            problem_of(&rejection)
        );
        println!(
            "margin: centred pad is off by {measured} px; tolerance 1e-3 px -> {:.0}x over",
            measured / 1e-3
        );
        Ok(())
    }

    #[test]
    fn negative_control_missing_canvas_divisor_is_rejected() -> PipelineResult<()> {
        // The other classic: forget the division by `scale`, i.e. treat the canvas fraction as if
        // it were already in source pixels. A self round-trip cannot see this either.
        let frame = Frame::new([400, 300], 512)?;
        assert_eq!(frame.extent, [512, 384]);
        assert!((frame.scale()[0] - 1.28).abs() < 1e-12);
        // The broken inverse: multiply the canvas fraction by the canvas and stop.
        let fraction = frame.forward([100.0, 100.0, 200.0, 200.0]);
        let broken: [f32; 4] = fraction.map(|value| value * frame.canvas as f32);
        let worst = (0..4)
            .map(|index| (broken[index] - [100.0f32, 100.0, 200.0, 200.0][index]).abs())
            .fold(0.0f32, f32::max);
        // x = 200 is 256 canvas px, so the error is (1.28 - 1) * 200 = 56 px.
        assert!(
            (worst - 56.0).abs() < 1e-3,
            "the scale-1 inverse is off by 56 px at x=200, got {worst}"
        );
        // A scale-1 frame is rejected by the library forward map.
        let geometry = preprocess::geometry([400, 300])?;
        let scale_one = Frame {
            extent: frame.source,
            ..frame
        };
        let rejection = must_reject(
            scale_one.verify_against(library_forward(geometry), 1e-3),
            "a scale-1 frame against the library forward map",
        );
        println!("rejected scale-1 inverse: {}", problem_of(&rejection));
        println!(
            "margin: scale-1 inverse is off by {worst} px at x=200 of a 400 px image; \
             tolerance 1e-3 px -> {:.0}x over",
            f64::from(worst) / 1e-3
        );
        Ok(())
    }

    /// The `max error N px` value out of a geometry rejection message, as a number.
    fn measured_error(error: &PipelineError) -> f64 {
        problem_of(error)
            .split("max error ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or(f64::NAN)
    }

    // ---------------------------------------------------------------------------------------
    // parity with the authorities
    // ---------------------------------------------------------------------------------------

    #[test]
    fn forward_matches_box_target_at_the_reference_canvas() -> PipelineResult<()> {
        // At canvas 512 `Frame::new` is `preprocess::geometry` and `Frame::forward` is
        // `BoxTarget::from_pixels`. Asserting that against the library function is the whole
        // justification for this module's arithmetic.
        let sources = [
            [64usize, 64usize],
            [128, 64],
            [64, 128],
            [400, 300],
            [37, 21],
            [256, 1],
            [1000, 37],
        ];
        for source in sources {
            let frame = Frame::new(source, preprocess::CANVAS)?;
            let geometry = preprocess::geometry(source)?;
            assert_eq!(
                [frame.extent[0], frame.extent[1]],
                [geometry.width, geometry.height],
                "{source:?}: extent must equal preprocess::geometry"
            );
            assert!(
                (frame.ratio - geometry.ratio).abs() < f64::EPSILON,
                "{source:?}"
            );
            // Only in-image boxes: `BoxTarget::from_pixels` rejects a box whose x1 <= x0 or
            // that leaves the source, and a 1-pixel-high source cannot hold a 1-px-high box that
            // starts at y = 1. The probe set is built per source so it stays legal.
            let width = source[0] as f32;
            let height = source[1] as f32;
            let boxes = [
                [0.0f32, 0.0, width, height],
                [width / 8.0, height / 8.0, width / 2.0, height / 2.0],
                [
                    width / 3.0,
                    height / 7.0,
                    width / 3.0 + 0.5,
                    height / 7.0 + 0.5,
                ],
            ];
            for pixels in boxes {
                let expected = BoxTarget::from_pixels(pixels, BoxKind::Object, &geometry)
                    .map_err(|error| PipelineError::Data {
                        context: "library forward",
                        problem: format!("{error}"),
                    })?
                    .canvas_box;
                let actual = frame.forward(pixels);
                for index in 0..4 {
                    assert!(
                        (actual[index] - expected[index]).abs() < 1e-6,
                        "{source:?} {pixels:?} coord {index}: {} != {}",
                        actual[index],
                        expected[index]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn letterbox_at_the_reference_canvas_is_bit_identical_to_the_library() -> PipelineResult<()> {
        // `preprocess::letterbox` is pinned to 512. At 512 this module's generalized letterbox
        // must be the *same tensor*, bit for bit, or the generalization silently changed the
        // preprocessing the model runs under.
        let sources = [
            [64usize, 64usize],
            [128, 64],
            [64, 128],
            [400, 300],
            [37, 21],
            [256, 1],
            [1, 256],
            [512, 512],
        ];
        for source in sources {
            let rgb: Vec<u8> = (0..source[0] * source[1] * 3)
                .map(|index| u8::try_from((index * 37 + 11) % 256).unwrap_or_default())
                .collect();
            let library =
                preprocess::letterbox(preprocess::Mode::Rgb, &rgb, source).map_err(|error| {
                    PipelineError::Data {
                        context: "preprocess::letterbox",
                        problem: format!("{error}"),
                    }
                })?;
            let mine = letterbox_at(preprocess::CANVAS, &rgb, source)?;
            assert_eq!(mine.shape, library.shape, "{source:?}: shape");
            assert_eq!(mine.data.len(), library.data.len(), "{source:?}: length");
            let differing = mine
                .data
                .iter()
                .zip(library.data.iter())
                .filter(|(left, right)| left.to_bits() != right.to_bits())
                .count();
            assert_eq!(
                differing, 0,
                "{source:?}: {differing} elements differ from preprocess::letterbox"
            );
            // And the tensor agrees with the frame that describes it.
            mine.verify_frame()?;
            println!(
                "{source:?}: {} elements bit-identical, content origin verified",
                mine.data.len()
            );
        }
        Ok(())
    }

    #[test]
    fn letterbox_pads_the_far_side_with_the_reference_fill() -> PipelineResult<()> {
        // The band is on the right/bottom, never the left/top, and it is `PADDING` (0.0), not
        // -1.0 as a "normalized black" would be. This is the pixel-level statement of pad = 0.
        let source = [128usize, 32usize];
        let rgb = vec![0u8; source[0] * source[1] * 3];
        let preprocessed = letterbox_at(512, &rgb, source)?;
        assert_eq!(preprocessed.frame.extent, [512, 128]);
        let plane = 512 * 512;
        for (x, y) in [(0usize, 400usize), (511, 500), (256, 300)] {
            for channel in 0..3 {
                assert_eq!(
                    preprocessed.data[channel * plane + y * 512 + x],
                    PADDING,
                    "({x},{y}) channel {channel} must be padding"
                );
            }
        }
        // An image sample is the normalized byte: -1.0 for black, not PADDING.
        assert_eq!(preprocessed.data[0], preprocess::normalize(0));
        assert_eq!(preprocess::normalize(0), -1.0);
        assert_eq!(preprocessed.verify_frame()?, [0, 0]);
        Ok(())
    }

    #[test]
    fn a_frame_claiming_the_wrong_extent_is_refuted_by_the_tensor() -> PipelineResult<()> {
        // The observation must catch an *understated* extent too: content appears past
        // pad + extent, which the band check sees.
        let rgb = vec![200u8; 128 * 32 * 3];
        let preprocessed = letterbox_at(512, &rgb, [128, 32])?;
        let mut lying = preprocessed.clone();
        lying.frame.extent = [512, 64];
        let rejection = must_reject(lying.verify_frame(), "an understated extent");
        let PipelineError::Data { context, .. } = rejection else {
            panic!("expected a data rejection, got {rejection:?}");
        };
        println!(
            "rejected understated extent: [{context}] {}",
            problem_of(&rejection)
        );
        // A frame that claims a pad the tensor does not have, in the other direction.
        let mut shifted = preprocessed.clone();
        shifted.frame.pad = [16.0, 0.0];
        assert!(
            shifted.verify_frame().is_err(),
            "a left pad the tensor does not have must be refuted"
        );
        // A fractional pad is not a letterbox offset at all.
        let mut fractional = preprocessed;
        fractional.frame.pad = [0.5, 0.0];
        assert!(fractional.verify_frame().is_err(), "a fractional pad");
        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // configuration and error paths
    // ---------------------------------------------------------------------------------------

    #[test]
    fn config_domains_are_enforced() -> PipelineResult<()> {
        for canvas in [32usize, 64, 96, 160, 512] {
            assert!(config(canvas).validate().is_ok(), "canvas {canvas}");
        }
        assert!(config(48).validate().is_err(), "48 is not a multiple of 32");
        assert!(config(0).validate().is_err());
        assert!(config(MIN_CANVAS / 2).validate().is_err());
        assert!(config(MAX_CANVAS * 2).validate().is_err());
        assert!(
            InferConfig {
                confidence: f32::NAN,
                ..config(64)
            }
            .validate()
            .is_err()
        );
        assert!(
            InferConfig {
                confidence: -0.1,
                ..config(64)
            }
            .validate()
            .is_err()
        );
        assert!(
            InferConfig {
                nms_iou: 1.5,
                ..config(64)
            }
            .validate()
            .is_err()
        );
        // The declared default is the reference's operating point at the corpus canvas.
        assert_eq!(InferConfig::default().confidence, 0.3);
        assert_eq!(InferConfig::default().nms_iou, 0.5);
        assert_eq!(InferConfig::default().canvas, 64);
        Ok(())
    }

    #[test]
    fn a_frame_whose_canvas_disagrees_with_the_config_is_rejected() -> PipelineResult<()> {
        let frame = Frame::new([64, 64], 512)?;
        let mismatch = Inference::from_boxes(frame, [64, 64], &[], &config(64));
        assert!(
            matches!(
                mismatch,
                Err(PipelineError::Config {
                    field: "canvas",
                    ..
                })
            ),
            "a canvas/config disagreement must be a typed error"
        );
        Ok(())
    }

    #[test]
    fn non_finite_boxes_are_rejected_not_clamped() -> PipelineResult<()> {
        let frame = Frame::new([64, 64], 64)?;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let candidate = candidate([bad, 0.0, 0.5, 0.5], BoxKind::Object);
            assert!(
                matches!(
                    Inference::from_boxes(frame, [8, 8], &[candidate], &config(64)),
                    Err(PipelineError::Detection(_))
                ),
                "{bad} must be rejected"
            );
        }
        Ok(())
    }

    #[test]
    fn a_mismatched_pixel_buffer_is_rejected() -> PipelineResult<()> {
        // 64 * 64 * 3 bytes are required; one short is an error naming the sizes.
        let short = vec![0u8; 64 * 64 * 3 - 1];
        match letterbox_at(64, &short, [64, 64]) {
            Err(PipelineError::Image {
                width,
                height,
                problem,
            }) => {
                assert_eq!((width, height), (64, 64));
                assert!(problem.contains("12287"), "{problem}");
            }
            other => panic!("short buffer must be rejected, got {other:?}"),
        }
        // And an empty source is refused before any allocation.
        assert!(Frame::new([0, 64], 64).is_err());
        assert!(Frame::new([64, 0], 64).is_err());
        assert!(Frame::new([1 << 21, 4], 64).is_err());
        Ok(())
    }

    #[test]
    fn detected_boxes_round_trip_to_the_library_type() -> PipelineResult<()> {
        // A caller that wants to score a run must be able to get `DetectedBox` back unchanged.
        let frame = Frame::new([128, 96], 512)?;
        let original = DetectedBox {
            canvas_box: [0.1, 0.2, 0.3, 0.4],
            score: 0.75,
            kind: BoxKind::Text,
            cell: [2, 5],
        };
        let inference = Inference::from_boxes(frame, [64, 64], &[original], &config(512))?;
        assert_eq!(inference.detections[0].as_detected(), original);
        assert_eq!(inference.detections[0].class_id, original.kind.index());
        assert_eq!(inference.detections[0].confidence, 0.75);
        assert_eq!(inference.detections[0].cell, [2, 5]);
        assert_eq!(
            inference.detections[0].bbox_xyxy_canvas_px,
            [51.2, 102.4, 153.6, 204.8]
        );
        assert_eq!(RAW_CHANNELS, neck::HEAD_CHANNELS);
        Ok(())
    }
}
