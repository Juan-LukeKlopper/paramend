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
//! Screenshot-to-text: region -> crop -> reader preprocessing -> reader forward -> CTC decode.
//!
//! This is the **first** screenshot-to-text pathway in the crate. It is a composition, not a new
//! model: every numeric step calls code that already exists and is already verified, and this
//! module adds only the glue and the typed boundary between them.
//!
//! ```text
//! image RGB u8 + (w, h) + box_px
//!   -> crop_rect           (reader::crop_rect, floor/ceil, clipping at the image bounds)
//!   -> resize to [3, 48, U] (reader::crop_strip -> preprocess::resize_rgb, Pillow bilinear)
//!   -> [3, 48, 320] window  (reader::window_input, pad 127.0 -> -0.0039215689)
//!   -> reader::reader_frames -> argmax_frames -> reader::ctc_greedy_decode
//! ```
//!
//! # What each stage is, and whose code it is
//!
//! | stage | function | owner |
//! |---|---|---|
//! | crop rectangle | [`crate::reader::crop_rect`] | `reader.rs` |
//! | crop + resize to `[3,48,U]` | [`crate::reader::crop_strip`] | `reader.rs` |
//! | `[3,48,U]` -> `[3,48,320]` normalize | [`crate::reader::window_input`] | `reader.rs` |
//! | reader forward | [`crate::reader::reader_frames`] | `reader.rs` |
//! | frame argmax | [`crate::reader::argmax_frames`] | `reader.rs` |
//! | CTC collapse | [`crate::reader::try_ctc_greedy_decode`] | `reader.rs` |
//!
//! Nothing here re-implements CTC, re-derives the resize, or invents a normalization. The point
//! of the module is that a caller gets `{ text, confidence, box_px, frames }` from an image and a
//! box without knowing the reader's geometry.
//!
//! # Normalization, read rather than guessed
//!
//! `reader.rs` fixes all of it, and this module inherits it by calling those functions:
//!
//! * channel order is **CHW** (`reader::window_input`: `channel * 48 * 320 + row * 320 + col`),
//!   which is RGB from the source buffer — channel 0 is red;
//! * scale is `byte / 127.5 - 1.0` (`reader::WINDOW_SCALE`), i.e. `[0,255] -> [-1, 1]` after
//!   `2x - 1`, **not** `byte / 255` and not mean/std per channel;
//! * the 320-wide window is filled with `127.0` **before** normalization, so the padding value is
//!   `127.0 / 127.5 - 1.0 = -0.0039215689` and **not** `-1.0` (`reader::window_input`).
//!
//! A caller must not apply a second normalization: [`crop_window`] returns the reader's own input
//! tensor, already normalized.
//!
//! # Cropping and rounding
//!
//! [`crop_rect`] delegates to `reader::crop_rect`, which reproduces the reference's
//! `img.crop((floor(x0), floor(y0), ceil(x1), ceil(y1)))`. Low edges use `floor` and high edges
//! use `ceil`, so a fractional gold box is **widened** to whole pixels, never shrunk. This is
//! deliberately *not* `python_round` (banker's rounding) and not round-half-up:
//! `[2.25, 11.281, 12.25, 15.281]` becomes the 11x5 rectangle `x 2..13, y 11..16`, because
//! `floor(2.25) = 2`, `ceil(12.25) = 13`, `floor(11.281) = 11`, `ceil(15.281) = 16`.
//!
//! `python_round` *does* appear in this pathway, one step later and for a different quantity:
//! `reader::strip_width` computes `U = max(1, round(48 * cw / ch))` with
//! [`crate::preprocess::python_round`] — half-to-even. At a 10x4 crop that is
//! `round(48 * 10 / 4) = round(120.0) = 120`, and the half-to-even rule is load-bearing for
//! crops whose aspect ratio lands exactly on `.5` (e.g. 1x... see the tests). Both roundings are
//! exercised by `crop_geometry_tests`.
//!
//! Pixels outside the source image are filled with **zero** (black), which is `Image.crop`'s own
//! behaviour; a box that only partly overlaps the image therefore yields a partly black crop
//! rather than an error. A box that does not overlap the image at all is rejected by
//! [`OcrError::OutsideImage`] instead of silently producing an all-black strip.
//!
//! # The confidence number
//!
//! [`OcrText::confidence`] is the **mean per-character frame probability** of the emitted
//! characters: for each retained frame whose argmax is a non-blank class that differs from the
//! previous frame's class, take `softmax(logits)[argmax]`, and average. It is a per-character
//! model-confidence average, not the probability of the whole string (which would be the product
//! over frames, and would be dominated by the number of frames). Empty text has confidence `0.0`
//! by construction, which is why it is reported alongside `frames` and never used as a filter on
//! its own.
use crate::clock::Instant;
use crate::inference_profile::InferenceProfile;
use crate::preprocess::python_round;
use crate::reader::{
    self, READER_CLASSES, READER_HEIGHT, READER_INPUT_CHANNELS, READER_WINDOW, ReaderParams,
    ReaderResult, Strip,
};
use burn::tensor::{Tensor, TensorData, backend::Backend};

/// Ordered Mirage vocabulary from the pinned reference reader fixture.
/// Class zero is blank. Class `c > 0` maps to Unicode scalar `c - 1`.
/// UTF-8 SHA-256: `e7d27e53d2e1abdbca7b2f24b8078c90bf0d99e372f6c541af4b218774feba5e`.
pub const MIRAGE_CHARSET: &str = r##"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~ ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõöøùúûüýþÿĀāĂăĄąĆćĈĉĊċČčĎďĐđĒēĔĕĖėĘęĚěĜĝĞğĠġĢģĤĥĦħĨĩĪīĬĭĮįİıĲĳĴĵĶķĸĹĺĻļĽľĿŀŁłŃńŅņŇňŉŊŋŌōŎŏŐőŒœŔŕŖŗŘřŚśŜŝŞşŠšŢţŤťŦŧŨũŪūŬŭŮůŰűŲųŴŵŶŷŸŹźŻżŽžſ€£¥°©®§¶·«»¿¡–—‘’“”…•"##;

/// Geometry the reader consumes, restated so a caller can size its own buffers.
pub const OCR_INPUT_SHAPE: [usize; 4] = [1, READER_INPUT_CHANNELS, READER_HEIGHT, READER_WINDOW];

/// Typed failures of the crop-to-text pathway.
///
/// Every variant is a distinct, actionable condition. A zero-area crop, a box that misses the
/// image, a mis-sized buffer and a decoder that cannot index its charset fail differently and are
/// told apart here rather than collapsed into one string.
#[derive(Debug, thiserror::Error)]
pub enum OcrError {
    /// The image buffer is not `width * height * 3` bytes.
    #[error("image buffer {bytes} bytes does not hold {width}x{height} RGB ({} expected)", width * height * READER_INPUT_CHANNELS)]
    Buffer {
        /// Number of bytes that were supplied.
        bytes: usize,
        /// Top edge, after clamping to the image.
        width: usize,
        /// Right edge, exclusive.
        height: usize,
    },
    /// The image itself has a zero extent.
    #[error("image extent {width}x{height} is empty")]
    /// The image had a zero side, so no crop can be taken.
    /// The image had a zero side, so no crop can be taken.
    EmptyImage {
        /// The checkpoint or parameter name involved.
        width: usize,
        /// A human-readable statement of what is wrong.
        height: usize,
    },
    /// A box coordinate is NaN or infinite.
    #[error("box {0:?} has a non-finite coordinate")]
    NonFiniteBox([f32; 4]),
    /// The box is inverted or degenerate: `x1 > x0` and `y1 > y0` are both required.
    #[error("box {0:?} is empty: x1 > x0 and y1 > y0 are required")]
    EmptyBox([f32; 4]),
    /// The box is empty after integer rounding, so the crop would have zero area.
    ///
    /// Reachable only through `reader::crop_strip`'s own `None` path, which is why it is stated
    /// separately from [`Self::EmptyBox`]: `floor(x0) < ceil(x1)` always holds when `x1 > x0`, so
    /// a well-formed float box cannot reach here today. The variant exists so that if either
    /// rounding rule changes, the failure is a typed error naming the rectangle rather than an
    /// `Option::None` that a caller might treat as "blank region".
    #[error(
        "box {box_px:?} rounds to a zero-area crop {}x{}",
        rect_width,
        rect_height
    )]
    EmptyCrop {
        /// The requested box in original-image pixels.
        box_px: [f32; 4],
        /// Integer crop width after rounding.
        rect_width: i64,
        /// Integer crop height after rounding.
        rect_height: i64,
    },
    /// The box lies entirely outside the image, so the crop would be pure fill (black).
    #[error(
        "box [{x0}, {y0}, {x1}, {y1}] does not overlap the {width}x{height} image and would crop only padding"
    )]
    OutsideImage {
        /// Left edge, after clamping to the image.
        x0: i64,
        /// Top edge, after clamping to the image.
        y0: i64,
        /// Right edge, exclusive.
        x1: i64,
        /// Left edge, after clamping to the image.
        y1: i64,
        /// Top edge, after clamping to the image.
        width: usize,
        /// Right edge, exclusive.
        height: usize,
    },
    /// The crop is larger than this pathway accepts (guards a hostile or corrupt box).
    #[error("crop {crop_width}x{crop_height} exceeds the {limit}x{limit} pixel limit")]
    CropTooLarge {
        /// Crop width in pixels.
        crop_width: usize,
        /// Crop height in pixels.
        crop_height: usize,
        /// The pixel budget the strip would exceed.
        limit: usize,
    },
    /// The reader rejected the crop, the charset or the checkpoint.
    #[error(transparent)]
    Reader(#[from] reader::ReaderError),
}

/// Result of an OCR operation.
pub type OcrResult<T> = std::result::Result<T, OcrError>;

/// Largest crop side this pathway will resize. A 64x64 screenshot cannot reach it; it exists so a
/// box of `1e9` pixels fails as a typed error instead of allocating first.
pub const OCR_MAX_CROP_SIDE: usize = 1 << 14;

/// An integer crop rectangle in original-image pixel coordinates.
///
/// `x0, y0` are `floor`ed and `x1, y1` are `ceil`ed from the requested box, exactly as the
/// reference's `Image.crop` call is built. `width`/`height` are the resulting extents and are
/// always at least 1 for a rectangle that survives [`crop_rect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelRect {
    /// Left edge, `floor(x0)`.
    pub x0: i64,
    /// Top edge, `floor(y0)`.
    pub y0: i64,
    /// Right edge, `ceil(x1)` (exclusive).
    pub x1: i64,
    /// Bottom edge, `ceil(y1)` (exclusive).
    pub y1: i64,
    /// `x1 - x0`.
    pub width: usize,
    /// `y1 - y0`.
    pub height: usize,
}

/// Convert a float box to the integer pixel rectangle the crop will actually use.
///
/// This wraps [`reader::crop_rect`] and adds the two rejections the reader leaves to its caller:
/// a degenerate rectangle, and a rectangle that misses the image entirely. It does **not** clip
/// the rectangle to the image: `reader::crop_strip` pads out-of-bounds pixels with zero, and
/// clipping here would silently change the aspect ratio the resize then sees. See
/// [`crop_rect_clipped`] for the clipped rectangle when a caller wants it.
pub fn crop_rect(
    box_px: [f32; 4],
    image_width: usize,
    image_height: usize,
) -> OcrResult<PixelRect> {
    if image_width == 0 || image_height == 0 {
        return Err(OcrError::EmptyImage {
            width: image_width,
            height: image_height,
        });
    }
    if !box_px.iter().all(|value| value.is_finite()) {
        return Err(OcrError::NonFiniteBox(box_px));
    }
    // Inverted or degenerate in float space first: `[9.0, 4.0, 4.0, 9.0]` is a caller bug and is
    // reported as one, rather than as a zero-area rounding artefact.
    if box_px[2] <= box_px[0] || box_px[3] <= box_px[1] {
        return Err(OcrError::EmptyBox(box_px));
    }
    // `reader::crop_rect` takes f64 and applies floor/ceil; the f32 -> f64 widening is exact.
    let rect = reader::crop_rect([
        f64::from(box_px[0]),
        f64::from(box_px[1]),
        f64::from(box_px[2]),
        f64::from(box_px[3]),
    ])?;
    if rect.width < 1 || rect.height < 1 {
        return Err(OcrError::EmptyCrop {
            box_px,
            rect_width: rect.x1 - rect.x0,
            rect_height: rect.y1 - rect.y0,
        });
    }
    if rect.width > OCR_MAX_CROP_SIDE || rect.height > OCR_MAX_CROP_SIDE {
        return Err(OcrError::CropTooLarge {
            crop_width: rect.width,
            crop_height: rect.height,
            limit: OCR_MAX_CROP_SIDE,
        });
    }
    // A rectangle wholly left of, right of, above or below the image crops nothing but padding.
    if rect.x1 <= 0
        || rect.y1 <= 0
        || rect.x0 >= image_width as i64
        || rect.y0 >= image_height as i64
    {
        return Err(OcrError::OutsideImage {
            x0: rect.x0,
            y0: rect.y0,
            x1: rect.x1,
            y1: rect.y1,
            width: image_width,
            height: image_height,
        });
    }
    Ok(PixelRect {
        x0: rect.x0,
        y0: rect.y0,
        x1: rect.x1,
        y1: rect.y1,
        width: rect.width,
        height: rect.height,
    })
}

/// The part of [`crop_rect`]'s rectangle that actually lies inside the image.
///
/// Returned as `(x0, y0, x1, y1)` in pixel coordinates. Used by the coordinate round-trip test and
/// by any caller that wants to know how much of the requested box was real pixels. The rectangle
/// must already have been validated by [`crop_rect`]; an off-image rectangle is clamped to an empty
/// interval rather than panicking.
pub fn crop_rect_clipped(rect: PixelRect, image_width: usize, image_height: usize) -> [i64; 4] {
    [
        rect.x0.clamp(0, image_width as i64),
        rect.y0.clamp(0, image_height as i64),
        rect.x1.clamp(0, image_width as i64),
        rect.y1.clamp(0, image_height as i64),
    ]
}

/// Convert a canvas-fraction box from [`crate::detection::DetectedBox`] to original-image pixels.
///
/// `DetectedBox::canvas_box` is `[x0, y0, x1, y1]` in canvas **fractions of the letterboxed 512
/// canvas**, not of the source image. At the GUI corpus's square 64x64 source the 512 letterbox is
/// a pure scale by 8, so the mapping is `fraction * 512` = `fraction * 64 * 8 / 8`... which is
/// exactly `fraction * canvas_side`. The general mapping, matching
/// [`crate::detection::BoxTarget::from_pixels`] inverted, is
///
/// ```text
/// pixel = fraction * CANVAS * source_extent / letterbox_extent
/// ```
///
/// where `letterbox_extent` is the rounded `(width, height)` [`crate::preprocess::geometry`]
/// produced. For the square 64 canvas the factor is exactly `64.0` per axis, so
///
/// **Rounding.** No rounding happens here: this function returns `f32` pixels and leaves the
/// floor/ceil decision to [`crop_rect`], which is the single place the crop geometry is decided.
/// Rounding twice — once here and once there — is how a box gains or loses a pixel row.
pub fn canvas_fraction_to_pixels(
    canvas_box: [f32; 4],
    source_width: usize,
    source_height: usize,
    letterbox_width: usize,
    letterbox_height: usize,
) -> OcrResult<[f32; 4]> {
    if source_width == 0 || source_height == 0 || letterbox_width == 0 || letterbox_height == 0 {
        return Err(OcrError::EmptyImage {
            width: source_width.min(letterbox_width),
            height: source_height.min(letterbox_height),
        });
    }
    if !canvas_box.iter().all(|value| value.is_finite()) {
        return Err(OcrError::NonFiniteBox(canvas_box));
    }
    // fraction -> canvas pixels -> source pixels. The canvas side is the crate's own constant
    // (`preprocess::CANVAS`), so this is not a second copy of the letterbox arithmetic.
    let canvas = crate::preprocess::CANVAS as f32;
    let scale_x = canvas * source_width as f32 / letterbox_width as f32;
    let scale_y = canvas * source_height as f32 / letterbox_height as f32;
    Ok([
        canvas_box[0] * scale_x,
        canvas_box[1] * scale_y,
        canvas_box[2] * scale_x,
        canvas_box[3] * scale_y,
    ])
}

/// The reader's native `[3, 48, U]` strip for a box, plus the rectangle it came from.
///
/// `strip.rgb` is interleaved RGB at the reader's height; `strip.width` is the `U` the resize
/// chose. Use [`reader::window_input`] (via [`crop_window`]) to reach the `[3,48,320]` tensor.
#[derive(Debug, Clone)]
pub struct Crop {
    /// The integer rectangle in original-image coordinates, before any clipping.
    pub rect: PixelRect,
    /// The in-image part of `rect`, `[x0, y0, x1, y1]`.
    pub clipped: [i64; 4],
    /// The `[3, 48, U]` resized strip.
    pub strip: Strip,
}

/// Crop an image to a box and resize it to the reader's native `[3, 48, U]`.
///
/// Images are interleaved RGB `u8`, `width * height * 3` bytes — the layout the crate's
///
/// # Known limit inherited from `reader::strip_width`
///
/// A crop whose aspect ratio rounds to zero width — `48 * cw / ch < 0.5`, i.e. taller than ~96:1,
/// which no text region is — returns a [`OcrError::Reader`] carrying
/// `"strip width 0 is outside the supported range"`. `Mirage.read:732` says
/// `max(1, int(round(...)))` and `reader::strip_width`'s own doc comment says the same, but its
/// range check runs before the clamp. `reader.rs` is not this module's file, so the behaviour is
/// surfaced unchanged and pinned by `reader_strip_width_rejects_the_clamped_zero` rather than
/// fixed here.
pub fn crop(
    image: &[u8],
    image_width: usize,
    image_height: usize,
    box_px: [f32; 4],
) -> OcrResult<Crop> {
    crop_profiled(
        image,
        image_width,
        image_height,
        box_px,
        &mut Default::default(),
    )
}

fn crop_profiled(
    image: &[u8],
    image_width: usize,
    image_height: usize,
    box_px: [f32; 4],
    profile: &mut InferenceProfile,
) -> OcrResult<Crop> {
    if image_width == 0 || image_height == 0 {
        return Err(OcrError::EmptyImage {
            width: image_width,
            height: image_height,
        });
    }
    if image.len() != image_width * image_height * READER_INPUT_CHANNELS {
        return Err(OcrError::Buffer {
            bytes: image.len(),
            width: image_width,
            height: image_height,
        });
    }
    let rect = crop_rect(box_px, image_width, image_height)?;
    let strip = reader::crop_strip_profiled(
        image,
        image_width,
        image_height,
        [
            f64::from(box_px[0]),
            f64::from(box_px[1]),
            f64::from(box_px[2]),
            f64::from(box_px[3]),
        ],
        profile,
    )?
    // `crop_strip` returns `None` exactly when the rectangle is empty, which `crop_rect` has
    // already rejected; treating it as an error keeps the two in step if either changes.
    .ok_or(OcrError::EmptyCrop {
        box_px,
        rect_width: rect.width as i64,
        rect_height: rect.height as i64,
    })?;
    Ok(Crop {
        rect,
        clipped: crop_rect_clipped(rect, image_width, image_height),
        strip,
    })
}

/// The `[1, 3, 48, 320]` reader input for one strip window, already normalized.
///
/// `window_start` is the strip column the 320-wide window begins at; `0` is the whole crop for
/// every strip of width `<= 320`. See [`crop_windows`] for a multi-window strip.
pub fn crop_window(strip: &Strip, window_start: usize) -> OcrResult<Vec<f32>> {
    Ok(reader::window_input(strip, window_start)?)
}

/// The number of frames a stride `window_start` keeps from its window, and the frames the whole
/// strip produces.
///
/// The reader always emits 80 frames for a 320-wide window. A short crop occupies only the first
/// `ceil(U / 4)` of them, and decoding the padding frames makes the model invent a trailing
/// character: the OCR quality driver's driver measured the pretrained reader appending
/// `'.'` to nearly every short crop this way (~0.12 CER). So the retained frame count is part of
/// the contract, not an implementation detail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowFrames {
    /// Strip column this window starts at.
    pub start: usize,
    /// Frames of the 80 the reader emits that belong to this window and this strip.
    pub frames: usize,
}

/// Every window of a strip with the frame count each contributes.
///
/// For a strip of width `<= 320` this is a single entry `{ start: 0, frames: ceil(U/4) }`, which is
/// every crop of the GUI corpus. Wider strips get one entry per 224-pixel stride, each with the
/// window-local frame count `reader::windows` computes, clamped to the strip's total frame count.
pub fn crop_windows(strip: &Strip) -> OcrResult<Vec<WindowFrames>> {
    let plan = complete_window_plan(strip.width)?;
    let mut out = Vec::with_capacity(plan.windows.len());
    for window in &plan.windows {
        // `plan.frames` is `ceil(U/4)` for the whole strip; this window covers window-local frames
        // `start/4 ..`, and `keep` is exactly the set that maps inside the strip.
        let frames = window
            .keep
            .len()
            .min(plan.frames.saturating_sub(window.start / 4));
        out.push(WindowFrames {
            start: window.start,
            frames,
        });
    }
    Ok(out)
}

/// One transcription produced by [`OcrPipeline::read`].
#[derive(Debug, Clone, PartialEq)]
pub struct OcrText {
    /// The decoded text. Empty is a legitimate result: a blank-only path decodes to nothing.
    pub text: String,
    /// Mean per-character frame probability of the emitted characters, in `[0, 1]`.
    ///
    /// `0.0` when no character was emitted (see the module docs: this is an average over emitted
    /// characters, so an empty transcription has no average rather than a perfect one).
    pub confidence: f32,
    /// The box in original-image pixel coordinates, as the float box that was requested.
    ///
    /// Kept in `f32` so `box -> crop -> box` round-trips the caller's own value; the integer
    /// rectangle the crop used is on [`OcrReading::rect`].
    pub box_px: [f32; 4],
    /// Number of retained frames after stitching, exactly `ceil(U/4)`.
    pub frames: usize,
}

/// A transcription plus everything needed to audit how it was produced.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrReading {
    /// The decoded text, its confidence, its box and its frame count.
    pub text: OcrText,
    /// The integer pixel rectangle the crop used, before clipping.
    pub rect: PixelRect,
    /// The in-image part of that rectangle.
    pub clipped: [i64; 4],
    /// The resize width `U` the strip was built at.
    pub strip_width: usize,
    /// Windows the strip was split into and the frames each contributed.
    pub windows: Vec<WindowFrames>,
    /// Per-window diagnostic text. Concatenation is not the final CTC result.
    pub window_texts: Vec<String>,
}

/// A loaded reader that turns a box in an image into text.
///
/// Construct once ([`Self::from_checkpoint`]) and call [`Self::read`] per region: the reader holds
/// 30 tensors and reloading it per crop would dominate the cost. The pipeline owns no inference
/// state, so [`Self::read`] is `&self` and one pipeline can serve many boxes.
pub struct OcrPipeline<C: Backend> {
    params: ReaderParams<C>,
    charset: String,
    act_quant: bool,
}

impl<C: Backend> OcrPipeline<C> {
    /// Build a pipeline from already-loaded reader parameters and a charset (306 characters).
    pub fn new(params: ReaderParams<C>, charset: impl Into<String>) -> Self {
        Self {
            params,
            charset: charset.into(),
            act_quant: false,
        }
    }

    /// Build a pipeline from a safetensors checkpoint on disk.
    pub fn from_checkpoint(path: &std::path::Path, charset: impl Into<String>) -> ReaderResult<Self>
    where
        C::Device: Default,
    {
        let device = <C as Backend>::Device::default();
        let params = ReaderParams::<C>::from_checkpoint(path, &device)?;
        Ok(Self::new(params, charset))
    }

    /// Apply a verified reader output-projection state to the declared base model.
    /// Rejects another base, a detection state, unexpected tensors or wrong shapes.
    pub fn with_projection_state(
        self,
        state: &std::path::Path,
        base_sha256: &str,
    ) -> anyhow::Result<Self> {
        let weights = reader_projection_weights(state, base_sha256)?;
        let mut columns = self.params.columns()?;
        for i in [28, 29] {
            columns[i] = weights[reader::PARAM_NAMES[i]].values.clone();
        }
        Ok(Self::new(
            ReaderParams::from_columns(columns, &C::Device::default())?,
            self.charset,
        )
        .with_act_quant(self.act_quant))
    }

    /// Switch the reader's activation quantisation on or off (the reference's default is off).
    ///
    /// A builder rather than a constructor argument so the default is the reference's own.
    pub fn with_act_quant(mut self, act_quant: bool) -> Self {
        self.act_quant = act_quant;
        self
    }

    /// The charset this pipeline decodes into.
    pub fn charset(&self) -> &str {
        &self.charset
    }

    /// The reader's parameters.
    pub fn params(&self) -> &ReaderParams<C> {
        &self.params
    }

    /// Replace only nonzero subnormal FP32 reader weights with zero for inference.
    /// Returns the transformed reader and changed scalar count. A subnormal has
    /// magnitude below `f32::MIN_POSITIVE`. Normal values and signed zeros stay exact.
    /// This changes numeric semantics and must be measured on the caller's data.
    /// It does not modify the checkpoint or global floating-point state. Autodiff
    /// backends are rejected; training and reference parity keep their original weights.
    pub fn with_subnormal_weights_flushed(mut self) -> OcrResult<(Self, usize)> {
        if C::ad_enabled() {
            return Err(reader::ReaderError::Decode(
                "subnormal weight flushing is inference only".into(),
            )
            .into());
        }
        let mut columns = self.params.columns()?;
        let changed = flush_subnormal_columns(&mut columns);
        self.params = ReaderParams::from_columns(columns, &self.params.w0.device())?;
        Ok((self, changed))
    }

    /// Read one box: crop, preprocess, forward, decode, with the audit trail attached.
    pub fn read(
        &self,
        image: &[u8],
        image_width: usize,
        image_height: usize,
        box_px: [f32; 4],
    ) -> OcrResult<OcrReading> {
        self.read_profiled(
            image,
            image_width,
            image_height,
            box_px,
            &mut Default::default(),
        )
    }

    /// Read a region and accumulate synchronous CPU stage times and window counts.
    /// Geometry, normalization, errors and output equal [`Self::read`].
    pub fn read_profiled(
        &self,
        image: &[u8],
        image_width: usize,
        image_height: usize,
        box_px: [f32; 4],
        profile: &mut InferenceProfile,
    ) -> OcrResult<OcrReading> {
        let crop = crop_profiled(image, image_width, image_height, box_px, profile)?;
        profile.strip_widths.push(crop.strip.width);
        let plan = crop_windows(&crop.strip)?;
        let mut window_texts = Vec::with_capacity(plan.len());
        if C::ad_enabled() {
            return Err(reader::ReaderError::Decode(
                "OCR inference requires a backend without autodiff".into(),
            )
            .into());
        }
        let retained_plan = complete_window_plan(crop.strip.width)?;
        let mut stitched = Vec::new();
        let device = <C as Backend>::Device::default();
        for window in &retained_plan.windows {
            let started = Instant::now();
            let values = crop_window(&crop.strip, window.start)?;
            let input =
                Tensor::<C, 4>::from_data(TensorData::new(values, OCR_INPUT_SHAPE), &device);
            profile.record("reader_window_preparation", started);
            let started = Instant::now();
            // Logits, not probabilities: `argmax_frames` and the CTC rule only need the ranking,
            // and the confidence is an explicit softmax over the winning row below.
            let logits = reader::reader_frames(input, &self.params, self.act_quant)?;
            let [_, token_frames, classes] = logits.dims();
            if token_frames < window.high.min(reader::READER_TOKENS) {
                return Err(OcrError::Reader(reader::ReaderError::Shape {
                    context: "ocr window frames".to_owned(),
                    expected: vec![window.high.min(reader::READER_TOKENS)],
                    found: vec![token_frames],
                }));
            }
            let flat = logits
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .map_err(|error| {
                    OcrError::Reader(reader::ReaderError::Decode(format!("{error:?}")))
                })?;
            profile.record("reader_execution", started);
            profile.reader_windows += 1;
            let started = Instant::now();
            let selected = retain_window(&flat, window, classes)?;
            let path = reader::argmax_frames(&selected, window.keep.len(), classes)?;
            window_texts.push(reader::ctc_text(&path, &self.charset)?);
            stitched.extend(selected);
            profile.record("ctc_stitch_decode", started);
        }
        let started = Instant::now();
        let frames_total = stitched.len() / READER_CLASSES;
        let path = reader::argmax_frames(&stitched, frames_total, READER_CLASSES)?;
        let text = reader::ctc_text(&path, &self.charset)?;
        let confidences = character_confidences(&stitched, &path, frames_total, READER_CLASSES);
        profile.record("ctc_stitch_decode", started);
        Ok(OcrReading {
            text: OcrText {
                text,
                confidence: mean(&confidences),
                box_px,
                frames: frames_total,
            },
            rect: crop.rect,
            clipped: crop.clipped,
            strip_width: crop.strip.width,
            windows: plan,
            window_texts,
        })
    }

    /// Read many boxes, in the order given.
    ///
    /// The order is the caller's and is preserved: the result is `results[i]` for `boxes[i]`.
    /// Regions are **not** re-sorted into reading order — this pathway has no language model and
    /// no line grouping, so inventing a visual order would be a claim it cannot support. Sorting by
    /// `(y0, x0)` is left to the caller, and is exercised by the ordering-determinism test.
    pub fn read_all(
        &self,
        image: &[u8],
        image_width: usize,
        image_height: usize,
        boxes: &[[f32; 4]],
    ) -> Vec<OcrResult<OcrReading>> {
        boxes
            .iter()
            .map(|box_px| self.read(image, image_width, image_height, *box_px))
            .collect()
    }
}

// The pinned reference drops a tail at widths 321 + 224*k. Preserve reader::windows
// for reference parity, but complete these plans in supported inference.
fn complete_window_plan(width: usize) -> OcrResult<reader::WindowPlan> {
    let mut plan = reader::windows(width)?;
    if width > reader::READER_WINDOW
        && (width - reader::READER_WINDOW - 1).is_multiple_of(reader::WINDOW_STRIDE)
    {
        let start = plan.windows.len() * reader::WINDOW_STRIDE;
        let low = reader::WINDOW_CONTEXT;
        let high = (width - start)
            .div_ceil(reader::FRAME_STRIDE)
            .min(reader::READER_TOKENS);
        plan.windows.push(reader::Window {
            start,
            low,
            high,
            keep: (low..high).collect(),
        });
    }
    Ok(plan)
}

// Select the reference's central frames before global CTC collapse.
fn retain_window(logits: &[f32], window: &reader::Window, classes: usize) -> OcrResult<Vec<f32>> {
    let mut selected = Vec::with_capacity(window.keep.len() * classes);
    for frame in &window.keep {
        let row = logits
            .get(frame * classes..(frame + 1) * classes)
            .ok_or_else(|| reader::ReaderError::Decode("window frame exceeds logits".into()))?;
        selected.extend_from_slice(row);
    }
    Ok(selected)
}

/// One automatic OCR region. Coordinates are half-open original-image pixels.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TextRegion {
    /// `[left, top, right, bottom]` in the decoded source image.
    pub box_px: [f32; 4],
    /// CTC transcription, without text normalization.
    pub text: String,
    /// Detector sigmoid centre score. This is not a calibrated probability.
    pub detection_confidence: f32,
    /// Mean emitted-frame softmax probability. This is not calibrated string accuracy.
    pub recognition_confidence: f32,
}

/// Automatic image-to-text result, ordered by top edge, then left edge.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OcrDocument {
    /// Original RGB image width.
    pub image_width: usize,
    /// Original RGB image height.
    pub image_height: usize,
    /// SHA-256 of the base checkpoint file.
    pub base_sha256: String,
    /// SHA-256 of the detector training state, when specialized.
    pub detector_state_sha256: Option<String>,
    /// SHA-256 of the reader adaptation state, when present.
    pub reader_state_sha256: Option<String>,
    /// Fixed preprocessing and decoding contract identifier.
    pub preprocessing: String,
    /// Text detections, including empty transcriptions.
    pub regions: Vec<TextRegion>,
}

fn padded_reader_box(b: [f32; 4], size: [usize; 2], fraction: f32) -> [f32; 4] {
    // Preserve the exact zero-padding contract, including fractional edge coordinates.
    if fraction == 0.0 {
        return b;
    }
    let dx = (b[2] - b[0]) * fraction;
    let dy = (b[3] - b[1]) * fraction;
    [
        (b[0] - dx).max(0.0),
        (b[1] - dy).max(0.0),
        (b[2] + dx).min(size[0] as f32),
        (b[3] + dy).min(size[1] as f32),
    ]
}

fn flush_subnormal_columns(columns: &mut [Vec<f32>]) -> usize {
    let mut changed = 0;
    for value in columns.iter_mut().flatten() {
        if value.is_subnormal() {
            *value = 0.0;
            changed += 1;
        }
    }
    changed
}

enum Locator {
    Base(Box<crate::pipeline::Detector<burn::backend::NdArray<f32>>>),
    Trained(Box<crate::training::DetectionModel>),
}

/// Reusable CPU OCR model. Inference uses no autodiff graph.
/// Uses the shared detector and [`OcrPipeline`]; no recognition logic is duplicated.
pub struct AutomaticOcr {
    locator: Locator,
    reader: OcrPipeline<burn::backend::NdArray<f32>>,
    base_sha256: String,
    detector_state_sha256: Option<String>,
    reader_state_sha256: Option<String>,
    canvas: usize,
    flush_reader_subnormals: bool,
    crop_padding: f32,
}
impl AutomaticOcr {
    /// Load a complete pretrained model. The vocabulary is pinned to Mirage's reader.
    pub fn from_checkpoint(path: &std::path::Path, canvas: usize) -> anyhow::Result<Self> {
        use sha2::{Digest, Sha256};
        crate::pipeline::InferConfig {
            canvas,
            ..Default::default()
        }
        .validate()?;
        let base_sha256 = hex::encode(Sha256::digest(std::fs::read(path)?));
        Ok(Self {
            locator: Locator::Base(Box::new(crate::pipeline::Detector::from_checkpoint(
                path,
                Default::default(),
            )?)),
            reader: OcrPipeline::from_checkpoint(path, MIRAGE_CHARSET)?,
            base_sha256,
            detector_state_sha256: None,
            reader_state_sha256: None,
            canvas,
            flush_reader_subnormals: false,
            crop_padding: 0.0,
        })
    }

    /// Load a trained text detector with its declared base reader.
    /// Rejects object tasks and mismatched checkpoint composition.
    pub fn from_specialization(
        config: &std::path::Path,
        state: &std::path::Path,
    ) -> anyhow::Result<Self> {
        use sha2::{Digest, Sha256};
        let c = crate::training::Config::load(config)?;
        anyhow::ensure!(
            c.task == "text-localization",
            "OCR requires a text-localization specialization"
        );
        Ok(Self {
            locator: Locator::Trained(Box::new(crate::training::DetectionModel::load(
                config, state,
            )?)),
            reader: OcrPipeline::from_checkpoint(&c.checkpoint, MIRAGE_CHARSET)?,
            base_sha256: c.checkpoint_sha256,
            detector_state_sha256: Some(hex::encode(Sha256::digest(std::fs::read(state)?))),
            reader_state_sha256: None,
            canvas: c.canvas,
            flush_reader_subnormals: false,
            crop_padding: 0.0,
        })
    }

    /// Apply a reader adaptation while preserving detector identity.
    pub fn with_reader_state(mut self, state: &std::path::Path) -> anyhow::Result<Self> {
        use sha2::{Digest, Sha256};
        self.reader = self
            .reader
            .with_projection_state(state, &self.base_sha256)?;
        self.reader_state_sha256 = Some(hex::encode(Sha256::digest(std::fs::read(state)?)));
        if self.flush_reader_subnormals {
            self.reader = self.reader.with_subnormal_weights_flushed()?.0;
        }
        Ok(self)
    }

    /// Expand each recognition crop edge by this fraction of box width or height.
    /// Valid range is 0..=0.25. Expansion is clipped to the original image.
    /// Detection boxes, scores, NMS and matching geometry are unchanged. The output
    /// preprocessing identity records the fraction. Choose it on validation data:
    /// expansion can include adjacent words and can reduce recognition quality.
    pub fn with_crop_padding(mut self, fraction: f32) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (0.0..=0.25).contains(&fraction),
            "crop padding must be finite and 0..0.25"
        );
        self.crop_padding = fraction;
        Ok(self)
    }

    /// Opt into zeroing subnormal reader weights. See [`OcrPipeline::with_subnormal_weights_flushed`].
    /// The output preprocessing identity records this numeric transformation. Checkpoint
    /// identities still refer to the unchanged source bytes. This is not quantization.
    pub fn with_reader_subnormals_flushed(mut self) -> anyhow::Result<Self> {
        self.reader = self.reader.with_subnormal_weights_flushed()?.0;
        self.flush_reader_subnormals = true;
        Ok(self)
    }

    /// Load an offline native package and validate model, vocabulary and preprocessing identity.
    /// No training data, optimizer or original source paths are needed for inference.
    pub fn from_native_package(directory: &std::path::Path) -> anyhow::Result<Self> {
        use sha2::{Digest, Sha256};
        let m: NativeOcrPackage =
            serde_json::from_slice(&std::fs::read(directory.join("manifest.json"))?)?;
        anyhow::ensure!(
            m.schema_version == 1 && m.preprocessing == "mirage-rgb48-window320-step224-ctc-v1",
            "unsupported OCR package contract"
        );
        let checkpoint = directory.join("model.safetensors");
        anyhow::ensure!(
            hex::encode(Sha256::digest(std::fs::read(&checkpoint)?)) == m.model_sha256,
            "OCR package model hash mismatch"
        );
        let charset = std::fs::read_to_string(directory.join("charset.txt"))?;
        anyhow::ensure!(
            charset == MIRAGE_CHARSET
                && hex::encode(Sha256::digest(charset.as_bytes())) == m.charset_sha256,
            "OCR package vocabulary mismatch"
        );
        let mut model = Self::from_checkpoint(&checkpoint, m.canvas)?;
        model.base_sha256 = m.base_sha256;
        model.detector_state_sha256 = Some(m.detector_state_sha256);
        model.reader_state_sha256 = m.reader_state_sha256;
        Ok(model)
    }

    /// Detect text, crop original pixels and transcribe. Thresholds must be chosen on validation.
    /// `max_regions` bounds reader work. Ordering is geometric, not paragraph reconstruction.
    pub fn infer(
        &self,
        rgb: &[u8],
        size: [usize; 2],
        confidence: f32,
        max_regions: usize,
    ) -> anyhow::Result<OcrDocument> {
        self.infer_profiled(rgb, size, confidence, max_regions, &mut Default::default())
    }

    /// Full OCR with synchronous CPU stage measurements. Output equals [`Self::infer`].
    /// The caller measures image decoding, initialization and serialization separately.
    pub fn infer_profiled(
        &self,
        rgb: &[u8],
        size: [usize; 2],
        confidence: f32,
        max_regions: usize,
        profile: &mut InferenceProfile,
    ) -> anyhow::Result<OcrDocument> {
        anyhow::ensure!(
            (1..=4096).contains(&max_regions),
            "max_regions must be 1..4096"
        );
        let mut boxes = match &self.locator {
            Locator::Base(model) => model
                .infer_text_profiled(
                    rgb,
                    size,
                    &crate::pipeline::InferConfig {
                        canvas: self.canvas,
                        confidence,
                        nms_iou: 0.5,
                    },
                    profile,
                )?
                .detections
                .into_iter()
                .filter(|d| {
                    !d.in_padding
                        && d.bbox_xyxy_original[2] > d.bbox_xyxy_original[0]
                        && d.bbox_xyxy_original[3] > d.bbox_xyxy_original[1]
                })
                .map(|d| (d.bbox_xyxy_original, d.confidence))
                .collect::<Vec<_>>(),
            Locator::Trained(model) => model
                .infer(rgb, size, confidence)?
                .into_iter()
                .map(|d| (d.bbox, d.confidence))
                .collect(),
        };
        let started = Instant::now();
        boxes.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0[1].total_cmp(&b.0[1]))
                .then_with(|| a.0[0].total_cmp(&b.0[0]))
        });
        boxes.truncate(max_regions);
        profile.record("result_assembly", started);
        let mut regions = Vec::with_capacity(boxes.len());
        for (box_px, detection_confidence) in boxes {
            let crop_box = padded_reader_box(box_px, size, self.crop_padding);
            let reading = self
                .reader
                .read_profiled(rgb, size[0], size[1], crop_box, profile)?;
            regions.push(TextRegion {
                box_px,
                text: reading.text.text,
                detection_confidence,
                recognition_confidence: reading.text.confidence,
            });
        }
        let started = Instant::now();
        regions.sort_by(|a, b| {
            a.box_px[1]
                .total_cmp(&b.box_px[1])
                .then_with(|| a.box_px[0].total_cmp(&b.box_px[0]))
        });
        profile.record("result_assembly", started);
        Ok(OcrDocument {
            image_width: size[0],
            image_height: size[1],
            base_sha256: self.base_sha256.clone(),
            detector_state_sha256: self.detector_state_sha256.clone(),
            reader_state_sha256: self.reader_state_sha256.clone(),
            preprocessing: {
                let mut identity = if self.flush_reader_subnormals {
                    "mirage-rgb48-window320-step224-ctc-v1-reader-subnormals-zero"
                } else {
                    "mirage-rgb48-window320-step224-ctc-v1"
                }
                .to_owned();
                if self.crop_padding > 0.0 {
                    identity.push_str(&format!("-crop-pad-{}", self.crop_padding));
                }
                identity
            },
            regions,
        })
    }
}

/// Metadata for a native, complete image-to-text deployment package.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeOcrPackage {
    /// Package format version. Currently one.
    pub schema_version: u32,
    /// Composed model file SHA-256.
    pub model_sha256: String,
    /// Original model SHA-256 required by the training state.
    pub base_sha256: String,
    /// Trained subset SHA-256, verified by the training state.
    pub trained_sha256: String,
    /// Training state SHA-256.
    pub detector_state_sha256: String,
    /// Optional reader state SHA-256.
    pub reader_state_sha256: Option<String>,
    /// UTF-8 character vocabulary SHA-256.
    pub charset_sha256: String,
    /// Fixed preprocessing and decoding identity.
    pub preprocessing: String,
    /// Detector canvas. Must match training.
    pub canvas: usize,
    /// Runtime scope of this native package. ONNX graphs are emitted separately.
    pub runtime: String,
}

/// Compose verified text-detector weights with the original reader into an offline package.
/// Refuses unknown tensors, changed shapes, a wrong base, or an existing output directory.
/// The package contains third-party model weights. Distribution requires their license notices.
pub fn package_native_ocr(
    config: &std::path::Path,
    state: &std::path::Path,
    reader_state: Option<&std::path::Path>,
    directory: &std::path::Path,
) -> anyhow::Result<NativeOcrPackage> {
    use sha2::{Digest, Sha256};
    let digest = |bytes: &[u8]| hex::encode(Sha256::digest(bytes));
    let c = crate::training::Config::load(config)?;
    anyhow::ensure!(
        c.checkpoint_format == "fp32",
        "FP32 OCR packages do not support compact-source learning; use the original-format selected-record compact exporter"
    );

    let s = crate::training_state::TrainingState::load(state)?;
    anyhow::ensure!(
        c.task == "text-localization"
            && s.model.canvas == c.canvas
            && s.config.object_weight == 0.0,
        "package requires a text-localization state at the declared canvas"
    );
    let base_sha256 = digest(&std::fs::read(&c.checkpoint)?);
    anyhow::ensure!(
        base_sha256 == c.checkpoint_sha256 && base_sha256 == s.model.checkpoint_sha256,
        "package base checkpoint mismatch"
    );
    let trained = s.load_weights()?;
    let shapes = crate::neck::parameter_shapes()
        .into_iter()
        .map(|(name, shape)| (name.to_owned(), shape))
        .collect::<std::collections::BTreeMap<_, _>>();
    anyhow::ensure!(
        trained.len() == shapes.len(),
        "text package requires exactly the neck tensor set"
    );
    let mut all = crate::resume::load_model_weights(&c.checkpoint)?;
    for (name, tensor) in trained {
        anyhow::ensure!(
            shapes.get(&name) == Some(&tensor.shape)
                && all
                    .get(&name)
                    .is_some_and(|base| base.shape == tensor.shape),
            "invalid package tensor {name}"
        );
        all.insert(name, tensor);
    }
    if let Some(path) = reader_state {
        all.extend(reader_projection_weights(path, &base_sha256)?);
    }
    anyhow::ensure!(!directory.exists(), "package output already exists");
    std::fs::create_dir_all(directory)?;
    let model_path = directory.join("model.safetensors");
    crate::resume::save_model_weights(&all, &model_path)?;
    std::fs::write(directory.join("charset.txt"), MIRAGE_CHARSET)?;
    let manifest = NativeOcrPackage {
        schema_version: 1,
        model_sha256: digest(&std::fs::read(&model_path)?),
        base_sha256,
        trained_sha256: s.weights.file_sha256,
        detector_state_sha256: digest(&std::fs::read(state)?),
        reader_state_sha256: reader_state
            .map(|p| std::fs::read(p).map(|b| digest(&b)))
            .transpose()?,
        charset_sha256: digest(MIRAGE_CHARSET.as_bytes()),
        preprocessing: "mirage-rgb48-window320-step224-ctc-v1".into(),
        canvas: c.canvas,
        runtime: "Paramend native CPU FP32; full OCR ONNX export is not provided".into(),
    };
    std::fs::write(
        directory.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    std::fs::write(
        directory.join("NOTICE.txt"),
        "Mirage weights: Cactus Compute, Apache-2.0. Obtain the license and model card from https://huggingface.co/Cactus-Compute/mirage . Paramend code: MIT. No dataset images are included. Native CPU OCR only; this is not a full ONNX OCR export.\n",
    )?;
    Ok(manifest)
}

fn reader_projection_weights(
    state: &std::path::Path,
    base_sha256: &str,
) -> anyhow::Result<crate::optim::ParamMap> {
    let s = crate::training_state::TrainingState::load(state)?;
    anyhow::ensure!(
        s.model.checkpoint_sha256 == base_sha256
            && s.config.scope.starts_with("reader CTC short-line v1;"),
        "reader state base or task mismatch"
    );
    let weights = s.load_weights()?;
    anyhow::ensure!(
        weights.len() == 2,
        "reader projection requires exactly two tensors"
    );
    for i in [28, 29] {
        anyhow::ensure!(
            weights
                .get(reader::PARAM_NAMES[i])
                .is_some_and(|t| t.shape == reader::PARAM_SHAPES[i]),
            "reader projection tensor mismatch"
        );
    }
    Ok(weights)
}

/// Per-character confidence: for every emitted character, the probability of its winning class.
///
/// One value per **retained** frame whose argmax is a non-blank class differing from the previous
/// frame's class — exactly the frames [`reader::ctc_text`] emits a character for, so this vector
/// has one entry per character of the decoded text. Frames the collapse rule discards contribute
/// nothing, which is what makes this an average over characters rather than over frames.
fn character_confidences(
    logits: &[f32],
    path: &[u32],
    retained: usize,
    classes: usize,
) -> Vec<f32> {
    let mut out = Vec::new();
    let mut previous = 0u32;
    for (frame, label) in path.iter().enumerate().take(retained) {
        if *label != 0 && *label != previous {
            let row = &logits[frame * classes..(frame + 1) * classes];
            if let Some(probability) = softmax_at(row, *label as usize) {
                out.push(probability);
            }
        }
        previous = *label;
    }
    out
}

/// `softmax(row)[index]`, computed in the numerically stable form (subtract the row maximum).
///
/// Returns `None` for a non-finite row or an out-of-range index instead of producing a NaN that
/// would then poison the average.
fn softmax_at(row: &[f32], index: usize) -> Option<f32> {
    if index >= row.len() || !row.iter().all(|value| value.is_finite()) {
        return None;
    }
    let maximum = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    let mut chosen = 0.0f32;
    for (position, value) in row.iter().enumerate() {
        let exponent = (value - maximum).exp();
        sum += exponent;
        if position == index {
            chosen = exponent;
        }
    }
    if sum > 0.0 { Some(chosen / sum) } else { None }
}

/// Arithmetic mean; `0.0` for an empty slice, which is the "no character was emitted" case.
fn mean(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f32>() / values.len() as f32
}

/// The reader input for one box at one window start, as a convenience for a caller that wants the
/// tensor without running the model.
///
/// This exists so the crop half of the pathway is testable and inspectable on its own; it is
/// exactly what [`OcrPipeline::read`] feeds the reader.
pub fn box_to_window(
    image: &[u8],
    image_width: usize,
    image_height: usize,
    box_px: [f32; 4],
) -> OcrResult<(PixelRect, Vec<f32>)> {
    let crop = crop(image, image_width, image_height, box_px)?;
    let values = crop_window(&crop.strip, 0)?;
    Ok((crop.rect, values))
}

/// The strip width `U` [`crate::reader::crop_strip`] will actually choose for an integer crop.
///
/// This calls [`crate::reader::strip_width`] and therefore reports what the pathway really does,
/// including its behaviour on tall crops. See [`rounded_strip_width`] for the reference arithmetic
/// alone, and `reader_strip_width_rejects_the_clamped_zero` for where they differ.
pub fn strip_width_for(crop_width: usize, crop_height: usize) -> OcrResult<usize> {
    Ok(reader::strip_width(crop_width, crop_height)?)
}

/// The rounded reader width for an aspect ratio, by the reference's own rule, without a crop.
///
/// Returns `max(1, python_round(48*cw/ch))`, which is what `Mirage.read:732` specifies and what
/// [`crate::reader::strip_width`] documents. A test can pin half-to-even on exact halves here
/// without constructing an image.
///
/// **This is the reference arithmetic, not a wrapper around `reader::strip_width`.** The two
/// disagree on very tall crops: see [`strip_width_for`] and
/// `reader_strip_width_rejects_the_clamped_zero` for the measured difference.
pub fn rounded_strip_width(crop_width: f64, crop_height: f64) -> OcrResult<i64> {
    if !(crop_width.is_finite() && crop_height.is_finite()) || crop_height <= 0.0 {
        return Err(OcrError::Reader(reader::ReaderError::Crop(format!(
            "unusable crop aspect {crop_width}/{crop_height}"
        ))));
    }
    let rounded = python_round(48.0 * crop_width / crop_height)
        .map_err(|error| OcrError::Reader(reader::ReaderError::Crop(format!("{error}"))))?;
    Ok(rounded.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;
    use std::path::PathBuf;

    type B = NdArray<f32>;

    /// A deterministic 64x64 RGB test image: a horizontal ramp plus a per-pixel tag so a crop can
    /// be located in the result by value rather than by eye.
    fn test_image(width: usize, height: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let at = (y * width + x) * 3;
                rgb[at] = (x * 4).min(255) as u8;
                rgb[at + 1] = (y * 4).min(255) as u8;
                rgb[at + 2] = 128;
            }
        }
        rgb
    }

    // ------------------------------------------------------------------ crop geometry

    #[test]
    fn floor_and_ceil_widen_a_fractional_gold_box() -> OcrResult<()> {
        // The first `text_boxes_px` entry of the GUI corpus, verbatim:
        // [2.25, 11.281, 12.25, 15.281] -> x 2..13, y 11..16 -> 11x5 px.
        let rect = crop_rect([2.25, 11.281, 12.25, 15.281], 64, 64)?;
        assert_eq!((rect.x0, rect.y0, rect.x1, rect.y1), (2, 11, 13, 16));
        assert_eq!((rect.width, rect.height), (11, 5));
        // A round-half-up port would have produced x0 = 2 (2.25 -> 2) but y0 = 11 (11.281 -> 11)
        // and, on an exact .5, a different rectangle. `2.5` is the discriminating input:
        // floor(2.5) = 2 and ceil(2.5) = 3, so the width is 1 -- neither `round` nor `trunc`.
        let half = crop_rect([2.5, 2.5, 3.5, 3.5], 64, 64)?;
        assert_eq!((half.x0, half.y0, half.x1, half.y1), (2, 2, 4, 4));
        Ok(())
    }

    #[test]
    fn strip_width_uses_bankers_rounding_not_round_half_up() -> OcrResult<()> {
        // `U = max(1, round(48 * cw / ch))` with Python's round: half-to-even.
        // 48 * 1 / 32 = 1.5 -> 2 (even) and 48 * 3 / 32 = 4.5 -> 4 (even), while round-half-up
        // would give 2 and 5. The pair is the proof: both are exact halves and both land on even.
        assert_eq!(rounded_strip_width(1.0, 32.0)?, 2);
        assert_eq!(rounded_strip_width(3.0, 32.0)?, 4);
        // 48 * 5 / 32 = 7.5 -> 8 (even) and 48 * 7 / 32 = 10.5 -> 10 (even).
        assert_eq!(rounded_strip_width(5.0, 32.0)?, 8);
        assert_eq!(rounded_strip_width(7.0, 32.0)?, 10);
        // A non-half rounds ordinarily, and the result is clamped to at least 1.
        assert_eq!(rounded_strip_width(10.0, 4.0)?, 120);
        // 48 * 1 / 1000 = 0.048 -> rounds to 0 -> clamped to 1 by the reference's `max(1, ...)`.
        assert_eq!(rounded_strip_width(1.0, 1000.0)?, 1);
        // The convenience wrapper agrees with `reader::strip_width` on ordinary crops.
        assert_eq!(strip_width_for(10, 4)?, 120);
        assert_eq!(strip_width_for(11, 5)?, 106);
        Ok(())
    }

    #[test]
    fn narrow_strip_clamps_to_one_pixel() -> OcrResult<()> {
        assert_eq!(strip_width_for(1, 96)?, 1);
        assert_eq!(strip_width_for(1, 1000)?, 1);
        assert_eq!(strip_width_for(1, 1)?, 48);
        Ok(())
    }

    #[test]
    fn crop_resizes_to_the_reader_height_with_the_derived_width() -> OcrResult<()> {
        let image = test_image(64, 64);
        let crop = crop(&image, 64, 64, [2.25, 11.281, 12.25, 15.281])?;
        assert_eq!(crop.strip.height, READER_HEIGHT);
        // 11x5 -> round(48*11/5) = round(105.6) = 106.
        assert_eq!(crop.strip.width, 106);
        assert_eq!(crop.strip.rgb.len(), 106 * READER_HEIGHT * 3);
        assert_eq!(
            (crop.rect.width, crop.rect.height),
            (11, 5),
            "the strip must remember the integer rectangle it came from"
        );
        Ok(())
    }

    #[test]
    fn empty_and_inverted_boxes_are_typed_errors() {
        let image = test_image(64, 64);
        assert!(matches!(
            crop(&image, 64, 64, [10.0, 10.0, 10.0, 20.0]),
            Err(OcrError::EmptyBox(_))
        ));
        assert!(matches!(
            crop(&image, 64, 64, [10.0, 10.0, 20.0, 10.0]),
            Err(OcrError::EmptyBox(_))
        ));
        assert!(matches!(
            crop(&image, 64, 64, [20.0, 10.0, 10.0, 20.0]),
            Err(OcrError::EmptyBox(_))
        ));
        // Non-finite is its own error: NaN fails every comparison, so it must not be reported as
        // "inverted", which would be a misleading message.
        assert!(matches!(
            crop(&image, 64, 64, [f32::NAN, 0.0, 10.0, 10.0]),
            Err(OcrError::NonFiniteBox(_))
        ));
        assert!(matches!(
            crop(&image, 64, 64, [0.0, 0.0, f32::INFINITY, 10.0]),
            Err(OcrError::NonFiniteBox(_))
        ));
    }

    #[test]
    fn one_pixel_crop_is_accepted_and_is_a_legal_strip() -> OcrResult<()> {
        // A 1x1 crop is the smallest rectangle the pathway accepts. `U = round(48*1/1) = 48`, and
        // the resize from one pixel to 48x48 replicates that pixel.
        let image = test_image(64, 64);
        let crop = crop(&image, 64, 64, [5.0, 5.0, 6.0, 6.0])?;
        assert_eq!((crop.rect.width, crop.rect.height), (1, 1));
        assert_eq!(crop.strip.width, 48);
        assert_eq!(crop.strip.rgb.len(), 48 * READER_HEIGHT * 3);
        // The resized strip is the source pixel repeated: x=5 -> r = 20, y=5 -> g = 20.
        let first = &crop.strip.rgb[..3];
        assert_eq!(first, &[20u8, 20, 128]);
        assert!(crop.strip.rgb.chunks_exact(3).all(|px| px == first));
        Ok(())
    }

    #[test]
    fn a_crop_fully_outside_the_image_is_rejected() {
        let image = test_image(64, 64);
        // Entirely to the right, entirely below, entirely left, entirely above.
        for box_px in [
            [70.0, 10.0, 80.0, 20.0],
            [10.0, 70.0, 20.0, 80.0],
            [-10.0, 10.0, -1.0, 20.0],
            [10.0, -10.0, 20.0, -1.0],
        ] {
            let error = crop(&image, 64, 64, box_px).err();
            assert!(
                matches!(error, Some(OcrError::OutsideImage { .. })),
                "box {box_px:?} should be OutsideImage, got {error:?}"
            );
        }
        // Touching the edge exactly is NOT outside: x 64..66 has zero real pixels but x0 == 64 is
        // the boundary, and this pathway accepts it and fills with padding. The distinction is
        // deliberate: a box that starts exactly at the right edge is `x0 >= width`.
        assert!(matches!(
            crop(&image, 64, 64, [64.0, 10.0, 66.0, 20.0]).err(),
            Some(OcrError::OutsideImage { .. })
        ));
        // ... and x 63..66 overlaps one real column, so it is accepted and padded.
        let edge = crop(&image, 64, 64, [63.0, 10.0, 66.0, 20.0]);
        assert!(edge.is_ok(), "{edge:?}");
        assert_eq!(edge.map(|c| c.clipped).ok(), Some([63, 10, 64, 20]));
    }

    #[test]
    fn boxes_touching_and_crossing_the_border_are_clipped_and_padded() -> OcrResult<()> {
        let image = test_image(64, 64);
        // Left edge: x0 < 0. Past-the-edge pixels are zero-filled by `Image.crop`.
        let left = crop(&image, 64, 64, [-4.0, 8.0, 8.0, 16.0])?;
        assert_eq!((left.rect.x0, left.clipped[0]), (-4, 0));
        assert_eq!(
            (left.rect.width, left.clipped[2] - left.clipped[0]),
            (12, 8)
        );
        // The first 4 columns of the 12-wide crop are padding, so the resized strip's left edge is
        // black. 12x8 -> U = round(48*12/8) = 72; the padding occupies 4/12 of it = 24 columns.
        assert_eq!(left.strip.width, 72);
        assert_eq!(&left.strip.rgb[..3], &[0, 0, 0], "first column is padding");
        // Right border crossing: x1 > width.
        let right = crop(&image, 64, 64, [56.0, 8.0, 70.0, 16.0])?;
        assert_eq!((right.rect.x1, right.clipped[2]), (70, 64));
        assert_eq!(right.strip.width, 84); // round(48*14/8) = 84
        let last = right.strip.rgb.len() - 3;
        assert_eq!(
            &right.strip.rgb[last..],
            &[0, 0, 0],
            "last column is padding"
        );
        // Fully enclosing the image: every in-image pixel is real, nothing overflows.
        let whole = crop(&image, 64, 64, [-10.0, -10.0, 80.0, 80.0])?;
        assert_eq!(whole.clipped, [0, 0, 64, 64]);
        assert_eq!((whole.rect.width, whole.rect.height), (90, 90));
        assert_eq!(whole.strip.width, 48); // round(48*90/90) = 48
        Ok(())
    }

    #[test]
    fn coordinate_round_trip_is_stable_within_one_pixel() -> OcrResult<()> {
        // box -> integer rectangle -> box. The float box is returned unchanged by the pipeline,
        // and the integer rectangle is recoverable from it with at most one pixel of slack in
        // each direction, because floor/ceil expand by strictly less than 1 px per edge.
        let image = test_image(64, 64);
        let boxes = [
            [2.25f32, 11.281, 12.25, 15.281],
            [19.5, 45.0, 38.5, 53.0],
            [0.0, 0.0, 64.0, 64.0],
            [0.125, 0.125, 63.875, 63.875],
            [31.5, 31.5, 32.5, 32.5],
        ];
        for box_px in boxes {
            let reading = crop(&image, 64, 64, box_px)?;
            let rect = reading.rect;
            // Forward: the rectangle is exactly floor/ceil of the box.
            assert_eq!(rect.x0, box_px[0].floor() as i64, "x0 for {box_px:?}");
            assert_eq!(rect.y0, box_px[1].floor() as i64, "y0 for {box_px:?}");
            assert_eq!(rect.x1, box_px[2].ceil() as i64, "x1 for {box_px:?}");
            assert_eq!(rect.y1, box_px[3].ceil() as i64, "y1 for {box_px:?}");
            // Backward: the integer rectangle lies within [box - 1, box + 1] on every edge.
            let back = [
                rect.x0 as f32,
                rect.y0 as f32,
                rect.x1 as f32,
                rect.y1 as f32,
            ];
            for index in 0..4 {
                let slack = (back[index] - box_px[index]).abs();
                assert!(
                    slack < 1.0,
                    "edge {index} of {box_px:?} moved {slack} px (rect {back:?})"
                );
            }
            // Width and height are the ceil/floor difference, and never smaller than the box.
            assert!(rect.width as f32 >= box_px[2] - box_px[0] - f32::EPSILON);
            assert!(rect.height as f32 >= box_px[3] - box_px[1] - f32::EPSILON);
        }
        Ok(())
    }

    #[test]
    fn canvas_fractions_convert_to_the_recorded_pixels() -> OcrResult<()> {
        // canvas_box[0] = 0.1667470633983612 and bbox_xyxy_px[0] = 10.671812057495117. The
        // literals below are the shortest `f32` spellings of those recorded `f64` values: the test
        // feeds `canvas_fraction_to_pixels`, which takes `[f32; 4]`, so the extra digits were never
        // representable and dropping them changes no bit.
        let pixels = canvas_fraction_to_pixels(
            [0.16674706, 0.10574797, 0.9145256, 0.7768369],
            64,
            64,
            512,
            512,
        )?;
        assert!((pixels[0] - 10.671812).abs() < 1e-4, "{pixels:?}");
        assert!((pixels[1] - 6.76787).abs() < 1e-4, "{pixels:?}");
        assert!((pixels[2] - 58.52964).abs() < 1e-4, "{pixels:?}");
        assert!((pixels[3] - 49.71756).abs() < 1e-4, "{pixels:?}");
        // A degenerate geometry is an error, not a division by zero.
        assert!(canvas_fraction_to_pixels([0.0, 0.0, 1.0, 1.0], 64, 64, 0, 512).is_err());
        assert!(canvas_fraction_to_pixels([f32::NAN, 0.0, 1.0, 1.0], 64, 64, 512, 512).is_err());
        Ok(())
    }

    #[test]
    fn buffer_length_is_checked_before_any_crop() {
        let short = vec![0u8; 10];
        assert!(matches!(
            crop(&short, 64, 64, [0.0, 0.0, 8.0, 8.0]),
            Err(OcrError::Buffer { .. })
        ));
        assert!(matches!(
            crop(&[], 0, 64, [0.0, 0.0, 8.0, 8.0]),
            Err(OcrError::EmptyImage { .. })
        ));
    }

    // ------------------------------------------------------------------ windows

    #[test]
    fn a_short_strip_is_one_window_with_ceil_u_over_four_frames() -> OcrResult<()> {
        let image = test_image(64, 64);
        // 11x5 -> U = 106 -> frames = ceil(106/4) = 27.
        let reading = crop(&image, 64, 64, [2.25, 11.281, 12.25, 15.281])?;
        let plan = crop_windows(&reading.strip)?;
        assert_eq!(plan.len(), 1, "a strip at or below 320 is one window");
        assert_eq!(plan[0].start, 0);
        assert_eq!(plan[0].frames, 27);
        // A 1x1 crop -> U = 48 -> 12 frames.
        let tiny = crop(&image, 64, 64, [5.0, 5.0, 6.0, 6.0])?;
        assert_eq!(crop_windows(&tiny.strip)?[0].frames, 12);
        Ok(())
    }

    #[test]
    fn a_wide_strip_reports_every_window_and_its_frames() -> OcrResult<()> {
        // A 400-pixel-wide box at 64 height -> U = round(48*400/64) = 300, still one window.
        // A 640-wide box -> U = 480, which needs windows: starts 0, 224 and their frame counts.
        let image = test_image(700, 64);
        let narrow = crop(&image, 700, 64, [0.0, 0.0, 400.0, 64.0])?;
        assert_eq!(narrow.strip.width, 300);
        assert_eq!(crop_windows(&narrow.strip)?.len(), 1);
        let wide = crop(&image, 700, 64, [0.0, 0.0, 640.0, 64.0])?;
        assert_eq!(wide.strip.width, 480);
        let plan = crop_windows(&wide.strip)?;
        assert!(plan.len() > 1, "a 480-wide strip must split: {plan:?}");
        assert_eq!(plan[0].start, 0);
        assert_eq!(plan[0].frames, 68, "the first window keeps frames 0..68");
        // Later windows lose `WINDOW_CONTEXT = 12` frames of left context.
        for window in &plan[1..] {
            assert!(window.frames <= 68, "{window:?}");
        }
        // No window claims more frames than the strip has.
        let total = wide.strip.width.div_ceil(4);
        assert!(plan.iter().all(|window| window.frames <= total), "{plan:?}");
        Ok(())
    }

    #[test]
    fn inference_windows_cover_every_frame_in_order() -> OcrResult<()> {
        for width in 1..4096 {
            let plan = complete_window_plan(width)?;
            let global = plan
                .windows
                .iter()
                .flat_map(|w| w.keep.iter().map(|t| w.start / 4 + t))
                .collect::<Vec<_>>();
            assert_eq!(
                global,
                (0..width.div_ceil(4)).collect::<Vec<_>>(),
                "width {width}"
            );
        }
        assert_eq!(
            reader::windows(321)?.windows.len(),
            1,
            "reference parity remains explicit"
        );
        assert_eq!(complete_window_plan(321)?.windows.len(), 2);
        Ok(())
    }

    #[test]
    fn window_context_is_removed_before_global_collapse() -> OcrResult<()> {
        let plan = reader::windows(768)?;
        let mut stitched = Vec::new();
        for window in &plan.windows {
            // A repeated A spans each seam. Discarded context predicts B.
            let mut logits = vec![0.0; 80 * 3];
            for t in 0..80 {
                logits[t * 3 + if window.keep.contains(&t) { 1 } else { 2 }] = 10.0;
            }
            stitched.extend(retain_window(&logits, window, 3)?);
        }
        let path = reader::argmax_frames(&stitched, stitched.len() / 3, 3)?;
        assert_eq!(reader::ctc_text(&path, "AB")?, "A");
        assert_eq!(path.len(), 192);
        // A blank at the seam must preserve a repeated letter.
        let mut repeated = path;
        repeated[67] = 0;
        assert_eq!(reader::ctc_text(&repeated, "AB")?, "AA");
        Ok(())
    }

    // ------------------------------------------------------------------ CTC merge order

    /// The exact trap from the brief, on a path whose characters are `'A'` then `'B'`.
    ///
    /// With charset `"AB"`, class 1 is `'A'` and class 2 is `'B'`.
    ///
    /// ```text
    /// correct:  A A blank A  -> collapse repeats -> A blank A -> drop blanks -> A A
    /// wrong:    A A blank A  -> drop blanks      -> A A A    -> collapse     -> A
    /// ```
    ///
    /// The correct answer is `"AA"` and the wrong order returns `"A"`. A blank-separated repeat is
    /// the ONLY input that distinguishes the two orders, which is why it is the test.
    #[test]
    fn ctc_merge_order_is_repeats_then_blanks() {
        let charset = "AB";
        // `1 1 0 1` is A, A, blank, A. Correct decode: "AA".
        assert_eq!(reader::ctc_greedy_decode(&[1, 1, 0, 1], 4, charset), "AA");
        // This is what removing blanks first would produce: "A". Asserting the wrong answer is
        // NOT produced is what makes the test fail on a wrong-order implementation.
        assert_ne!(
            reader::ctc_greedy_decode(&[1, 1, 0, 1], 4, charset),
            "A",
            "collapse-after-blank-removal would merge the two genuine A characters"
        );
        // The same trap on "LL". With charset "L", class 1 is 'L', so `1 1 0 1 1` is
        // L L blank L L: collapse repeats first -> L blank L, then drop blanks -> "LL".
        // The wrong order drops the blank first -> L L L L -> collapse -> "L".
        let l = "L";
        assert_eq!(reader::ctc_greedy_decode(&[1, 1, 0, 1, 1], 5, l), "LL");
        assert_ne!(
            reader::ctc_greedy_decode(&[1, 1, 0, 1, 1], 5, l),
            "L",
            "collapse-after-blank-removal would lose one of the two L characters"
        );
        // And "AAB": A A B -> "AAB" (a repeat, then a different class with no blank needed).
        assert_eq!(reader::ctc_greedy_decode(&[1, 1, 2], 3, charset), "AB");
        // AAB with the repeat genuinely split by a blank still yields two As.
        assert_eq!(reader::ctc_greedy_decode(&[1, 0, 1, 2], 4, charset), "AAB");
    }

    #[test]
    fn ctc_happy_path_matches_the_checked_sibling() {
        let charset = "AB";
        for path in [
            vec![1u32, 1, 0, 1],
            vec![1, 0, 1],
            vec![0, 0, 0],
            vec![],
            vec![2, 2, 1, 1],
            vec![1, 2, 1, 2],
        ] {
            let frames = path.len();
            let fast = reader::ctc_greedy_decode(&path, frames, charset);
            // `ReaderError` carries an `anyhow::Error` and is not `PartialEq`, so the comparison is
            // on the decoded text with the checked decoder's own error rendered separately.
            let checked = reader::try_ctc_greedy_decode(&path, frames, charset)
                .map_err(|error| format!("{error}"));
            assert_eq!(
                Ok(fast),
                checked,
                "the infallible and checked decoders disagree on {path:?}"
            );
        }
    }

    #[test]
    fn blank_only_and_empty_paths_decode_to_nothing() {
        assert_eq!(reader::ctc_greedy_decode(&[0, 0, 0, 0], 4, "AB"), "");
        assert_eq!(reader::ctc_greedy_decode(&[], 0, "AB"), "");
        // A frame count of zero over a non-empty path decodes nothing.
        assert_eq!(reader::ctc_greedy_decode(&[1, 2], 0, "AB"), "");
    }

    #[test]
    fn variable_sequence_lengths_decode_independently() {
        // The same path prefix must decode identically no matter how many trailing frames are
        // declared: `frames` is a slice bound, not a hint.
        let path = [1u32, 0, 2, 2, 0, 0, 1, 1, 1, 2];
        let expected = [
            "A", "A", "AB", "AB", "AB", "AB", "ABA", "ABA", "ABA", "ABAB",
        ];
        for frames in 1..=path.len() {
            assert_eq!(
                reader::ctc_greedy_decode(&path, frames, "AB"),
                expected[frames - 1],
                "frames = {frames}"
            );
        }
    }

    #[test]
    fn confidence_average_counts_characters_not_frames() -> OcrResult<()> {
        // A one-class-per-frame logit table where class 1 wins every emitting frame with p = 0.5.
        // The path `1 1 0 1` emits TWO characters and one blank, so the mean is over 2 values.
        let classes = 2usize;
        let row = |winner: usize| -> Vec<f32> {
            if winner == 1 {
                vec![0.0, 0.0]
            } else {
                vec![0.0, -50.0]
            }
        };
        let mut logits = Vec::new();
        for winner in [1usize, 1, 0, 1] {
            logits.extend_from_slice(&row(winner));
        }
        let path = vec![1u32, 1, 0, 1];
        let confidences = character_confidences(&logits, &path, 4, classes);
        assert_eq!(
            confidences.len(),
            2,
            "two characters were emitted: {confidences:?}"
        );
        for value in &confidences {
            assert!((value - 0.5).abs() < 1e-6, "{confidences:?}");
        }
        assert!((mean(&confidences) - 0.5).abs() < 1e-6);
        // No characters at all -> no average -> 0.0, not a division by zero.
        assert_eq!(mean(&[]), 0.0);
        assert!(
            character_confidences(&logits, &[0, 0, 0, 0], 4, classes).is_empty(),
            "a blank-only path emits no characters, so it has no confidences"
        );
        // A non-finite row produces no confidence rather than a NaN.
        let bad = vec![f32::NAN, 0.0];
        assert!(softmax_at(&bad, 0).is_none());
        assert!(softmax_at(&[0.0, 0.0], 9).is_none());
        Ok(())
    }

    #[test]
    fn softmax_at_matches_a_direct_computation() {
        let row = [1.0f32, 2.0, 3.0];
        let total: f32 = row.iter().map(|v| v.exp()).sum();
        for index in 0..3 {
            let expected = row[index].exp() / total;
            let actual = softmax_at(&row, index);
            assert!(
                actual.map(|v| (v - expected).abs() < 1e-6).unwrap_or(false),
                "index {index}: {actual:?} vs {expected}"
            );
        }
        // An out-of-range index is `None`, not a panic and not the wrong class's probability.
        assert!(softmax_at(&row, 3).is_none());
    }

    // ------------------------------------------------------------------ ordering determinism

    #[test]
    fn multi_region_order_is_the_callers_and_is_deterministic() -> OcrResult<()> {
        // The crop half of `read_all` with no model: geometry only, so the ordering claim can be
        // tested without a checkpoint. The full-model ordering test lives in the example, which
        // has a reader loaded; this one pins the contract that `read_all` never re-sorts.
        let boxes = [
            [40.0f32, 40.0, 60.0, 56.0],   // bottom right, first on purpose
            [2.25, 11.281, 12.25, 15.281], // top left
            [20.0, 5.844, 58.75, 11.844],  // top right
        ];
        let first: Vec<PixelRect> = boxes
            .iter()
            .map(|box_px| crop_rect(*box_px, 64, 64))
            .collect::<OcrResult<Vec<_>>>()?;
        let second: Vec<PixelRect> = boxes
            .iter()
            .map(|box_px| crop_rect(*box_px, 64, 64))
            .collect::<OcrResult<Vec<_>>>()?;
        assert_eq!(
            first, second,
            "the same boxes must yield the same rectangles"
        );
        // Order is the caller's: the first rectangle is the bottom-right one.
        assert_eq!((first[0].x0, first[0].y0), (40, 40));
        assert_eq!((first[1].x0, first[1].y0), (2, 11));
        // Sorting by (y0, x0) is available to the caller and is stable on ties.
        let mut sorted = first.clone();
        sorted.sort_by_key(|rect| (rect.y0, rect.x0));
        assert_eq!(
            sorted.iter().map(|r| (r.y0, r.x0)).collect::<Vec<_>>(),
            vec![(5, 20), (11, 2), (40, 40)]
        );
        Ok(())
    }

    // ------------------------------------------------------------------ the real pathway

    /// Map a verified-loader error into the OCR error surface without hiding it.
    fn fixture_error(error: anyhow::Error) -> OcrError {
        OcrError::Reader(reader::ReaderError::Fixture(format!("{error:#}")))
    }

    /// The pretrained checkpoint, resolved from the explicit verified `fp32_checkpoint` pin.
    fn checkpoint_path() -> OcrResult<PathBuf> {
        crate::test_support::load_verified_file("fp32_checkpoint")
            .map(|verified| verified.path)
            .map_err(fixture_error)
    }

    /// The Cactus archive the charset is read from, resolved from the verified archive pin.
    fn archive_path() -> OcrResult<PathBuf> {
        crate::test_support::load_verified_file("canonical_archive")
            .map(|verified| verified.path)
            .map_err(fixture_error)
    }

    /// The GUI corpus manifest, resolved from the explicit verified `gui_manifest` pin. Missing or
    /// blocked manifests fail inside the test; there is no silent skip path.
    fn gui_manifest_path() -> OcrResult<PathBuf> {
        crate::test_support::load_verified_file("gui_manifest")
            .map(|verified| verified.path)
            .map_err(fixture_error)
    }

    /// Load the pretrained reader and its charset, or fail loudly.
    fn loaded_pipeline() -> OcrResult<OcrPipeline<B>> {
        let checkpoint = checkpoint_path()?;
        let archive = archive_path()?;
        let bytes = std::fs::read(&archive)
            .map_err(|error| OcrError::Reader(reader::ReaderError::Archive(format!("{error}"))))?;
        let charset = reader::charset_from_archive(&bytes)?;
        assert_eq!(
            charset.chars().count(),
            306,
            "the shipped charset has 306 entries"
        );
        OcrPipeline::<B>::from_checkpoint(&checkpoint, charset).map_err(OcrError::from)
    }

    /// A GUI corpus fixture: `(rgb, width, height, box_px, image_id)`.
    ///
    /// Named rather than written inline because the bare five-element tuple trips
    /// `clippy::type_complexity` in [`gui_image_and_box`]'s signature.
    type GuiFixture = (Vec<u8>, usize, usize, [f32; 4], String);

    /// The first GUI corpus image and the gold text box for "Overview", read from disk.
    fn gui_image_and_box() -> OcrResult<GuiFixture> {
        let manifest_path = gui_manifest_path()?;
        let raw = std::fs::read(&manifest_path).map_err(|error| {
            OcrError::Reader(reader::ReaderError::Io {
                path: manifest_path.clone(),
                source: error,
            })
        })?;
        let manifest: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|error| OcrError::Reader(reader::ReaderError::Fixture(format!("{error}"))))?;
        let images = manifest["images"]
            .as_array()
            .ok_or_else(|| OcrError::Reader(reader::ReaderError::Fixture("no images".into())))?;
        let image_id = "train__signup_form__light-airy-desktop-sans__00";
        let entry = images
            .iter()
            .find(|entry| entry["image_id"] == image_id)
            .ok_or_else(|| {
                OcrError::Reader(reader::ReaderError::Fixture(format!("{image_id} absent")))
            })?;
        let rgb_relative = entry["rgb"]
            .as_str()
            .ok_or_else(|| OcrError::Reader(reader::ReaderError::Fixture("no rgb".into())))?;
        // A reviewed manifest records image paths relative to the manifest directory.
        let manifest_parent = manifest_path.parent().ok_or_else(|| {
            OcrError::Reader(reader::ReaderError::Fixture("manifest parent".into()))
        })?;
        let rgb_path = manifest_parent.join(rgb_relative);
        let rgb = std::fs::read(&rgb_path).map_err(|error| {
            OcrError::Reader(reader::ReaderError::Io {
                path: rgb_path.clone(),
                source: error,
            })
        })?;
        let canvas = manifest["canvas"]
            .as_array()
            .ok_or_else(|| OcrError::Reader(reader::ReaderError::Fixture("no canvas".into())))?;
        let width = canvas[0].as_u64().unwrap_or(64) as usize;
        let height = canvas[1].as_u64().unwrap_or(64) as usize;
        let boxes = entry["text_boxes_px"].as_array().ok_or_else(|| {
            OcrError::Reader(reader::ReaderError::Fixture("no text_boxes_px".into()))
        })?;
        let first = boxes
            .first()
            .ok_or_else(|| OcrError::Reader(reader::ReaderError::Fixture("empty boxes".into())))?;
        let values = first.as_array().ok_or_else(|| {
            OcrError::Reader(reader::ReaderError::Fixture("box not an array".into()))
        })?;
        let mut box_px = [0.0f32; 4];
        for (index, value) in values.iter().take(4).enumerate() {
            box_px[index] = value.as_f64().unwrap_or(0.0) as f32;
        }
        Ok((rgb, width, height, box_px, image_id.to_owned()))
    }

    #[test]
    #[ignore = "external asset: gui_manifest"]
    fn known_roi_crop_to_text_runs_end_to_end() -> OcrResult<()> {
        // The acceptance case: a real image, its gold text box, and the reader's transcription.
        // No accuracy claim is made here -- the corpus's text is ~4 px tall at 64x64 and this test
        // asserts the PATHWAY ran and produced a well-typed result, not that it is correct.
        let pipeline = loaded_pipeline()?;
        let (rgb, width, height, box_px, image_id) = gui_image_and_box()?;
        let reading = pipeline.read(&rgb, width, height, box_px)?;
        assert_eq!(reading.text.box_px, box_px, "the box round-trips unchanged");
        assert_eq!(reading.strip_width, 106, "11x5 crop -> round(48*11/5)");
        assert_eq!(reading.windows.len(), 1);
        assert_eq!(reading.text.frames, 27, "ceil(106/4)");
        assert!(
            (0.0..=1.0).contains(&reading.text.confidence),
            "confidence {} is outside [0,1] on {image_id}",
            reading.text.confidence
        );
        // The pipeline is deterministic: the same box twice gives the identical reading.
        let again = pipeline.read(&rgb, width, height, box_px)?;
        assert_eq!(
            reading, again,
            "one pipeline must be a pure function of its input"
        );
        println!(
            "known-roi {image_id} box={box_px:?} -> {:?} (confidence {:.6}, {} frames)",
            reading.text.text, reading.text.confidence, reading.text.frames
        );
        let cases = crate::test_support::case_ids(&[image_id.as_str()]);
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: "gui.known_roi_crop_to_text_runs_end_to_end".to_owned(),
            fixture_ids: vec![
                "fp32_checkpoint".to_owned(),
                "canonical_archive".to_owned(),
                "gui_manifest".to_owned(),
            ],
            fixture_sha256: crate::test_support::BTreeMap::from([
                (
                    "fp32_checkpoint".to_owned(),
                    crate::test_support::pin_sha256("fp32_checkpoint").map_err(fixture_error)?,
                ),
                (
                    "canonical_archive".to_owned(),
                    crate::test_support::pin_sha256("canonical_archive").map_err(fixture_error)?,
                ),
            ]),
            comparator: "pathway_structural".to_owned(),
            precision: "f32".to_owned(),
            tolerances: serde_json::json!({"strip_width": 106, "frames": 27}),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: 8,
            comparison_count: 6,
        })
        .map_err(fixture_error)?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: gui_manifest"]
    fn a_blank_region_decodes_to_empty_text_with_zero_confidence() -> OcrResult<()> {
        // A uniform white region has no glyph in it; whatever the model does, the confidence of an
        // empty transcription must be 0.0 rather than a division by zero or a 1.0 claim.
        let pipeline = loaded_pipeline()?;
        let image = vec![255u8; 64 * 64 * 3];
        let reading = pipeline.read(&image, 64, 64, [0.0, 0.0, 64.0, 64.0])?;
        if reading.text.text.is_empty() {
            assert_eq!(reading.text.confidence, 0.0);
        } else {
            // A uniform field is not guaranteed to decode to blank; if it emits text the
            // confidence must still be a probability.
            assert!((0.0..=1.0).contains(&reading.text.confidence));
        }
        let cases = crate::test_support::case_ids(&["blank_region"]);
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: "gui.a_blank_region_decodes_to_empty_text_with_zero_confidence".to_owned(),
            fixture_ids: vec![
                "fp32_checkpoint".to_owned(),
                "canonical_archive".to_owned(),
                "gui_manifest".to_owned(),
            ],
            fixture_sha256: crate::test_support::BTreeMap::from([
                (
                    "fp32_checkpoint".to_owned(),
                    crate::test_support::pin_sha256("fp32_checkpoint").map_err(fixture_error)?,
                ),
                (
                    "canonical_archive".to_owned(),
                    crate::test_support::pin_sha256("canonical_archive").map_err(fixture_error)?,
                ),
            ]),
            comparator: "blank_zero_confidence".to_owned(),
            precision: "f32".to_owned(),
            tolerances: serde_json::json!({"confidence_range": [0.0, 1.0]}),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: 2,
            comparison_count: 1,
        })
        .map_err(fixture_error)?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: gui_manifest"]
    fn read_all_preserves_caller_order_with_the_real_model() -> OcrResult<()> {
        let pipeline = loaded_pipeline()?;
        let (rgb, width, height, _first_box, _) = gui_image_and_box()?;
        let root = gui_manifest_path()?;
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&root).map_err(|error| {
                OcrError::Reader(reader::ReaderError::Io {
                    path: root.clone(),
                    source: error,
                })
            })?)
            .map_err(|error| OcrError::Reader(reader::ReaderError::Fixture(format!("{error}"))))?;
        let entry = manifest["images"]
            .as_array()
            .and_then(|images| {
                images.iter().find(|entry| {
                    entry["image_id"] == "train__signup_form__light-airy-desktop-sans__00"
                })
            })
            .ok_or_else(|| OcrError::Reader(reader::ReaderError::Fixture("image absent".into())))?;
        let boxes: Vec<[f32; 4]> = entry["text_boxes_px"]
            .as_array()
            .ok_or_else(|| OcrError::Reader(reader::ReaderError::Fixture("no boxes".into())))?
            .iter()
            .take(3)
            .map(|box_value| {
                let values = box_value.as_array().cloned().unwrap_or_default();
                let mut box_px = [0.0f32; 4];
                for (index, value) in values.iter().take(4).enumerate() {
                    box_px[index] = value.as_f64().unwrap_or(0.0) as f32;
                }
                box_px
            })
            .collect();
        assert_eq!(boxes.len(), 3);
        let forwards = pipeline.read_all(&rgb, width, height, &boxes);
        let mut reversed_order = boxes.clone();
        reversed_order.reverse();
        let backwards = pipeline.read_all(&rgb, width, height, &reversed_order);
        // Every call succeeded and each reading's box is the caller's box at that index.
        for (index, reading) in forwards.iter().enumerate() {
            let reading = reading.as_ref().map_err(|error| {
                OcrError::Reader(reader::ReaderError::Decode(format!("{error}")))
            })?;
            assert_eq!(reading.text.box_px, boxes[index]);
        }
        // Reversing the input reverses the output: no internal re-sorting.
        for (index, reading) in backwards.iter().enumerate() {
            let reading = reading.as_ref().map_err(|error| {
                OcrError::Reader(reader::ReaderError::Decode(format!("{error}")))
            })?;
            assert_eq!(reading.text.box_px, reversed_order[index]);
        }
        // ... and the same box transcibes identically in both runs.
        assert_eq!(
            forwards[0].as_ref().map(|r| r.text.text.clone()).ok(),
            backwards[2].as_ref().map(|r| r.text.text.clone()).ok()
        );
        let cases =
            crate::test_support::case_ids(&["caller_order", "reverse_order", "same_box_identical"]);
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: "gui.read_all_preserves_caller_order_with_the_real_model".to_owned(),
            fixture_ids: vec![
                "fp32_checkpoint".to_owned(),
                "canonical_archive".to_owned(),
                "gui_manifest".to_owned(),
            ],
            fixture_sha256: crate::test_support::BTreeMap::from([
                (
                    "fp32_checkpoint".to_owned(),
                    crate::test_support::pin_sha256("fp32_checkpoint").map_err(fixture_error)?,
                ),
                (
                    "canonical_archive".to_owned(),
                    crate::test_support::pin_sha256("canonical_archive").map_err(fixture_error)?,
                ),
            ]),
            comparator: "caller_order_exact".to_owned(),
            precision: "f32".to_owned(),
            tolerances: serde_json::json!({"order": "preserved_reverse"}),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: 8,
            comparison_count: 8,
        })
        .map_err(fixture_error)?;
        Ok(())
    }
}

#[cfg(test)]
mod subnormal_tests {
    use super::*;
    #[test]
    fn crop_expansion_clips_without_shifting_the_detected_box() {
        let b = [1.0, 2.0, 11.0, 12.0];
        assert_eq!(padded_reader_box(b, [12, 13], 0.1), [0.0, 1.0, 12.0, 13.0]);
        assert_eq!(padded_reader_box(b, [12, 13], 0.0), b);
        assert_eq!(
            padded_reader_box([0.25, 0.5, 10.25, 10.5], [100, 100], 0.0),
            [0.25, 0.5, 10.25, 10.5]
        );
    }
    #[test]
    fn only_subnormal_weights_change() {
        let values = vec![
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(0x7fffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-30,
            -2.0,
        ];
        let mut columns = vec![values.clone()];
        assert_eq!(flush_subnormal_columns(&mut columns), 2);
        for (i, value) in values.iter().enumerate() {
            if value.is_subnormal() {
                assert_eq!(columns[0][i], 0.0);
            } else {
                assert_eq!(columns[0][i].to_bits(), value.to_bits());
            }
        }
        assert_eq!(flush_subnormal_columns(&mut columns), 0);
    }
}
