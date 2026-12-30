//! Translated/adapted from the pinned Oasis reference implementation
//! (<https://huggingface.co/phanerozoic/oasis>, revision
//! 3d7967510c10fcdbca48a6ab325287ce3307d9fb, reference.py SHA-256
//! ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62),
//! Apache-2.0; see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
//! The 8-bit BILINEAR fixed-point resampler (`bilinear_filter`, coefficient
//! tables, `clip8`, horizontal/vertical passes, `resize_rgb`) is adapted
//! from Pillow 12.3.0 `src/libImaging/Resample.c` (SHA-256
//! 808c212d03289b9ab70fad67168da1b14ed8dd74f1607c7a7278c50cbc1ae0ab;
//! Copyright (c) 1997-2011 Secret Labs AB, (c) 1995-2011 Fredrik Lundh and
//! contributors, (c) 2010 Jeffrey 'Alex' Clark and contributors), MIT-CMU;
//! see LICENSES/Pillow-MIT-CMU.txt and THIRD_PARTY_NOTICES.md.
//! Changes: translated to Rust with checked lengths, typed errors,
//! project-owned buffers and an explicit RGB 8-bit path; fixed-point
//! constants and pass order are preserved. File-level mapping is in
//! docs/reference/PROVENANCE.md.
//! Mirage image preprocessing (`Mirage.letterbox`), reproduced exactly.
//!
//! Reference: pinned Oasis `reference.py` `Mirage.letterbox`, line 538:
//!
//! ```text
//! img = img.convert("RGB")
//! r  = CANVAS / max(W0, H0)
//! w, h = max(1, round(W0 * r)), max(1, round(H0 * r))
//! rs = np.asarray(img.resize((w, h), Image.BILINEAR), np.float32) / 127.5 - 1.0
//! canvas = np.full((512, 512, 3), OPTS["canvas_fill"], np.float32)   # 0.0
//! canvas[:h, :w] = rs
//! x = torch.from_numpy(canvas).permute(2, 0, 1)[None]                # [1,3,512,512]
//! ```
//!
//! Four details are reproduced literally because they are not interchangeable:
//!
//! 1. `round` is Python's, which rounds half to even. Rust's `f64::round` rounds
//!    half away from zero, so `python_round` exists and is used instead.
//! 2. `Image.BILINEAR` on an 8-bit RGB image uses Pillow's integer two-pass
//!    resampler (`src/libImaging/Resample.c`): fixed-point coefficients with 22
//!    fractional bits, a `1 << 21` accumulator bias and a truncating `>> 22`
//!    back to 8 bits. `resize_rgb` is a direct port of that path.
//! 3. `canvas_fill` is written into the float canvas *before* normalization, so
//!    the letterbox padding is exactly `0.0`, not `-1.0`. The reference's own
//!    comment calls it a "normalised value of letterbox padding", but the code
//!    applies it unnormalized; the code is followed here.
//! 4. Pillow resamples horizontally first (its `ImagingResampleInner` always
//!    runs the horizontal pass before the vertical one), so the pass order is
//!    part of the port rather than an implementation detail.
//!
//! The module exposes a pure `letterbox` plus a fixture-driven parity gate
use crate::data::{Features, atomic_json, file_hash, hash};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fs, path::Path, time::Instant};
/// Reference canvas side (`CANVAS` in reference.py).
pub const CANVAS: usize = 512;
/// Reference `OPTS["canvas_fill"]`, written into the float canvas unnormalized.
pub const PADDING: f32 = 0.0;
/// Reference normalization divisor, applied in float32 like numpy does.
pub const SCALE: f32 = 127.5;
/// Pillow 8bpc fixed-point fraction bits: `32 - 8 - 2`.
const PRECISION_BITS: u32 = 22;
/// Python's `round`: round half to even.
///
/// `floor` and `value - floor` are exact in f64 for every value this module
/// feeds in (image dimensions stay far below 2^52), so the tie test is exact
/// rather than approximate.
pub fn python_round(value: f64) -> Result<i64> {
    ensure!(value.is_finite(), "cannot round a non-finite value");
    ensure!(
        value.abs() < 9.0e15,
        "cannot round {value}: beyond exact integer range"
    );
    let floor = value.floor();
    let fraction = value - floor;
    // Half-to-even: an exact .5 stays on `floor` when `floor` is even.
    let rounded = if fraction < 0.5 || (fraction == 0.5 && floor % 2.0 == 0.0) {
        floor
    } else {
        floor + 1.0
    };
    Ok(rounded as i64)
}
/// Source image geometry derived from the reference's reshape rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Geometry {
    /// Source width in original-image pixels.
    pub source_width: usize,
    /// Source height in original-image pixels.
    pub source_height: usize,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// The single scale factor applied to both axes. Equal in both axes by construction, which is what makes the inverse map a scale and an offset.
    pub ratio: f64,
}
/// Compute the reference resize geometry for a source of `[width, height]`.
pub fn geometry(source: [usize; 2]) -> Result<Geometry> {
    let [source_width, source_height] = source;
    ensure!(
        source_width > 0 && source_height > 0,
        "empty source image {source_width}x{source_height}"
    );
    ensure!(
        source_width <= 1 << 20 && source_height <= 1 << 20,
        "implausible source image {source_width}x{source_height}"
    );
    let ratio = CANVAS as f64 / source_width.max(source_height) as f64;
    let width = python_round(source_width as f64 * ratio)?.max(1);
    let height = python_round(source_height as f64 * ratio)?.max(1);
    ensure!(
        width.max(height) == CANVAS as i64,
        "resize geometry {width}x{height} does not fill the canvas side"
    );
    Ok(Geometry {
        source_width,
        source_height,
        width: width as usize,
        height: height as usize,
        ratio,
    })
}
/// How an image reaches `Image.convert("RGB")` in the reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Native RGB: unchanged.
    Rgb,
    /// RGBA: alpha dropped, colour untouched.
    Rgba,
    /// 8-bit greyscale: replicated to all three channels.
    L,
    /// Greyscale plus alpha: alpha dropped, grey replicated.
    La,
}
impl Mode {
    /// Parse the Pillow mode string recorded in the fixture.
    pub fn parse(value: &str) -> Result<Self> {
        Ok(match value {
            "RGB" => Self::Rgb,
            "RGBA" => Self::Rgba,
            "L" => Self::L,
            "LA" => Self::La,
            other => anyhow::bail!("unsupported Pillow mode {other}"),
        })
    }
    /// Bytes per pixel in the recorded source buffer.
    pub fn bands(self) -> usize {
        match self {
            Self::Rgb => 3,
            Self::Rgba => 4,
            Self::L => 1,
            Self::La => 2,
        }
    }
}
impl std::fmt::Display for Mode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Rgb => "RGB",
            Self::Rgba => "RGBA",
            Self::L => "L",
            Self::La => "LA",
        })
    }
}
/// Reproduce `Image.convert("RGB")` for the modes the frozen dataset uses.
///
/// The frozen manifest is 100% RGB; RGBA/LA/L support exists so that alpha
/// dropping and grey replication are exercised rather than assumed.
pub fn to_rgb(mode: Mode, source: &[u8], pixels: usize) -> Result<Vec<u8>> {
    ensure!(pixels > 0, "empty source image");
    let bands = mode.bands();
    ensure!(
        source.len() == pixels * bands,
        "source buffer of {} bytes does not hold {pixels} {mode} pixels",
        source.len()
    );
    let mut rgb = Vec::with_capacity(pixels * 3);
    for pixel in source.chunks_exact(bands) {
        match mode {
            Mode::Rgb => rgb.extend_from_slice(pixel),
            Mode::Rgba => rgb.extend_from_slice(&pixel[..3]),
            Mode::L => rgb.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]),
            Mode::La => rgb.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]),
        }
    }
    Ok(rgb)
}
/// Pillow's `bilinear_filter` over a normalized distance.
fn bilinear_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 { 1.0 - x } else { 0.0 }
}
/// Pillow `normalize_coeffs_8bpc`: scaled with a half-away-from-zero bias, then
/// truncated toward zero.
fn fixed(weight: f64) -> i64 {
    let scaled = weight * f64::from(1u32 << PRECISION_BITS);
    if scaled < 0.0 {
        (-0.5 + scaled) as i64
    } else {
        (0.5 + scaled) as i64
    }
}
/// Pillow's per-axis fixed-point coefficient table.
struct Coefficients {
    /// `(first source index, coefficient count)` per output pixel.
    bounds: Vec<(usize, usize)>,
    weights: Vec<i64>,
    ksize: usize,
}
/// Port of Pillow `precompute_coeffs`, normalized as `normalize_coeffs_8bpc`.
fn coefficients(input: usize, output: usize) -> Result<Coefficients> {
    ensure!(input > 0 && output > 0, "empty resample axis");
    let scale = input as f64 / output as f64;
    let filterscale = scale.max(1.0);
    let support = filterscale; // BILINEAR.support == 1.0
    let ksize = (support.ceil() as usize) * 2 + 1;
    let inverse = 1.0 / filterscale;
    let mut bounds = Vec::with_capacity(output);
    let mut weights = vec![0i64; output * ksize];
    let mut row = vec![0.0f64; ksize];
    for xx in 0..output {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > input as i64 {
            xmax = input as i64;
        }
        let count = (xmax - xmin) as usize;
        ensure!(xmax >= xmin && count > 0, "inverted resample bounds");
        row.fill(0.0);
        let mut sum = 0.0;
        for (slot, x) in row.iter_mut().zip(0..count) {
            let weight = bilinear_filter((x as f64 + xmin as f64 - center + 0.5) * inverse);
            *slot = weight;
            sum += weight;
        }
        if sum != 0.0 {
            for weight in row.iter_mut().take(count) {
                *weight /= sum;
            }
        }
        for (x, weight) in row.iter().enumerate() {
            weights[xx * ksize + x] = fixed(*weight);
        }
        bounds.push((xmin as usize, count));
    }
    Ok(Coefficients {
        bounds,
        weights,
        ksize,
    })
}
/// Pillow `clip8`: arithmetic shift, then saturate to a byte.
fn clip8(accumulator: i64) -> u8 {
    let shifted = accumulator >> PRECISION_BITS;
    if shifted < 0 {
        0
    } else if shifted > 255 {
        255
    } else {
        shifted as u8
    }
}
/// Accumulator bias, `1 << (PRECISION_BITS - 1)` in Pillow.
const BIAS: i64 = 1i64 << (PRECISION_BITS - 1);
/// One horizontal pass over every row: `_ImagingResampleHorizontal_8bpc`.
fn horizontal(input: &[u8], in_width: usize, in_height: usize, table: &Coefficients) -> Vec<u8> {
    let out_width = table.bounds.len();
    let mut output = vec![0u8; out_width * in_height * 3];
    for yy in 0..in_height {
        let line_in = &input[yy * in_width * 3..(yy + 1) * in_width * 3];
        let line_out = &mut output[yy * out_width * 3..(yy + 1) * out_width * 3];
        for xx in 0..out_width {
            let (xmin, count) = table.bounds[xx];
            let weights = &table.weights[xx * table.ksize..(xx + 1) * table.ksize];
            let mut accumulator = [BIAS; 3];
            for (x, weight) in weights.iter().enumerate().take(count) {
                let pixel = (x + xmin) * 3;
                for channel in 0..3 {
                    accumulator[channel] += i64::from(line_in[pixel + channel]) * weight;
                }
            }
            for channel in 0..3 {
                line_out[xx * 3 + channel] = clip8(accumulator[channel]);
            }
        }
    }
    output
}
/// One vertical pass over every column: `_ImagingResampleVertical_8bpc`.
fn vertical(input: &[u8], in_width: usize, table: &Coefficients) -> Vec<u8> {
    let out_height = table.bounds.len();
    let mut output = vec![0u8; in_width * out_height * 3];
    for yy in 0..out_height {
        let (ymin, count) = table.bounds[yy];
        let weights = &table.weights[yy * table.ksize..(yy + 1) * table.ksize];
        for xx in 0..in_width {
            let mut accumulator = [BIAS; 3];
            for (y, weight) in weights.iter().enumerate().take(count) {
                let pixel = ((y + ymin) * in_width + xx) * 3;
                for channel in 0..3 {
                    accumulator[channel] += i64::from(input[pixel + channel]) * weight;
                }
            }
            for channel in 0..3 {
                output[(yy * in_width + xx) * 3 + channel] = clip8(accumulator[channel]);
            }
        }
    }
    output
}
/// `img.resize((width, height), Image.BILINEAR)` for an 8-bit RGB buffer.
pub fn resize_rgb(
    source: &[u8],
    source_width: usize,
    source_height: usize,
    width: usize,
    height: usize,
) -> Result<Vec<u8>> {
    ensure!(width > 0 && height > 0, "empty resize target");
    ensure!(
        source.len() == source_width * source_height * 3,
        "RGB buffer length {} differs from {source_width}x{source_height}",
        source.len()
    );
    let mut current = source.to_vec();
    let (mut current_width, mut current_height) = (source_width, source_height);
    if width != current_width {
        let table = coefficients(current_width, width)?;
        current = horizontal(&current, current_width, current_height, &table);
        current_width = width;
    }
    if height != current_height {
        let table = coefficients(current_height, height)?;
        current = vertical(&current, current_width, &table);
        current_height = height;
    }
    ensure!(
        current_width == width && current_height == height && current.len() == width * height * 3,
        "resize did not produce {width}x{height}"
    );
    Ok(current)
}
/// `pixel / 127.5 - 1.0` in float32, matching numpy's float32 arithmetic.
pub fn normalize(pixel: u8) -> f32 {
    f32::from(pixel) / SCALE - 1.0
}
/// One letterboxed sample in the reference's NCHW layout.
#[derive(Debug, Clone)]
pub struct Letterbox {
    /// Row-major CHW pixel data.
    pub data: Vec<f32>,
    /// Shape as `[1, C, H, W]`.
    pub shape: [usize; 4],
    /// Row-major CHW pixel data.
    pub geometry: Geometry,
}
/// Place a resized RGB image at the top-left of the padded canvas, then emit NCHW.
fn assemble(resized: &[u8], geometry: Geometry) -> Result<Vec<f32>> {
    ensure!(
        resized.len() == geometry.width * geometry.height * 3,
        "resized buffer does not match {}x{}",
        geometry.width,
        geometry.height
    );
    // Interleaved RGB canvas, reference `canvas_fill` value, top-left placement.
    let mut canvas = vec![PADDING; CANVAS * CANVAS * 3];
    for y in 0..geometry.height {
        let destination = y * CANVAS * 3;
        let origin = y * geometry.width * 3;
        for x in 0..geometry.width * 3 {
            canvas[destination + x] = normalize(resized[origin + x]);
        }
    }
    let plane = CANVAS * CANVAS;
    let mut nchw = vec![PADDING; 3 * plane];
    for y in 0..CANVAS {
        for x in 0..CANVAS {
            let pixel = (y * CANVAS + x) * 3;
            for channel in 0..3 {
                nchw[channel * plane + y * CANVAS + x] = canvas[pixel + channel];
            }
        }
    }
    Ok(nchw)
}
/// Pure `Mirage.letterbox` over a decoded source buffer.
pub fn letterbox(mode: Mode, source: &[u8], size: [usize; 2]) -> Result<Letterbox> {
    let pixels = size[0]
        .checked_mul(size[1])
        .context("source pixel count overflows")?;
    let rgb = to_rgb(mode, source, pixels)?;
    let geometry = geometry(size)?;
    let resized = resize_rgb(&rgb, size[0], size[1], geometry.width, geometry.height)?;
    Ok(Letterbox {
        data: assemble(&resized, geometry)?,
        shape: [1, 3, CANVAS, CANVAS],
        geometry,
    })
}
/// Per-image error summary; same shape as the native-stem parity report.
#[derive(Debug, Clone, Serialize)]
pub struct Errors {
    /// Largest absolute difference.
    pub max_absolute: f64,
    /// Mean absolute difference.
    pub mean_absolute: f64,
    /// Largest absolute difference.
    pub max_relative: f64,
}
fn errors(actual: &[f32], expected: &[f32]) -> Result<Errors> {
    ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "parity length differs: {} vs {}",
        actual.len(),
        expected.len()
    );
    ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "nonfinite parity values"
    );
    let mut maximum = 0.0f64;
    let mut sum = 0.0;
    let mut relative = 0.0f64;
    for (a, e) in actual.iter().zip(expected) {
        let delta = (*a as f64 - *e as f64).abs();
        maximum = maximum.max(delta);
        sum += delta;
        relative = relative.max(delta / (*e as f64).abs().max(1e-8));
    }
    Ok(Errors {
        max_absolute: maximum,
        mean_absolute: sum / actual.len() as f64,
        max_relative: relative,
    })
}
/// Explicit per-image tolerances.
///
/// `resize_rgb` is a fixed-point port of Pillow's 8bpc path and both sides map
/// bytes to float32 through the identical `pixel/127.5 - 1` expression, so the
/// admissible error is zero: any nonzero delta means the resampler differs, not
/// that float32 rounded. These tolerances are therefore float32 slack (a few
/// ULPs of 1.0) rather than a resampling-sized budget, and the report keeps a
/// byte-level comparison alongside so a one-LSB resampler difference cannot
/// hide inside them.
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    pub max_absolute: f64,
    pub mean_absolute: f64,
    pub max_relative: f64,
}
/// Used by `verify`; see the type documentation for the argument.
pub const TOLERANCES: Tolerances = Tolerances {
    max_absolute: 1e-6,
    mean_absolute: 1e-7,
    max_relative: 1e-6,
};
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureStats {
    min: f64,
    max: f64,
    mean: f64,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureSample {
    schema_version: u32,
    source: String,
    image_sha256: Option<String>,
    split: Option<String>,
    group: Option<String>,
    class_index: Option<usize>,
    label: String,
    source_mode: String,
    source_shape: [usize; 2],
    source_sha256: String,
    source_hex: String,
    ratio: f64,
    resized_shape: [usize; 2],
    reference_resized_rgb_hex: String,
    output_shape: [usize; 4],
    expected_nchw_sha256: String,
    expected_stats: FixtureStats,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    schema_version: u32,
    component: String,
    reference_sha256: String,
    model_sha256: String,
    dataset_sha256: String,
    canvas: usize,
    canvas_fill: f64,
    resample: String,
    /// Recorded reference provenance. Kept so the fixture travels with the exact
    /// source and tool versions that produced it; not recomputed here, because
    /// the hashes it names are already gated against the frozen dataset.
    reference_path: String,
    model_path: String,
    source_manifest: String,
    pillow: String,
    torch: String,
    rounding: String,
    normalization: String,
    samples: Vec<FixtureSample>,
}
/// Map the reference's own resized RGB bytes to NCHW exactly as it does.
fn reference_nchw(resized: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
    ensure!(
        resized.len() == width * height * 3,
        "reference resample record does not match {width}x{height}"
    );
    let mut nchw = vec![PADDING; 3 * CANVAS * CANVAS];
    for channel in 0..3 {
        for y in 0..height {
            for x in 0..width {
                nchw[channel * CANVAS * CANVAS + y * CANVAS + x] =
                    normalize(resized[(y * width + x) * 3 + channel]);
            }
        }
    }
    Ok(nchw)
}
fn digest_f32(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    hash(&bytes)
}
fn statistics(values: &[f32]) -> (f32, f32, f64) {
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for value in values {
        minimum = minimum.min(*value);
        maximum = maximum.max(*value);
        sum += *value as f64;
    }
    (minimum, maximum, sum / values.len() as f64)
}
/// Confirm the letterbox padding is exactly `PADDING`, i.e. top-left placement.
fn padding_is_zero(sample: &Letterbox, geometry: Geometry) -> bool {
    let plane = CANVAS * CANVAS;
    for channel in 0..3 {
        for y in 0..CANVAS {
            for x in 0..CANVAS {
                let inside = y < geometry.height && x < geometry.width;
                if !inside && sample.data[channel * plane + y * CANVAS + x] != PADDING {
                    return false;
                }
            }
        }
    }
    true
}
/// Verify one fixture sample against the Rust implementation.
fn verify_sample(sample: &FixtureSample, manifest: &HashSet<&str>) -> Result<serde_json::Value> {
    let started = Instant::now();
    ensure!(sample.schema_version == 1, "unsupported sample schema");
    let mode = Mode::parse(&sample.source_mode)?;
    let source = hex::decode(&sample.source_hex).context("decode recorded source bytes")?;
    ensure!(
        hash(&source) == sample.source_sha256,
        "recorded source bytes do not match their own digest"
    );
    match sample.source.as_str() {
        "manifest" => {
            let image = sample
                .image_sha256
                .as_deref()
                .context("manifest sample without an image hash")?;
            ensure!(
                manifest.contains(image),
                "image {image} is not in the frozen dataset manifest"
            );
            // `image_sha256` names the PNG file; `source_sha256` is the raw RGB
            // decoded from it. They prove different things, so requiring them to
            // be equal would reject every correctly generated fixture. The PNG
            // identity is established by the fixture generator (`sha(path)`), and
            // the raw bytes here are bound to the recorded digest above.
            ensure!(
                sample.image_sha256.as_deref() == Some(image),
                "fixture does not identify the manifest image"
            );
            ensure!(
                sample.split.is_some() && sample.group.is_some() && sample.class_index.is_some(),
                "manifest sample lacks dataset metadata"
            );
        }
        "synthetic" => ensure!(
            sample.image_sha256.is_none(),
            "synthetic sample must not claim a manifest image"
        ),
        other => anyhow::bail!("unsupported sample source {other}"),
    }
    let geometry = geometry(sample.source_shape)?;
    ensure!(
        (geometry.ratio - sample.ratio).abs() <= 1e-12,
        "ratio disagreement: {} vs {}",
        geometry.ratio,
        sample.ratio
    );
    let shape_agreement = geometry.width == sample.resized_shape[0]
        && geometry.height == sample.resized_shape[1]
        && sample.output_shape == [1, 3, CANVAS, CANVAS];
    let pixels = sample.source_shape[0]
        .checked_mul(sample.source_shape[1])
        .context("source pixel count overflows")?;
    let letterboxed = letterbox(mode, &source, sample.source_shape)?;
    let reference_resized =
        hex::decode(&sample.reference_resized_rgb_hex).context("decode Pillow's resample")?;
    let rgb = to_rgb(mode, &source, pixels)?;
    let resized = resize_rgb(
        &rgb,
        sample.source_shape[0],
        sample.source_shape[1],
        geometry.width,
        geometry.height,
    )?;
    ensure!(
        resized.len() == reference_resized.len(),
        "Pillow resample record length differs"
    );
    let mut differing = 0usize;
    let mut max_byte_delta = 0u8;
    for (a, b) in resized.iter().zip(&reference_resized) {
        if a != b {
            differing += 1;
        }
        max_byte_delta = max_byte_delta.max(a.abs_diff(*b));
    }
    let expected = reference_nchw(&reference_resized, geometry.width, geometry.height)?;
    let parity = errors(letterboxed.data.as_slice(), &expected)?;
    let expected_digest = digest_f32(&expected);
    let actual_digest = digest_f32(&letterboxed.data);
    // The fixture's own digest is authoritative: it was produced by the reference
    // itself, so a disagreement here means the fixture and this verifier no longer
    // describe the same tensor even if the recomputation above looks consistent.
    ensure!(
        sample.expected_nchw_sha256 == expected_digest,
        "fixture digest {} disagrees with the recomputed reference tensor {}; \
         the fixture and verifier do not describe the same computation",
        sample.expected_nchw_sha256,
        expected_digest
    );
    let (expected_min, expected_max, expected_mean) = statistics(&expected);
    let (actual_min, actual_max, _) = statistics(&letterboxed.data);
    let stats_agreement = (f64::from(expected_min) - sample.expected_stats.min).abs() <= 1e-9
        && (f64::from(expected_max) - sample.expected_stats.max).abs() <= 1e-9
        && (expected_mean - sample.expected_stats.mean).abs() <= 1e-6;
    let range_ok = actual_min >= -1.0 && actual_max <= 1.0;
    let padding_ok = padding_is_zero(&letterboxed, geometry);
    let passed = shape_agreement
        && stats_agreement
        && parity.max_absolute <= TOLERANCES.max_absolute
        && parity.mean_absolute <= TOLERANCES.mean_absolute
        && parity.max_relative <= TOLERANCES.max_relative
        && expected_digest == actual_digest
        && range_ok
        && padding_ok;
    Ok(serde_json::json!({
        "label": sample.label,
        "source": sample.source,
        "image_sha256": sample.image_sha256,
        "split": sample.split,
        "group": sample.group,
        "class_index": sample.class_index,
        "source_mode": sample.source_mode,
        "source_shape": sample.source_shape,
        "ratio": geometry.ratio,
        "expected_resized_shape": sample.resized_shape,
        "rust_resized_shape": [geometry.width, geometry.height],
        "shape_agreement": shape_agreement,
        "resized_bytes_differing": differing,
        "resized_bytes_total": resized.len(),
        "resized_max_byte_delta": max_byte_delta,
        "output_shape": letterboxed.shape,
        "expected_nchw_sha256": expected_digest,
        "rust_nchw_sha256": actual_digest,
        "nchw_sha256_match": expected_digest == actual_digest,
        "errors": parity,
        "expected_range": [expected_min, expected_max],
        "rust_range": [actual_min, actual_max],
        "fixture_stats_agreement": stats_agreement,
        "value_range_ok": range_ok,
        "padding_zero": padding_ok,
        "fixture_stats": {"min": sample.expected_stats.min, "max": sample.expected_stats.max, "mean": sample.expected_stats.mean},
        "seconds": started.elapsed().as_secs_f64(),
        "passed": passed,
    }))
}
/// Verify `Mirage.letterbox` against the pinned-reference fixture.
pub fn verify(
    fixture_path: &Path,
    dataset_path: &Path,
    output_path: &Path,
) -> Result<serde_json::Value> {
    let started = Instant::now();
    let dataset = Features::load(dataset_path)?;
    let bytes =
        fs::read(fixture_path).with_context(|| format!("read {}", fixture_path.display()))?;
    let fixture_digest = hash(&bytes);
    let fixture: Fixture = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse {}", fixture_path.display()))?;
    ensure!(fixture.schema_version == 1, "unsupported fixture schema");
    ensure!(
        fixture.canvas == CANVAS && (fixture.canvas_fill - f64::from(PADDING)).abs() <= 1e-12,
        "fixture canvas contract differs: side {} fill {}",
        fixture.canvas,
        fixture.canvas_fill
    );
    ensure!(
        fixture.component.contains("letterbox"),
        "fixture is not a letterbox fixture"
    );
    // Fail closed on provenance before any number is trusted.
    ensure!(
        fixture.model_sha256 == dataset.model_sha256,
        "fixture checkpoint hash does not match the dataset manifest"
    );
    ensure!(
        fixture.reference_sha256 == dataset.reference_sha256,
        "fixture reference hash does not match the dataset manifest"
    );
    ensure!(
        fixture.dataset_sha256 == file_hash(dataset_path)?,
        "fixture dataset hash does not match the feature artifact"
    );
    ensure!(
        fixture.samples.len() >= 4,
        "fixture needs at least four images"
    );
    let manifest: HashSet<&str> = dataset
        .samples
        .iter()
        .map(|sample| sample.image_sha256.as_str())
        .collect();
    let mut images = Vec::with_capacity(fixture.samples.len());
    for sample in &fixture.samples {
        images.push(verify_sample(sample, &manifest)?);
    }
    let shapes = images
        .iter()
        .filter(|image| image["shape_agreement"] == true)
        .count();
    let exact = images
        .iter()
        .filter(|image| image["nchw_sha256_match"] == true)
        .count();
    let verified = images
        .iter()
        .filter(|image| image["source"] == "manifest")
        .count();
    let passed = shapes == images.len()
        && exact == images.len()
        && verified >= 4
        && images.iter().all(|image| image["passed"] == true);
    let report = serde_json::json!({
        "schema_version": 1,
        "component": "Mirage.letterbox image preprocessing",
        "backend": "Rust f32 CPU with a port of Pillow's 8bpc integer BILINEAR resampler",
        "reference_sha256": fixture.reference_sha256,
        "model_sha256": fixture.model_sha256,
        "dataset_sha256": fixture.dataset_sha256,
        "fixture_sha256": fixture_digest,
        "fixture_resample": fixture.resample,
        "fixture_provenance": {
            "reference_path": fixture.reference_path,
            "model_path": fixture.model_path,
            "source_manifest": fixture.source_manifest,
            "pillow": fixture.pillow,
            "torch": fixture.torch,
            "rounding": fixture.rounding,
            "normalization": fixture.normalization,
        },
        "canvas": CANVAS,
        "canvas_fill": PADDING,
        "output_layout": "NCHW f32 [1,3,512,512]",
        "rounding": "python round (half to even)",
        "tolerances": {"max_absolute": TOLERANCES.max_absolute, "mean_absolute": TOLERANCES.mean_absolute, "max_relative": TOLERANCES.max_relative},
        "images_evaluated": images.len(),
        "manifest_images_verified": verified,
        "shape_agreements": shapes,
        "exact_nchw_matches": exact,
        "images": images,
        "seconds": started.elapsed().as_secs_f64(),
        "passed": passed,
        "limitation": "Preprocessing parity only: letterbox geometry, Pillow BILINEAR resampling, top-left zero padding and pixel/127.5-1 normalization in NCHW. No encoder, no training, no model-quality claim.",
    });
    atomic_json(output_path, &report)?;
    ensure!(
        passed,
        "preprocessing parity failed; inspect {}",
        output_path.display()
    );
    Ok(report)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn python_round_is_half_to_even() -> Result<()> {
        for (value, expected) in [
            (0.5, 0),
            (1.5, 2),
            (2.5, 2),
            (3.5, 4),
            (-0.5, 0),
            (-1.5, -2),
            (-2.5, -2),
            (0.499_999_999_999_999_94, 0),
            (0.500_000_000_000_000_1, 1),
            (288.0, 288),
            (236.587_677_725_118_5, 237),
            (237.124_423_963_133_6, 237),
            (511.999_999_999_999_94, 512),
        ] {
            assert_eq!(python_round(value)?, expected, "round({value})");
        }
        Ok(())
    }
    #[test]
    fn python_round_differs_from_rust_round() -> Result<()> {
        // Rust rounds half away from zero, Python rounds half to even; that
        // difference is the whole reason `python_round` exists.
        assert_eq!(2.5f64.round() as i64, 3);
        assert_eq!(python_round(2.5)?, 2);
        assert_eq!(python_round(3.5)?, 4);
        assert_eq!(1.5f64.round() as i64, python_round(1.5)?);
        Ok(())
    }
    #[test]
    fn python_round_rejects_nonfinite() {
        assert!(python_round(f64::NAN).is_err());
        assert!(python_round(f64::INFINITY).is_err());
        assert!(python_round(1e17).is_err());
    }
    #[test]
    fn geometry_covers_aspect_ratios() -> Result<()> {
        for (source, expected) in [
            // wide 16:9
            ([1280, 720], [512, 288]),
            // 4:3
            ([640, 480], [512, 384]),
            // 5:4
            ([1024, 768], [512, 384]),
            // tall phone
            ([390, 844], [237, 512]),
            // extreme tall
            ([804, 1736], [237, 512]),
            // square
            ([512, 512], [512, 512]),
            // smaller than the canvas: upscaled
            ([300, 300], [512, 512]),
            ([160, 120], [512, 384]),
            // single pixel
            ([1, 1], [512, 512]),
            // one side already the canvas
            ([512, 300], [512, 300]),
        ] {
            let geometry = geometry(source)?;
            assert_eq!([geometry.width, geometry.height], expected, "{source:?}");
            assert_eq!(geometry.width.max(geometry.height), CANVAS);
        }
        assert!(geometry([0, 10]).is_err());
        assert!(geometry([1 << 21, 10]).is_err());
        Ok(())
    }
    #[test]
    fn geometry_ratio_matches_reference() -> Result<()> {
        let geometry = geometry([390, 844])?;
        assert!((geometry.ratio - 512.0 / 844.0).abs() < 1e-15);
        Ok(())
    }
    #[test]
    fn resize_matches_pillow_upscale() -> Result<()> {
        // Pillow 12.3.0: Image.new("RGB",(5,3)).resize((8,5), BILINEAR)
        let source: Vec<u8> = vec![
            0, 0, 0, 37, 17, 5, 74, 34, 10, 111, 51, 15, 148, 68, 20, 11, 3, 29, 48, 20, 34, 85,
            37, 39, 122, 54, 44, 159, 71, 49, 22, 6, 58, 59, 23, 63, 96, 40, 68, 133, 57, 73, 170,
            74, 78,
        ];
        let expected: Vec<u8> = vec![
            0, 0, 0, 16, 7, 2, 39, 18, 5, 62, 29, 8, 86, 39, 12, 109, 50, 15, 132, 61, 18, 148, 68,
            20, 4, 1, 12, 20, 8, 14, 43, 19, 17, 66, 30, 20, 90, 40, 24, 113, 51, 27, 136, 62, 30,
            152, 69, 32, 11, 3, 29, 27, 10, 31, 50, 21, 34, 73, 32, 37, 97, 42, 41, 120, 53, 44,
            143, 64, 47, 159, 71, 49, 18, 5, 46, 34, 12, 48, 57, 23, 51, 80, 34, 54, 104, 44, 58,
            127, 55, 61, 150, 66, 64, 166, 73, 66, 22, 6, 58, 38, 13, 60, 61, 24, 63, 84, 35, 66,
            108, 45, 70, 131, 56, 73, 154, 67, 76, 170, 74, 78,
        ];
        assert_eq!(resize_rgb(&source, 5, 3, 8, 5)?, expected);
        Ok(())
    }
    #[test]
    fn resize_matches_pillow_downscale() -> Result<()> {
        // Pillow 12.3.0: Image.new("RGB",(3,2)).resize((5,4), BILINEAR)
        let source: Vec<u8> = vec![
            0, 0, 0, 61, 11, 29, 122, 22, 58, 7, 41, 13, 68, 52, 42, 129, 63, 71,
        ];
        let expected: Vec<u8> = vec![
            0, 0, 0, 24, 4, 12, 61, 11, 29, 98, 18, 46, 122, 22, 58, 2, 10, 3, 26, 14, 15, 63, 21,
            32, 100, 28, 49, 124, 32, 61, 5, 31, 10, 29, 35, 22, 66, 42, 39, 103, 49, 56, 127, 53,
            68, 7, 41, 13, 31, 45, 25, 68, 52, 42, 105, 59, 59, 129, 63, 71,
        ];
        assert_eq!(resize_rgb(&source, 3, 2, 5, 4)?, expected);
        Ok(())
    }
    #[test]
    fn resize_identity_copies() -> Result<()> {
        let source: Vec<u8> = (0..30).collect();
        assert_eq!(resize_rgb(&source, 5, 2, 5, 2)?, source);
        Ok(())
    }
    #[test]
    fn resize_rejects_wrong_length() {
        assert!(resize_rgb(&[0; 10], 2, 2, 3, 3).is_err());
    }
    #[test]
    fn rejects_zero_size_and_implausible_dimensions() {
        // A zero side can never produce a canvas-side resize.
        assert!(geometry([0, 100]).is_err());
        assert!(geometry([100, 0]).is_err());
        assert!(geometry([0, 0]).is_err());
        assert!(geometry([(1 << 20) + 1, (1 << 20) + 1]).is_err());
        assert!(geometry([(1 << 20) + 1, 1]).is_err());
    }
    #[test]
    fn rejects_truncated_and_oversized_buffers() {
        // Declared 4x4 RGB needs 48 bytes; one short and one long must both fail.
        assert!(letterbox(Mode::Rgb, &[0; 47], [4, 4]).is_err());
        assert!(letterbox(Mode::Rgb, &[0; 49], [4, 4]).is_err());
        // Correct length for a different declared mode is still wrong for RGB.
        assert!(letterbox(Mode::Rgb, &[0; 64], [4, 4]).is_err());
        assert!(letterbox(Mode::Rgba, &[0; 48], [4, 4]).is_err());
    }
    #[test]
    fn rejects_pixel_count_overflow() {
        // Dimensions that individually pass the plausibility gate but whose product
        // overflows usize must be a typed error, not a wrap.
        let huge = 1usize << (usize::BITS / 2);
        assert!(letterbox(Mode::L, &[0; 4], [huge, huge]).is_err());
        assert!(geometry([huge, 1]).is_err());
    }
    #[test]
    fn rejects_unsupported_mode_lookalikes() {
        for name in ["rgb", "RGB ", "P", "CMYK", "I;16", ""] {
            assert!(Mode::parse(name).is_err(), "{name} must be rejected");
        }
    }
    #[test]
    fn mode_conversion_drops_alpha_and_replicates_grey() -> Result<()> {
        let rgba = [10u8, 20, 30, 40, 50, 60, 70, 80];
        assert_eq!(to_rgb(Mode::Rgba, &rgba, 2)?, vec![10, 20, 30, 50, 60, 70]);
        assert_eq!(
            to_rgb(Mode::L, &[7u8, 200], 2)?,
            vec![7, 7, 7, 200, 200, 200]
        );
        assert_eq!(
            to_rgb(Mode::La, &[9u8, 255, 11, 0], 2)?,
            vec![9, 9, 9, 11, 11, 11]
        );
        assert_eq!(to_rgb(Mode::Rgb, &[1, 2, 3], 1)?, vec![1, 2, 3]);
        assert!(to_rgb(Mode::Rgb, &[1, 2, 3, 4], 1).is_err());
        assert!(to_rgb(Mode::Rgb, &[], 0).is_err());
        assert!(Mode::parse("CMYK").is_err());
        assert_eq!(Mode::parse("RGBA")?, Mode::Rgba);
        assert_eq!(Mode::La.bands(), 2);
        assert_eq!(Mode::L.bands(), 1);
        Ok(())
    }
    #[test]
    fn letterbox_pads_top_left_with_zero() -> Result<()> {
        // Tall source: the right of the canvas must stay at the fill value.
        let source: Vec<u8> = (0..390 * 844).map(|i| (i % 251) as u8).collect();
        let letterboxed = letterbox(Mode::L, &source, [390, 844])?;
        assert_eq!(letterboxed.shape, [1, 3, CANVAS, CANVAS]);
        assert_eq!(
            [letterboxed.geometry.width, letterboxed.geometry.height],
            [237, 512]
        );
        let plane = CANVAS * CANVAS;
        for channel in 0..3 {
            for y in 0..CANVAS {
                for x in 237..CANVAS {
                    assert_eq!(letterboxed.data[channel * plane + y * CANVAS + x], 0.0);
                }
            }
        }
        // Wide source: the bottom of the canvas must stay at the fill value and
        // the top-left pixel must be the first resampled sample, not a centred crop.
        let source: Vec<u8> = (0..640 * 480).map(|i| (i % 253) as u8).collect();
        let letterboxed = letterbox(Mode::L, &source, [640, 480])?;
        assert_eq!(
            [letterboxed.geometry.width, letterboxed.geometry.height],
            [512, 384]
        );
        for channel in 0..3 {
            for y in 384..CANVAS {
                for x in 0..CANVAS {
                    assert_eq!(letterboxed.data[channel * plane + y * CANVAS + x], 0.0);
                }
            }
        }
        let rgb = to_rgb(Mode::L, &source, 640 * 480)?;
        let resized = resize_rgb(&rgb, 640, 480, 512, 384)?;
        assert_eq!(letterboxed.data[0], normalize(resized[0]));
        Ok(())
    }
    #[test]
    fn letterbox_places_the_resample_at_the_origin() -> Result<()> {
        // The canvas corner must hold the resampled corner, i.e. the placement
        // is top-left rather than centred or bottom-right.
        let source: Vec<u8> = (0..640 * 480).map(|i| (i % 253) as u8).collect();
        let rgb = to_rgb(Mode::L, &source, 640 * 480)?;
        let geometry = geometry([640, 480])?;
        let resized = resize_rgb(&rgb, 640, 480, geometry.width, geometry.height)?;
        let letterboxed = letterbox(Mode::L, &source, [640, 480])?;
        let plane = CANVAS * CANVAS;
        for y in [0usize, 1, 191, 383] {
            for x in [0usize, 1, 255, 511] {
                for channel in 0..3 {
                    assert_eq!(
                        letterboxed.data[channel * plane + y * CANVAS + x],
                        normalize(resized[(y * geometry.width + x) * 3 + channel]),
                        "pixel ({x},{y}) channel {channel}"
                    );
                }
            }
        }
        Ok(())
    }
    #[test]
    fn letterbox_values_are_in_range() -> Result<()> {
        let source: Vec<u8> = (0..300 * 180).map(|i| (i % 256) as u8).collect();
        let letterboxed = letterbox(Mode::L, &source, [300, 180])?;
        assert_eq!(letterboxed.data.len(), 3 * CANVAS * CANVAS);
        assert!(letterboxed.data.iter().all(|v| (-1.0..=1.0).contains(v)));
        assert_eq!(normalize(0), -1.0);
        assert_eq!(normalize(255), 1.0);
        Ok(())
    }
    #[test]
    fn normalize_matches_numpy_float32() {
        for byte in [0u8, 1, 127, 128, 254, 255] {
            let value = normalize(byte);
            assert!(value.is_finite());
            assert!((-1.0..=1.0).contains(&value));
        }
        assert!((normalize(128) - 0.003_921_568_6).abs() < 1e-7);
    }
    #[test]
    fn errors_reports_per_image_numbers() -> Result<()> {
        let e = errors(&[1.0, 3.0], &[1.0, 2.0])?;
        assert_eq!(e.max_absolute, 1.0);
        assert_eq!(e.mean_absolute, 0.5);
        assert!(errors(&[f32::NAN], &[0.0]).is_err());
        assert!(errors(&[1.0], &[1.0, 2.0]).is_err());
        assert!(errors(&[], &[]).is_err());
        Ok(())
    }
    #[test]
    fn padding_invariant_is_enforced() -> Result<()> {
        let source: Vec<u8> = (0..390 * 844).map(|i| (i % 251) as u8).collect();
        let letterboxed = letterbox(Mode::L, &source, [390, 844])?;
        assert!(padding_is_zero(&letterboxed, letterboxed.geometry));
        // A non-zero fill value in the padding region must be detected.
        let mut tampered = letterboxed.clone();
        tampered.data[300 * CANVAS + 400] = 0.25;
        assert!(!padding_is_zero(&tampered, tampered.geometry));
        Ok(())
    }
    #[test]
    fn fixture_schema_rejects_unknown_fields() {
        assert!(serde_json::from_str::<Fixture>(r#"{"schema_version":1}"#).is_err());
        assert!(
            serde_json::from_str::<FixtureSample>(r#"{"schema_version":1,"extra":2}"#).is_err()
        );
    }
    #[test]
    fn fixture_fixture_is_fail_closed() -> Result<()> {
        // A missing fixture must not silently pass.
        let error = verify(
            Path::new("/paramend-missing-preprocess-fixture.json"),
            Path::new("/paramend/datasets/mirage-frozen-v1.json"),
            Path::new("/paramend-missing-report.json"),
        );
        assert!(error.is_err());
        Ok(())
    }
}
