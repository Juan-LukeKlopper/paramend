//! **Predicted** boxes into the segmentation pathway.
//!
//! ```text
//! segment_infer <detector.safetensors> <image.png|manifest.json> <outdir>
//!                  [--mask-checkpoint PATH] [--mask-neck-checkpoint PATH]
//!                  [--also-detector PATH] [--confidence X] [--nms-iou X]
//!                  [--mask-threshold X] [--canvas N] [--detect-canvas N] [--limit N]
//! ```
//!
//! Two canvases: `--canvas` is the **mask** canvas and must be 512; `--detect-canvas` is the
//! **detection** canvas and defaults to 64, the detector's trained operating point.
//!
//! # The gap this closes
//!
//! `crate::mask` and `crate::segment` have always consumed **gold** boxes: the box extent and the
//! stride-8 centre cell are annotation inputs, and `mask.rs` says so in its own module docs
//! ("predicted-box masks are a later step and are deliberately absent"). `segment::Scope::PredictedBox`
//! exists only so a report cannot relabel a gold-box number. Meanwhile `crate::pipeline` turns a raw
//! image into structured detections and stops there. Nothing in the workspace joined the two, which
//! is what this driver does.
//!
//! # The API boundary, and why the pipeline type is not enough
//!
//! `Detector::infer` returns `Inference`, which carries `Detection`s and a `Frame` — but not the
//! tensors the mask head needs. `mask::masks` takes `D [1,128,64,64]` and `S4 [1,64,128,128]`, and
//! `mask::instance` takes that pair's `P`/`C` plus a canvas-fraction box and a coefficient cell.
//! So this driver re-runs the chain the library documents, using only public entry points:
//!
//! ```text
//! png bytes -> decode -> rgb u8
//!   -> pipeline::letterbox_at(canvas, rgb, [w,h])        -> tensor [1,3,512,512] + Frame
//!   -> Encoder::forward_dense(x, extent_h, extent_w)     -> (E, S16, S8)
//!   -> Encoder::stem_stages_from(x, extent_h, extent_w)  -> (stages, masks); S4 = silu(stages[1])
//!   -> spatial_mask(.., 16) / spatial_mask(.., 8)        -> neck masks
//!   -> neck::neck(E, S16, S8, ms16, ms8, &detect_neck)   -> D [1,128,64,64]  (detection canvas)
//!   -> neck::head(D, &detect_neck)                       -> raw [1,n8,n8,10]
//!   -> detection::decode_with_confidence(raw, conf, iou) -> Vec<DetectedBox>   (predicted boxes)
//!   -> mask::masks(D2, S4, ms4, ms8, &mask_params)       -> P [1,32,128,128], C [1,32,64,64]
//!   -> mask::instance(P, C, canvas_box, cell)            -> logits/probability [128,128]
//! ```
//!
//! `D2` is the mask neck's `D`, which is a separate input: see `--mask-neck-checkpoint`.
//!
//! Every operator on that list is the library's own; nothing is re-implemented here. The only
//! arithmetic this file owns is the coordinate restoration (§ below), the truth-mask resampling
//! used for scoring, and the PNG / PGM codecs.
//!
//! # What the mask path actually needs (confirmed from the source, not assumed)
//!
//! * **It consumes coefficients and prototypes.** `mask::instance` reduces
//!   `einsum("r,rhw->hw", C[:, i, j], P)` — so a mask is one *column* of `C`, selected by the
//!   instance's stride-8 cell, applied to every prototype.
//! * **The cell is a mask-pathway input, not a detection by-product.** `mask::instance` never
//!   derives it. For a gold box it is `mask::centre_cell`. For a predicted box there are two
//!   defensible choices — the detector's own peak cell (`Detection::cell`) or the geometric rule —
//!   and they are not the same number. Both are measured (§ arms), because that difference is one
//!   of the ways a predicted-box mask can lose and it is not the box's fault.
//! * **Alignment is a mask, not a crop.** `mask::masks` applies `ms[4]`/`ms[8]` inside every
//!   residual block, and `mask::instance` multiplies by `inside_box(canvas_box)`. With a letterbox
//!   the valid masks must be the *image* extent masks (`spatial_mask`), not all-ones: passing ones
//!   would let the head see the padding band and would let a mask extend past the image. All-ones
//!   is what `segment::prototypes_and_coefficients` uses, and it documents exactly this caveat.
//! * **The grid is fixed and pins the MASK canvas.** `mask::masks` asserts `D [1,128,64,64]` and
//!   `S4 [1,64,128,128]`. The dense neck emits `D` at `canvas / 8` and the stride-4 skip at
//!   `canvas / 4`, so `canvas = 512` is the only canvas that satisfies it — the same conclusion
//!   `segment.rs` states in its module docs. Any other `--canvas` is rejected with that reason
//!   instead of being silently rescaled. **The corpus's authored canvas of 64 cannot carry masks
//!   at all**, only boxes.
//! * **The DETECTION canvas is free, and defaults to 64.** Nothing pins detection: the raw head is
//!   where its boxes are trustworthy; running it at 512 instead would be off-distribution and
//!   would confound box quality with mask decoding, which is the one thing this driver must keep
//!   apart. So detection runs at `--detect-canvas` (default 64) and the boxes are bridged to the
//!   mask canvas (§ below). `--detect-canvas 512` is supported and needed for one arm.
//! * **Masks are restored to image scale by nearest sampling, and that is exact here.** A composed
//!   mask lives on the 128-cell canvas grid, where cell `k` has coordinate `(k + 0.5) / 128`
//!   (`mask::grid_coordinate`). To write a mask at original resolution this driver maps each
//!   original pixel *centre* through the frame's forward map into a canvas fraction and takes that
//!   cell. The corpus's own manifest documents the same rule as exact replication at 64→128; the
//!   same argument makes 128→`W_o` a sampling of one continuous field rather than a second model.
//!
//! # Bridging the two canvases (a real trap)
//!
//! A detection is in **its** canvas's fractions; `mask::instance` wants the **mask** canvas's
//! fractions. Those are not the same number, because `preprocess::geometry` rounds each axis
//! independently with `python_round` at each canvas. For a 192x64 source:
//!
//! | canvas | extent | `s_x` | `s_y` | `y` fraction of a fixed image row |
//! |---|---|---|---|---|
//! | 64 | `[64, 21]` | `0.3333` | `0.328125` | `row * 0.328125 / 64` |
//! | 512 | `[512, 171]` | `2.6667` | `2.671875` | `row * 2.671875 / 512` |
//!
//! `0.328125/64 = 0.005127` against `2.671875/512 = 0.005218` — a **1.8% relative difference**, so
//! multiplying a canvas-64 fraction by a ratio would move every box by a visible amount on a short
//! axis. The correct bridge is the contract's, in both directions:
//!
//! ```text
//! detection fraction --Frame::restore_unclamped--> original pixels --Frame::forward--> mask fraction
//! ```
//!
//! with a `Frame` per canvas. Both maps are the library's ([`bridge`]); neither formula is typed in
//! this file. This is also the only place the driver uses the coordinate contract *forward*, not
//! just as a report-side inverse — so a wrong `scale` or a centred pad breaks the masks, not merely
//! the printed coordinates.
//!
//! The **cell** does not bridge. The decoder's `cell` is on `detect_canvas / 8` (8x8 at canvas 64)
//! and the coefficient grid is 64x64, so at the default the two are different grids and the
//! detector's cell cannot name a coefficient column. The `predicted_box_predicted_cell` arm is
//! therefore reported as `available: false` with that reason at canvas 64, and runs at
//! `--detect-canvas 512`, where the grids coincide. A silently absent arm would be worse than an
//! explained one.
//!
//! # The coordinate contract
//!
//! the coordinate contract is the authority and it is **not** the textbook
//! centred-pad single-ratio formula:
//!
//! * the pad is **top-left**, so `pad = [0,0]` and there is no centring offset;
//! * the scale is **per-axis**, `s_x = extent_w / W_o`, `s_y = extent_h / H_o`, because
//!   `preprocess::geometry` rounds each axis independently with `python_round` (half-to-even);
//! * therefore `x_o = x_canvas_px / s_x` and `y_o = y_canvas_px / s_y`, and the two are different
//!   numbers for any non-square source.
//!
//! This driver never re-derives that algebra. Restoration is `Frame::restore_unclamped` /
//! `Frame::restore`, and the forward direction is `Frame::forward`; `Frame` carries `extent`,
//! `ratio` and `pad` as values, and `pipeline.rs` proves `forward` against
//! `detection::BoxTarget::from_pixels` — a forward map it does not own. Re-typing the formula here
//! would be the one way to introduce the sub-pixel error the contract warns about, so the formula
//! is not typed here at all. [`grid_cell_to_fraction`] and [`pixel_centre_to_grid`] are the only
//! two places the 128-grid convention appears.
//!
//! # The arms
//!
//! | arm | box | stride-8 cell | what it measures |
//! |---|---|---|---|
//! | `predicted_box_predicted_cell` | detector | `Detection::cell` | **the deliverable**: end to end |
//! | `predicted_box_geometric_cell` | detector | `mask::centre_cell` | control: what the same box scores with the gold cell rule |
//!
//! The third arm exists because the cell and the box are two independent inputs. Without it, a
//! predicted-box regression could be blamed on localisation when it is a cell disagreement.
//!
//! # Measurement discipline
//!
//! A predicted-box mask scores lower than a gold-box mask for at least three reasons that must not
//! be pooled: the box is in the wrong place, the box is the wrong size, or the mask decode is
//! worse on that box. Two numbers keep them apart, per instance:
//!
//! * `box_iou` — predicted box against truth box, both in canvas fractions. IoU is invariant under
//!   a per-axis positive affine map, so this is the same number in original pixels and it is a
//!   pure localisation measure.
//! * `box_ceiling` — `|truth ∩ inside_box| / |truth|`: the **exactly attainable** maximum mask IoU
//!   at that box. `mask = sigmoid(logit) * inside_box`, so every prediction is a subset of the box,
//!   hence `|P ∩ truth| ≤ |box ∩ truth|` and `|P ∪ truth| ≥ |truth|`; predicting exactly
//!   `box ∩ truth` attains the bound, so it is tight and not merely an inequality. When
//!   `mask_iou ≈ box_ceiling` the whole shortfall is the box; when `mask_iou ≪ box_ceiling` the
//!   decode is losing too. The invariant `mask_iou <= box_ceiling` is asserted, not hoped for.
//! * `box_fill_iou` — `|truth ∩ inside_box| / |truth ∪ inside_box|`: what a mask that simply fills
//!   the box scores. A `mask_iou` below it means the decoder did worse than ignoring the head and
//!   painting the box, and that count is reported per arm.
//!
//! An earlier draft of this file used `|truth ∩ box| / |truth ∪ box|` as the ceiling. That is
//! wrong twice over: it is *below* the achievable IoU for a tightly-boxed object (a disc in its
//! bounding box caps at ~0.79 while a perfect mask scores 1.0), so the assertion would have fired
//! on correct output. The recall form above is the one that is both an upper bound and attained.
//!
//! IoU is reported per instance and as the union-weighted aggregate from
//! `segment::aggregate_iou` — union weighting so a one-pixel box cannot carry a full object's
//! weight. Both a plain instance mean and the union-weighted value are given, and the count of
//! instances each covers, because the gold arm's mean is over *all* instances while the predicted
//! arm's is only over *matched* ones. The gold arm is therefore also reported on the matched
//! subset, which is the only apples-to-apples comparison.
//!
//! # Saturation
//!
//! The prior segmentation evidence is 24 synthetic samples and **gold** boxes, IoU 0.966 → 0.994.
//! That is a ceiling on a saturated synthetic dataset, not practical instance segmentation, and
//! this driver's report says so next to every number. The gold arm here exists as a reference for
//! the predicted arm on the same images, not as a result.
//!
//! # Determinism
//!
//! `result_sha256` is a hash of a canonical subset: the checkpoint hashes, the settings, and per
//! image the file/decoded hashes, the frame, every detection, and — for every arm and instance —
//! the SHA-256 of the probability grid and of the written binary mask. Wall-clock time and memory
//! stay outside it, so two runs on one input must produce the same digest.
//!
//! # Empty predictions
//!
//! A detector that finds nothing yields zero masks and a clean exit: no arm entry is fabricated, no
//! sentinel instance appears, and the image's record says `empty_prediction: true`. The gold arm
//! still runs (truth is truth), which is exactly how a "detector missed everything" sample should
//! read: gold-arm IoU present, predicted-arm instance count zero.
//!
//! # What this driver does not do
//!
//! It does not train anything, does not choose the confidence threshold on the images it scores
//! (0.3 is `detection::DEFAULT_CONFIDENCE`, declared before measurement), does not resolve
//! occlusion between overlapping instances beyond `mask::inside_box`'s per-instance clip, and makes
//! no real-world claim: the fixture is synthetic.

// Licence notice: the canonical Huffman single-bit walk in this PNG/DEFLATE
// decoder follows zlib contrib/puff/puff.c version 2.3 (zlib 1.3.1;
// SHA-256 5b9d75aeb5baf3575415bc6ade3f2a02e50b6b971b3f8b4fda2b03543bc6e52f;
// Copyright (C) 2002-2013 Mark Adler). Zlib license; see LICENSES/Zlib.txt
// and THIRD_PARTY_NOTICES.md. Changes: rewritten in Rust with checked
// bounds and typed errors. Retained conservatively pending confirmation that
// the implementation is independent.
use anyhow::{Context, Result, ensure};
use burn::backend::NdArray;
use burn::tensor::{Tensor, TensorData, activation};
use paramend::encoder::Encoder;
use paramend::mask::{self, MASK_RESOLUTION, MaskParams};
use paramend::neck::{self, NeckParams};
use paramend::{Frame, InferConfig, PreprocessMode, letterbox_at};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = NdArray<f32>;

/// The only canvas the fixed mask grid admits: `D` is `canvas / 8`, and `mask::masks` requires 64.
const CANVAS: usize = 512;
/// The canvas the detector runs at by default.
///
/// instead would be off-distribution and would confound box quality with mask decoding, which is
/// the one thing this driver must keep apart. So the default is 64, and the boxes are bridged to
/// the mask canvas through original-image pixels.
const DEFAULT_DETECT_CANVAS: usize = 64;
/// Canvas fraction → mask-grid index scale, `MASK_RESOLUTION / 1.0` over the canvas.
const GRID: usize = MASK_RESOLUTION;
/// Declared confidence threshold. `detection::DEFAULT_CONFIDENCE`, chosen before any run.
const DEFAULT_CONFIDENCE: f32 = 0.3;
/// Declared NMS IoU. The library's own default operating point.
const DEFAULT_NMS_IOU: f32 = 0.5;
/// Declared mask probability threshold: `segment::REPORT_THRESHOLD`, so the numbers are comparable
const DEFAULT_MASK_THRESHOLD: f32 = 0.5;
/// Minimum box IoU for a detection to be assigned to a truth instance.
///
/// Declared before measurement. Below this a "match" would put an arbitrary box in the predicted
/// arm and the mask IoU would measure the wrong pair; the unmatched counts are reported, so
/// raising it cannot silently improve the score by dropping instances.
const MATCH_IOU: f32 = 0.3;

// =============================================================================================
// PNG decoding
//
// `crates/paramend` has no image dependency and this lane may not add one, so the decoder lives
// here: a direct implementation of RFC 2083 over the zlib stream a PNG carries. It supports bit
// depth 8 and colour types 0/2/4/6 (the modes `preprocess::Mode` defines), verifies every chunk
// CRC and the stream's Adler-32, and rejects 16-bit, palette and interlaced files with a typed
// error rather than a guess.
// =============================================================================================

/// A typed PNG failure naming the structure and the value that was wrong.
#[derive(Debug, thiserror::Error)]
enum PngError {
    #[error("not a PNG: signature {0:02x?}")]
    Signature([u8; 8]),
    #[error("truncated at offset {offset}: {needed} bytes needed, file holds {length}")]
    Truncated {
        offset: usize,
        needed: usize,
        length: usize,
    },
    #[error("chunk {kind}: {problem}")]
    Chunk { kind: String, problem: String },
    #[error("IHDR: {0}")]
    Header(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("zlib: {0}")]
    Zlib(String),
    #[error("deflate: {0}")]
    Deflate(String),
    #[error("adler32 mismatch: stream says {declared}, data is {computed}")]
    Adler { declared: u32, computed: u32 },
    #[error("crc32 mismatch on chunk {kind}: file says {declared:08x}, data is {computed:08x}")]
    Crc {
        kind: String,
        declared: u32,
        computed: u32,
    },
    #[error("scanline filter {filter} is not in 0..=4")]
    Filter { filter: u8 },
    #[error("image: {0}")]
    Image(String),
}

/// CRC32 (ISO-HDLC), bitwise so there is no table to get wrong.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Adler-32, the zlib stream checksum.
fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for byte in bytes {
        a = (a + u32::from(*byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

/// LSB-first bit reader, the order DEFLATE packs bits in.
struct Bits<'a> {
    data: &'a [u8],
    position: usize,
    buffer: u64,
    count: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            position: 0,
            buffer: 0,
            count: 0,
        }
    }

    /// The next `width` bits, least-significant first. `width <= 16`.
    fn take(&mut self, width: u32) -> Result<u32, PngError> {
        debug_assert!(width <= 16);
        while self.count < width {
            let byte = *self.data.get(self.position).ok_or_else(|| {
                PngError::Deflate(format!(
                    "ran out of input after {} bytes reading {width} bits",
                    self.position
                ))
            })?;
            self.position += 1;
            self.buffer |= u64::from(byte) << self.count;
            self.count += 8;
        }
        let value = (self.buffer & ((1u64 << width) - 1)) as u32;
        self.buffer >>= width;
        self.count -= width;
        Ok(value)
    }

    /// Drop the bits up to the next byte boundary, for a stored block's header.
    fn align(&mut self) {
        let drop = self.count % 8;
        self.buffer >>= drop;
        self.count -= drop;
    }
}

/// A canonical Huffman table, decoded with the single-bit walk from zlib's `puff.c`.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    /// Build from code lengths, rejecting over-subscribed codes and lengths above 15.
    fn new(lengths: &[u8]) -> Result<Self, PngError> {
        let mut counts = [0u16; 16];
        for length in lengths {
            if *length as usize >= 16 {
                return Err(PngError::Deflate(format!(
                    "code length {length} is beyond 15"
                )));
            }
            counts[*length as usize] += 1;
        }
        if counts[0] as usize == lengths.len() {
            // No codes at all: legal for a distance table in a block with no matches.
            return Ok(Self {
                counts,
                symbols: Vec::new(),
            });
        }
        // Kraft: sum(count[len] * 2^(15-len)) must not exceed 2^15.
        let mut left = 1i64;
        for count in counts.iter().skip(1) {
            left = (left << 1) - i64::from(*count);
            if left < 0 {
                return Err(PngError::Deflate("over-subscribed Huffman code".to_owned()));
            }
        }
        let mut offsets = [0u16; 16];
        for length in 1..15 {
            offsets[length + 1] = offsets[length] + counts[length];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (symbol, length) in lengths.iter().enumerate() {
            if *length != 0 {
                symbols[offsets[*length as usize] as usize] = u16::try_from(symbol)
                    .map_err(|_| PngError::Deflate("symbol index exceeds u16".to_owned()))?;
                offsets[*length as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    /// One symbol: accumulate bits until the prefix is a complete code.
    fn decode(&self, bits: &mut Bits<'_>) -> Result<u16, PngError> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for length in 1..16 {
            code |= bits.take(1)? as i32;
            let count = i32::from(self.counts[length]);
            if code - first < count {
                let slot = index + (code - first);
                return self
                    .symbols
                    .get(slot as usize)
                    .copied()
                    .ok_or_else(|| PngError::Deflate(format!("symbol slot {slot} is missing")));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(PngError::Deflate(
            "no Huffman code matched within 15 bits".to_owned(),
        ))
    }
}

/// DEFLATE length codes 257..=285: base length and extra bits.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// DEFLATE distance codes 0..=29.
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// The order the code-length alphabet is stored in.
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Inflate a raw DEFLATE stream (RFC 1951).
fn inflate(data: &[u8], expected: Option<usize>) -> Result<Vec<u8>, PngError> {
    let mut bits = Bits::new(data);
    let mut output: Vec<u8> = Vec::with_capacity(expected.unwrap_or(1 << 16));
    loop {
        let last = bits.take(1)?;
        let kind = bits.take(2)?;
        match kind {
            0 => {
                // Stored: byte-align, then LEN/NLEN and the bytes.
                bits.align();
                let len = bits.take(16)?;
                let nlen = bits.take(16)?;
                if len != !nlen & 0xffff {
                    return Err(PngError::Deflate(format!(
                        "stored block length {len} does not complement {nlen}"
                    )));
                }
                for _ in 0..len {
                    output.push(bits.take(8)? as u8);
                }
            }
            1 | 2 => {
                let (literals, distances) = if kind == 1 {
                    let mut lengths = [0u8; 288];
                    for (index, slot) in lengths.iter_mut().enumerate() {
                        *slot = match index {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    let mut distance_lengths = [0u8; 30];
                    distance_lengths.fill(5);
                    (Huffman::new(&lengths)?, Huffman::new(&distance_lengths)?)
                } else {
                    let literal_count = bits.take(5)? as usize + 257;
                    let distance_count = bits.take(5)? as usize + 1;
                    let code_length_count = bits.take(4)? as usize + 4;
                    if literal_count > 286 || distance_count > 30 {
                        return Err(PngError::Deflate(format!(
                            "dynamic block declares {literal_count} literal and \
                             {distance_count} distance codes, beyond 286/30"
                        )));
                    }
                    let mut code_lengths = [0u8; 19];
                    for slot in CODE_LENGTH_ORDER.iter().take(code_length_count) {
                        code_lengths[*slot] = bits.take(3)? as u8;
                    }
                    let alphabet = Huffman::new(&code_lengths)?;
                    let total = literal_count + distance_count;
                    let mut lengths = Vec::with_capacity(total);
                    while lengths.len() < total {
                        match alphabet.decode(&mut bits)? {
                            value @ 0..=15 => lengths.push(value as u8),
                            16 => {
                                let previous = *lengths.last().ok_or_else(|| {
                                    PngError::Deflate(
                                        "code-length repeat 16 with no previous length".to_owned(),
                                    )
                                })?;
                                let repeat = 3 + bits.take(2)? as usize;
                                lengths.extend(std::iter::repeat_n(previous, repeat));
                            }
                            17 => {
                                let repeat = 3 + bits.take(3)? as usize;
                                lengths.extend(std::iter::repeat_n(0u8, repeat));
                            }
                            other => {
                                let repeat = 11 + bits.take(7)? as usize;
                                if other != 18 || lengths.len() + repeat > total {
                                    return Err(PngError::Deflate(format!(
                                        "code-length symbol {other} with repeat {repeat}"
                                    )));
                                }
                                lengths.extend(std::iter::repeat_n(0u8, repeat));
                            }
                        }
                    }
                    if lengths.len() != total {
                        return Err(PngError::Deflate(format!(
                            "code-length run produced {} of {total}",
                            lengths.len()
                        )));
                    }
                    let (literal_lengths, distance_lengths) = lengths.split_at(literal_count);
                    if literal_lengths[256] == 0 {
                        return Err(PngError::Deflate(
                            "dynamic block has no end-of-block code".to_owned(),
                        ));
                    }
                    (
                        Huffman::new(literal_lengths)?,
                        Huffman::new(distance_lengths)?,
                    )
                };
                loop {
                    let symbol = literals.decode(&mut bits)?;
                    match symbol {
                        0..=255 => output.push(symbol as u8),
                        256 => break,
                        257..=285 => {
                            let slot = symbol as usize - 257;
                            let length = usize::from(LENGTH_BASE[slot])
                                + bits.take(u32::from(LENGTH_EXTRA[slot]))? as usize;
                            let distance_symbol = distances.decode(&mut bits)?;
                            if distance_symbol as usize >= 30 {
                                return Err(PngError::Deflate(format!(
                                    "distance symbol {distance_symbol} is reserved"
                                )));
                            }
                            let slot = distance_symbol as usize;
                            let distance = usize::from(DISTANCE_BASE[slot])
                                + bits.take(u32::from(DISTANCE_EXTRA[slot]))? as usize;
                            if distance > output.len() {
                                return Err(PngError::Deflate(format!(
                                    "back-reference {distance} reaches before the {}-byte output",
                                    output.len()
                                )));
                            }
                            let start = output.len() - distance;
                            for step in 0..length {
                                let byte = output[start + step];
                                output.push(byte);
                            }
                        }
                        other => {
                            return Err(PngError::Deflate(format!(
                                "literal symbol {other} is reserved"
                            )));
                        }
                    }
                }
            }
            other => return Err(PngError::Deflate(format!("block type {other} is reserved"))),
        }
        if last == 1 {
            break;
        }
    }
    Ok(output)
}

/// Inflate a zlib stream (RFC 1950): two header bytes, the DEFLATE payload, Adler-32.
fn inflate_zlib(data: &[u8], expected: Option<usize>) -> Result<Vec<u8>, PngError> {
    if data.len() < 6 {
        return Err(PngError::Zlib(format!(
            "stream is {} bytes, at least 6 are needed",
            data.len()
        )));
    }
    let (cmf, flg) = (data[0], data[1]);
    if cmf & 0x0f != 8 {
        return Err(PngError::Zlib(format!(
            "compression method {} is not deflate",
            cmf & 0x0f
        )));
    }
    if (u16::from(cmf) * 256 + u16::from(flg)) % 31 != 0 {
        return Err(PngError::Zlib(
            "header check bits do not make the pair a multiple of 31".to_owned(),
        ));
    }
    if flg & 0x20 != 0 {
        return Err(PngError::Zlib(
            "a preset dictionary is not used by PNG".to_owned(),
        ));
    }
    let body = &data[2..data.len() - 4];
    let declared = u32::from_be_bytes([
        data[data.len() - 4],
        data[data.len() - 3],
        data[data.len() - 2],
        data[data.len() - 1],
    ]);
    let output = inflate(body, expected)?;
    let computed = adler32(&output);
    if computed != declared {
        return Err(PngError::Adler { declared, computed });
    }
    Ok(output)
}

/// The IHDR fields this decoder reads.
struct PngHeader {
    width: usize,
    height: usize,
    bit_depth: u8,
    colour_type: u8,
    interlace: u8,
}

/// Walk the chunk list, verifying every CRC, and collect IHDR fields and the IDAT payload.
fn parse_chunks(file: &[u8]) -> Result<(PngHeader, Vec<u8>), PngError> {
    if file.len() < 8 || file[..8] != [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a] {
        let mut signature = [0u8; 8];
        signature.copy_from_slice(&file[..8.min(file.len())]);
        return Err(PngError::Signature(signature));
    }
    let mut offset = 8usize;
    let mut header: Option<PngHeader> = None;
    let mut compressed = Vec::new();
    let mut saw_end = false;
    while offset < file.len() {
        let length = u32::from_be_bytes(
            file.get(offset..offset + 4)
                .ok_or(PngError::Truncated {
                    offset,
                    needed: 4,
                    length: file.len(),
                })?
                .try_into()
                .map_err(|_| PngError::Chunk {
                    kind: "length".to_owned(),
                    problem: "not four bytes".to_owned(),
                })?,
        ) as usize;
        let kind_bytes = file
            .get(offset + 4..offset + 8)
            .ok_or(PngError::Truncated {
                offset,
                needed: 4,
                length: file.len(),
            })?;
        let kind = String::from_utf8_lossy(kind_bytes).into_owned();
        let body_start = offset + 8;
        let body_end = body_start
            .checked_add(length)
            .ok_or_else(|| PngError::Chunk {
                kind: kind.clone(),
                problem: format!("length {length} overflows"),
            })?;
        let body = file.get(body_start..body_end).ok_or(PngError::Truncated {
            offset: body_start,
            needed: length,
            length: file.len(),
        })?;
        let declared = u32::from_be_bytes(
            file.get(body_end..body_end + 4)
                .ok_or(PngError::Truncated {
                    offset: body_end,
                    needed: 4,
                    length: file.len(),
                })?
                .try_into()
                .map_err(|_| PngError::Chunk {
                    kind: kind.clone(),
                    problem: "crc is not four bytes".to_owned(),
                })?,
        );
        // The CRC covers the type and the body, not the length.
        let mut covered = Vec::with_capacity(4 + body.len());
        covered.extend_from_slice(kind_bytes);
        covered.extend_from_slice(body);
        let computed = crc32(&covered);
        if computed != declared {
            return Err(PngError::Crc {
                kind,
                declared,
                computed,
            });
        }
        match kind.as_str() {
            "IHDR" => {
                if body.len() != 13 {
                    return Err(PngError::Header(format!(
                        "IHDR is {} bytes, 13 expected",
                        body.len()
                    )));
                }
                let dimension = |slot: &[u8]| -> Result<usize, PngError> {
                    let value = u32::from_be_bytes(
                        slot.try_into()
                            .map_err(|_| PngError::Header("dimension".to_owned()))?,
                    ) as usize;
                    if value == 0 {
                        return Err(PngError::Header("a dimension is zero".to_owned()));
                    }
                    Ok(value)
                };
                let parsed = PngHeader {
                    width: dimension(&body[0..4])?,
                    height: dimension(&body[4..8])?,
                    bit_depth: body[8],
                    colour_type: body[9],
                    interlace: body[12],
                };
                if body[10] != 0 || body[11] != 0 {
                    return Err(PngError::Header(format!(
                        "compression {} / filter {} must both be 0",
                        body[10], body[11]
                    )));
                }
                header = Some(parsed);
            }
            "IDAT" => compressed.extend_from_slice(body),
            "IEND" => {
                saw_end = true;
                break;
            }
            _ => {}
        }
        offset = body_end + 4;
    }
    let header = header.ok_or_else(|| PngError::Header("no IHDR chunk".to_owned()))?;
    if !saw_end {
        return Err(PngError::Chunk {
            kind: "IEND".to_owned(),
            problem: "no IEND chunk: the file is truncated".to_owned(),
        });
    }
    if compressed.is_empty() {
        return Err(PngError::Chunk {
            kind: "IDAT".to_owned(),
            problem: "no image data".to_owned(),
        });
    }
    Ok((header, compressed))
}

/// Bytes per full PNG pixel, before any reduction to RGB.
fn png_bpp(colour_type: u8) -> Result<usize, PngError> {
    Ok(match colour_type {
        0 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        other => {
            return Err(PngError::Unsupported(format!(
                "colour type {other} (palette type 3 is not supported)"
            )));
        }
    })
}

/// Undo the per-scanline filter (PNG spec §9.2).
fn unfilter(raw: &[u8], height: usize, stride: usize, bpp: usize) -> Result<Vec<u8>, PngError> {
    let expected = height * (stride + 1);
    if raw.len() != expected {
        return Err(PngError::Image(format!(
            "{} bytes of scanlines, {expected} expected for {height} rows of {stride} bytes",
            raw.len()
        )));
    }
    let mut out = vec![0u8; height * stride];
    for y in 0..height {
        let filter = raw[y * (stride + 1)];
        let source = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let (before, after) = out.split_at_mut(y * stride);
        let row = &mut after[..stride];
        let previous: Option<&[u8]> = if y == 0 {
            None
        } else {
            Some(&before[(y - 1) * stride..])
        };
        for x in 0..stride {
            let a = if x >= bpp { i32::from(row[x - bpp]) } else { 0 };
            let b = previous.map_or(0, |line| i32::from(line[x]));
            let c = if x >= bpp {
                previous.map_or(0, |line| i32::from(line[x - bpp]))
            } else {
                0
            };
            let predictor = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => {
                    // Paeth: whichever of a, b, c is closest to a + b - c.
                    let p = a + b - c;
                    let pa = (p - a).abs();
                    let pb = (p - b).abs();
                    let pc = (p - c).abs();
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
                other => return Err(PngError::Filter { filter: other }),
            };
            row[x] = (i32::from(source[x]) + predictor).rem_euclid(256) as u8;
        }
    }
    Ok(out)
}

/// A decoded image: interleaved 8-bit RGB plus the extent.
struct Decoded {
    /// `width * height * 3` bytes, exactly what `preprocess::Mode`'s RGB conversion produces.
    rgb: Vec<u8>,
    width: usize,
    height: usize,
    mode: PreprocessMode,
}

/// Decode a PNG file to interleaved 8-bit RGB.
fn decode_png(bytes: &[u8]) -> Result<Decoded, PngError> {
    let (header, compressed) = parse_chunks(bytes)?;
    if header.bit_depth != 8 {
        return Err(PngError::Unsupported(format!(
            "bit depth {} (only 8 is supported)",
            header.bit_depth
        )));
    }
    if header.interlace != 0 {
        return Err(PngError::Unsupported(format!(
            "interlace method {} (only 0, none, is supported)",
            header.interlace
        )));
    }
    let bpp = png_bpp(header.colour_type)?;
    let stride = header
        .width
        .checked_mul(bpp)
        .ok_or_else(|| PngError::Image("row stride overflows".to_owned()))?;
    let raw = inflate_zlib(&compressed, Some(header.height * (stride + 1)))?;
    let scanlines = unfilter(&raw, header.height, stride, bpp)?;
    // `Image.convert("RGB")` for the supported modes, as `preprocess::Mode` defines it: RGB
    // unchanged, RGBA and LA drop alpha, L and LA replicate grey.
    let pixel_count = header.width * header.height;
    let mut rgb = Vec::with_capacity(pixel_count * 3);
    for pixel in scanlines.chunks_exact(bpp) {
        match header.colour_type {
            0 | 4 => rgb.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]),
            2 | 6 => rgb.extend_from_slice(&pixel[..3]),
            other => return Err(PngError::Unsupported(format!("colour type {other}"))),
        }
    }
    if rgb.len() != pixel_count * 3 {
        return Err(PngError::Image(format!(
            "produced {} RGB bytes, {} expected",
            rgb.len(),
            pixel_count * 3
        )));
    }
    let mode = match header.colour_type {
        0 => PreprocessMode::L,
        2 => PreprocessMode::Rgb,
        4 => PreprocessMode::La,
        _ => PreprocessMode::Rgba,
    };
    Ok(Decoded {
        rgb,
        width: header.width,
        height: header.height,
        mode,
    })
}

// =============================================================================================
// PGM writing
// =============================================================================================

/// Write an 8-bit binary mask as a PGM (`P5`), atomically.
///
/// A mask at original resolution is `width * height` bytes of `0`/`255`. PGM is used because it is
/// a two-line header plus the raw bytes: a reader can check the payload against the digest in the
/// JSON without a codec, which is what makes the determinism claim auditable.
fn write_pgm(path: &Path, width: usize, height: usize, mask: &[u8]) -> Result<()> {
    ensure!(
        mask.len() == width * height,
        "mask {} holds {} bytes, {width}x{height} needs {}",
        path.display(),
        mask.len(),
        width * height
    );
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut bytes = Vec::with_capacity(mask.len() + 32);
    bytes.extend_from_slice(format!("P5\n{width} {height}\n255\n").as_bytes());
    bytes.extend_from_slice(mask);
    let pending = path.with_extension("pgm.pending");
    fs::write(&pending, &bytes)?;
    fs::rename(&pending, path)?;
    Ok(())
}

// =============================================================================================
// truth manifest
// =============================================================================================

/// One annotated instance from the fixture's manifest.
#[derive(Debug, Deserialize)]
struct TruthInstance {
    /// Corpus class name, carried for the report only.
    #[serde(default)]
    class_name: String,
    /// `[x0, y0, x1, y1]` in original image pixels, `x1`/`y1` exclusive.
    box_xyxy_pixels: [f64; 4],
    /// Packed mask, row-major, MSB first, hex.
    mask_hex: String,
    /// SHA-256 of the **unpacked** grid, so a decoding mistake is caught here.
    mask_sha256: String,
}

/// One annotated image from the fixture's manifest.
#[derive(Debug, Deserialize)]
struct TruthSample {
    id: String,
    png: String,
    #[serde(default)]
    png_sha256: String,
    /// SHA-256 of Pillow's `convert("RGB")` bytes: the oracle for this driver's PNG decoder.
    #[serde(default)]
    pillow_rgb_sha256: String,
    width: usize,
    height: usize,
    instances: Vec<TruthInstance>,
}

/// The fixture manifest.
#[derive(Debug, Deserialize)]
struct TruthManifest {
    #[serde(default)]
    schema_version: u32,
    #[serde(default)]
    mask_grid: usize,
    samples: Vec<TruthSample>,
}

// =============================================================================================
// coordinate restoration
// =============================================================================================

/// The canvas-fraction coordinate of mask-grid cell `index` on an axis of `GRID` cells.
///
/// This is `mask::grid_coordinate` restated for an arbitrary axis index; it is the *canvas* cell
/// centre, `(k + 0.5) / 128`. It is the only place this file types the mask grid convention, and
/// it is checked against `mask::grid_coordinate` in the tests.
fn grid_cell_to_fraction(index: usize) -> f32 {
    (index as f32 + 0.5) / GRID as f32
}

/// The mask-grid index a canvas fraction falls in: `floor(fraction * 128)`, clamped.
///
/// The inverse of [`grid_cell_to_fraction`] on cell interiors, which is what nearest sampling
/// needs: cell `k` covers `[k/128, (k+1)/128)`.
fn fraction_to_grid_cell(fraction: f32) -> usize {
    let scaled = (fraction * GRID as f32).floor();
    if !scaled.is_finite() {
        return 0;
    }
    scaled.clamp(0.0, (GRID - 1) as f32) as usize
}

/// A frame plus the source extent: every conversion this driver needs, in one place.
///
/// Nothing here re-derives the coordinate contract. Both directions are `Frame`'s:
/// [`Frame::forward`] and [`Frame::restore_unclamped`]. The sub-pixel trap
/// (the coordinate contract §3.1) is a *re-derivation* bug — a centred pad or a
/// single `ratio` — and the way to not have it is to not write the formula.
struct Restorer {
    frame: Frame,
    width: usize,
    height: usize,
}

impl Restorer {
    fn new(frame: Frame) -> Self {
        Self {
            frame,
            width: frame.source[0],
            height: frame.source[1],
        }
    }

    /// Original-image pixels → canvas fractions, for building a gold box.
    fn pixels_to_fraction(&self, pixels: [f32; 4]) -> [f32; 4] {
        self.frame.forward(pixels)
    }

    /// Canvas fractions → original-image pixels, unclamped.
    fn fraction_to_pixels(&self, fraction: [f32; 4]) -> [f32; 4] {
        self.frame.restore_unclamped(fraction)
    }

    /// The truth mask at original resolution, resampled onto the 128-cell canvas grid.
    ///
    /// Cell `(row, column)` is mapped through the inverse of the letterbox to a *fractional*
    /// original-image coordinate and sampled at the pixel that contains it. A cell that lands
    /// outside the image — the padding band of a non-square source — is background, which is
    /// correct: the model was masked to the image extent there and `inside_box` would clip it
    /// anyway.
    fn pixels_to_grid(&self, mask: &[u8]) -> Vec<f32> {
        let mut grid = vec![0.0f32; GRID * GRID];
        for row in 0..GRID {
            let fraction_y = grid_cell_to_fraction(row);
            for column in 0..GRID {
                let fraction_x = grid_cell_to_fraction(column);
                let point =
                    self.fraction_to_pixels([fraction_x, fraction_y, fraction_x, fraction_y]);
                let x = point[0].floor();
                let y = point[1].floor();
                if !(x >= 0.0 && y >= 0.0) {
                    continue;
                }
                let (x, y) = (x as usize, y as usize);
                if x >= self.width || y >= self.height {
                    continue;
                }
                if mask[y * self.width + x] > 0 {
                    grid[row * GRID + column] = 1.0;
                }
            }
        }
        grid
    }

    /// A 128-cell probability grid, restored to original image resolution.
    ///
    /// Each original pixel's **centre** is pushed forward through the letterbox to a canvas
    /// fraction and looked up in the grid. This is nearest sampling of one continuous field; the
    /// corpus's own manifest documents the same rule as exact at its 64→128 ratio, and the same
    /// argument applies to any ratio because a grid cell and an image pixel both describe an area
    /// whose representative point is its centre.
    fn grid_to_pixels(&self, grid: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.width * self.height];
        for (row_index, row) in out.chunks_mut(self.width).enumerate() {
            // The pixel's *centre*, which is the representative point of its area — the same
            // convention the mask grid uses for its cells.
            let pixel_y = row_index as f32 + 0.5;
            for (column_index, pixel) in row.iter_mut().enumerate() {
                let pixel_x = column_index as f32 + 0.5;
                let fraction = self.pixels_to_fraction([pixel_x, pixel_y, pixel_x, pixel_y]);
                let column = fraction_to_grid_cell(fraction[0]);
                let row_cell = fraction_to_grid_cell(fraction[1]);
                *pixel = grid[row_cell * GRID + column];
            }
        }
        out
    }
}

// =============================================================================================
// the model
// =============================================================================================

/// Everything loaded once: the encoder, one neck per detector arm, and the mask head.
struct Model {
    encoder: Encoder<B>,
    detector: Vec<DetectorArm>,
    mask_params: MaskParams<B>,
    /// The neck the mask head consumes `D` from.
    ///
    /// This is **not** necessarily the detection neck, and keeping them apart is a real finding.
    /// **fine-tuned** neck. Feeding the mask head the fine-tuned neck's `D` asks it to decode a
    /// feature distribution it never saw. `--mask-neck-checkpoint` exists so the two can be
    /// paired honestly instead of silently crossed; it defaults to the detector checkpoint, which
    /// is the right default when one checkpoint carries both.
    mask_neck: NeckParams<B>,
    mask_neck_checkpoint_sha256: String,
    mask_checkpoint_sha256: String,
}

/// One detector arm: a neck (and its raw head), the canvas it runs at, and provenance.
struct DetectorArm {
    label: String,
    neck: NeckParams<B>,
    /// The canvas this arm detects at. Free, because detection is not resolution-fixed.
    canvas: usize,
    checkpoint_sha256: String,
}

/// One detection, bridged into the mask canvas.
struct Bridged {
    /// The raw decoder output, in the **detection** canvas's fractions.
    raw: paramend::DetectedBox,
    /// The same box restored to original-image pixels and re-expressed in the **mask** canvas's
    /// fractions. This is the box the mask is composed at.
    canvas_box: [f32; 4],
    /// The detection's own stride-8 cell, only when the detection canvas *is* the mask canvas:
    /// otherwise its grid is coarser than the 64x64 coefficient grid and the cell does not name a
    /// coefficient column at all.
    cell: Option<[usize; 2]>,
}

/// The tensors the mask pathway needs from one image, plus the bridged detections.
struct Features {
    /// `P [1,32,128,128]`.
    prototypes: Tensor<B, 4>,
    /// `C [1,32,64,64]`.
    coefficients: Tensor<B, 4>,
    detections: Vec<Bridged>,
}

/// The encoder's output for one image: everything the detector and mask arms both consume.
///
/// Computed **once per image**, not once per arm. The encoder is the expensive part at canvas 512;
/// each detector arm only re-runs the neck and head, and each mask arm only re-runs the mask head.
/// The tensors are clones of one graph output, so this is a shallow copy, not a second forward.
struct EncoderPass {
    /// `E [1,n32,512]`.
    dense_features: Tensor<B, 3>,
    /// `S16 [1,256,n16,n16]`.
    skip16: Tensor<B, 4>,
    /// `S8 [1,128,n8,n8]`.
    skip8: Tensor<B, 4>,
    /// `S4 = silu(stages[1])`, `[1,64,128,128]` at canvas 512.
    skip4: Tensor<B, 4>,
    /// The five valid-extent masks `[stride 2, 4, 8, 16, 32]`, from the same encoder call.
    masks: [Tensor<B, 4>; 5],
}

/// Run the frozen encoder once for one image.
///
/// # Why the stem is executed twice
///
/// `Encoder::forward_dense` returns `(E, S16, S8)` and `Encoder::stem_stages_from` returns the five
/// PRE-silu stage outputs — but there is no public entry point that returns both, so reaching the
/// stride-4 skip costs a second stem execution. The stem is a small fraction of a canvas-512
/// forward (the 16 body blocks and 12 top blocks dominate), so this is a cost, not a bug; a public
/// `forward_dense_with_stages` would remove it. Reported as a library gap rather than worked
/// around, because the alternative is re-implementing the encoder here.
fn encoder_pass(encoder: &Encoder<B>, tensor: &Tensor<B, 4>, frame: Frame) -> Result<EncoderPass> {
    let [extent_height, extent_width] = [frame.extent[1], frame.extent[0]];
    let (dense_features, skip16, skip8) = encoder
        .forward_dense(tensor.clone(), extent_height, extent_width)
        .context("encoder forward_dense")?;
    // `S4` is the stride-4 stem stage, POST-silu: `stem_stages` returns the PRE-silu stage and the
    // encoder applies `silu` where the reference does. `stages[1]` is stride 4
    // (`[stride2, stride4, stride8, stride16, stride32]`).
    let (stages, masks) = encoder
        .stem_stages_from(tensor.clone(), extent_height, extent_width)
        .context("encoder stem_stages_from")?;
    Ok(EncoderPass {
        dense_features,
        skip16,
        skip8,
        skip4: activation::silu(stages[1].clone()),
        masks,
    })
}

/// Bridge a detection from its own canvas into the mask canvas, through original-image pixels.
///
/// # Why this is not a unit conversion
///
/// The two canvases generally have **different letterbox extents**, because
/// `preprocess::geometry` rounds each axis independently with `python_round` at each canvas. For a
/// 192x64 source the canvas-64 extent is `[64, 21]` and the canvas-512 extent is `[512, 171]`, so
/// the effective `y` scale is `21/64 = 0.328125` against `171/64 = 2.671875` — the same box has
/// *different canvas fractions* on the two canvases. Scaling a fraction by a ratio would therefore
/// be wrong, and the error is exactly the sub-pixel kind `COORDINATE_CONTRACT.md` §3.1 warns about.
///
/// The correct bridge is the one the contract defines, in both directions:
/// `fraction → Frame::restore_unclamped → original pixels → Frame::forward → mask-canvas fraction`,
/// with a frame per canvas. Both maps are the library's; neither formula is typed here.
fn bridge(detection: paramend::DetectedBox, detect: &Frame, mask: &Frame) -> Bridged {
    let pixels = detect.restore_unclamped(detection.canvas_box);
    let canvas_box = mask.forward(pixels);
    Bridged {
        // The decoder's own cell is on `detect_canvas / 8`; the coefficient grid is 64x64. Those
        // are the same grid only when the detection canvas is the mask canvas.
        cell: if detect.canvas == mask.canvas {
            Some(detection.cell)
        } else {
            None
        },
        raw: detection,
        canvas_box,
    }
}

/// One detector arm's forward: neck, raw head, decode — and, when this arm is on the mask canvas,
/// the mask-head projection as well.
///
/// Every operator is the library's. The two masks the mask head needs are the encoder's own
/// valid-extent masks at strides 4 and 8 — **not** all-ones, which is what
/// `segment::prototypes_and_coefficients` uses for full-canvas training data. With a letterbox,
/// all-ones would let the mask head see the padding band and a mask could extend past the image.
fn detect(
    pass: &EncoderPass,
    arm: &DetectorArm,
    settings: &Settings,
    detect_frame: &Frame,
    mask_frame: &Frame,
) -> Result<Vec<Bridged>> {
    let dense = neck::neck(
        pass.dense_features.clone(),
        pass.skip16.clone(),
        pass.skip8.clone(),
        pass.masks[3].clone(),
        pass.masks[2].clone(),
        &arm.neck,
    )
    .map_err(|error| anyhow::anyhow!("neck: {error}"))?;
    let raw = neck::head(dense, &arm.neck).map_err(|error| anyhow::anyhow!("raw head: {error}"))?;
    let config = settings.detect_config();
    let detections = paramend::decode_with_confidence(raw, config.confidence, config.nms_iou)
        .map_err(|error| anyhow::anyhow!("decode: {error}"))?;
    Ok(detections
        .into_iter()
        .map(|detection| bridge(detection, detect_frame, mask_frame))
        .collect())
}

/// The mask-head projection: `D` and `S4` at the mask canvas, from the encoder pass at that canvas.
fn mask_features(
    pass: &EncoderPass,
    mask_neck: &NeckParams<B>,
    mask_params: &MaskParams<B>,
) -> Result<(Tensor<B, 4>, Tensor<B, 4>)> {
    let dense = neck::neck(
        pass.dense_features.clone(),
        pass.skip16.clone(),
        pass.skip8.clone(),
        pass.masks[3].clone(),
        pass.masks[2].clone(),
        mask_neck,
    )
    .map_err(|error| anyhow::anyhow!("mask neck: {error}"))?;
    let masks = mask::masks(
        dense,
        pass.skip4.clone(),
        pass.masks[1].clone(),
        pass.masks[2].clone(),
        mask_params,
    )
    .map_err(|error| anyhow::anyhow!("mask::masks: {error}"))?;
    Ok((masks.proto, masks.coef))
}

/// Run one detector arm's mask arms and produce its record for the output.
#[allow(clippy::too_many_arguments)]
fn run_arm(
    settings: &Settings,
    restorer: &Restorer,
    truth: Option<&TruthSample>,
    truth_boxes: &[[f32; 4]],
    truth_masks: &[Vec<u8>],
    features: &Features,
    masks_dir: &Path,
    arm: &DetectorArm,
) -> Result<Value> {
    let pairs = assign(&features.detections, truth_boxes);
    let run = run_arms(
        features,
        &ArmContext {
            settings,
            restorer,
            truth,
            truth_boxes,
            truth_masks,
            pairs: &pairs,
            masks_dir: Some(masks_dir),
            label: &arm.label,
        },
    )?;
    Ok(json!({
        "detector": arm.label,
        "detector_checkpoint_sha256": arm.checkpoint_sha256,
        "detection_canvas": arm.canvas,
        "mask_canvas": CANVAS,
        "detection_count": features.detections.len(),
        "empty_prediction": features.detections.is_empty(),
        "detections": run.detections_json,
        "assignment": run.assignment_json,
        "arms": run.arms,
        "digest": run.digest,
    }))
}

// =============================================================================================
// arms
// =============================================================================================

/// Which box and which stride-8 cell an arm composes at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    GoldBoxGeometric,
    /// Detector box, the detector's own peak cell: the deliverable.
    PredictedBoxDetector,
    /// Detector box, `mask::centre_cell`: isolates the cell choice from the box.
    PredictedBoxGeometric,
}

impl Arm {
    /// Every arm. The detector-cell arm is listed here and skipped at run time when the detection
    /// canvas is not the mask canvas, with the reason recorded in the output — a silently missing
    /// arm would be worse than an explained one.
    const ALL: [Arm; 3] = [
        Arm::GoldBoxGeometric,
        Arm::PredictedBoxDetector,
        Arm::PredictedBoxGeometric,
    ];

    fn available(self, detect_canvas: usize) -> bool {
        !matches!(self, Self::PredictedBoxDetector) || detect_canvas == CANVAS
    }

    fn name(self) -> &'static str {
        match self {
            Self::GoldBoxGeometric => "gold_box_gold_cell",
            Self::PredictedBoxDetector => "predicted_box_predicted_cell",
            Self::PredictedBoxGeometric => "predicted_box_geometric_cell",
        }
    }
}

/// What one composed mask is scored against, when truth exists for it.
struct Score {
    /// IoU of this arm's box against the truth box, canvas fractions.
    box_iou: f32,
    /// `|truth ∩ inside_box| / |truth|`: the **exactly attainable** maximum mask IoU at this box.
    ///
    /// A mask is `sigmoid(logit) * inside_box`, so any prediction `P` satisfies `P ⊆ box`; hence
    /// `|P ∩ truth| <= |box ∩ truth|` and `|P ∪ truth| >= |truth|`, and the ratio is bounded by
    /// this number. It is attainable: predicting exactly `box ∩ truth` scores it. So this is the
    /// whole box-localisation loss, measured with no decoder in the way.
    box_ceiling: f64,
    /// `|truth ∩ inside_box| / |truth ∪ inside_box|`: what a mask that simply fills the box scores.
    ///
    /// The reference point for "did the decoder add anything": a `mask_iou` below this is worse
    /// than ignoring the mask head and painting the box.
    box_fill_iou: f64,
    /// `mask::mask_metrics` on the 128 canvas grid.
    grid: mask::MaskMetrics,
    /// Binary mask IoU at original image resolution, after restoration.
    pixel_iou: f64,
}

/// One composed instance: a box, a stride-8 cell, the mask they produced, and its score.
///
/// A composition exists even when there is no truth for it — that is the false positive case, and
/// it must still be reported (with `score: None`) rather than dropped, or a detector that fires on
/// nothing would look better than it is.
struct Composition {
    /// Truth instance this composition is scored against, if any.
    truth: Option<usize>,
    /// Detection it came from; `None` for the gold-box arm.
    detection: Option<usize>,
    class_name: String,
    canvas_box: [f32; 4],
    cell: [usize; 2],
    /// `None` when no truth was available or this detection matched no truth instance.
    score: Option<Score>,
    probability_sha256: String,
    mask_sha256: String,
}

fn tensor_values<const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|error| anyhow::anyhow!("tensor data: {error:?}"))
}

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Unpack a `packbits` mask row (MSB first) at an explicit `width x height` extent.
///
/// The extent is the **image's**, not the manifest's `mask_grid`: a truth mask is at original
/// image resolution, which is 64x64 for the corpus samples and 192x64 / 320x40 / ... for the
/// constructed ones. A single global grid silently truncates the wide images, which is exactly the
/// failure the recorded `mask_sha256` catches.
fn unpack_mask(hex: &str, width: usize, height: usize) -> Result<Vec<u8>> {
    let bytes = hex::decode(hex).context("mask hex")?;
    let expect = width * height;
    ensure!(
        bytes.len() * 8 >= expect,
        "packed mask holds {} bits, {expect} expected for {width}x{height}",
        bytes.len() * 8
    );
    let mut out = Vec::with_capacity(expect);
    for index in 0..expect {
        let byte = bytes[index / 8];
        out.push((byte >> (7 - (index % 8))) & 1);
    }
    Ok(out)
}

/// `intersection / union` of a probability grid against a binary mask at original resolution.
fn mask_iou_at(prediction: &[f32], truth: &[u8], threshold: f32) -> Result<(usize, usize, f64)> {
    ensure!(
        prediction.len() == truth.len() && !prediction.is_empty(),
        "mask IoU operands differ: {} vs {}",
        prediction.len(),
        truth.len()
    );
    let (mut intersection, mut union) = (0usize, 0usize);
    for (p, g) in prediction.iter().zip(truth) {
        let p = *p >= threshold;
        let g = *g > 0;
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

/// Greedy one-to-one assignment of detections to truth instances by box IoU.
///
/// Deterministic: candidates are sorted by `(iou descending, truth index ascending, detection index
/// ascending)`, so equal IoUs cannot reorder between runs. `MATCH_IOU` is the declared floor, and
/// the unmatched indexes are reported, so a higher floor cannot silently improve a mean by dropping
/// instances.
fn assign(detections: &[Bridged], truth: &[[f32; 4]]) -> Vec<(usize, usize)> {
    let mut candidates: Vec<(usize, usize, f32)> = Vec::new();
    for (truth_index, truth_box) in truth.iter().enumerate() {
        for (detection_index, detection) in detections.iter().enumerate() {
            let iou =
                paramend::detection::intersection_over_union(detection.canvas_box, *truth_box);
            if iou >= MATCH_IOU {
                candidates.push((truth_index, detection_index, iou));
            }
        }
    }
    candidates.sort_by(|left, right| {
        right
            .2
            .total_cmp(&left.2)
            .then_with(|| left.0.cmp(&right.0))
            .then_with(|| left.1.cmp(&right.1))
    });
    let mut used_truth = vec![false; truth.len()];
    let mut used_detection = vec![false; detections.len()];
    let mut pairs = Vec::new();
    for (truth_index, detection_index, _) in candidates {
        if used_truth[truth_index] || used_detection[detection_index] {
            continue;
        }
        used_truth[truth_index] = true;
        used_detection[detection_index] = true;
        pairs.push((truth_index, detection_index));
    }
    pairs
}

/// Settings as they appear in the output and inside the determinism digest.
struct Settings {
    /// The canvas the **mask** pathway runs at. Only [`CANVAS`] works.
    canvas: usize,
    /// The canvas the **detector** runs at. Free, because detection is not resolution-fixed.
    ///
    /// validated at (96% of whose boxes are at most 8 px from truth, per
    /// bridged to [`CANVAS`] through original-image pixels.
    detect_canvas: usize,
    confidence: f32,
    nms_iou: f32,
    mask_threshold: f32,
}

impl Settings {
    /// The detection config, at the **detection** canvas.
    fn detect_config(&self) -> InferConfig {
        InferConfig {
            confidence: self.confidence,
            nms_iou: self.nms_iou,
            canvas: self.detect_canvas,
        }
    }

    fn json(&self) -> Value {
        json!({
            "mask_canvas": self.canvas,
            "detect_canvas": self.detect_canvas,
            "confidence": self.confidence,
            "nms_iou": self.nms_iou,
            "mask_threshold": self.mask_threshold,
            "match_iou": MATCH_IOU,
            "mask_resolution": GRID,
            "coefficient_resolution": mask::COEFFICIENT_RESOLUTION,
            "prototypes": mask::PROTOTYPES,
        })
    }
}

/// Compose and score one box in one arm.
#[allow(clippy::too_many_arguments)]
fn compose(
    features: &Features,
    restorer: &Restorer,
    settings: &Settings,
    canvas_box: [f32; 4],
    cell: [usize; 2],
    truth: Option<(&[u8], [f32; 4])>,
    arm: Arm,
    label: &str,
) -> Result<(Composition, Vec<u8>)> {
    let composed = mask::instance(
        features.prototypes.clone(),
        features.coefficients.clone(),
        canvas_box,
        cell,
    )
    .map_err(|error| anyhow::anyhow!("mask::instance: {error}"))?;
    let probability = tensor_values(composed.probability)?;
    let restored = restorer.grid_to_pixels(&probability);
    let binary: Vec<u8> = restored
        .iter()
        .map(|value| {
            if *value >= settings.mask_threshold {
                255
            } else {
                0
            }
        })
        .collect();
    let score = match truth {
        None => None,
        Some((truth_pixels, truth_box)) => {
            let grid_truth = restorer.pixels_to_grid(truth_pixels);
            let grid = mask::mask_metrics(&probability, &grid_truth, settings.mask_threshold)
                .map_err(|error| anyhow::anyhow!("mask_metrics: {error}"))?;
            // `sigmoid(logit) * inside_box` is identically zero outside the box, so no mask can
            // beat the box. Check it rather than describe it: it is the claim that separates
            // localisation loss from decode loss.
            let region = mask::inside_box(canvas_box)
                .map_err(|error| anyhow::anyhow!("inside_box: {error}"))?;
            let (mut box_and_truth, mut box_or_truth, mut truth_cells) = (0usize, 0usize, 0usize);
            for (inside, gold) in region.inside().iter().zip(&grid_truth) {
                let inside = *inside > 0.5;
                let gold = *gold > 0.5;
                box_and_truth += usize::from(inside && gold);
                box_or_truth += usize::from(inside || gold);
                truth_cells += usize::from(gold);
            }
            // `P ⊆ box`, so `IoU(P, truth) <= |box ∩ truth| / |truth|`, and the bound is attained by
            // predicting exactly `box ∩ truth`. That is the box's whole share of the loss.
            let box_ceiling = if truth_cells == 0 {
                1.0
            } else {
                box_and_truth as f64 / truth_cells as f64
            };
            let box_fill_iou = if box_or_truth == 0 {
                1.0
            } else {
                box_and_truth as f64 / box_or_truth as f64
            };
            ensure!(
                grid.iou <= box_ceiling + 1e-9,
                "{label} arm {}: mask IoU {} exceeds the attainable ceiling {} for its box; a mask \
                 left its own box or the ceiling is wrong",
                arm.name(),
                grid.iou,
                box_ceiling
            );
            let (_, _, pixel_iou) = mask_iou_at(&restored, truth_pixels, settings.mask_threshold)?;
            Some(Score {
                box_iou: paramend::detection::intersection_over_union(canvas_box, truth_box),
                box_ceiling,
                box_fill_iou,
                grid,
                pixel_iou,
            })
        }
    };
    Ok((
        Composition {
            truth: None,
            detection: None,
            class_name: String::new(),
            canvas_box,
            cell,
            score,
            probability_sha256: hash(&f32_bytes(&probability)),
            mask_sha256: hash(&binary),
        },
        binary,
    ))
}

/// Everything one detector arm produced on one image.
struct ArmRun {
    detections_json: Value,
    assignment_json: Value,
    arms: serde_json::Map<String, Value>,
    digest: Value,
}

/// Everything one detector arm's mask run needs beyond [`Features`].
struct ArmContext<'a> {
    settings: &'a Settings,
    restorer: &'a Restorer,
    truth: Option<&'a TruthSample>,
    /// Truth boxes in canvas fractions, from `Frame::forward`.
    truth_boxes: &'a [[f32; 4]],
    /// Truth masks at the fixture grid, unpacked and hash-checked.
    truth_masks: &'a [Vec<u8>],
    /// One-to-one (truth, detection) assignment.
    pairs: &'a [(usize, usize)],
    masks_dir: Option<&'a Path>,
    label: &'a str,
}

/// Run every mask arm for one detector arm.
fn run_arms(features: &Features, context: &ArmContext<'_>) -> Result<ArmRun> {
    let ArmContext {
        settings,
        restorer,
        truth,
        truth_boxes,
        truth_masks,
        pairs,
        masks_dir,
        label,
    } = *context;
    let mut arms = serde_json::Map::new();
    let mut digests = serde_json::Map::new();
    for arm in Arm::ALL {
        // The plan is (truth index, detection index). The gold arm composes at every truth box;
        // the predicted arms compose at **every detection**, matched or not, because an unmatched
        // detection is a real mask the pipeline produced and dropping it would hide a false
        // positive.
        if !arm.available(settings.detect_canvas) {
            arms.insert(
                arm.name().to_owned(),
                json!({
                    "arm": arm.name(),
                    "available": false,
                    "reason": format!(
                        "the detector runs at canvas {}, so its stride-8 cell is on a {}x{} grid, \
                         not the mask pathway's 64x64 coefficient grid. This arm needs the \
                         detection canvas to be 512.",
                        settings.detect_canvas,
                        settings.detect_canvas / 8,
                        settings.detect_canvas / 8
                    ),
                }),
            );
            continue;
        }
        let plans: Vec<(Option<usize>, Option<usize>)> = match arm {
            Arm::GoldBoxGeometric => (0..truth_boxes.len())
                .map(|index| (Some(index), None))
                .collect(),
            _ => (0..features.detections.len())
                .map(|detection| {
                    let matched = pairs.iter().find(|(_, d)| *d == detection).map(|(t, _)| *t);
                    (matched, Some(detection))
                })
                .collect(),
        };
        let mut composed: Vec<Composition> = Vec::new();
        for (truth_index, detection_index) in plans {
            let canvas_box = match detection_index {
                None => truth_boxes[truth_index.context("gold arm needs a truth box")?],
                Some(index) => features.detections[index].canvas_box,
            };
            // The cell rule is the arm's definition. The predicted cells come from the detector's
            // own peak; the geometric rule is `mask::centre_cell`, the frozen target-assignment
            // rule the gold arm uses.
            let cell = match (arm, detection_index) {
                (Arm::PredictedBoxDetector, Some(index)) => features.detections[index]
                    .cell
                    .context("the detector-cell arm ran from a canvas with no coefficient cell")?,
                _ => mask::centre_cell(canvas_box),
            };
            let truth_pair =
                truth_index.map(|index| (truth_masks[index].as_slice(), truth_boxes[index]));
            let (mut composition, binary) = compose(
                features, restorer, settings, canvas_box, cell, truth_pair, arm, label,
            )?;
            composition.truth = truth_index;
            composition.detection = detection_index;
            composition.class_name = truth_index
                .and_then(|index| truth.map(|sample| sample.instances[index].class_name.clone()))
                .unwrap_or_else(|| {
                    detection_index.map_or_else(String::new, |index| format!("detection-{index}"))
                });
            if let Some(directory) = masks_dir {
                let stem = composition.truth.map_or_else(
                    || format!("unmatched-{}", composition.detection.unwrap_or_default()),
                    |index| format!("{index:02}_{}", sanitise(&composition.class_name)),
                );
                write_pgm(
                    &directory
                        .join(label)
                        .join(arm.name())
                        .join(format!("{stem}.pgm")),
                    restorer.width,
                    restorer.height,
                    &binary,
                )?;
            }
            composed.push(composition);
        }
        arms.insert(
            arm.name().to_owned(),
            summarise(&composed, arm, settings, pairs.len()),
        );
        digests.insert(
            arm.name().to_owned(),
            json!({
                "instances": composed.iter().map(|entry| json!({
                    "truth": entry.truth,
                    "detection": entry.detection,
                    "probability_sha256": entry.probability_sha256,
                    "mask_sha256": entry.mask_sha256,
                })).collect::<Vec<_>>(),
            }),
        );
    }
    let detections_json = json!(
        features
            .detections
            .iter()
            .map(|bridged| {
                let detection = &bridged.raw;
                json!({
                    "class_id": detection.kind.index(),
                    "kind": detection.kind.name(),
                    "confidence": detection.score,
                    "cell_detection_canvas": detection.cell,
                    "coefficient_cell": bridged.cell,
                    "canvas_box_detection": detection.canvas_box,
                    "canvas_box_mask": bridged.canvas_box,
                    "original_px_unclamped": restorer.frame.restore_unclamped(detection.canvas_box),
                    "original_px": restorer.frame.restore(detection.canvas_box),
                    "in_padding": restorer.frame.in_padding(detection.canvas_box),
                })
            })
            .collect::<Vec<_>>()
    );
    let assignment_json = json!({
        "match_iou": MATCH_IOU,
        "matched": pairs.len(),
        "truth_instances": truth_boxes.len(),
        "unmatched_truth": (0..truth_boxes.len())
            .filter(|index| !pairs.iter().any(|(t, _)| t == index))
            .collect::<Vec<_>>(),
        "unmatched_detections": (0..features.detections.len())
            .filter(|index| !pairs.iter().any(|(_, d)| d == index))
            .collect::<Vec<_>>(),
        "pairs": pairs.iter().map(|(truth, detection)| json!({
            "truth": truth,
            "detection": detection,
            "box_iou": paramend::detection::intersection_over_union(
                features.detections[*detection].canvas_box, truth_boxes[*truth]),
        })).collect::<Vec<_>>(),
    });
    Ok(ArmRun {
        detections_json,
        assignment_json,
        arms,
        digest: json!({
            "detections": features.detections.iter().map(|bridged| json!({
                "cell_detection_canvas": bridged.raw.cell,
                "coefficient_cell": bridged.cell,
                "canvas_box_mask": bridged.canvas_box,
                "score": bridged.raw.score,
                "kind": bridged.raw.kind.name(),
            })).collect::<Vec<_>>(),
            "arms": digests,
        }),
    })
}

/// Aggregate one arm's compositions: per-instance entries plus the aggregates.
///
/// The gold arm scores every truth instance; the predicted arms score whatever their assignment
/// matched. Reporting the gold arm both over all instances and over the matched subset is the only
/// apples-to-apples comparison, so both are emitted.
fn summarise(composed: &[Composition], arm: Arm, settings: &Settings, matched: usize) -> Value {
    // A composition without a score has no truth to be scored against — a false positive, or the
    // no-truth image mode. It is counted in `unscored` and never averaged in as 1.0.
    let scored: Vec<(&Composition, &Score)> = composed
        .iter()
        .filter_map(|entry| entry.score.as_ref().map(|score| (entry, score)))
        .collect();
    let matched_subset: Vec<(&Composition, &Score)> = scored
        .iter()
        .filter(|(entry, _)| entry.truth.is_some_and(|truth| truth < matched))
        .copied()
        .collect();
    let reduce = |entries: &[(&Composition, &Score)]| -> Vec<paramend::segment::InstanceMetrics> {
        entries
            .iter()
            .map(|(entry, score)| paramend::segment::InstanceMetrics {
                sample: arm.name().to_owned(),
                instance: entry.truth.map_or_else(
                    || format!("unmatched-{}", entry.detection.unwrap_or_default()),
                    |index| index.to_string(),
                ),
                kind: paramend::segment::ScopeKind::Foreground,
                threshold: settings.mask_threshold,
                intersection: score.grid.intersection,
                union: score.grid.union,
                iou: score.grid.iou,
            })
            .collect()
    };
    let union_weighted = paramend::segment::aggregate_iou(&reduce(&scored));
    let matched_iou_union = if matched_subset.is_empty() {
        f64::NAN
    } else {
        paramend::segment::aggregate_iou(&reduce(&matched_subset))
    };
    let average = |values: Vec<f64>| -> f64 {
        if values.is_empty() {
            f64::NAN
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    };
    let iou_mean = average(scored.iter().map(|(_, s)| s.grid.iou).collect());
    let pixel_mean = average(scored.iter().map(|(_, s)| s.pixel_iou).collect());
    let box_mean = average(scored.iter().map(|(_, s)| f64::from(s.box_iou)).collect());
    let ceiling_mean = average(scored.iter().map(|(_, s)| s.box_ceiling).collect());
    let decode_loss_mean = average(
        scored
            .iter()
            .map(|(_, s)| s.box_ceiling - s.grid.iou)
            .collect(),
    );
    let fill_mean = average(scored.iter().map(|(_, s)| s.box_fill_iou).collect());
    let matched_iou_mean = average(matched_subset.iter().map(|(_, s)| s.grid.iou).collect());
    json!({
        "arm": arm.name(),
        "compositions": composed.len(),
        "scored": scored.len(),
        "unscored": composed.len() - scored.len(),
        "instances": composed.iter().map(|entry| json!({
            "truth": entry.truth,
            "detection": entry.detection,
            "class_name": entry.class_name,
            "canvas_box": entry.canvas_box,
            "cell": entry.cell,
            "box_iou": entry.score.as_ref().map(|s| s.box_iou),
            "box_ceiling": entry.score.as_ref().map(|s| s.box_ceiling),
            "box_fill_iou": entry.score.as_ref().map(|s| s.box_fill_iou),
            "mask_iou": entry.score.as_ref().map(|s| s.grid.iou),
            "mask_dice": entry.score.as_ref().map(|s| s.grid.dice),
            "mask_pixel_iou": entry.score.as_ref().map(|s| s.pixel_iou),
            "intersection": entry.score.as_ref().map(|s| s.grid.intersection),
            "union": entry.score.as_ref().map(|s| s.grid.union),
            "predicted_pixels": entry.score.as_ref().map(|s| s.grid.predicted),
            "gold_pixels": entry.score.as_ref().map(|s| s.grid.gold),
            "decode_loss": entry.score.as_ref().map(|s| s.box_ceiling - s.grid.iou),
            "probability_sha256": entry.probability_sha256,
            "mask_sha256": entry.mask_sha256,
        })).collect::<Vec<_>>(),
        "aggregate": {
            "scored_instances": scored.len(),
            "iou_union_weighted": union_weighted,
            "iou_mean": iou_mean,
            "iou_pixel_mean": pixel_mean,
            "box_iou_mean": box_mean,
            "box_ceiling_mean": ceiling_mean,
            "box_fill_iou_mean": fill_mean,
            "decode_loss_mean": decode_loss_mean,
            "below_box_fill": scored.iter().filter(|(_, s)| s.grid.iou < s.box_fill_iou).count(),
            "matched_subset": {
                "instances": matched_subset.len(),
                "iou_union_weighted": matched_iou_union,
                "iou_mean": matched_iou_mean,
            },
            "note": "iou_union_weighted is segment::aggregate_iou over the 128-cell mask grid,                      weighted by union so a small instance cannot carry a large one. box_ceiling                      is the mask IoU a perfect decoder would score at this arm's box, so                      decode_loss = box_ceiling - mask_iou is the part that is NOT box                      localisation. The predicted arms compose at every detection; an unmatched                      detection is a false positive with no truth, counted in unscored and never                      averaged in as 1.0. matched_subset restricts the arm to the truth instances                      some detection actually found, which is the only apples-to-apples comparison                      between arms.",
        },
    })
}

/// Restrict a free-form class name to something safe in a path component.
fn sanitise(name: &str) -> String {
    name.chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .collect()
}

/// Whether two checkpoints carry byte-identical encoder tensors.
///
/// A second `--also-detector` arm reuses the encoder loaded from the first, which is only valid if
/// the two files agree on every encoder tensor. Both are read as safetensors and the named payloads
/// compared byte for byte; a tensor missing from either file is an error, not a pass.
fn encoders_match(first: &Path, second: &Path) -> Result<bool> {
    let names: Vec<String> = paramend::encoder::parameter_shapes().into_keys().collect();
    let digests = |path: &Path| -> Result<BTreeMap<String, [u8; 32]>> {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let archive = safetensors::SafeTensors::deserialize(&bytes)
            .map_err(|error| anyhow::anyhow!("{}: {error:?}", path.display()))?;
        let mut out = BTreeMap::new();
        for name in &names {
            let view = archive.tensor(name).map_err(|error| {
                anyhow::anyhow!(
                    "{} has no encoder tensor {name} ({error:?})",
                    path.display()
                )
            })?;
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&Sha256::digest(view.data()));
            out.insert(name.clone(), digest);
        }
        Ok(out)
    };
    let (a, b) = (digests(first)?, digests(second)?);
    let differing: Vec<&String> = a
        .iter()
        .filter(|(name, digest)| b.get(*name) != Some(*digest))
        .map(|(name, _)| name)
        .collect();
    if !differing.is_empty() {
        println!(
            "  note: {} of {} encoder tensors differ between {} and {}; the second arm will NOT \
             share the encoder",
            differing.len(),
            names.len(),
            first.display(),
            second.display()
        );
    }
    Ok(differing.is_empty())
}

fn main() -> Result<()> {
    let started = Instant::now();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.len() < 3 {
        anyhow::bail!(
            "usage: segment_infer <detector.safetensors> <image.png|manifest.json> <outdir>\n\
             \x20      [--mask-checkpoint PATH] [--also-detector PATH] [--confidence X]\n\
             \x20      [--nms-iou X] [--mask-threshold X] [--canvas N] [--limit N]\n\
             \n\
             The mask pathway is resolution-fixed: mask::masks asserts D [1,128,64,64] and the\n\
             dense neck emits D at canvas/8, so canvas 512 is the only canvas that works.\n\
             \n\
             one raw image, predicted boxes, no truth needed:\n\
             \x20 segment_infer /path/to/detector.safetensors /path/to/image.png /path/to/out\n\
             \n\
             both arms, per-instance IoU, determinism hash:\n\
             \x20 segment_infer /path/to/detector.safetensors /path/to/manifest.json \\\n\
             \x20   /path/to/out --mask-checkpoint /path/to/mask.safetensors"
        );
    }
    let detector_path = PathBuf::from(&arguments[0]);
    let input = PathBuf::from(&arguments[1]);
    let outdir = PathBuf::from(&arguments[2]);
    ensure!(
        detector_path.is_file(),
        "no checkpoint at {}",
        detector_path.display()
    );
    ensure!(input.is_file(), "no input at {}", input.display());
    let mut settings = Settings {
        canvas: CANVAS,
        detect_canvas: DEFAULT_DETECT_CANVAS,
        confidence: DEFAULT_CONFIDENCE,
        nms_iou: DEFAULT_NMS_IOU,
        mask_threshold: DEFAULT_MASK_THRESHOLD,
    };
    let mut mask_checkpoint = detector_path.clone();
    let mut mask_neck_checkpoint = detector_path.clone();
    let mut also: Vec<PathBuf> = Vec::new();
    let mut limit: Option<usize> = None;
    let mut index = 3;
    while index < arguments.len() {
        let flag = arguments[index].as_str();
        let mut value = |name: &str| -> Result<String> {
            index += 1;
            arguments
                .get(index)
                .cloned()
                .with_context(|| format!("{name} needs a value"))
        };
        match flag {
            "--mask-checkpoint" => mask_checkpoint = PathBuf::from(value(flag)?),
            "--mask-neck-checkpoint" => mask_neck_checkpoint = PathBuf::from(value(flag)?),
            "--also-detector" => also.push(PathBuf::from(value(flag)?)),
            "--confidence" => settings.confidence = value(flag)?.parse()?,
            "--nms-iou" => settings.nms_iou = value(flag)?.parse()?,
            "--mask-threshold" => settings.mask_threshold = value(flag)?.parse()?,
            "--canvas" => settings.canvas = value(flag)?.parse()?,
            "--detect-canvas" => settings.detect_canvas = value(flag)?.parse()?,
            "--limit" => limit = Some(value(flag)?.parse()?),
            other => anyhow::bail!("unknown flag {other}"),
        }
        index += 1;
    }
    // The fixed grid is a contract, not a preference: `mask::masks` asserts `D [1,128,64,64]` and
    // the dense neck emits `D` at `canvas / 8`, so anything but 512 is rejected with the reason
    // instead of being silently rescaled. The corpus canvas of 64 supports boxes only.
    ensure!(
        settings.canvas == CANVAS,
        "--canvas {} is not usable with the mask pathway: mask::masks asserts D [1,{},64,64] and \
         the dense neck emits D at canvas/8, so canvas {} is the only value that satisfies the \
         fixed grid. The corpus canvas of 64 supports boxes only.",
        settings.canvas,
        mask::MASK_CHANNELS,
        CANVAS
    );
    settings
        .detect_config()
        .validate()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    ensure!(
        settings.mask_threshold.is_finite() && (0.0..=1.0).contains(&settings.mask_threshold),
        "mask threshold {} must lie in [0, 1]",
        settings.mask_threshold
    );

    let device = <B as burn::tensor::backend::Backend>::Device::default();
    let load_started = Instant::now();
    let encoder = Encoder::<B>::from_checkpoint(
        &detector_path,
        &device,
        paramend::TrainableGroups::default(),
    )
    .context("encoder")?;
    let mut detectors = vec![DetectorArm {
        label: detector_label(&detector_path),
        neck: NeckParams::<B>::from_checkpoint(&detector_path, &device)
            .map_err(|error| anyhow::anyhow!("neck: {error}"))?,
        canvas: settings.detect_canvas,
        checkpoint_sha256: file_hash(&detector_path)?,
    }];
    for path in &also {
        ensure!(
            path.is_file(),
            "no alternate detector checkpoint at {}",
            path.display()
        );
        // One encoder serves every arm. That is only sound when the files agree on every encoder
        // tensor, so it is checked on the bytes and refused otherwise — a wrong result from a
        // silently mismatched encoder would look exactly like a bad mask head.
        ensure!(
            encoders_match(&detector_path, path)?,
            "{} does not carry the same encoder tensors as {}; one encoder cannot serve two              different encoders. Compare the two separately, or pick checkpoints that share a              frozen encoder.",
            path.display(),
            detector_path.display()
        );
        detectors.push(DetectorArm {
            label: detector_label(path),
            neck: NeckParams::<B>::from_checkpoint(path, &device)
                .map_err(|error| anyhow::anyhow!("neck {}: {error}", path.display()))?,
            canvas: settings.detect_canvas,
            checkpoint_sha256: file_hash(path)?,
        });
    }
    let mask_params = MaskParams::<B>::from_checkpoint(&mask_checkpoint, &device)
        .map_err(|error| anyhow::anyhow!("mask head: {error}"))?;
    ensure!(
        mask_neck_checkpoint.is_file(),
        "no mask-neck checkpoint at {}",
        mask_neck_checkpoint.display()
    );
    // A different mask neck must share the encoder, for the same reason the detector arms do.
    ensure!(
        encoders_match(&detector_path, &mask_neck_checkpoint)?,
        "{} does not carry the same encoder tensors as {}; the mask neck's D must come from the          same frozen encoder as the detection features.",
        mask_neck_checkpoint.display(),
        detector_path.display()
    );
    let mask_neck = NeckParams::<B>::from_checkpoint(&mask_neck_checkpoint, &device)
        .map_err(|error| anyhow::anyhow!("mask neck: {error}"))?;
    let model = Model {
        encoder,
        detector: detectors,
        mask_params,
        mask_neck,
        mask_neck_checkpoint_sha256: file_hash(&mask_neck_checkpoint)?,
        mask_checkpoint_sha256: file_hash(&mask_checkpoint)?,
    };
    let load_seconds = load_started.elapsed().as_secs_f64();

    // Input: a fixture manifest (truth available) or one raw image (predicted boxes only).
    let is_manifest = input
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    let (samples, manifest_sha256, mode) = if is_manifest {
        let manifest: TruthManifest = serde_json::from_slice(
            &fs::read(&input).with_context(|| format!("manifest {}", input.display()))?,
        )
        .context("manifest json")?;
        ensure!(
            manifest.schema_version == 1,
            "unsupported fixture schema {}",
            manifest.schema_version
        );
        ensure!(
            manifest.mask_grid > 0,
            "fixture declares mask_grid 0; the packed truth masks need a grid"
        );
        let base = input.parent().unwrap_or(Path::new(".")).to_owned();
        let count = limit
            .unwrap_or(manifest.samples.len())
            .min(manifest.samples.len());
        ensure!(count > 0, "manifest holds no samples to run");
        let selected: Vec<(PathBuf, TruthSample)> = manifest
            .samples
            .into_iter()
            .take(count)
            .map(|sample| (base.join(&sample.png), sample))
            .collect();
        (selected, file_hash(&input)?, "manifest")
    } else {
        ensure!(
            input
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("png")),
            "input {} is neither a .png nor a fixture-manifest .json",
            input.display()
        );
        // No truth at all: the arms still compose every predicted box, they just cannot score it.
        (
            vec![(
                input.clone(),
                TruthSample {
                    id: input
                        .file_stem()
                        .map(|stem| stem.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "image".to_owned()),
                    png: input.display().to_string(),
                    png_sha256: String::new(),
                    pillow_rgb_sha256: String::new(),
                    width: 0,
                    height: 0,
                    instances: Vec::new(),
                },
            )],
            String::new(),
            "image",
        )
    };

    let mut records = Vec::new();
    let mut digests = Vec::new();
    // Every scored instance, keyed by (detector label, image id, truth index), so the two arms can
    // be compared on the *same* instances rather than on two different averages.
    let mut scored: BTreeMap<(String, String, usize, &'static str), (f64, f64)> = BTreeMap::new();
    for (png_path, sample) in &samples {
        let png_bytes =
            fs::read(png_path).with_context(|| format!("png {}", png_path.display()))?;
        let file_sha256 = hash(&png_bytes);
        ensure!(
            sample.png_sha256.is_empty() || sample.png_sha256 == file_sha256,
            "{}: PNG sha256 {} does not match the manifest's {}",
            sample.id,
            file_sha256,
            sample.png_sha256
        );
        let decoded = decode_png(&png_bytes).with_context(|| {
            format!(
                "decode {} (PNG bit depth 8, colour types 0/2/4/6, no interlace)",
                png_path.display()
            )
        })?;
        let (width, height) = (decoded.width, decoded.height);
        // The decoder is checked against an independent authority, not against itself: Pillow's
        // and with `--strict` a mismatch is fatal rather than a note.
        let rgb_sha256 = hash(&decoded.rgb);
        let pillow_matches = if sample.pillow_rgb_sha256.is_empty() {
            None
        } else {
            Some(rgb_sha256 == sample.pillow_rgb_sha256)
        };
        ensure!(
            pillow_matches != Some(false),
            "{}: the decoded RGB does not match Pillow's convert(\"RGB\") bytes \
             (decoded {}, Pillow {})",
            sample.id,
            rgb_sha256,
            sample.pillow_rgb_sha256
        );
        ensure!(
            sample.width == 0 || (sample.width == width && sample.height == height),
            "{}: manifest says {}x{}, the PNG is {width}x{height}",
            sample.id,
            sample.width,
            sample.height
        );
        // Two canvases, two letterboxes, and the frames that bridge them. The mask canvas is
        // fixed at CANVAS; the detection canvas is the arm's.
        let mask_preprocessed = letterbox_at(CANVAS, &decoded.rgb, [width, height])
            .with_context(|| format!("letterbox {} at canvas {CANVAS}", sample.id))?;
        let mask_frame = mask_preprocessed.frame;
        let mask_restorer = Restorer::new(mask_frame);
        // Truth in the mask canvas's fractions: the library's own forward map, never a re-typed
        // formula. The truth boxes are per-instance annotation, not per-canvas, so they are mapped
        // with the mask frame only.
        let truth_boxes: Vec<[f32; 4]> = sample
            .instances
            .iter()
            .map(|instance| {
                mask_restorer.pixels_to_fraction(instance.box_xyxy_pixels.map(|v| v as f32))
            })
            .collect();
        let truth_masks: Vec<Vec<u8>> = sample
            .instances
            .iter()
            .map(|instance| unpack_mask(&instance.mask_hex, width, height))
            .collect::<Result<_>>()?;
        // A truth mask must decode to the hash the fixture recorded, or nothing downstream means
        // anything.
        for (instance, unpacked) in sample.instances.iter().zip(&truth_masks) {
            ensure!(
                hash(unpacked) == instance.mask_sha256,
                "{}: unpacked truth mask does not match its recorded sha256",
                sample.id
            );
        }
        let truth = if sample.instances.is_empty() {
            None
        } else {
            Some(sample)
        };
        let masks_dir = outdir.join(&sample.id);

        // The mask canvas's encoder pass: one per image, shared by every arm. This is the expensive
        // part, and the whole reason the arms share it.
        let mask_tensor = Tensor::<B, 4>::from_data(
            TensorData::new(mask_preprocessed.data, mask_preprocessed.shape),
            &device,
        );
        let mask_pass = encoder_pass(&model.encoder, &mask_tensor, mask_frame)
            .with_context(|| format!("encoder at the mask canvas on {}", sample.id))?;

        let mut run_records = serde_json::Map::new();
        let mut run_digests = serde_json::Map::new();
        // Encoder passes are per canvas: a detection canvas that is not the mask canvas needs its
        // own letterbox and its own forward. Cached so two arms on one canvas share a pass.
        let mut passes: BTreeMap<usize, EncoderPass> = BTreeMap::new();
        for arm in &model.detector {
            // One letterbox per detection canvas. It carries both the frame (needed to bridge the
            // boxes) and the tensor (needed for the forward), so it is computed once.
            let mut detect_preprocessed: Option<paramend::Preprocessed> = None;
            let detect_frame = if arm.canvas == CANVAS {
                mask_frame
            } else {
                let preprocessed = letterbox_at(arm.canvas, &decoded.rgb, [width, height])
                    .with_context(|| format!("letterbox {} at canvas {}", sample.id, arm.canvas))?;
                let frame = preprocessed.frame;
                detect_preprocessed = Some(preprocessed);
                frame
            };
            let detections = match detect_preprocessed {
                None => detect(&mask_pass, arm, &settings, &mask_frame, &mask_frame),
                Some(preprocessed) => {
                    let tensor = Tensor::<B, 4>::from_data(
                        TensorData::new(preprocessed.data, preprocessed.shape),
                        &device,
                    );
                    if let std::collections::btree_map::Entry::Vacant(slot) =
                        passes.entry(arm.canvas)
                    {
                        let pass = encoder_pass(&model.encoder, &tensor, detect_frame)
                            .with_context(|| {
                                format!("encoder at canvas {} on {}", arm.canvas, sample.id)
                            })?;
                        slot.insert(pass);
                    }
                    let pass = passes
                        .get(&arm.canvas)
                        .context("detection canvas pass was not cached")?;
                    detect(pass, arm, &settings, &detect_frame, &mask_frame)
                }
            }
            .with_context(|| format!("{} on {}", arm.label, sample.id))?;
            let (prototypes, coefficients) =
                mask_features(&mask_pass, &model.mask_neck, &model.mask_params)
                    .with_context(|| format!("mask head on {}", sample.id))?;
            let features = Features {
                prototypes,
                coefficients,
                detections,
            };
            let record = run_arm(
                &settings,
                &mask_restorer,
                truth,
                &truth_boxes,
                &truth_masks,
                &features,
                &masks_dir,
                arm,
            )?;
            for (arm_name, entry) in record["arms"]
                .as_object()
                .map(|map| map.iter().collect::<Vec<_>>())
                .unwrap_or_default()
            {
                let Some(instances) = entry["instances"].as_array() else {
                    continue;
                };
                let parsed = Arm::ALL
                    .into_iter()
                    .find(|candidate| candidate.name() == arm_name.as_str());
                let Some(arm_kind) = parsed else {
                    continue;
                };
                for instance in instances {
                    let (Some(truth), Some(iou), Some(ceiling)) = (
                        instance["truth"].as_u64(),
                        instance["mask_iou"].as_f64(),
                        instance["box_ceiling"].as_f64(),
                    ) else {
                        continue;
                    };
                    scored.insert(
                        (
                            arm.label.clone(),
                            sample.id.clone(),
                            truth as usize,
                            arm_kind.name(),
                        ),
                        (iou, ceiling),
                    );
                }
            }
            run_digests.insert(arm.label.clone(), record["digest"].clone());
            run_records.insert(arm.label.clone(), record);
        }
        records.push(json!({
            "id": sample.id,
            "png": png_path.display().to_string(),
            "file_sha256": file_sha256,
            "rgb_sha256": rgb_sha256,
            "pillow_rgb_matches": pillow_matches,
            "decoded": {
                "width": width,
                "height": height,
                "mode": decoded.mode.to_string(),
                "png_bytes": png_bytes.len(),
            },
            "mask_frame": {
                "source": mask_frame.source,
                "canvas": mask_frame.canvas,
                "extent": mask_frame.extent,
                "ratio": mask_frame.ratio,
                "pad": mask_frame.pad,
                "scale": mask_frame.scale(),
                "image_area": mask_frame.image_area(),
            },
            "truth_instance_count": sample.instances.len(),
            "detectors": run_records,
        }));
        digests.push(json!({
            "id": sample.id,
            "file_sha256": file_sha256,
            "rgb_sha256": rgb_sha256,
            "mask_frame": {
                "extent": mask_frame.extent,
                "ratio": mask_frame.ratio,
                "pad": mask_frame.pad,
            },
            "detectors": run_digests,
        }));
    }

    // The attribution, emitted into the artifact rather than left to a scratch script.
    //
    // `gap = gold_iou - predicted_iou` is what the predicted arm loses against the gold arm on the
    // *same* instances. It splits exactly into `box = gold_ceiling - predicted_ceiling` (the part a
    // perfect decoder could not recover at that box) and `decode = predicted_decode_loss -
    // gold_decode_loss` (the rest). The residual is reported and is zero by construction.
    let stratum_of = |id: &str| -> &'static str {
        if id.starts_with("ff5-") {
            "corpus_64x64"
        } else {
            "constructed"
        }
    };
    let mut comparison = serde_json::Map::new();
    for arm in &model.detector {
        for (stratum, filter) in [
            ("ALL", None),
            ("corpus_64x64", Some("corpus_64x64")),
            ("constructed", Some("constructed")),
        ] {
            let mut gold_iou = Vec::new();
            let mut gold_ceiling = Vec::new();
            let mut predicted_iou = Vec::new();
            let mut predicted_ceiling = Vec::new();
            let mut box_iou = Vec::new();
            for ((label, image, truth, arm_name), (iou, ceiling)) in &scored {
                if label != &arm.label
                    || *arm_name != Arm::GoldBoxGeometric.name()
                    || filter.is_some_and(|wanted| stratum_of(image) != wanted)
                {
                    continue;
                }
                let Some((p_iou, p_ceil)) = scored.get(&(
                    label.clone(),
                    image.clone(),
                    *truth,
                    Arm::PredictedBoxGeometric.name(),
                )) else {
                    continue;
                };
                gold_iou.push(*iou);
                gold_ceiling.push(*ceiling);
                predicted_iou.push(*p_iou);
                predicted_ceiling.push(*p_ceil);
                box_iou.push(instance_box_iou(&records, label, image, *truth));
            }
            let n = gold_iou.len();
            let mean = |values: &[f64]| -> Option<f64> {
                if values.is_empty() {
                    None
                } else {
                    Some(values.iter().sum::<f64>() / values.len() as f64)
                }
            };
            let (Some(g), Some(p), Some(gc), Some(pc)) = (
                mean(&gold_iou),
                mean(&predicted_iou),
                mean(&gold_ceiling),
                mean(&predicted_ceiling),
            ) else {
                comparison.insert(
                    format!("{}/{stratum}", arm.label),
                    json!({
                        "instances": 0,
                        "note": "no instance is scored in both arms",
                    }),
                );
                continue;
            };
            let gap = g - p;
            let box_term = gc - pc;
            let decode_term = (pc - p) - (gc - g);
            comparison.insert(
                format!("{}/{stratum}", arm.label),
                json!({
                    "instances": n,
                    "gold_box_arm_iou": g,
                    "predicted_box_arm_iou": p,
                    "gap": gap,
                    "box_iou_mean": mean(&box_iou),
                    "gold_box_ceiling": gc,
                    "predicted_box_ceiling": pc,
                    "gap_from_box_localisation": box_term,
                    "gap_from_mask_decoding": decode_term,
                    "box_share": if gap.abs() > 0.0 { Some(box_term / gap) } else { None },
                    "decode_share": if gap.abs() > 0.0 { Some(decode_term / gap) } else { None },
                    "residual": gap - box_term - decode_term,
                    "note": "gap = gold arm IoU - predicted arm IoU on the SAME instances. \
                             gap_from_box_localisation = gold ceiling - predicted ceiling, the part \
                             a perfect decoder could not recover at the predicted box. \
                             gap_from_mask_decoding is the remainder: the decoder also did worse. \
                             residual is zero by construction. A box_share near 1 means the loss is \
                             the boxes; a positive decode_share means it is not.",
                }),
            );
        }
    }

    let canonical = json!({
        "detectors": model.detector.iter().map(|arm| json!({
            "label": arm.label, "checkpoint_sha256": arm.checkpoint_sha256,
        })).collect::<Vec<_>>(),
        "mask_checkpoint_sha256": model.mask_checkpoint_sha256,
        "mask_neck_checkpoint_sha256": model.mask_neck_checkpoint_sha256,
        "mode": mode,
        "manifest_sha256": manifest_sha256,
        "settings": settings.json(),
        "images": digests,
    });
    let result_sha256 = hash(&serde_json::to_vec(&canonical)?);

    let pillow_verified = records
        .iter()
        .filter(|record| record["pillow_rgb_matches"].as_bool() == Some(true))
        .count();
    let total_truth: usize = records
        .iter()
        .map(|record| record["truth_instance_count"].as_u64().unwrap_or_default() as usize)
        .sum();
    let total_detections: u64 = records
        .iter()
        .map(|record| {
            record["detectors"]
                .as_object()
                .map(|map| {
                    map.values()
                        .map(|entry| entry["detection_count"].as_u64().unwrap_or_default())
                        .sum::<u64>()
                })
                .unwrap_or_default()
        })
        .sum();
    let value = json!({
        "schema_version": 1,
        "side": "predicted detection boxes -> Mirage mask pathway, CPU only",
        "mode": mode,
        "protocol": {
            "driver": "crates/paramend/examples/segment_infer.rs",
            "detector": "Encoder::forward_dense + neck::neck + neck::head + decode_with_confidence",
            "mask": "mask::masks + mask::instance at the arm's box and stride-8 cell",
            "checkpoint": detector_path.display().to_string(),
            "checkpoint_sha256": file_hash(&detector_path)?,
            "mask_checkpoint": mask_checkpoint.display().to_string(),
            "mask_checkpoint_sha256": model.mask_checkpoint_sha256,
            "mask_neck_checkpoint": mask_neck_checkpoint.display().to_string(),
            "mask_neck_checkpoint_sha256": model.mask_neck_checkpoint_sha256,
            "mask_neck_note": "the neck the mask head reads D from is a separate input: a mask \
                               head is trained against one frozen neck's D, so it is paired \
                               with that neck explicitly. --mask-neck-checkpoint selects the \
                               neck instead of silently crossing heads and necks.",
            "backend": "burn NdArray<f32> (CPU)",
            "canvas": settings.canvas,
            "canvas_note": "512 is forced by the fixed mask grid: mask::masks asserts D [1,128,64,64] \
                            and the dense neck emits D at canvas/8, so canvas 512 is the only value \
                            that satisfies it. The corpus canvas of 64 supports boxes only.",
            "coordinate_contract": "the coordinate contract: the pad is top-left \
                                    (pad = [0,0]), the scale is per-axis (extent/source) and the \
                                    rounding is half-to-even. Restoration is Frame::restore / \
                                    Frame::restore_unclamped and the forward map is Frame::forward; \
                                    the formula is never re-typed here, which is what keeps the \
                                    sub-pixel error of a centred-pad single-ratio rewrite out.",
            "mask_restoration": "a composed mask lives on 128 canvas cells at (k+0.5)/128; an \
                                 original pixel's centre is mapped forward to a canvas fraction \
                                 and looked up in that grid, i.e. nearest sampling of one \
                                 continuous field",
            "decoder": "in-driver PNG decoder (this file); no image dependency was added to the crate",
            "scope": "The truth is a synthetic corpus's exact rasteriser output, not human \
                      annotation. Nothing here is a real-image or real-world segmentation claim.",
            "previous_evidence": "An earlier saturation-limited synthetic diagnostic is not a comparison \
                                  for the predicted-box arm; the gold arm re-measured here is the \
                                  reference.",
        },
        "settings": settings.json(),
        "attribution": comparison,
        "images": records,
        "image_count": records.len(),
        "pillow_verified_images": pillow_verified,
        "truth_instance_total": total_truth,
        "detection_total": total_detections,
        "result_sha256": result_sha256,
        "load_seconds": load_seconds,
        "seconds": started.elapsed().as_secs_f64(),
        "peak_rss_kib": memory_kib("VmHWM:"),
    });
    let run_path = outdir.join("run.json");
    atomic_json(&run_path, &value)?;

    println!(
        "segment_infer: mode={mode} canvas={} images={} truth_instances={total_truth} \
         detections={total_detections}",
        settings.canvas, value["image_count"]
    );
    for record in value["images"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
    {
        println!(
            "  {:<24} {}x{}  truth={}",
            record["id"].as_str().unwrap_or("?"),
            record["decoded"]["width"],
            record["decoded"]["height"],
            record["truth_instance_count"]
        );
        for (label, detector) in record["detectors"]
            .as_object()
            .map(|map| map.iter().collect::<Vec<_>>())
            .unwrap_or_default()
        {
            println!(
                "    {label:<24} detections={:<3} empty={}",
                detector["detection_count"], detector["empty_prediction"]
            );
            for (arm, entry) in detector["arms"]
                .as_object()
                .map(|map| map.iter().collect::<Vec<_>>())
                .unwrap_or_default()
            {
                if entry["available"].as_bool() == Some(false) {
                    println!("      {arm:<32} n/a: {}", entry["reason"]);
                    continue;
                }
                let aggregate = &entry["aggregate"];
                let number = |value: &Value| value.as_f64().unwrap_or(f64::NAN);
                println!(
                    "      {arm:<32} n={:<2} iou_uw={:.4} iou_mean={:.4} box_iou={:.4} \
                     ceiling={:.4} fill={:.4} pixel={:.4} below_fill={}",
                    aggregate["scored_instances"],
                    number(&aggregate["iou_union_weighted"]),
                    number(&aggregate["iou_mean"]),
                    number(&aggregate["box_iou_mean"]),
                    number(&aggregate["box_ceiling_mean"]),
                    number(&aggregate["box_fill_iou_mean"]),
                    number(&aggregate["iou_pixel_mean"]),
                    aggregate["below_box_fill"],
                );
            }
        }
    }
    println!(
        "result_sha256={result_sha256} load={load_seconds:.1}s total={:.1}s -> {}",
        value["seconds"].as_f64().unwrap_or_default(),
        run_path.display()
    );
    Ok(())
}

/// One instance's box IoU, read back from the finished record.
///
/// The box IoU is per (arm, instance) and is identical across the two predicted arms, so it lives in
/// the record rather than in the attribution map; this is the accessor that keeps the map small.
fn instance_box_iou(records: &[Value], label: &str, image: &str, truth: usize) -> f64 {
    records
        .iter()
        .find(|record| record["id"].as_str() == Some(image))
        .and_then(|record| record["detectors"].get(label))
        .and_then(|detector| detector["arms"].get(Arm::PredictedBoxGeometric.name()))
        .and_then(|arm| arm["instances"].as_array())
        .and_then(|instances| {
            instances
                .iter()
                .find(|instance| instance["truth"].as_u64() == Some(truth as u64))
        })
        .and_then(|instance| instance["box_iou"].as_f64())
        .unwrap_or(f64::NAN)
}

/// A short label for a checkpoint path, so two detectors are distinguishable in the output.
fn detector_label(path: &Path) -> String {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "detector".to_owned())
}

fn file_hash(path: &Path) -> Result<String> {
    Ok(hash(&fs::read(path)?))
}

fn memory_kib(field: &str) -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix(field)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

fn atomic_json(path: &Path, value: &Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
    fs::rename(&temporary, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_and_adler32_match_the_reference_vectors() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32(b""), 1);
    }

    /// The mask grid convention here must be the library's, or every restored mask is a cell off.
    #[test]
    fn grid_cell_to_fraction_matches_the_library() {
        for index in [0usize, 1, 63, 64, 127] {
            assert_eq!(
                grid_cell_to_fraction(index),
                mask::grid_coordinate(index),
                "cell {index}"
            );
        }
        // The inverse: cell k covers [k/128, (k+1)/128).
        assert_eq!(fraction_to_grid_cell(0.0), 0);
        assert_eq!(fraction_to_grid_cell(0.007), 0);
        assert_eq!(fraction_to_grid_cell(0.0079), 1);
        assert_eq!(fraction_to_grid_cell(1.0), 127);
        assert_eq!(fraction_to_grid_cell(-3.0), 0);
        assert_eq!(fraction_to_grid_cell(f32::NAN), 0);
    }

    /// The forward and inverse maps must be each other's inverse to well under a pixel.
    ///
    /// This is exactly the property a centred-pad single-ratio rewrite breaks, and it costs nothing
    /// to check on the geometries the contract singles out (`COORDINATE_CONTRACT.md` §3).
    #[test]
    fn restoration_round_trips_through_the_frame() {
        for source in [
            [640usize, 480usize],
            [480, 640],
            [1000, 100],
            [37, 21],
            [512, 512],
        ] {
            let frame = Frame::new(source, CANVAS).expect("frame");
            let restorer = Restorer::new(frame);
            let width = source[0] as f32;
            let height = source[1] as f32;
            for probe in [
                [0.0f32, 0.0, width, height],
                [width / 3.0, height / 7.0, width / 2.0, height / 2.0],
                [1.0, 2.0, 3.0, 4.0],
            ] {
                let back = restorer.fraction_to_pixels(restorer.pixels_to_fraction(probe));
                for index in 0..4 {
                    assert!(
                        (back[index] - probe[index]).abs() < 1e-2,
                        "{source:?} {probe:?} -> {back:?}"
                    );
                }
            }
        }
    }

    /// The 1000x100 case the contract documents: `s_x = 0.512`, `s_y = 0.510`.
    ///
    /// The contract's binding check is `y_o(51 canvas px) == 100.0` within 1e-3, which the
    /// single-ratio form fails by 0.39. Asserted here against `Frame`, which is the library's own
    /// per-axis inverse — so the driver's restoration inherits the property rather than restating
    /// it.
    #[test]
    fn the_documented_extreme_aspect_restores_per_axis() {
        let frame = Frame::new([1000, 100], CANVAS).expect("frame");
        let restorer = Restorer::new(frame);
        // A degenerate box at the image's bottom edge, expressed in canvas fractions:
        // y = 51 canvas px / 512.
        let bottom = 51.0 / CANVAS as f32;
        let point = restorer.fraction_to_pixels([0.0, bottom, 0.0, bottom]);
        assert!(
            (point[1] - 100.0).abs() < 1e-3,
            "per-axis restoration gave y = {} for the image bottom, 100.0 expected",
            point[1]
        );
        // The single-ratio form the contract warns about is 0.39 px off on the same point.
        let ratio = frame.ratio as f32;
        let single = 51.0 / ratio;
        assert!(
            (single - 100.0).abs() > 0.3,
            "the single-ratio control is only {} px off; it is not discriminating",
            (single - 100.0).abs()
        );
    }

    /// A truth mask and a probability grid at the same resolution must survive one round trip.
    #[test]
    fn grid_and_pixel_round_trip_for_a_square_source() {
        let frame = Frame::new([64, 64], CANVAS).expect("frame");
        let restorer = Restorer::new(frame);
        let mut grid = vec![0.0f32; GRID * GRID];
        for row in 0..GRID {
            for column in 0..GRID {
                if row >= 32 && row < 96 && column >= 32 && column < 96 {
                    grid[row * GRID + column] = 1.0;
                }
            }
        }
        let pixels = restorer.grid_to_pixels(&grid);
        assert_eq!(pixels.len(), 64 * 64);
        let back = restorer.pixels_to_grid(
            &pixels
                .iter()
                .map(|value| u8::from(*value >= 0.5))
                .collect::<Vec<_>>(),
        );
        let metrics = mask::mask_metrics(&back, &grid, 0.5).expect("metrics");
        assert!(
            metrics.iou > 0.9,
            "round trip IoU {} is too low",
            metrics.iou
        );
    }

    #[test]
    fn packed_masks_unpack_in_msb_first_order() {
        let unpacked = unpack_mask("8140", 4, 4).expect("unpack");
        assert_eq!(
            unpacked,
            vec![1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn assignment_is_one_to_one_and_deterministic() {
        let detection = |canvas_box: [f32; 4], cell: [usize; 2]| paramend::DetectedBox {
            canvas_box,
            score: 0.9,
            kind: paramend::BoxKind::Object,
            cell,
        };
        let bridged = |canvas_box: [f32; 4], cell: [usize; 2]| Bridged {
            canvas_box,
            raw: detection(canvas_box, cell),
            cell: Some(cell),
        };
        let detections = vec![
            bridged([0.1, 0.1, 0.4, 0.4], [3, 3]),
            bridged([0.5, 0.5, 0.9, 0.9], [40, 40]),
            bridged([0.1, 0.1, 0.45, 0.45], [3, 4]),
        ];
        let truth = vec![[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9]];
        let first = assign(&detections, &truth);
        let second = assign(&detections, &truth);
        assert_eq!(first, second, "assignment must not depend on run order");
        assert_eq!(first.len(), 2, "each truth instance takes one detection");
        assert!(first.contains(&(0, 0)), "the exact match must win");
        let empty = assign(&detections, &[[0.7, 0.05, 0.9, 0.2]]);
        assert!(empty.is_empty(), "no candidate is above the declared floor");
        assert!(assign(&detections, &[]).is_empty());
        // No detections at all is the empty-prediction case: zero pairs, no panic.
        assert!(assign(&[], &truth).is_empty());
    }

    #[test]
    fn a_pixel_mask_iou_has_known_answers() {
        let prediction = vec![1.0f32, 1.0, 0.0, 0.0];
        let truth = vec![1u8, 0, 0, 0];
        let (intersection, union, iou) = mask_iou_at(&prediction, &truth, 0.5).expect("iou");
        assert_eq!((intersection, union), (1, 2));
        assert!((iou - 0.5).abs() < 1e-12);
        // Two empty sides score 1.0, the standard convention.
        assert_eq!(
            mask_iou_at(&vec![0.0f32; 4], &vec![0u8; 4], 0.5)
                .expect("iou")
                .2,
            1.0
        );
    }

    /// The claimed ceiling must really be an upper bound *and* attainable.
    ///
    /// `mask = sigmoid(logit) * inside_box` is a subset of the box, so the best any decoder can do
    /// is `box ∩ truth`, whose IoU against `truth` is `|box ∩ truth| / |truth|`. Checked on the case
    /// that broke the first draft: a disc inside a tight bounding box, where
    /// `|box∩truth|/|box∪truth|` is ~0.79 and would have called a perfect mask an error.
    #[test]
    fn the_box_ceiling_is_an_attainable_upper_bound() {
        let frame = Frame::new([64, 64], CANVAS).expect("frame");
        let restorer = Restorer::new(frame);
        // A disc inscribed in the image, and its tight bounding box in canvas fractions.
        let mut disc = vec![0u8; 64 * 64];
        let mut box_pixels = [f32::MAX; 4];
        for y in 0..64 {
            for x in 0..64 {
                let dx = x as f32 + 0.5 - 32.0;
                let dy = y as f32 + 0.5 - 32.0;
                if (dx * dx + dy * dy).sqrt() <= 24.0 {
                    disc[y * 64 + x] = 1;
                    box_pixels[0] = box_pixels[0].min(x as f32);
                    box_pixels[1] = box_pixels[1].min(y as f32);
                    box_pixels[2] = box_pixels[2].max(x as f32 + 1.0);
                    box_pixels[3] = box_pixels[3].max(y as f32 + 1.0);
                }
            }
        }
        let truth = restorer.pixels_to_grid(&disc);
        let canvas_box = restorer.pixels_to_fraction(box_pixels);
        let region = mask::inside_box(canvas_box).expect("inside_box");
        let (mut and, mut or, mut cells) = (0usize, 0usize, 0usize);
        for (inside, gold) in region.inside().iter().zip(&truth) {
            let (inside, gold) = (*inside > 0.5, *gold > 0.5);
            and += usize::from(inside && gold);
            or += usize::from(inside || gold);
            cells += usize::from(gold);
        }
        let ceiling = and as f64 / cells as f64;
        let fill = and as f64 / or as f64;
        // The perfect prediction (truth itself) scores 1.0, which the fill form would reject.
        let perfect = mask::mask_metrics(&truth, &truth, 0.5).expect("metrics");
        assert_eq!(perfect.iou, 1.0);
        assert!(
            perfect.iou <= ceiling + 1e-9,
            "perfect mask {:.4} exceeded the ceiling {:.4}",
            perfect.iou,
            ceiling
        );
        assert!(
            fill < 0.85,
            "the discarded fill form is {fill:.4}; the test no longer discriminates"
        );
        assert!(
            ceiling > 0.99,
            "a disc in its tight box should be fully reachable, ceiling {ceiling:.4}"
        );
    }

    #[test]
    fn class_names_are_safe_path_components() {
        assert_eq!(sanitise("bar"), "bar");
        assert_eq!(sanitise("a/b c"), "a_b_c");
        assert_eq!(sanitise(""), "");
    }
}
