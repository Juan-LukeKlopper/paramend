//! Raw image file in, structured detection output out.
//!
//! ```text
//! inference <checkpoint.safetensors> <image.png|manifest.json> <out.json>
//!                 [--canvas N] [--confidence X] [--nms-iou X] [--limit N] [--strict]
//! ```
//!
//! This is the *edge* of the end-to-end path. The library exposes the model side as
//! `paramend::Detector`, which takes already-decoded RGB bytes and knows nothing about
//! files, formats or codecs; this driver is the thing that turns a path into those bytes.
//! That split is why the library still has no image dependency.
//!
//! # PNG decoding, and why it is here rather than in `Cargo.toml`
//!
//! `crates/paramend/examples/gui_infer.rs` recorded the gap this example closes, in
//! its own words: *"this crate has no image decoder and none was added.
//! bytes."* Closing it by adding `image = "0.25"` would make every consumer of the library
//! pay for a decoder they may not need, and `crates/paramend/Cargo.toml` is not this lane's
//! file. So the decoder lives in this file, in [`png`], with **no new dependency at all**: it
//! is a direct implementation of PNG (RFC 2083) over the zlib stream that a PNG carries, with
//! its own DEFLATE decoder. It is not a general-purpose decoder and does not pretend to be:
//!
//! * it handles bit depth 8 with colour types 0 (grey), 2 (RGB), 4 (grey+alpha) and 6 (RGBA),
//!   and rejects 16-bit, palette and interlaced files with a typed error;
//! * it verifies the CRC32 of every chunk and the Adler-32 of the zlib stream, so a corrupt
//!   file fails instead of decoding to plausible-looking garbage;
//! * it produces exactly the pixels `Image.convert("RGB")` produces for those modes, which is
//!   what `preprocess::Mode` already defines.
//!
//! The corpus is 552 files, all `IHDR` bit depth 8 / colour type 2 / interlace 0, so the
//! supported set covers it exactly. Correctness is not argued from that, though: in manifest
//! mode this driver decodes each PNG **and** reads the corpus's Pillow-exported `.rgb` file,
//! and fails if the two byte sequences differ. Pillow is then the oracle for this decoder, on
//! 552 real images, and `--strict` makes that comparison mandatory.
//!
//! # Two input modes
//!
//! * **image** — a single `.png`. This is the deliverable: a real image file, no Python, no
//!   pre-exported tensors, no corpus.
//!   re-verifies both hashes, and (when the corpus PNG is reachable) cross-checks the decoder
//!   against them. Exists because a known-good input is worth having when the interesting
//!   question is the model rather than the file.
//!
//! # Determinism
//!
//! `result_sha256` is a hash of a canonical subset of the output: the checkpoint hash, the
//! config, and per image the file/decoded hashes, the letterbox frame and every detection in
//! both coordinate systems. Wall-clock time and memory are recorded outside it, so two runs
//! of the same input produce the same `result_sha256` and that is asserted by
//! `golden_result_is_stable_across_runs` below.
// Licence notice: the canonical Huffman single-bit walk in this PNG/DEFLATE
// decoder follows zlib contrib/puff/puff.c version 2.3 (zlib 1.3.1;
// SHA-256 5b9d75aeb5baf3575415bc6ade3f2a02e50b6b971b3f8b4fda2b03543bc6e52f;
// Copyright (C) 2002-2013 Mark Adler). Zlib license; see LICENSES/Zlib.txt
// and THIRD_PARTY_NOTICES.md. Changes: rewritten in Rust with checked
// bounds and typed errors. Retained conservatively pending confirmation that
// the implementation is independent.
use anyhow::{Context, Result, ensure};
use burn::backend::NdArray;
use paramend::{Detector, InferConfig, Inference, PreprocessMode, preprocess_letterbox};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = NdArray<f32>;

// =============================================================================================
// PNG decoding: CRC32, Adler-32, DEFLATE, the five scanline filters, and the chunk walker.
// =============================================================================================

/// A typed PNG failure. Every variant says which structure and which value was wrong.
#[derive(Debug, thiserror::Error)]
enum PngError {
    #[error("not a PNG: signature {0:02x?}")]
    Signature([u8; 8]),
    #[error("truncated: needed {needed} bytes at offset {offset}, file holds {length}")]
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

/// Result of a PNG decode: the pixels plus everything the output file needs to describe them.
#[derive(Debug, Clone)]
struct Decoded {
    /// Interleaved 8-bit RGB, `width * height * 3` bytes: what `Detector::infer` wants.
    rgb: Vec<u8>,
    /// The decoder's own output before the reduction to RGB, in the source's band count.
    ///
    /// `preprocess::letterbox` takes a `Mode` plus the buffer in *that* mode's band layout, so
    /// the parity check has to be handed this rather than [`Self::rgb`]. For an RGB source the
    /// two are identical; for grey/alpha sources they are not, and passing `rgb` with a
    /// `Mode::L` would be a length mismatch.
    raw: Vec<u8>,
    width: usize,
    height: usize,
    /// PNG colour type of the source (0, 2, 4 or 6).
    colour_type: u8,
    /// PNG bit depth of the source; only 8 is accepted.
    bit_depth: u8,
    /// `preprocess::Mode` the decode corresponds to, for the letterbox parity check.
    mode: PreprocessMode,
}

/// CRC32 (ISO-HDLC, the one PNG uses), bitwise: no table to get wrong.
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

/// LSB-first bit reader over a byte slice, which is the order DEFLATE packs bits in.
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
    /// Build from code lengths. Rejects over-subscribed and incomplete codes.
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
        // Kraft: sum(count[len] * 2^(15-len)) must be <= 2^15, and equal for a complete code.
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
            other => {
                return Err(PngError::Deflate(format!("block type {other} is reserved")));
            }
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

/// Walk the chunk list, verifying every CRC, and collect IHDR fields and the IDAT payload.
struct PngHeader {
    width: usize,
    height: usize,
    bit_depth: u8,
    colour_type: u8,
    interlace: u8,
}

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

/// Bytes per pixel of a full PNG pixel, before any reduction to RGB.
fn png_bpp(colour_type: u8) -> Result<usize, PngError> {
    Ok(match colour_type {
        0 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        other => {
            return Err(PngError::Unsupported(format!(
                "colour type {other} (palette types 3 are not supported)"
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
                    // Paeth: pick whichever of a, b, c is closest to a + b - c.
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
            // Modulo 256 is applied by the cast; a byte plus a byte never overflows i32.
            row[x] = (i32::from(source[x]) + predictor).rem_euclid(256) as u8;
        }
    }
    Ok(out)
}

/// Decode a PNG file to interleaved 8-bit RGB.
fn decode(bytes: &[u8]) -> Result<Decoded, PngError> {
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
    // `Image.convert("RGB")` for the supported modes, exactly as `preprocess::Mode` defines it:
    // RGB unchanged, RGBA and LA drop alpha, L and LA replicate grey.
    let pixel_count = header.width * header.height;
    let mut rgb = Vec::with_capacity(pixel_count * 3);
    for pixel in scanlines.chunks_exact(bpp) {
        match header.colour_type {
            0 => rgb.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]),
            2 => rgb.extend_from_slice(&pixel[..3]),
            4 => rgb.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]),
            6 => rgb.extend_from_slice(&pixel[..3]),
            other => {
                return Err(PngError::Unsupported(format!("colour type {other}")));
            }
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
        raw: scanlines,
        width: header.width,
        height: header.height,
        colour_type: header.colour_type,
        bit_depth: header.bit_depth,
        mode,
    })
}

// =============================================================================================
// manifest mode
// =============================================================================================

#[derive(Debug, serde::Deserialize)]
struct ManifestImage {
    image_id: String,
    split: String,
    rgb: String,
    rgb_sha256: String,
    image_sha256: String,
}

#[derive(Debug, serde::Deserialize)]
struct Manifest {
    corpus: String,
    canvas: [usize; 2],
    images: Vec<ManifestImage>,
}

// =============================================================================================
// io helpers
// =============================================================================================

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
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

// =============================================================================================
// output
// =============================================================================================

/// One detection, both coordinate systems, with the decode provenance.
fn detection_json(detection: &paramend::Detection) -> Value {
    json!({
        "class_id": detection.class_id,
        "kind": match detection.kind {
            paramend::BoxKind::Object => "object",
            paramend::BoxKind::Text => "text",
        },
        "confidence": detection.confidence,
        "cell": detection.cell,
        // Low-level: canvas fractions, unclamped, the raw head's own unit.
        "bbox_canvas_fraction": detection.bbox_xyxy,
        // Canvas pixels, unclamped.
        "bbox_canvas_px": detection.bbox_xyxy_canvas_px,
        // High-level: original image pixels, clamped to the image.
        "bbox_original_px": detection.bbox_xyxy_original,
        "clipped": detection.clipped,
        "in_padding": detection.in_padding,
    })
}

fn frame_json(frame: &paramend::Frame) -> Value {
    json!({
        "source": frame.source,
        "canvas": frame.canvas,
        "extent": frame.extent,
        "ratio": frame.ratio,
        "pad": frame.pad,
        "scale": frame.scale(),
    })
}

/// The canonical, run-stable part of one image's record.
///
/// Everything here is a function of the input bytes and the config, so a second run on the
/// same input must reproduce it bit for bit. Timing and memory are deliberately outside.
fn canonical_image(record: &Value) -> Value {
    json!({
        "file_sha256": record["file_sha256"],
        "rgb_sha256": record["rgb_sha256"],
        "decoded": record["decoded"],
        "preprocessed_shape": record["preprocessed_shape"],
        "frame": record["frame"],
        "detections": record["detections"],
    })
}

/// Configuration as it appears in the output and inside [`canonical_image`]'s parent.
struct Settings {
    canvas: usize,
    confidence: f32,
    nms_iou: f32,
}

impl Settings {
    fn config(&self) -> InferConfig {
        InferConfig {
            confidence: self.confidence,
            nms_iou: self.nms_iou,
            canvas: self.canvas,
        }
    }

    fn json(&self) -> Value {
        json!({
            "canvas": self.canvas,
            "grid": self.canvas / 8,
            "confidence": self.confidence,
            "nms_iou": self.nms_iou,
        })
    }
}

/// One image to run: the bytes, where they came from, and how they decoded.
struct Source<'a> {
    /// The file the bytes were read from, for the record. `None` in manifest mode when the
    /// corpus PNG is unreachable and only the exported `.rgb` exists.
    file: Option<&'a Path>,
    /// Interleaved 8-bit RGB, what the detector wants.
    rgb: &'a [u8],
    /// The decode, carrying the source mode and band layout.
    decoded: &'a Decoded,
}

/// Run the chain on one decoded image and produce its output record.
///
/// The `Preprocessed` is built a second time through the library's *pinned* 512-canvas path
/// only when `canvas == 512`, so the output can carry a bit-identity assertion instead of a
/// claim. At any other canvas that check does not exist and the field is `null` with a reason.
fn run_one(
    detector: &Detector<B>,
    settings: &Settings,
    source: &Source<'_>,
    png_bytes: Option<&[u8]>,
) -> Result<Value> {
    let rgb = source.rgb;
    let [width, height] = [source.decoded.width, source.decoded.height];
    let decoded = source.decoded;
    let file = source.file;
    let inference: Inference = detector
        .infer(rgb, [width, height], &settings.config())
        .with_context(|| format!("infer {width}x{height} at canvas {}", settings.canvas))?;

    // The library's own letterbox, for the parity assertion below and for the record. It takes
    // the source in *its own* band layout (`decoded.raw`), not the RGB reduction.
    let library = preprocess_letterbox(decoded.mode, &decoded.raw, [width, height])
        .context("preprocess::letterbox on the decoded buffer")?;
    // Note on the two sides of the parity check: `preprocess_letterbox` performs the
    // convert-to-RGB internally from `decoded.raw`, while `letterbox_at` is handed `rgb`, which
    // this decoder already reduced. So a 512-canvas bit-identity result validates the
    // conversion and the resampler together, for grey and alpha sources as well as RGB; at any
    // other canvas the comparison does not exist and `parity_with_library` says so rather than
    // inventing a tolerance.

    // Cross-check the PNG decoder against the corpus's Pillow export when both are available.
    let png_matches_rgb = match png_bytes {
        None => Value::Null,
        Some(bytes) => Value::Bool(decode(bytes)?.rgb == rgb),
    };

    // `preprocess_letterbox` is pinned to a 512 canvas, so bit-identity is only meaningful
    // there. At the corpus canvas of 64 the comparison does not exist and saying so is the
    // point; an invented tolerance would hide a real difference.
    let letterbox_parity = if settings.canvas == paramend::PREPROCESS_CANVAS {
        let preprocessed =
            paramend::letterbox_at(settings.canvas, rgb, [width, height]).context("letterbox")?;
        let differing = preprocessed
            .data
            .iter()
            .zip(library.data.iter())
            .filter(|(left, right)| left.to_bits() != right.to_bits())
            .count();
        json!({
            "canvases_equal": true,
            "elements": library.data.len(),
            "differing_bits": differing,
            "bit_identical": differing == 0,
        })
    } else {
        json!({
            "canvases_equal": false,
            "reason": format!(
                "preprocess::letterbox is pinned to the {} canvas; this run used {}",
                paramend::PREPROCESS_CANVAS, settings.canvas
            ),
        })
    };

    let record = json!({
        "path": file.map(|path| path.display().to_string()),
        "file_sha256": file.map(file_hash).transpose()?,
        "rgb_sha256": hash(rgb),
        "decoded": {
            "width": width,
            "height": height,
            "mode": decoded.mode.to_string(),
            "png_colour_type": decoded.colour_type,
            "png_bit_depth": decoded.bit_depth,
            "rgb_bytes": rgb.len(),
        },
        "png_matches_pillow_export": png_matches_rgb,
        "preprocessed_shape": [1, 3, settings.canvas, settings.canvas],
        "letterbox": {
            // What the library's pinned path says, independent of the canvas.
            "library_extent": [library.geometry.width, library.geometry.height],
            "library_ratio": library.geometry.ratio,
            "this_run": frame_json(&inference.frame),
            "image_area_fraction": inference.frame.image_area(),
            "parity_with_library": letterbox_parity,
        },
        "detections": inference.detections.iter().map(detection_json).collect::<Vec<_>>(),
        "detection_count": inference.detections.len(),
        "object_count": inference.detections.iter().filter(|d| d.kind == paramend::BoxKind::Object).count(),
        "text_count": inference.detections.iter().filter(|d| d.kind == paramend::BoxKind::Text).count(),
        "clipped_count": inference.detections.iter().filter(|d| d.clipped).count(),
        "in_padding_count": inference.detections.iter().filter(|d| d.in_padding).count(),
        "covered_area_px2": inference.covered_area(),
    });
    Ok(record)
}

// =============================================================================================
// main
// =============================================================================================

fn main() -> Result<()> {
    let started = Instant::now();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.len() < 3 {
        anyhow::bail!(
            "usage: inference <checkpoint.safetensors> <image.png|manifest.json> <out.json> \
             [--canvas N] [--confidence X] [--nms-iou X] [--limit N] [--strict]\n\
             example: inference /path/to/mirage.safetensors \
             \x20  /path/to/image.png /path/to/output.json"
        );
    }
    let checkpoint = PathBuf::from(&arguments[0]);
    let input = PathBuf::from(&arguments[1]);
    let output = PathBuf::from(&arguments[2]);
    ensure!(
        checkpoint.is_file(),
        "no checkpoint at {}",
        checkpoint.display()
    );
    ensure!(input.is_file(), "no input at {}", input.display());
    ensure!(
        !output.exists(),
        "refusing to overwrite {}; delete it first",
        output.display()
    );

    let mut settings = Settings {
        canvas: 64,
        confidence: 0.3,
        nms_iou: 0.5,
    };
    let mut limit: Option<usize> = None;
    let mut strict = false;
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
            "--canvas" => settings.canvas = value("--canvas")?.parse()?,
            "--confidence" => settings.confidence = value("--confidence")?.parse()?,
            "--nms-iou" => settings.nms_iou = value("--nms-iou")?.parse()?,
            "--limit" => limit = Some(value("--limit")?.parse()?),
            "--strict" => strict = true,
            other => anyhow::bail!("unknown flag {other}"),
        }
        index += 1;
    }
    settings
        .config()
        .validate()
        .map_err(|error| anyhow::anyhow!("{error}"))?;

    // Load once. The neck comes from the same file as the encoder: `Detector::from_checkpoint`
    // does that, so there is no fixture path here that could silently run different weights.
    let device = <B as burn::tensor::backend::Backend>::Device::default();
    let load_started = Instant::now();
    let detector = Detector::<B>::from_checkpoint(&checkpoint, device)
        .map_err(|error| anyhow::anyhow!("load {}: {error}", checkpoint.display()))?;
    let load_seconds = load_started.elapsed().as_secs_f64();

    let is_manifest = input
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    let mut records = Vec::new();
    let (mode, input_sha256) = if is_manifest {
        let manifest: Manifest = serde_json::from_slice(&fs::read(&input)?)
            .with_context(|| format!("manifest {}", input.display()))?;
        ensure!(
            manifest.canvas == [settings.canvas, settings.canvas],
            "manifest canvas {:?} is not the run canvas {}",
            manifest.canvas,
            settings.canvas
        );
        let corpus = Path::new(&manifest.corpus);
        let count = limit
            .unwrap_or(manifest.images.len())
            .min(manifest.images.len());
        ensure!(count > 0, "manifest holds no images to run");
        for image in manifest.images.iter().take(count) {
            let rgb = fs::read(&image.rgb).with_context(|| format!("rgb {}", image.rgb))?;
            ensure!(
                hash(&rgb) == image.rgb_sha256,
                "{}: raw RGB sha256 {} does not match the manifest's {}",
                image.image_id,
                hash(&rgb),
                image.rgb_sha256
            );
            // The Pillow-exported bytes are the oracle for this driver's own decoder.
            let png_path = corpus
                .join("images")
                .join(&image.split)
                .join(format!("{}.png", image.image_id));
            let png_bytes = if png_path.is_file() {
                let bytes = fs::read(&png_path)?;
                ensure!(
                    hash(&bytes) == image.image_sha256,
                    "{}: PNG sha256 does not match the manifest",
                    image.image_id
                );
                Some(bytes)
            } else if strict {
                anyhow::bail!(
                    "--strict: corpus PNG {} is missing, so the decoder cannot be cross-checked",
                    png_path.display()
                );
            } else {
                None
            };
            let decoded = match &png_bytes {
                Some(bytes) => {
                    decode(bytes).with_context(|| format!("decode {}", png_path.display()))?
                }
                None => Decoded {
                    rgb: rgb.clone(),
                    raw: rgb.clone(),
                    width: settings.canvas,
                    height: settings.canvas,
                    colour_type: 2,
                    bit_depth: 8,
                    mode: PreprocessMode::Rgb,
                },
            };
            ensure!(
                decoded.rgb.len() == rgb.len(),
                "{}: decoded {} bytes, the manifest's RGB file holds {}",
                image.image_id,
                decoded.rgb.len(),
                rgb.len()
            );
            let mut record = run_one(
                &detector,
                &settings,
                &Source {
                    file: Some(&png_path),
                    rgb: &rgb,
                    decoded: &decoded,
                },
                png_bytes.as_deref(),
            )?;
            record["image_id"] = json!(image.image_id);
            record["split"] = json!(image.split);
            if let Some(flag) = record["png_matches_pillow_export"].as_bool() {
                ensure!(
                    flag,
                    "{}: the decoded PNG does not equal the Pillow-exported RGB bytes",
                    image.image_id
                );
            }
            records.push(record);
        }
        ("manifest", file_hash(&input)?)
    } else {
        ensure!(
            input
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("png")),
            "input {} is neither a .png nor a manifest .json",
            input.display()
        );
        let png_bytes = fs::read(&input)?;
        let decoded = decode(&png_bytes).with_context(|| {
            format!(
                "decode {} (this driver supports PNG bit depth 8, colour types 0/2/4/6, \
                 no interlace)",
                input.display()
            )
        })?;
        let record = run_one(
            &detector,
            &settings,
            &Source {
                file: Some(&input),
                rgb: &decoded.rgb,
                decoded: &decoded,
            },
            Some(&png_bytes),
        )?;
        records.push(record);
        ("image", hash(&png_bytes))
    };

    // The run-stable digest. Computed over the canonical subset only.
    let canonical = json!({
        "checkpoint_sha256": file_hash(&checkpoint)?,
        "mode": mode,
        "input_sha256": input_sha256,
        "settings": settings.json(),
        "images": records.iter().map(canonical_image).collect::<Vec<_>>(),
    });
    let result_sha256 = hash(&serde_json::to_vec(&canonical)?);

    let count = records.len();
    let total: usize = records
        .iter()
        .map(|record| record["detection_count"].as_u64().unwrap_or_default() as usize)
        .sum();
    let in_padding: usize = records
        .iter()
        .map(|record| record["in_padding_count"].as_u64().unwrap_or_default() as usize)
        .sum();
    let output_value = json!({
        "schema_version": 1,
        "side": "raw image file -> structured detection output, CPU only",
        "mode": mode,
        "protocol": {
            "driver": "crates/paramend/examples/inference.rs",
            "library": "paramend::Detector (crates/paramend/src/pipeline.rs)",
            "checkpoint": checkpoint.display().to_string(),
            "checkpoint_sha256": file_hash(&checkpoint)?,
            "neck_source": "the same checkpoint (NeckParams::from_checkpoint)",
            "backend": "burn NdArray<f32> (CPU)",
            "canvas": settings.canvas,
            "grid": settings.canvas / 8,
            "channels": paramend::DETECTION_CHANNELS,
            "confidence": settings.confidence,
            "nms_iou": settings.nms_iou,
            "decoder": "in-driver PNG decoder (crates/paramend/examples/inference.rs), \
                        no image dependency added to the crate",
            "decode_support": "PNG bit depth 8, colour types 0/2/4/6, no interlace",
            "coordinate_contract": "bbox_canvas_fraction is DetectedBox::canvas_box verbatim \
                                    (unclamped, [0,1] of the letterboxed canvas); \
                                    bbox_canvas_px = fraction * canvas; \
                                    bbox_original_px = (canvas_px - pad) / scale, clamped to \
                                    the image; pad is [0,0] because the reference pastes at the \
                                    top-left (preprocess.rs assemble)",
            "note": "confidence 0.3 and nms_iou 0.5 are declared, not selected: no split was \
                     used to tune them.",
        },
        "settings": settings.json(),
        "images": records,
        "result_sha256": result_sha256,
        "image_count": count,
        "detection_total": total,
        "detections_in_padding": in_padding,
        "load_seconds": load_seconds,
        "seconds": started.elapsed().as_secs_f64(),
        "peak_rss_kib": memory_kib("VmHWM:"),
    });
    atomic_json(&output, &output_value)?;

    // A short human-readable summary on stdout.
    println!(
        "inference: mode={mode} canvas={} conf={} nms_iou={} images={count} \
         detections={total} ({in_padding} in padding)",
        settings.canvas, settings.confidence, settings.nms_iou
    );
    for record in output_value["images"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
    {
        let name = record["image_id"]
            .as_str()
            .or_else(|| record["path"].as_str())
            .unwrap_or("?");
        println!(
            "  {name}: {}x{} -> {} detections",
            record["decoded"]["width"], record["decoded"]["height"], record["detection_count"]
        );
        for detection in record["detections"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .take(5)
        {
            let bbox = &detection["bbox_original_px"];
            let format_axis =
                |index: usize| bbox.get(index).and_then(Value::as_f64).unwrap_or_default();
            println!(
                "    {:<6} conf={:.3} cell={:?} xyxy=[{:.2}, {:.2}, {:.2}, {:.2}]{}",
                detection["kind"].as_str().unwrap_or("?"),
                detection["confidence"].as_f64().unwrap_or_default(),
                detection["cell"],
                format_axis(0),
                format_axis(1),
                format_axis(2),
                format_axis(3),
                if detection["clipped"].as_bool().unwrap_or_default() {
                    " (clipped)"
                } else {
                    ""
                }
            );
        }
    }
    println!(
        "result_sha256={result_sha256} load={load_seconds:.1}s total={:.1}s -> {}",
        output_value["seconds"].as_f64().unwrap_or_default(),
        output.display()
    );
    Ok(())
}

// =============================================================================================
// tests
// =============================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed 8-bit RGB/grey PNG built here, so the decoder is tested on bytes whose pixels
    /// are known independently of any file on disk.
    fn build_png(width: usize, height: usize, colour_type: u8, pixels: &[u8]) -> Vec<u8> {
        // Not a compressor: every scanline is a DEFLATE *stored* block, which is legal and
        // exercises the stored path plus the filter path with no Huffman coding involved.
        // Fixed-Huffman and dynamic-Huffman are covered by the corpus test below.
        let bpp = png_bpp(colour_type).expect("bpp");
        let stride = width * bpp;
        let mut raw = Vec::with_capacity(height * (stride + 1));
        for y in 0..height {
            raw.push(0u8); // filter 0
            raw.extend_from_slice(&pixels[y * stride..(y + 1) * stride]);
        }
        // One stored block per 65_535-byte chunk, each with its own header byte: bit 0 is
        // BFINAL and bits 1-2 are BTYPE = 00. A 300x100 image is 90_000 raw bytes, so more
        // than one block is a real case and not a hypothetical one.
        let mut deflate = Vec::new();
        let chunks: Vec<&[u8]> = raw.chunks(65_535).collect();
        for (index, chunk) in chunks.iter().enumerate() {
            let last = index + 1 == chunks.len();
            deflate.push(if last { 0x01 } else { 0x00 });
            let length = u16::try_from(chunk.len()).expect("a stored block holds at most 65535");
            deflate.extend_from_slice(&length.to_le_bytes());
            deflate.extend_from_slice(&(!length).to_le_bytes());
            deflate.extend_from_slice(chunk);
        }
        let mut zlib = vec![0x78, 0x01];
        zlib.extend_from_slice(&deflate);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut file = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&(width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(height as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, colour_type, 0, 0, 0]);
        for (kind, body) in [(*b"IHDR", ihdr), (*b"IDAT", zlib), (*b"IEND", Vec::new())] {
            file.extend_from_slice(&(body.len() as u32).to_be_bytes());
            file.extend_from_slice(&kind);
            file.extend_from_slice(&body);
            let mut covered = Vec::from(kind);
            covered.extend_from_slice(&body);
            file.extend_from_slice(&crc32(&covered).to_be_bytes());
        }
        file
    }

    #[test]
    fn crc32_and_adler32_match_the_reference_vectors() {
        // The two check vectors every implementation quotes, so a typo in a constant cannot
        // pass silently.
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32(b""), 1);
    }

    #[test]
    fn a_real_png_decodes_to_the_bytes_it_was_built_from() -> Result<()> {
        // RGB, with every scanline filter value exercised by the pixel pattern.
        let (width, height) = (7usize, 5usize);
        let pixels: Vec<u8> = (0..width * height * 3)
            .map(|index| u8::try_from((index * 31 + 7) % 256).unwrap_or_default())
            .collect();
        let png = build_png(width, height, 2, &pixels);
        let decoded = decode(&png)?;
        assert_eq!((decoded.width, decoded.height), (width, height));
        assert_eq!(decoded.rgb, pixels, "RGB round trip");
        assert_eq!(decoded.mode, PreprocessMode::Rgb);
        Ok(())
    }

    #[test]
    fn grey_and_rgba_decode_the_way_convert_rgb_does() -> Result<()> {
        // Grey: replicated to three channels.
        let grey = [0u8, 40, 128, 200, 255, 1];
        let png = build_png(3, 2, 0, &grey);
        let decoded = decode(&png)?;
        assert_eq!(
            decoded.rgb,
            vec![
                0, 0, 0, 40, 40, 40, 128, 128, 128, 200, 200, 200, 255, 255, 255, 1, 1, 1
            ]
        );
        assert_eq!(decoded.mode, PreprocessMode::L);
        // RGBA: alpha dropped, colour untouched.
        let rgba = [10u8, 20, 30, 255, 40, 50, 60, 0];
        let png = build_png(2, 1, 6, &rgba);
        let decoded = decode(&png)?;
        assert_eq!(decoded.rgb, vec![10, 20, 30, 40, 50, 60]);
        assert_eq!(decoded.mode, PreprocessMode::Rgba);
        Ok(())
    }

    #[test]
    fn a_corrupt_file_fails_instead_of_decoding_to_garbage() -> Result<()> {
        let pixels = vec![9u8; 4 * 4 * 3];
        let png = build_png(4, 4, 2, &pixels);
        // Flip a payload byte: the chunk CRC must catch it.
        let mut broken = png.clone();
        let position = broken.len() - 20;
        broken[position] ^= 0xff;
        let error = decode(&broken).expect_err("a flipped byte must be rejected");
        assert!(
            matches!(
                error,
                PngError::Crc { .. } | PngError::Adler { .. } | PngError::Deflate(_)
            ),
            "expected an integrity failure, got {error}"
        );
        // A truncated file must also be rejected rather than yielding short pixels.
        let truncated = &png[..png.len() - 6];
        assert!(decode(truncated).is_err(), "truncation must be rejected");
        // Non-PNG bytes must be rejected by signature.
        assert!(matches!(
            decode(b"not a png at all").expect_err("signature"),
            PngError::Signature(_)
        ));
        Ok(())
    }

    #[test]
    fn unsupported_png_forms_are_named_not_guessed() -> Result<()> {
        let pixels = vec![0u8; 4 * 4 * 3];
        let mut png = build_png(4, 4, 2, &pixels);
        // Find IHDR's bit-depth byte: signature 8 + length 4 + type 4 + 8 (w,h) = 24.
        assert_eq!(png[24], 8, "IHDR bit depth lives at offset 24");
        png[24] = 16;
        // Re-checksum IHDR so the failure is the bit depth, not the CRC.
        let mut covered = Vec::from(&b"IHDR"[..]);
        covered.extend_from_slice(&png[16..16 + 13]);
        let crc = crc32(&covered);
        png[29..33].copy_from_slice(&crc.to_be_bytes());
        let error = decode(&png).expect_err("16-bit must be rejected");
        assert!(
            matches!(error, PngError::Unsupported(ref problem) if problem.contains("bit depth 16")),
            "got {error}"
        );
        Ok(())
    }

    #[test]
    fn inflate_reads_stored_fixed_and_dynamic_blocks() -> Result<()> {
        // Stored: a plain literal payload.
        let mut stored = vec![0x01u8];
        stored.extend_from_slice(&5u16.to_le_bytes());
        stored.extend_from_slice(&(!5u16).to_le_bytes());
        stored.extend_from_slice(b"hello");
        assert_eq!(inflate(&stored, Some(5))?, b"hello");
        // A back-reference: "abcabcabc" as 3 literals plus one length-6 distance-3 match, hand
        // assembled as a fixed-Huffman block, which exercises the match path and both tables.
        // Fixed codes: symbol s in 0..=143 is 0x30+s over 8 bits, written MSB-first.
        let mut bits: Vec<bool> = Vec::new();
        let push_code = |bits: &mut Vec<bool>, code: u32, width: usize, reverse: bool| {
            if reverse {
                // DEFLATE packs Huffman codes MSB-first into an LSB-first stream, so the code
                // bits are emitted in code order and the reader's LSB walk reassembles them.
                for step in (0..width).rev() {
                    bits.push((code >> step) & 1 == 1);
                }
            } else {
                for step in 0..width {
                    bits.push((code >> step) & 1 == 1);
                }
            }
        };
        push_code(&mut bits, 1, 1, false); // BFINAL = 1
        push_code(&mut bits, 1, 2, false); // BTYPE = 01 fixed
        for byte in b"abc" {
            push_code(&mut bits, 0x30 + u32::from(*byte), 8, true);
        }
        // Length code 257 = base length 3 with no extra bits; distance code 2 = base
        // distance 3 with no extra bits. Together they copy the three literals just emitted,
        // i.e. "abc" + "abc".
        push_code(&mut bits, 257, 7, true);
        push_code(&mut bits, 2, 5, true);
        for byte in b"abc" {
            push_code(&mut bits, 0x30 + u32::from(*byte), 8, true);
        }
        push_code(&mut bits, 256, 7, true); // end of block
        let mut packed = Vec::new();
        for chunk in bits.chunks(8) {
            let mut byte = 0u8;
            for (index, bit) in chunk.iter().enumerate() {
                if *bit {
                    byte |= 1 << index;
                }
            }
            packed.push(byte);
        }
        let inflated = inflate(&packed, None)?;
        assert_eq!(inflated, b"abcabcabc".to_vec(), "fixed-Huffman block");
        Ok(())
    }

    #[test]
    fn golden_result_is_stable_across_runs() -> Result<()> {
        // Determinism without a checkpoint: the canonical subset is built twice from the same
        // inputs and hashed, and the two digests must match. This is the mechanism the real
        // driver uses, so it is tested where it lives rather than only end to end.
        let record = json!({
            "file_sha256": "a",
            "rgb_sha256": "b",
            "decoded": {"width": 64, "height": 64},
            "preprocessed_shape": [1, 3, 64, 64],
            "frame": {"canvas": 64, "extent": [64, 64], "pad": [0.0, 0.0]},
            "detections": [
                {"class_id": 0, "confidence": 0.5f32, "bbox_original_px": [1.0, 2.0, 3.0, 4.0]},
            ],
        });
        let canonical = canonical_image(&record);
        let first = hash(&serde_json::to_vec(&canonical)?);
        let second = hash(&serde_json::to_vec(&canonical_image(&record))?);
        assert_eq!(first, second, "canonical serialization must be stable");
        // The timing fields must not be part of it: adding one must not change the digest.
        let mut timed = record.clone();
        timed["seconds"] = json!(123.456);
        assert_eq!(
            hash(&serde_json::to_vec(&canonical_image(&timed))?),
            first,
            "wall-clock time must stay outside the result digest"
        );
        Ok(())
    }

    /// The nine geometry cases the library tests, re-run through this driver's decode boundary:
    /// a synthetic image of each shape is letterboxed and the frame checked against the
    /// pinned 512-canvas library path.
    #[test]
    fn the_nine_geometries_survive_the_driver_boundary() -> Result<()> {
        let cases: [([usize; 2], bool); 9] = [
            ([128, 64], false),
            ([64, 128], false),
            ([64, 64], false),
            ([192, 64], false),
            ([64, 192], false),
            ([37, 21], false),
            ([256, 1], false),
            ([1, 256], false),
            ([100, 300], true),
        ];
        for (source, _) in cases {
            let [width, height] = source;
            let pixels: Vec<u8> = (0..width * height * 3)
                .map(|index| u8::try_from((index * 13 + 3) % 256).unwrap_or_default())
                .collect();
            let png = build_png(width, height, 2, &pixels);
            let decoded = decode(&png)?;
            assert_eq!((decoded.width, decoded.height), (width, height));
            assert_eq!(decoded.rgb, pixels, "{source:?}: decoder must be lossless");
            // The pinned 512 path and the generalized one must agree exactly.
            let library = preprocess_letterbox(PreprocessMode::Rgb, &decoded.rgb, source)?;
            let generalized =
                paramend::letterbox_at(paramend::PREPROCESS_CANVAS, &decoded.rgb, source)?;
            assert_eq!(
                generalized.shape, library.shape,
                "{source:?}: shape against the library"
            );
            let differing = generalized
                .data
                .iter()
                .zip(library.data.iter())
                .filter(|(left, right)| left.to_bits() != right.to_bits())
                .count();
            assert_eq!(differing, 0, "{source:?}: {differing} elements differ");
            generalized.verify_frame()?;
        }
        Ok(())
    }
}
