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
//! Checked access to the released Mirage Cactus archive.
//!
//! The directory is positional, little-endian, and has 44-byte records.
//! CQ matrices store output rows, LSB-first codes, then FP16 group norms.
//! This module executes packed matrix-vector products without a dense weight copy.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
/// SHA-256 of the pinned Mirage semantic tokenizer RAW payload.
pub const SEMANTIC_VOCAB_SHA256: &str =
    "81e2f69bb923985d0d98a4b3c206c433eb62067ab4ba5b0c26763d12d4b14a5e";

/// One positional tensor directory record.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Entry {
    /// 1: FP16, 2: FP32, 3: Cactus Quants, 4: RAW.
    pub dtype: u8,
    /// Stored tensor shape; matrices use output-input order.
    pub shape: Vec<usize>,
    /// Absolute byte offset.
    pub offset: usize,
    /// Stored byte count.
    pub bytes: usize,
    /// Quantization group width.
    pub group: usize,
    /// Packed code width.
    pub bits: usize,
}
/// Validated archive view. Borrowed bytes remain owned by the caller.
pub struct Archive<'a> {
    data: &'a [u8],
    /// Tensor directory in runtime order.
    pub entries: Vec<Entry>,
    validated_entries: Vec<Entry>,
    codebook: Vec<f32>,
    restored: Option<std::sync::Arc<std::collections::BTreeMap<usize, Vec<f32>>>>,
}
/// One original CQ record encoded for training-forward and archive export.
/// Values use stored output-input matrix order. Scales are the serialized FP16
/// values expanded to FP32. Codes retain the original LSB-first packing contract.
///
/// # Ordering trap
///
/// [`Archive::quantize_cq`] takes values in the record's **stored** layout, which is
/// also the layout this struct's `values` field uses. [`Archive::inspect_cq`] returns
/// `values` in the same stored layout, because decoding is the inverse of what
/// `quantize_cq` encodes. The trap is one level up: a tensor whose archive entry sets
/// `transpose: true` (record 708, `top_11/self_attn/k_proj/kernel`, shape `[512, 32]`)
/// is stored transposed relative to the logical model weight, and the model consumes
/// the transposed form.
///
/// So `inspect_cq(...).values` and a logical model weight of the same element count
/// are related by a transpose, not by an identity, and this module offers no
/// conversion: the caller owns the mapping (see `supervision::engine::logical_key` and
/// `stored_key` for the original late-key case). Passing a logical weight straight
/// into `quantize_cq` encodes a transposed matrix. That call succeeds and produces
/// plausible numbers, so the mistake is not detectable from the result.
///
/// A further consequence, verified on the real archive: re-encoding the *dequantized*
/// values is not a fixed point. Dequantized values already sit on codebook entries, so
/// codes are stable, but the group norm they imply is smaller than the stored master
/// norm, so scale-only iteration walks downward. Byte-identical requantization is a
/// property of the original master values, not of the decoded ones.
#[derive(Clone, Debug, Serialize)]
pub struct CqEncoding {
    /// Original positional record identity.
    pub record: usize,
    /// Packed code plane followed by little-endian FP16 group norms.
    pub payload: Vec<u8>,
    /// Independently executable dense view of this exact payload, in stored order.
    pub values: Vec<f32>,
    /// Serialized group norms in row-major group order.
    pub scales: Vec<f32>,
    /// Unpacked codebook indices in row-major padded order.
    pub codes: Vec<u8>,
    /// Smallest normalized distance to a codebook midpoint; absent for scale-only updates.
    pub boundary_margin: Option<f32>,
}
fn u32le(b: &[u8], o: usize) -> usize {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize
}
fn u64le(b: &[u8], o: usize) -> Result<usize> {
    Ok(usize::try_from(u64::from_le_bytes(
        b[o..o + 8].try_into()?,
    ))?)
}
fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1. } else { -1. };
    let exp = (bits >> 10) & 31;
    let frac = bits & 1023;
    match exp {
        0 => sign * (frac as f32) * 2f32.powi(-24),
        31 => {
            if frac == 0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1. + frac as f32 / 1024.) * 2f32.powi(exp as i32 - 15),
    }
}
impl<'a> Archive<'a> {
    /// Parse and bounds-check all records. Unknown tags and malformed extents fail.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        ensure!(
            data.len() >= 196 && u32le(data, 0) == 0x05e12a84,
            "unsupported Cactus header"
        );
        let n = u32le(data, 4);
        let nc = u32le(data, 8);
        ensure!(n <= 4096 && nc == 28, "unsupported directory/codebook size");
        let table = 196 + nc * 4;
        ensure!(table + n * 44 <= data.len(), "truncated directory");
        let codebook = (0..nc)
            .map(|i| {
                f32::from_le_bytes(data[196 + 4 * i..200 + 4 * i].try_into().unwrap_or([0; 4]))
            })
            .collect::<Vec<_>>();
        ensure!(codebook.iter().all(|v| v.is_finite()), "nonfinite codebook");
        let mut entries = Vec::new();
        for i in 0..n {
            let o = table + 44 * i;
            let rank = data[o + 1] as usize;
            ensure!(
                rank <= 4 && (rank > 0 || data[o] == 4),
                "invalid tensor rank"
            );
            let e = Entry {
                dtype: data[o],
                shape: (0..rank).map(|j| u32le(data, o + 4 + 4 * j)).collect(),
                offset: u64le(data, o + 20)?,
                bytes: u64le(data, o + 28)?,
                group: u32le(data, o + 36),
                bits: u32le(data, o + 40),
            };
            ensure!(
                (1..=4).contains(&e.dtype) && e.shape.iter().all(|v| *v > 0),
                "invalid tensor metadata"
            );
            ensure!(
                e.offset >= table + n * 44
                    && e.offset
                        .checked_add(e.bytes)
                        .is_some_and(|end| end <= data.len()),
                "tensor extent outside archive"
            );
            let elements = e
                .shape
                .iter()
                .try_fold(1usize, |a, b| a.checked_mul(*b))
                .ok_or_else(|| anyhow::anyhow!("shape overflow"))?;
            if e.dtype == 1 || e.dtype == 2 {
                ensure!(
                    elements.checked_mul(if e.dtype == 1 { 2 } else { 4 }) == Some(e.bytes),
                    "floating tensor size mismatch"
                );
            }
            if e.dtype == 3 {
                ensure!(
                    e.group == 128 && [2, 4].contains(&e.bits),
                    "unsupported CQ layout"
                );
                let cols = *e
                    .shape
                    .last()
                    .ok_or_else(|| anyhow::anyhow!("empty shape"))?;
                let groups = cols.div_ceil(e.group);
                let rows = elements / cols;
                ensure!(
                    rows.checked_mul(groups)
                        .and_then(|v| v.checked_mul(e.group * e.bits / 8 + 2))
                        == Some(e.bytes),
                    "CQ byte count mismatch"
                );
            }
            entries.push(e);
        }
        let mut extents = entries
            .iter()
            .map(|e| (e.offset, e.offset + e.bytes))
            .collect::<Vec<_>>();
        extents.sort_unstable();
        ensure!(
            extents.windows(2).all(|p| p[0].1 <= p[1].0),
            "overlapping tensor records"
        );
        Ok(Self {
            data,
            validated_entries: entries.clone(),
            entries,
            codebook,
            restored: None,
        })
    }
    /// Replace selected record arithmetic with finite FP32 values in stored layout.
    /// Archive bytes and directory remain unchanged. This is an explicit diagnostic
    /// variant, not packed execution of the replaced records or a serialized archive.
    ///
    /// # Errors
    /// Rejects unknown/RAW records, inconsistent element counts and nonfinite values.
    pub fn with_restored_records(
        mut self,
        records: std::sync::Arc<std::collections::BTreeMap<usize, Vec<f32>>>,
    ) -> Result<Self> {
        for (id, values) in records.iter() {
            self.blob(*id)?;
            let e = self
                .entries
                .get(*id)
                .ok_or_else(|| anyhow::anyhow!("restored record absent"))?;
            ensure!(
                e.dtype != 4
                    && e.shape.iter().product::<usize>() == values.len()
                    && values.iter().all(|v| v.is_finite()),
                "invalid restored record {id}"
            );
        }
        self.restored = Some(records);
        Ok(self)
    }
    pub(crate) fn attach_restoration(
        mut self,
        records: Option<std::sync::Arc<std::collections::BTreeMap<usize, Vec<f32>>>>,
    ) -> Self {
        self.restored = records;
        self
    }
    /// Access a checked tensor blob by directory index.
    pub fn blob(&self, index: usize) -> Result<&'a [u8]> {
        ensure!(
            self.validated_entries.get(index).is_some()
                && self.entries.get(index) == self.validated_entries.get(index),
            "directory mutated after validation"
        );
        let e = self
            .entries
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("entry index outside archive"))?;
        Ok(&self.data[e.offset..e.offset + e.bytes])
    }
    /// Execute a real packed CQ matrix-vector product. Input is in original
    /// coordinates. The natural normalized Hadamard rotation is applied per group.
    /// Scratch is bounded by one padded input, not the dense matrix size.
    pub fn matvec(&self, index: usize, input: &[f32]) -> Result<Vec<f32>> {
        self.matvec_rows(index, input, 0, None)
    }
    fn matvec_rows(
        &self,
        index: usize,
        input: &[f32],
        first: usize,
        count: Option<usize>,
    ) -> Result<Vec<f32>> {
        let blob = self.blob(index)?;
        let e = self
            .entries
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("entry index outside archive"))?;
        ensure!(e.dtype == 3, "CQ entry required");
        let cols = *e
            .shape
            .last()
            .ok_or_else(|| anyhow::anyhow!("empty shape"))?;
        ensure!(
            input.len() == cols && input.iter().all(|v| v.is_finite()),
            "invalid matrix input"
        );
        let rows = e.shape[..e.shape.len() - 1].iter().product::<usize>();
        if let Some(values) = self.restored.as_ref().and_then(|m| m.get(&index)) {
            let count = count.unwrap_or(rows);
            ensure!(
                first.checked_add(count).is_some_and(|end| end <= rows),
                "restored row range outside record"
            );
            let output: Vec<f32> = (first..first + count)
                .map(|r| {
                    values[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(input)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect();
            ensure!(
                output.iter().all(|v| v.is_finite()),
                "nonfinite restored product"
            );
            return Ok(output);
        }
        let ng = cols.div_ceil(e.group);
        let padded = ng * e.group;
        let mut rotated = vec![0f32; padded];
        rotated[..cols].copy_from_slice(input);
        for g in rotated.chunks_exact_mut(e.group) {
            let mut h = 1;
            while h < e.group {
                for start in (0..e.group).step_by(h * 2) {
                    for j in start..start + h {
                        let a = g[j];
                        let b = g[j + h];
                        g[j] = a + b;
                        g[j + h] = a - b;
                    }
                }
                h *= 2;
            }
            for v in g {
                *v /= (e.group as f32).sqrt();
            }
        }
        let codes = rows * padded * e.bits / 8;
        let cb_start = if e.bits == 2 { 0 } else { 12 };
        let count = count.unwrap_or(rows);
        ensure!(
            first.checked_add(count).is_some_and(|end| end <= rows),
            "matrix row range outside record"
        );
        let mut result = vec![0.; count];
        for (local, out) in result.iter_mut().enumerate() {
            let r = first + local;
            for g in 0..ng {
                let norm_at = codes + 2 * (r * ng + g);
                let norm = half(u16::from_le_bytes([blob[norm_at], blob[norm_at + 1]]));
                ensure!(norm.is_finite() && norm >= 0., "invalid CQ group norm");
                let mut sum = 0.;
                for j in 0..e.group {
                    let lane = (r * padded + g * e.group + j) * e.bits;
                    let code = (blob[lane / 8] >> (lane % 8)) & ((1 << e.bits) - 1);
                    sum += rotated[g * e.group + j] * self.codebook[cb_start + code as usize];
                }
                *out += norm * sum;
            }
        }
        ensure!(
            result.iter().all(|v| v.is_finite()),
            "nonfinite packed product"
        );
        Ok(result)
    }
    /// Decode one CQ row without expanding the matrix. Used by the original tied
    /// semantic table and Engram lookups. Rejects non-CQ records, invalid row IDs
    /// and nonfinite group norms. Returns an owned FP32 row; archive bytes stay borrowed.
    pub fn cq_row(&self, index: usize, row: usize) -> Result<Vec<f32>> {
        let blob = self.blob(index)?;
        let e = self
            .entries
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("missing CQ row record"))?;
        ensure!(
            e.dtype == 3 && e.shape.len() == 2 && row < e.shape[0],
            "invalid CQ row identity"
        );
        let cols = e.shape[1];
        if let Some(values) = self.restored.as_ref().and_then(|m| m.get(&index)) {
            return Ok(values[row * cols..(row + 1) * cols].to_vec());
        }
        self.decode_cq_row(index, blob, row)
    }
    fn decode_cq_row(&self, index: usize, blob: &[u8], row: usize) -> Result<Vec<f32>> {
        let e = &self.entries[index];
        let cols = e.shape[1];
        let padded = cols.div_ceil(128) * 128;
        let codes = e.shape[0] * padded * e.bits / 8;
        let cb = if e.bits == 2 { 0 } else { 12 };
        let mut result = Vec::with_capacity(padded);
        for g in 0..padded / 128 {
            let at = codes + 2 * (row * (padded / 128) + g);
            let scale = half(u16::from_le_bytes([blob[at], blob[at + 1]]));
            ensure!(scale.is_finite() && scale >= 0., "invalid CQ row norm");
            let mut v = vec![0.; 128];
            for (j, x) in v.iter_mut().enumerate() {
                let bit = (row * padded + g * 128 + j) * e.bits;
                let code = (blob[bit / 8] >> (bit % 8)) & ((1 << e.bits) - 1);
                *x = self.codebook[cb + code as usize] * scale;
            }
            let mut h = 1;
            while h < 128 {
                for start in (0..128).step_by(h * 2) {
                    for j in start..start + h {
                        let (a, b) = (v[j], v[j + h]);
                        v[j] = a + b;
                        v[j + h] = a - b;
                    }
                }
                h *= 2;
            }
            result.extend(v.into_iter().map(|x| x / 128f32.sqrt()));
        }
        result.truncate(cols);
        ensure!(
            result.iter().all(|v| v.is_finite()),
            "nonfinite decoded CQ row"
        );
        Ok(result)
    }
    /// Encode one complete CQ matrix using the original H128/codebook/FP16 rules.
    ///
    /// Input uses stored output-input order, including only unpadded columns.
    /// The normalized Sylvester matrix uses the pinned FP32 constants. Midpoint
    /// ties choose the lower code, as in the pinned stock quantizer. Host reduction
    /// ordering is explicit; independent codec receipts must bind actual studies.
    /// This function does not mutate the archive or imply differentiability.
    ///
    /// # Errors
    /// Rejects invalid record identity, non-CQ/unsupported layout, wrong input
    /// extent, nonfinite input/arithmetic, or norms outside finite FP16 range.
    pub fn quantize_cq(&self, index: usize, values: &[f32]) -> Result<CqEncoding> {
        self.blob(index)?;
        let e = &self.entries[index];
        ensure!(e.dtype == 3 && e.shape.len() == 2, "not a CQ matrix");
        let (rows, cols) = (e.shape[0], e.shape[1]);
        ensure!(
            values.len() == rows * cols && values.iter().all(|v| v.is_finite()),
            "invalid CQ master values"
        );
        let padded = cols.div_ceil(128) * 128;
        let groups = padded / 128;
        let code_bytes = rows * padded * e.bits / 8;
        let mut payload = vec![0u8; e.bytes];
        let cb = if e.bits == 2 { 0 } else { 12 };
        let levels = 1usize << e.bits;
        let codebook = &self.codebook[cb..cb + levels];
        ensure!(
            codebook.windows(2).all(|v| v[0] < v[1]),
            "unsorted CQ codebook"
        );
        let midpoints: Vec<_> = codebook.windows(2).map(|v| (v[0] + v[1]) * 0.5).collect();
        let mut margin = f32::INFINITY;
        for row in 0..rows {
            for group in 0..groups {
                let mut rotated = [0f32; 128];
                for (j, out) in rotated.iter_mut().enumerate() {
                    // Dense normalized H128 mirrors the pinned stock codec.
                    for k in 0..128 {
                        let col = group * 128 + k;
                        if col < cols {
                            let sign = if (j & k).count_ones() % 2 == 0 {
                                1.
                            } else {
                                -1.
                            };
                            *out += values[row * cols + col] * (sign / 128f32.sqrt());
                        }
                    }
                }
                let norm = rotated.iter().map(|v| v * v).sum::<f32>().sqrt();
                ensure!(norm.is_finite(), "CQ norm overflow");
                let stored = burn::tensor::f16::from_f32(norm);
                ensure!(stored.is_finite(), "CQ FP16 norm overflow");
                let at = code_bytes + 2 * (row * groups + group);
                payload[at..at + 2].copy_from_slice(&stored.to_bits().to_le_bytes());
                for (j, value) in rotated.iter().enumerate() {
                    let normalized = value / norm.max(1e-30);
                    let code = midpoints.partition_point(|m| *m < normalized);
                    for midpoint in &midpoints {
                        margin = margin.min((normalized - midpoint).abs());
                    }
                    let bit = (row * padded + group * 128 + j) * e.bits;
                    payload[bit / 8] |= (code as u8) << (bit % 8);
                }
            }
        }
        self.cq_encoding(index, payload, Some(margin))
    }
    /// Replace only the original CQ group scales; preserve every original code.
    ///
    /// # Errors
    /// Rejects invalid/non-CQ records, wrong scale count, negative or nonfinite
    /// scales, and FP16 overflow. Zero and representable FP16 underflow are allowed.
    pub fn scale_cq(&self, index: usize, scales: &[f32]) -> Result<CqEncoding> {
        let mut payload = self.blob(index)?.to_vec();
        let e = &self.entries[index];
        ensure!(e.dtype == 3 && e.shape.len() == 2, "not a CQ matrix");
        let padded = e.shape[1].div_ceil(128) * 128;
        let n = e.shape[0] * padded / 128;
        ensure!(scales.len() == n, "CQ scale extent differs");
        let at = e.shape[0] * padded * e.bits / 8;
        for (i, &scale) in scales.iter().enumerate() {
            ensure!(scale.is_finite() && scale >= 0., "invalid CQ scale");
            let value = burn::tensor::f16::from_f32(scale);
            ensure!(value.is_finite(), "CQ FP16 scale overflow");
            payload[at + i * 2..at + i * 2 + 2].copy_from_slice(&value.to_bits().to_le_bytes());
        }
        self.cq_encoding(index, payload, None)
    }
    /// Decode one CQ record at unit group norm over its full padded width.
    ///
    /// [`Archive::inspect_cq`] truncates each decoded row to the record's declared
    /// column count. The group each element's scale belongs to is defined over the
    /// padded width, so a per-group derivative needs the padded matrix. This
    /// mirrors the real decode: inverse Hadamard of the codebook values, divided by
    /// `sqrt(128)`, with every group norm set to one.
    ///
    /// # Errors
    /// Rejects a non-CQ record, a code extent that differs from the padded record,
    /// or a nonfinite result.
    pub fn unit_padded_cq(&self, index: usize) -> Result<Vec<f32>> {
        let e = &self.entries[index];
        ensure!(e.dtype == 3 && e.shape.len() == 2, "not a CQ matrix");
        let [rows, cols] = [e.shape[0], e.shape[1]];
        let padded = cols.div_ceil(128) * 128;
        let blob = self.blob(index)?;
        let book = if e.bits == 2 { 0 } else { 12 };
        let mut out = Vec::with_capacity(rows * padded);
        for row in 0..rows {
            for group in 0..padded / 128 {
                let mut v = vec![0f32; 128];
                for (j, x) in v.iter_mut().enumerate() {
                    let bit = (row * padded + group * 128 + j) * e.bits;
                    let code = (blob[bit / 8] >> (bit % 8)) & ((1 << e.bits) - 1);
                    *x = self.codebook[book + code as usize];
                }
                let mut h = 1;
                while h < 128 {
                    for start in (0..128).step_by(h * 2) {
                        for j in start..start + h {
                            let (a, b) = (v[j], v[j + h]);
                            v[j] = a + b;
                            v[j + h] = a - b;
                        }
                    }
                    h *= 2;
                }
                out.extend(v.into_iter().map(|x| x / 128f32.sqrt()));
            }
        }
        ensure!(
            out.len() == rows * padded && out.iter().all(|v| v.is_finite()),
            "invalid padded CQ direction"
        );
        Ok(out)
    }
    /// Inspect the original record with the same decoder used for trained records.
    ///
    /// # Errors
    /// Rejects invalid/non-CQ records and malformed scales or decoded arithmetic.
    pub fn inspect_cq(&self, index: usize) -> Result<CqEncoding> {
        self.cq_encoding(index, self.blob(index)?.to_vec(), None)
    }
    fn cq_encoding(
        &self,
        index: usize,
        payload: Vec<u8>,
        margin: Option<f32>,
    ) -> Result<CqEncoding> {
        let e = &self.entries[index];
        ensure!(e.dtype == 3 && e.shape.len() == 2, "not a CQ matrix");
        let padded = e.shape[1].div_ceil(128) * 128;
        let n = e.shape[0] * padded;
        let at = n * e.bits / 8;
        let mut values = Vec::with_capacity(e.shape[0] * e.shape[1]);
        for row in 0..e.shape[0] {
            values.extend(self.decode_cq_row(index, &payload, row)?);
        }
        let scales = payload[at..]
            .chunks_exact(2)
            .map(|b| half(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let codes = (0..n)
            .map(|i| (payload[i * e.bits / 8] >> (i * e.bits % 8)) & ((1 << e.bits) - 1))
            .collect();
        Ok(CqEncoding {
            record: index,
            payload,
            values,
            scales,
            codes,
            boundary_margin: margin,
        })
    }
}

/// Semantic SentencePiece BPE vocabulary carried by Mirage's RAW archive entry.
/// Its 8,203 pieces are distinct from the OCR reader's character alphabet.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vocabulary {
    /// Surface pieces, including control markers.
    pub pieces: Vec<String>,
    /// Piece types from the archive.
    pub types: Vec<u8>,
    /// EOS token ID.
    pub eos: usize,
    /// BOS token ID.
    pub bos: usize,
    /// Unknown token ID.
    pub unknown: usize,
}
impl Vocabulary {
    /// Output-token mask for one proposal set. Unoccupied reference tokens and
    /// language markers are excluded. IDs remain in original proposal order.
    pub fn generation_mask(&self, refs: &[usize]) -> Result<Vec<bool>> {
        ensure!(
            refs.iter().all(|r| (8203..8299).contains(r)),
            "invalid region reference ID"
        );
        let mut allowed = vec![true; 8299];
        for (i, p) in self.pieces.iter().enumerate() {
            if p.starts_with("<|") && p.ends_with("|>") && p.len() == 6 {
                allowed[i] = false;
            }
        }
        allowed[8203..].fill(false);
        for &r in refs {
            allowed[r] = true;
        }
        Ok(allowed)
    }
    /// Decode the actual Mirage tokenizer attachment (entry 805).
    pub fn from_archive(archive: &Archive<'_>) -> Result<Self> {
        let b = archive.blob(805)?;
        ensure!(
            hex::encode(Sha256::digest(b)) == SEMANTIC_VOCAB_SHA256,
            "semantic tokenizer identity mismatch"
        );
        ensure!(b.len() >= 24, "short tokenizer");
        let n = u32le(b, 0);
        ensure!(
            n == 8203 && b[20] == 0 && b[21] == 1,
            "unsupported tokenizer contract"
        );
        let mut at = 24;
        let mut pieces = Vec::new();
        let mut types = Vec::new();
        for _ in 0..n {
            ensure!(at + 7 <= b.len(), "truncated piece");
            let typ = b[at + 4];
            let len = u16::from_le_bytes([b[at + 5], b[at + 6]]) as usize;
            at += 7;
            ensure!(at + len <= b.len(), "truncated surface");
            pieces.push(std::str::from_utf8(&b[at..at + len])?.to_owned());
            types.push(typ);
            at += len;
        }
        ensure!(at == b.len(), "trailing tokenizer bytes");
        Ok(Self {
            pieces,
            types,
            eos: u32le(b, 8),
            bos: u32le(b, 12),
            unknown: u32le(b, 16),
        })
    }
    /// Find an exact piece, such as a language marker.
    pub fn id(&self, piece: &str) -> Result<usize> {
        self.pieces
            .iter()
            .position(|p| p == piece)
            .ok_or_else(|| anyhow::anyhow!("unknown token piece {piece}"))
    }
    /// Decode piece IDs and byte fallback, preserving visible special tokens.
    /// Region references use the original `<objN>` and `<txtN>` surfaces.
    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut out = String::new();
        let mut bytes = Vec::new();
        for &id in ids {
            ensure!(id < 8299, "token outside vocabulary");
            if id < 8203 && self.types[id] == 4 {
                let p = &self.pieces[id];
                bytes.push(u8::from_str_radix(&p[3..5], 16)?);
                continue;
            }
            if !bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&bytes));
                bytes.clear();
            }
            if id >= 8203 {
                let k = id - 8203;
                out.push_str(&if k < 64 {
                    format!("<obj{k}>")
                } else {
                    format!("<txt{}>", k - 64)
                });
            } else {
                out.push_str(&self.pieces[id].replace('▁', " "));
            }
        }
        out.push_str(&String::from_utf8_lossy(&bytes));
        Ok(out)
    }
    /// Encode text using the released no-dummy-prefix, byte-fallback BPE rule.
    /// Adjacent known pairs merge by lowest piece ID. User markers stay whole.
    pub fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let lookup: std::collections::BTreeMap<&str, usize> = self
            .pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.as_str(), i))
            .collect();
        let escaped = text.replace(' ', "▁");
        let mut at = 0;
        let mut output = Vec::new();
        while at < escaped.len() {
            if let Some((id, p)) = self
                .pieces
                .iter()
                .enumerate()
                .filter(|(i, _)| self.types[*i] == 3)
                .find(|(_, p)| escaped[at..].starts_with(p.as_str()))
            {
                output.push(id);
                at += p.len();
                continue;
            }
            let start = at;
            at += escaped[at..]
                .chars()
                .next()
                .ok_or_else(|| anyhow::anyhow!("empty symbol"))?
                .len_utf8();
            while at < escaped.len()
                && !self
                    .pieces
                    .iter()
                    .enumerate()
                    .any(|(i, p)| self.types[i] == 3 && escaped[at..].starts_with(p))
            {
                at += escaped[at..]
                    .chars()
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("empty symbol"))?
                    .len_utf8();
            }
            let mut syms: Vec<String> = escaped[start..at].chars().map(|c| c.to_string()).collect();
            loop {
                let best = syms
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, w)| {
                        lookup
                            .get(format!("{}{}", w[0], w[1]).as_str())
                            .map(|id| (*id, i))
                    })
                    .min();
                if let Some((_, i)) = best {
                    let right = syms.remove(i + 1);
                    syms[i].push_str(&right);
                } else {
                    break;
                }
            }
            for s in syms {
                if let Some(id) = lookup.get(s.as_str()) {
                    output.push(*id);
                } else {
                    for b in s.bytes() {
                        output.push(self.id(&format!("<0x{b:02X}>"))?);
                    }
                }
            }
        }
        Ok(output)
    }
}

mod decoder;
mod incremental;
mod weights;
pub use weights::{RestorationReceipt, TensorBinding, VisualWeights, tensor_bindings};
mod routed;
mod session;
pub use decoder::CrossMemory;
pub use session::Session;

impl Archive<'_> {
    pub(crate) fn float_record(&self, index: usize, shape: &[usize]) -> Result<Vec<f32>> {
        let entry = self
            .entries
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("missing float record"))?;
        ensure!(
            entry.shape == shape && [1, 2].contains(&entry.dtype),
            "float record layout differs"
        );
        let blob = self.blob(index)?;
        if let Some(values) = self.restored.as_ref().and_then(|m| m.get(&index)) {
            return Ok(values.clone());
        }
        let values: Vec<f32> = if entry.dtype == 1 {
            blob.chunks_exact(2)
                .map(|b| half(u16::from_le_bytes([b[0], b[1]])))
                .collect()
        } else {
            blob.chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite float record"
        );
        Ok(values)
    }

    /// Execute one original decoder cross-attention residual subgraph.
    ///
    /// `input` is the pre-cross-attention hidden vector `[512]`. `memory` is
    /// row-major `[M,512]`, `1 <= M <= 352`. `valid` masks rows. The returned
    /// `[512]` includes the original skip, cross RMS normalization, eight-head
    /// attention, sigmoid channel gate, output projection and residual gate.
    /// All five projection matrices are read directly from genuine packed CQ2
    /// records `239 + 10*layer .. 244 + 10*layer`. Normalization and residual
    /// gates use the adjacent original FP16 records. No CQ matrix is expanded.
    ///
    /// This bounded implementation recomputes memory K/V on each call. Its FP32
    /// activation buffers hold `M*(384+512)` values, plus query/output scratch.
    /// It does not implement official activation or KV quantization, the other
    /// decoder blocks, a whole compact model, or adapted-weight requantization.
    pub fn cross_attention(
        &self,
        layer: usize,
        input: &[f32],
        memory: &[f32],
        valid: &[bool],
    ) -> Result<Vec<f32>> {
        ensure!(
            layer < 8
                && input.len() == 512
                && !valid.is_empty()
                && valid.len() <= 352
                && memory.len() == valid.len() * 512
                && valid.iter().any(|v| *v),
            "invalid packed cross-attention shape"
        );
        ensure!(
            input.iter().chain(memory).all(|v| v.is_finite()),
            "nonfinite cross-attention input"
        );
        self.prepare_cross_memory(layer, memory, valid)?
            .execute(input)
    }
}

/// Machine-readable facts about an original-format compact archive.
///
/// This reports format structure, logical tensor ownership and the compiled
/// support status. It does not execute the model and does not claim task
/// quality. When `original` is supplied it also verifies the directory and
/// reports the records whose payload differs; the caller remains responsible
/// for requiring a composition receipt before adapted arithmetic.
///
/// # Errors
/// Rejects malformed archives, a changed tokenizer identity, a different
/// original directory or an invalid base archive.
pub fn inspect_archive(data: &[u8], original: Option<&[u8]>) -> Result<serde_json::Value> {
    let archive = Archive::parse(data)?;
    let vocabulary = Vocabulary::from_archive(&archive)?;
    let charset = crate::reader::charset_from_archive(data)?;
    let bindings = weights::tensor_bindings()?;
    let mut dtype_counts = std::collections::BTreeMap::new();
    for entry in &archive.entries {
        *dtype_counts
            .entry(entry.dtype.to_string())
            .or_insert(0usize) += 1;
    }
    let records = bindings
        .iter()
        .map(|binding| {
            let entry = &archive.entries[binding.record];
            serde_json::json!({
                "tensor": binding.tensor,
                "record": binding.record,
                "stored_shape": entry.shape,
                "logical_transpose": binding.transpose,
                "dtype": entry.dtype,
                "bytes": entry.bytes,
                "values": entry.shape.iter().product::<usize>(),
            })
        })
        .collect::<Vec<_>>();
    // The selected shared group is exactly the 18 neck/head tensors, not every
    // tensor whose logical name happens to start with `dense/` (the prototype
    // and coefficient heads share that prefix).
    let dense_names = crate::neck::parameter_shapes()
        .into_iter()
        .map(|(name, _)| name)
        .collect::<std::collections::BTreeSet<_>>();
    let dense = bindings
        .iter()
        .filter(|binding| dense_names.contains(binding.tensor.as_str()))
        .collect::<Vec<_>>();
    let mut dense_records = dense
        .iter()
        .map(|binding| binding.record)
        .collect::<Vec<_>>();
    dense_records.sort_unstable();
    let dense_values = dense
        .iter()
        .map(|binding| binding.shape.iter().product::<usize>())
        .sum::<usize>();
    let mut changed = Vec::new();
    if let Some(original) = original {
        let base = Archive::parse(original)?;
        ensure!(
            base.entries == archive.entries && original.len() == data.len(),
            "compact archive directory differs from original"
        );
        for index in 0..archive.entries.len() {
            if base.blob(index)? != archive.blob(index)? {
                changed.push(index);
            }
        }
    }
    Ok(serde_json::json!({
        "schema_version": 1,
        "format": "cactus-original",
        "archive_sha256": crate::semantic::paramend_sha256(data),
        "bytes": data.len(),
        "records": archive.entries.len(),
        "codebook_entries": 28,
        "dtype_counts": dtype_counts,
        "tensor_bindings": records,
        "dense_group": {
            "name": "original 18-tensor neck/head",
            "records": dense_records,
            "parameter_values": dense_values,
        },
        "vocabulary": {
            "pieces": vocabulary.pieces.len(),
            "eos": vocabulary.eos,
            "bos": vocabulary.bos,
            "unknown": vocabulary.unknown,
        },
        "reader_charset_classes": charset.chars().count(),
        "changed_records": if original.is_some() { Some(changed) } else { None },
        "support": {
            "scope": "declared implementation status, not a task-quality measurement",
            "native_cpu_compact": "supported",
            "native_cpu_fp32": "supported",
            "wasi_compact": "historically executed; host-dependent",
            "browser_compact": "reported separately by the browser build and execution receipt",
            "onnx_fp32_detection_text": "supported as a separately exported package",
            "official_kv8_activation_precision": "unverified",
            "compact_native_learning": "experimental, bounded evidence",
            "full_encoder_gpu_backward": "failed historical numerical gate; not supported",
        },
    }))
}

#[cfg(test)]
mod robustness {
    use super::*;
    fn fixture() -> Vec<u8> {
        let mut b = vec![0; 386];
        b[..4].copy_from_slice(&0x05e12a84u32.to_le_bytes());
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        b[8..12].copy_from_slice(&28u32.to_le_bytes());
        let t = 308;
        b[t] = 3;
        b[t + 1] = 2;
        b[t + 4..t + 8].copy_from_slice(&1u32.to_le_bytes());
        b[t + 8..t + 12].copy_from_slice(&128u32.to_le_bytes());
        b[t + 20..t + 28].copy_from_slice(&352u64.to_le_bytes());
        b[t + 28..t + 36].copy_from_slice(&34u64.to_le_bytes());
        b[t + 36..t + 40].copy_from_slice(&128u32.to_le_bytes());
        b[t + 40..t + 44].copy_from_slice(&2u32.to_le_bytes());
        b[384..386].copy_from_slice(&0x3c00u16.to_le_bytes());
        b
    }
    #[test]
    fn cq_training_preserves_codes_and_rejects_bad_scales() -> Result<()> {
        let mut data = fixture();
        for (i, value) in [-0.15f32, -0.04, 0.04, 0.15].iter().enumerate() {
            data[196 + i * 4..200 + i * 4].copy_from_slice(&value.to_le_bytes());
        }
        let archive = Archive::parse(&data)?;
        let original = archive.inspect_cq(0)?;
        let same = archive.scale_cq(0, &original.scales)?;
        assert_eq!(same.payload, archive.blob(0)?);
        let scaled = archive.scale_cq(0, &[2.])?;
        assert_eq!(scaled.codes, original.codes);
        assert!(
            scaled
                .values
                .iter()
                .zip(&original.values)
                .all(|(a, b)| *a == 2. * b)
        );
        for bad in [
            vec![],
            vec![-1.],
            vec![f32::NAN],
            vec![f32::INFINITY],
            vec![1e10],
        ] {
            assert!(archive.scale_cq(0, &bad).is_err());
        }
        assert!(archive.quantize_cq(0, &[0.; 127]).is_err());
        assert!(archive.quantize_cq(0, &[f32::NAN; 128]).is_err());
        assert!(archive.quantize_cq(1, &[0.; 128]).is_err());
        let zero = archive.quantize_cq(0, &[0.; 128])?;
        assert_eq!(zero.scales, vec![0.]);
        assert!(zero.values.iter().all(|v| *v == 0.));
        Ok(())
    }
    #[test]
    #[ignore = "external asset: cq_master_input"]
    fn real_archive_requantization_reproduces_the_original_bytes() -> Result<()> {
        // The synthetic fixture above carries an artificial, unsorted codebook, so it
        // cannot exercise the nearest-code quantizer. This property is only meaningful
        // on a genuine archive, and it is the property that makes "untrained
        // requantization is byte-identical" a usable control: encoding the ORIGINAL
        // FP32 master values with this codec must reproduce the shipped archive bytes
        // exactly, and must report a boundary margin while doing it.
        //
        // Note what is deliberately NOT asserted: re-encoding the DEQUANTIZED values is
        // not a fixed point. Dequantized values already sit on codebook entries, and
        // the group norm they imply differs from the master norm, so iterating the
        // quantizer walks the scales. That is expected, not a defect, and a test that
        // demanded otherwise would be asserting the wrong property.
        let archive_asset = crate::test_support::load_verified_bytes("canonical_archive")?;
        let input_asset = crate::test_support::load_verified_bytes("cq_master_input")?;
        let bytes = archive_asset.bytes.clone();
        let input = std::str::from_utf8(&input_asset.bytes)
            .map_err(|error| anyhow::anyhow!("master input is not UTF-8: {error}"))?
            .to_owned();
        #[derive(serde::Deserialize)]
        struct Master {
            record: usize,
            values: Vec<f32>,
        }
        let master: Master = serde_json::from_str(&input)?;
        let archive = Archive::parse(&bytes)?;
        let shipped = archive.inspect_cq(master.record)?;
        let encoded = archive.quantize_cq(master.record, &master.values)?;
        assert_eq!(
            encoded.payload, shipped.payload,
            "encoding the original master values must reproduce the shipped record"
        );
        assert_eq!(encoded.codes, shipped.codes);
        assert_eq!(encoded.scales, shipped.scales);
        let margin = encoded
            .boundary_margin
            .ok_or_else(|| anyhow::anyhow!("quantize_cq must report a boundary margin"))?;
        assert!(margin.is_finite() && margin >= 0., "margin {margin}");
        let cases = crate::test_support::case_ids(&["master_record_requantization"]);
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: "master.real_archive_requantization_reproduces_the_original_bytes".to_owned(),
            fixture_ids: vec!["canonical_archive".to_owned(), "cq_master_input".to_owned()],
            fixture_sha256: crate::test_support::BTreeMap::from([
                ("canonical_archive".to_owned(), archive_asset.sha256.clone()),
                ("cq_master_input".to_owned(), input_asset.sha256.clone()),
            ]),
            comparator: "exact_bytes".to_owned(),
            precision: "mixed".to_owned(),
            tolerances: serde_json::json!({"payload_bytes": "exact", "boundary_margin_min": 0.0}),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: 5,
            comparison_count: 5,
        })?;
        Ok(())
    }
    #[test]
    fn restoration_checks_payload_and_arithmetic() -> Result<()> {
        use std::{collections::BTreeMap, sync::Arc};
        let data = fixture();
        let mut mutated = Archive::parse(&data)?;
        mutated.entries[0].shape = vec![usize::MAX, usize::MAX];
        assert!(
            mutated
                .with_restored_records(Arc::new(BTreeMap::from([(0, vec![1.; 128])])))
                .is_err()
        );
        for (key, values) in [
            (1, vec![1.; 128]),
            (0, vec![1.; 127]),
            (0, vec![f32::NAN; 128]),
        ] {
            assert!(
                Archive::parse(&data)?
                    .with_restored_records(Arc::new(BTreeMap::from([(key, values)])))
                    .is_err()
            );
        }
        let a = Archive::parse(&data)?
            .with_restored_records(Arc::new(BTreeMap::from([(0, vec![2.; 128])])))?;
        assert_eq!(a.cq_row(0, 0)?, vec![2.; 128]);
        assert_eq!(a.matvec(0, &[3.; 128])?, vec![768.]);
        assert!(a.matvec(0, &[f32::MAX; 128]).is_err());
        assert!(a.matvec_rows(0, &[1.; 128], 1, Some(1)).is_err());
        assert!(a.cq_row(0, 1).is_err());
        assert_eq!(Archive::parse(&data)?.matvec(0, &[3.; 128])?, vec![0.]);
        Ok(())
    }
    #[test]
    fn malformed_extents_and_metadata_fail_without_panics() -> Result<()> {
        let good = fixture();
        let mut overflowing = good.clone();
        overflowing[196..200].copy_from_slice(&f32::MAX.to_le_bytes());
        assert!(Archive::parse(&overflowing)?.cq_row(0, 0).is_err());
        for scale in [0xbc00u16, 0x7c00, 0x7e00] {
            let mut bad = good.clone();
            bad[384..386].copy_from_slice(&scale.to_le_bytes());
            let archive = Archive::parse(&bad)?;
            assert!(archive.cq_row(0, 0).is_err());
            assert!(archive.matvec(0, &[1.; 128]).is_err());
        }
        assert!(Archive::parse(&good)?.cq_row(0, 0).is_ok());
        for n in 0..good.len() {
            assert!(Archive::parse(&good[..n]).is_err());
        }
        for (at, value) in [(308, 9), (309, 5), (344, 0), (348, 8)] {
            let mut b = good.clone();
            b[at] = value;
            assert!(Archive::parse(&b).is_err());
        }
        let mut b = good.clone();
        b[328..336].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Archive::parse(&b).is_err());
        let mut b = good.clone();
        b[312..328].fill(255);
        b[309] = 4;
        assert!(Archive::parse(&b).is_err());
        let mut a = Archive::parse(&good)?;
        a.entries[0].group = 0;
        assert!(a.matvec(0, &[0.; 128]).is_err());
        assert!(a.cq_row(0, 0).is_err());
        a.entries[0].offset = usize::MAX;
        assert!(a.blob(0).is_err());
        Ok(())
    }
    #[test]
    fn duplicate_payload_records_are_rejected() {
        let good = fixture();
        let mut b = good[..352].to_vec();
        b.extend_from_slice(&good[308..352]);
        b.extend_from_slice(&good[352..]);
        b[4..8].copy_from_slice(&2u32.to_le_bytes());
        for t in [308, 352] {
            b[t + 20..t + 28].copy_from_slice(&396u64.to_le_bytes());
        }
        assert!(Archive::parse(&b).is_err());
    }
}
