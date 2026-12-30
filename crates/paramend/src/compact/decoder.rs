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
//! Connected original decoder execution. FP32 activations are explicit.
use super::*;

pub(super) fn norm(x: &mut [f32], scale: &[f32]) {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6).sqrt();
    for (v, s) in x.iter_mut().zip(scale) {
        *v = *v / rms * (1. + s);
    }
}
pub(super) fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}
pub(super) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x {
        *v /= sum;
    }
}
/// Immutable, archive-bound cross-attention K/V projections.
///
/// Construct a new object for each changed image, memory, layer or archive. There
/// is no global cache or caller-provided cache key. Borrowing the archive prevents
/// weight replacement while this object is live. Storage is `M*896*4` bytes plus
/// validity and original floating controls. K/V are FP32, not official 8-bit KV.
#[derive(Clone)]
pub struct CrossMemory<'m, 'a> {
    archive: &'m Archive<'a>,
    base: usize,
    valid: Vec<bool>,
    keys: Vec<f32>,
    values: Vec<f32>,
    scale: Vec<f32>,
    qscale: Vec<f32>,
    postscale: Vec<f32>,
    residual: f32,
}
impl CrossMemory<'_, '_> {
    /// Retained K/V activation payload, excluding vector headers and controls.
    pub fn kv_bytes(&self) -> usize {
        (self.keys.len() + self.values.len()) * 4
    }
    /// Execute one query using prepared memory. No memory projections run here.
    /// Small query/score/output vectors are allocated on each call.
    pub fn execute(&self, input: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            input.len() == 512 && input.iter().all(|v| v.is_finite()),
            "invalid cross query"
        );
        let mut xc = input.to_vec();
        norm(&mut xc, &self.scale);
        let mut q = self.archive.matvec(self.base + 1, &xc)?;
        for h in q.chunks_exact_mut(48) {
            norm(h, &self.qscale);
        }
        let mut attended = vec![0.; 512];
        let mut scores = vec![0.; self.valid.len()];
        for h in 0..8 {
            for (i, score) in scores.iter_mut().enumerate() {
                *score = if self.valid[i] {
                    (0..48)
                        .map(|j| q[h * 48 + j] * self.keys[i * 384 + h * 48 + j])
                        .sum::<f32>()
                        / 48f32.sqrt()
                } else {
                    f32::NEG_INFINITY
                };
            }
            softmax(&mut scores);
            for (i, score) in scores.iter().enumerate() {
                for j in 0..64 {
                    attended[h * 64 + j] += score * self.values[i * 512 + h * 64 + j];
                }
            }
        }
        let gate = self.archive.matvec(self.base + 4, &xc)?;
        for (v, g) in attended.iter_mut().zip(gate) {
            *v *= sigmoid(g);
        }
        let mut out = self.archive.matvec(self.base + 5, &attended)?;
        norm(&mut out, &self.postscale);
        for (v, skip) in out.iter_mut().zip(input) {
            *v = skip + sigmoid(self.residual) * *v;
        }
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "nonfinite packed cross output"
        );
        Ok(out)
    }
}
impl<'a> Archive<'a> {
    /// Project immutable image/region memory once for repeated cross queries.
    /// Uses original CQ2 matrices and FP16 normalization/gates at the given layer.
    pub fn prepare_cross_memory(
        &self,
        layer: usize,
        memory: &[f32],
        valid: &[bool],
    ) -> Result<CrossMemory<'_, 'a>> {
        ensure!(
            layer < 8
                && !valid.is_empty()
                && valid.len() <= 352
                && memory.len() == valid.len() * 512
                && valid.iter().any(|v| *v)
                && memory.iter().all(|v| v.is_finite()),
            "invalid cross memory"
        );
        let base = 238 + 10 * layer;
        for (off, rows) in [(1, 384), (2, 384), (3, 512), (4, 512), (5, 512)] {
            let e = self
                .entries
                .get(base + off)
                .ok_or_else(|| anyhow::anyhow!("missing cross projection"))?;
            ensure!(
                e.dtype == 3 && e.bits == 2 && e.shape == [rows, 512],
                "cross projection mapping differs"
            );
        }
        let kscale = self.float_record(base + 7, &[48])?;
        let mut keys = Vec::with_capacity(valid.len() * 384);
        let mut values = Vec::with_capacity(valid.len() * 512);
        for row in memory.chunks_exact(512) {
            let mut k = self.matvec(base + 2, row)?;
            for h in k.chunks_exact_mut(48) {
                norm(h, &kscale);
            }
            keys.extend(k);
            values.extend(self.matvec(base + 3, row)?);
        }
        Ok(CrossMemory {
            archive: self,
            base,
            valid: valid.to_vec(),
            keys,
            values,
            scale: self.float_record(base, &[512])?,
            qscale: self.float_record(base + 6, &[48])?,
            postscale: self.float_record(base + 8, &[512])?,
            residual: self.float_record(base + 9, &[1])?[0],
        })
    }
    /// Execute a complete original block at a layer without Engram (0,1,2,4,5,6).
    ///
    /// Input/output is row-major `[T,512]`, with `1 <= T <= 1536`. The subgraph
    /// contains causal grouped-query self-attention, original three raw taps,
    /// rotary positions, cross-attention, all learned Kronecker transforms,
    /// conditional scaling, norms and residuals. Ten matrices remain packed CQ2;
    /// other controls retain original FP16/FP32 storage. No matrix is expanded.
    /// This is the block inside mHC routing, not a complete routed decoder layer.
    /// Engram layers are rejected. KV/activations are FP32. Scratch grows with
    /// sequence length; cross K/V are projected once per call and reused for T.
    pub fn decoder_block(
        &self,
        layer: usize,
        input: &[f32],
        memory: &[f32],
        valid: &[bool],
    ) -> Result<Vec<f32>> {
        ensure!(
            layer != 3 && layer != 7,
            "Engram layer requires token history"
        );
        self.block_inner(layer, input, memory, valid)
    }
    pub(super) fn block_inner(
        &self,
        layer: usize,
        input: &[f32],
        memory: &[f32],
        valid: &[bool],
    ) -> Result<Vec<f32>> {
        ensure!(
            layer < 8
                && !input.is_empty()
                && input.len().is_multiple_of(512)
                && input.len() / 512 <= 1536
                && input.iter().all(|v| v.is_finite()),
            "invalid block input or Engram layer"
        );
        let b = 1 + 27 * layer;
        for (offset, rows) in [(1, 384), (2, 96), (3, 128), (9, 512), (10, 512)] {
            let entry = self
                .entries
                .get(b + offset)
                .ok_or_else(|| anyhow::anyhow!("missing self projection"))?;
            ensure!(
                entry.dtype == 3 && entry.bits == 2 && entry.shape == [rows, 512],
                "self projection mapping differs"
            );
        }
        let t = input.len() / 512;
        let scale = self.float_record(b, &[512])?;
        let mut xn = input.to_vec();
        for row in xn.chunks_exact_mut(512) {
            norm(row, &scale);
        }
        let mut qkv = Vec::new();
        for (i, dim) in [(0, 384), (1, 96), (2, 128)] {
            let taps = self.float_record(b + 4 + i, &[3, dim])?;
            let raw: Vec<_> = xn
                .chunks_exact(512)
                .map(|row| self.matvec(b + 1 + i, row))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect();
            let mut out = vec![0.; t * dim];
            for pos in 0..t {
                for j in 0..3.min(pos + 1) {
                    for c in 0..dim {
                        out[pos * dim + c] += taps[j * dim + c] * raw[(pos - j) * dim + c];
                    }
                }
            }
            if i < 2 {
                let gain = self.float_record(b + 7 + i, &[48])?;
                for (pos, row) in out.chunks_exact_mut(dim).enumerate() {
                    for h in row.chunks_exact_mut(48) {
                        norm(h, &gain);
                        for j in 0..24 {
                            let angle = pos as f32 / 100000f32.powf((2 * j) as f32 / 48.);
                            let (sn, cs) = angle.sin_cos();
                            let (a, z) = (h[j], h[j + 24]);
                            h[j] = a * cs - z * sn;
                            h[j + 24] = z * cs + a * sn;
                        }
                    }
                }
            }
            qkv.push(out);
        }
        let post = self.float_record(b + 11, &[512])?;
        let residual = sigmoid(self.float_record(b + 12, &[1])?[0]);
        let cross = self.prepare_cross_memory(layer, memory, valid)?;
        let mut output = Vec::with_capacity(input.len());
        for pos in 0..t {
            let mut attended = vec![0.; 512];
            let mut scores = vec![0.; pos + 1];
            for h in 0..8 {
                for (i, score) in scores.iter_mut().enumerate() {
                    *score = (0..48)
                        .map(|j| qkv[0][pos * 384 + h * 48 + j] * qkv[1][i * 96 + (h / 4) * 48 + j])
                        .sum::<f32>()
                        / 48f32.sqrt();
                }
                softmax(&mut scores);
                for (i, score) in scores.iter().enumerate() {
                    for j in 0..64 {
                        attended[h * 64 + j] += score * qkv[2][i * 128 + (h / 4) * 64 + j];
                    }
                }
            }
            let gate = self.matvec(b + 9, &xn[pos * 512..(pos + 1) * 512])?;
            for (v, g) in attended.iter_mut().zip(gate) {
                *v *= sigmoid(g);
            }
            let mut x = self.matvec(b + 10, &attended)?;
            norm(&mut x, &post);
            for (v, skip) in x.iter_mut().zip(&input[pos * 512..(pos + 1) * 512]) {
                *v = skip + residual * *v;
            }
            let mut x = cross.execute(&x)?;
            let mut z = x.clone();
            norm(&mut z, &self.float_record(b + 13, &[512])?);
            let delta = self.kronecker_mlp(b, &z)?;
            for (v, d) in x.iter_mut().zip(delta) {
                *v += d;
            }
            output.extend(x);
        }
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "nonfinite block output"
        );
        Ok(output)
    }
    pub(super) fn kronecker_mlp(&self, b: usize, x: &[f32]) -> Result<Vec<f32>> {
        let diagonals = (14..19)
            .map(|i| self.float_record(b + i, &[512]))
            .collect::<Result<Vec<_>>>()?;
        let cv = self.float_record(b + 25, &[512, 8])?;
        let cu = self.float_record(b + 26, &[8, 512])?;
        let mut c: Vec<f32> = (0..8)
            .map(|j| (0..512).map(|i| x[i] * cv[i * 8 + j]).sum())
            .collect();
        softmax(&mut c);
        let cond: Vec<f32> = (0..512)
            .map(|j| 1. + (0..8).map(|i| c[i] * cu[i * 512 + j]).sum::<f32>())
            .collect();
        let kron = |z: &[f32], off| -> Result<Vec<f32>> {
            let a = self.float_record(b + off, &[16, 16])?;
            let bb = self.float_record(b + off + 1, &[32, 32])?;
            let mut tmp = vec![0.; 512];
            let mut out = vec![0.; 512];
            for i in 0..16 {
                for j in 0..32 {
                    tmp[i * 32 + j] = (0..16).map(|k| a[k * 16 + i] * z[k * 32 + j]).sum();
                }
            }
            for i in 0..16 {
                for j in 0..32 {
                    out[i * 32 + j] = (0..32).map(|k| tmp[i * 32 + k] * bb[k * 32 + j]).sum();
                }
            }
            Ok(out)
        };
        let permute = |z: Vec<f32>, record| -> Result<Vec<f32>> {
            let p = self.float_record(record, &[512])?;
            let mut seen = vec![false; 512];
            let mut out = Vec::with_capacity(512);
            for v in p {
                let i = v as usize;
                ensure!(
                    v >= 0. && v == i as f32 && i < 512 && !seen[i],
                    "invalid permutation"
                );
                seen[i] = true;
                out.push(z[i]);
            }
            Ok(out)
        };
        let z: Vec<_> = x.iter().zip(&diagonals[0]).map(|(v, d)| v * d).collect();
        let z = permute(kron(&z, 19)?, 226)?;
        // Original record order: d1,d2,b2,d3,d4.
        let z: Vec<_> = z
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let y = diagonals[1][i] * cond[i] * v + diagonals[2][i];
                y * sigmoid(y)
            })
            .collect();
        let z = permute(kron(&z, 21)?, 227)?;
        let z: Vec<_> = z.iter().zip(&diagonals[3]).map(|(v, d)| v * d).collect();
        Ok(kron(&z, 23)?
            .iter()
            .zip(&diagonals[4])
            .map(|(v, d)| v * d)
            .collect())
    }
}
