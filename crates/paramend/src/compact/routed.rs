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
//! Connected original decoder with FP32 activations and full-prefix execution.
use super::{
    Archive,
    decoder::{norm, sigmoid},
};
use anyhow::{Result, ensure};

impl Archive<'_> {
    /// Execute the original Engram at layer 3 or 7 over a complete causal prefix.
    /// Input is row-major `[tokens.len(),512]`. Tokens must be original IDs below
    /// 8299, and the prefix length must be 1..=1536. Uses actual CQ2 table rows,
    /// key/value projections, four dilation-3 taps and normalized similarity.
    /// Returns owned FP32 activations. No global cache or dense table is created.
    /// Fails on invalid tokens, shapes, site or record mapping.
    pub fn engram(&self, layer: usize, tokens: &[usize], input: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            [3, 7].contains(&layer)
                && !tokens.is_empty()
                && tokens.len() <= 1536
                && tokens.iter().all(|t| *t < 8299)
                && input.len() == tokens.len() * 512
                && input.iter().all(|x| x.is_finite()),
            "invalid Engram input"
        );
        let b = if layer == 3 { 228 } else { 232 };
        self.check_cq(b, &[73728, 128], 2)?;
        for i in 1..=2 {
            self.check_cq(b + i, &[512, 512], 2)?;
        }
        let taps = self.float_record(b + 3, &[4, 512])?;
        let mut raw: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        let mut out = input.to_vec();
        for pos in 0..tokens.len() {
            let mut e = vec![0.; 512];
            for (oi, order) in [2, 3].iter().enumerate() {
                for h in 0..2 {
                    if pos + 1 >= *order {
                        let id = (oi * 2 + h) * 18432
                            + crate::semantic_decoder::engram_index(tokens, pos, oi, *order, h);
                        e[(oi * 2 + h) * 128..(oi * 2 + h + 1) * 128]
                            .copy_from_slice(&self.cq_row(b, id)?);
                    }
                }
            }
            let mut key = self.matvec(b + 1, &e)?;
            let mut x = input[pos * 512..(pos + 1) * 512].to_vec();
            norm(&mut key, &[0.; 512]);
            norm(&mut x, &[0.; 512]);
            let alpha = sigmoid(x.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() / 512f32.sqrt());
            raw.push(self.matvec(b + 2, &e)?);
            for tap in 0..4 {
                if pos >= 3 * tap {
                    for j in 0..512 {
                        out[pos * 512 + j] += alpha * taps[tap * 512 + j] * raw[pos - 3 * tap][j];
                    }
                }
            }
        }
        ensure!(out.iter().all(|v| v.is_finite()), "nonfinite Engram output");
        Ok(out)
    }

    pub(super) fn check_cq(&self, index: usize, shape: &[usize], bits: usize) -> Result<()> {
        let e = self
            .entries
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("missing decoder record {index}"))?;
        ensure!(
            e.dtype == 3 && e.shape == shape && e.bits == bits,
            "decoder mapping differs at {index}"
        );
        Ok(())
    }

    /// Execute a complete original four-lane decoder layer. `lanes` is row-major
    /// `[T,4,512]` and tokens are the complete prefix. Applies CQ4 routing, twenty
    /// log-domain Sinkhorn iterations, original block and Engram at sites 3/7.
    /// Uses FP32 activations/KV; this is not official KV8 execution. Allocations
    /// grow with T. Rejects invalid dimensions, tokens and archive layouts.
    pub fn routed_layer(
        &self,
        layer: usize,
        tokens: &[usize],
        lanes: &[f32],
        memory: &[f32],
        valid: &[bool],
    ) -> Result<Vec<f32>> {
        self.route(layer, tokens, lanes, |u| {
            let input = if layer == 3 || layer == 7 {
                self.engram(layer, tokens, u)?
            } else {
                u.to_vec()
            };
            self.block_inner(layer, &input, memory, valid)
        })
    }

    pub(super) fn route(
        &self,
        layer: usize,
        tokens: &[usize],
        lanes: &[f32],
        block: impl FnOnce(&[f32]) -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        ensure!(
            layer < 8
                && !tokens.is_empty()
                && tokens.len() <= 1536
                && tokens.iter().all(|t| *t < 8299)
                && lanes.len() == tokens.len() * 2048
                && lanes.iter().all(|v| v.is_finite()),
            "invalid routed prefix"
        );
        for (i, rows) in [(223, 32), (224, 32), (225, 128)] {
            self.check_cq(i, &[rows, 2048], 4)?;
        }
        let a_pre = self.float_record(217, &[8])?[layer];
        let a_post = self.float_record(218, &[8])?[layer];
        let a_res = self.float_record(219, &[8])?[layer];
        let b_pre = self.float_record(220, &[8, 4])?;
        let b_post = self.float_record(221, &[8, 4])?;
        let b_res = self.float_record(222, &[8, 4, 4])?;
        let mut routes = Vec::with_capacity(tokens.len());
        let mut posts = Vec::with_capacity(tokens.len());
        let mut u = vec![0.; tokens.len() * 512];
        for (pos, x) in lanes.chunks_exact(2048).enumerate() {
            let mut nx = x.to_vec();
            norm(&mut nx, &[0.; 2048]);
            let pre = self.matvec_rows(223, &nx, layer * 4, Some(4))?;
            let post = self.matvec_rows(224, &nx, layer * 4, Some(4))?;
            let mut r = self.matvec_rows(225, &nx, layer * 16, Some(16))?;
            for i in 0..4 {
                let selected = i == layer % 4;
                let w = sigmoid(
                    a_pre * pre[i] + b_pre[layer * 4 + i] + if selected { 4. } else { -4. },
                );
                for j in 0..512 {
                    u[pos * 512 + j] += w * x[i * 512 + j];
                }
            }
            posts.push(
                (0..4)
                    .map(|i| {
                        2. * sigmoid(
                            a_post * post[i]
                                + b_post[layer * 4 + i]
                                + if i == layer % 4 { 0. } else { -4. },
                        )
                    })
                    .collect::<Vec<_>>(),
            );
            for i in 0..16 {
                r[i] = a_res * r[i] + b_res[layer * 16 + i];
            }
            for _ in 0..20 {
                for row in r.chunks_exact_mut(4) {
                    let z = lse(row);
                    for v in row {
                        *v -= z;
                    }
                }
                for col in 0..4 {
                    let z = lse(&(0..4).map(|i| r[i * 4 + col]).collect::<Vec<_>>());
                    for i in 0..4 {
                        r[i * 4 + col] -= z;
                    }
                }
            }
            routes.push(r.into_iter().map(f32::exp).collect::<Vec<_>>());
        }
        let y = block(&u)?;
        let mut out = vec![0.; lanes.len()];
        for pos in 0..tokens.len() {
            for i in 0..4 {
                for j in 0..512 {
                    out[pos * 2048 + i * 512 + j] = (0..4)
                        .map(|k| routes[pos][i * 4 + k] * lanes[pos * 2048 + k * 512 + j])
                        .sum::<f32>()
                        + posts[pos][i] * (y[pos * 512 + j] - u[pos * 512 + j]);
                }
            }
        }
        ensure!(out.iter().all(|v| v.is_finite()), "nonfinite routed output");
        Ok(out)
    }

    /// Return all logits `[T,8299]` for an original token prefix using the same
    /// CQ4 record for input embeddings and output projection. Runs all eight
    /// routed layers and both Engrams directly from packed records. Memory is
    /// `[M,512]` with the same validity contract as prepared cross memory.
    /// FP32 activations/KV and full-prefix recomputation are explicit experimental
    /// choices. No official-runtime or KV8 parity is implied. Fails on invalid
    /// tokens, nonfinite data, oversized prefixes or incompatible record maps.
    pub fn semantic_logits(
        &self,
        tokens: &[usize],
        memory: &[f32],
        valid: &[bool],
    ) -> Result<Vec<f32>> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= 1536 && tokens.iter().all(|t| *t < 8299),
            "invalid semantic prefix"
        );
        self.check_cq(0, &[8299, 512], 4)?;
        let mut x = Vec::with_capacity(tokens.len() * 2048);
        for tok in tokens {
            let row = self.cq_row(0, *tok)?;
            for _ in 0..4 {
                x.extend(row.iter().map(|v| v * 512f32.sqrt()));
            }
        }
        for layer in 0..8 {
            x = self.routed_layer(layer, tokens, &x, memory, valid)?;
        }
        let scale = self.float_record(236, &[512])?;
        let mut logits = Vec::with_capacity(tokens.len() * 8299);
        for lanes in x.chunks_exact(2048) {
            let mut h: Vec<f32> = (0..512)
                .map(|j| (0..4).map(|i| lanes[i * 512 + j]).sum::<f32>() / 4.)
                .collect();
            norm(&mut h, &scale);
            logits.extend(self.matvec(0, &h)?);
        }
        Ok(logits)
    }
}
fn lse(x: &[f32]) -> f32 {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    m + x.iter().map(|v| (v - m).exp()).sum::<f32>().ln()
}
