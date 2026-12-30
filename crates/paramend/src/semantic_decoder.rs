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
//! Reference Mirage autoregressive decoder.
//!
//! Eight blocks use grouped query attention, three causal projection taps,
//! image-memory attention, Kronecker MLPs, Engram lookups, and four mHC lanes.
//! All state belongs to one bounded token stream. The embedding is also the
//! output projection. This module accepts memory from [`crate::semantic`].
use anyhow::{Result, ensure};
use burn::tensor::{Int, Tensor, TensorData, activation, backend::Backend};
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;
use std::collections::BTreeMap;

mod loss;
mod sequence;
pub use loss::token_loss;

const PRE: &str = "stack/layers/block/";
const WIDTH: usize = 512;
/// Maximum accepted prefix, including BOS and language tokens.
pub const MAX_CONTEXT: usize = 1536;

/// Logical live FP32 cache payload. This excludes parameter tensors, tensor
/// handles, allocator overhead, temporary operators, and autodiff graphs.
#[derive(Clone, Debug, Serialize)]
pub struct DecoderStorage {
    /// Number of consumed input tokens.
    pub tokens: usize,
    /// Self-attention keys and values in bytes.
    pub self_attention_bytes: usize,
    /// Causal Q/K/V raw projection history in bytes.
    pub projection_history_bytes: usize,
    /// Engram value history in bytes.
    pub engram_history_bytes: usize,
    /// Image cross-attention keys and values in bytes.
    pub cross_attention_bytes: usize,
}

/// Pretrained decoder parameters. Tensors retain their original checkpoint names.
#[derive(Clone, Debug)]
pub struct DecoderWeights<B: Backend> {
    /// Flat parameters. A caller may select explicit autodiff leaves before construction.
    pub tensors: BTreeMap<String, Tensor<B, 1>>,
    shapes: BTreeMap<String, Vec<usize>>,
    permutations: [Vec<i64>; 2],
}

impl<B: Backend> DecoderWeights<B> {
    /// Load the semantic inference tensors from FP32 safetensors bytes.
    /// Auxiliary MTP and name heads have no consumer in the reference graph.
    pub fn from_bytes(bytes: &[u8], device: &B::Device) -> Result<Self> {
        let archive = SafeTensors::deserialize(bytes)?;
        let mut tensors = BTreeMap::new();
        let mut shapes = BTreeMap::new();
        for (name, view) in archive.tensors() {
            if !(name.starts_with("stack/")
                || name.starts_with("engrams_")
                || name == "embedding/embedding")
            {
                continue;
            }
            ensure!(view.dtype() == Dtype::F32, "{name}: FP32 required");
            let values: Vec<f32> = view
                .data()
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "{name}: nonfinite weight"
            );
            shapes.insert(name.clone(), view.shape().to_vec());
            let n = values.len();
            tensors.insert(
                name,
                Tensor::from_data(TensorData::new(values, [n]), device),
            );
        }
        let expected: BTreeMap<String, Vec<usize>> =
            serde_json::from_str(include_str!("semantic_shapes.json"))?;
        ensure!(
            shapes == expected,
            "decoder parameter names or shapes differ from reference"
        );
        let permutations = serde_json::from_str(include_str!("semantic_permutations.json"))?;
        Ok(Self {
            tensors,
            shapes,
            permutations,
        })
    }

    fn p(&self, name: &str, layer: Option<usize>) -> Tensor<B, 2> {
        let shape = &self.shapes[name];
        let value = self.tensors[name].clone();
        let (value, shape) = if let Some(l) = layer {
            let n: usize = shape[1..].iter().product();
            (value.narrow(0, l * n, n), &shape[1..])
        } else {
            (value, &shape[..])
        };
        let columns = shape.last().copied().unwrap_or(1);
        let rows = shape.iter().product::<usize>() / columns;
        value.reshape([rows, columns])
    }

    fn layer(&self, name: &str, l: usize) -> Tensor<B, 2> {
        self.p(&format!("{PRE}{name}"), Some(l))
    }
    fn mhc(&self, name: &str, l: usize) -> Tensor<B, 2> {
        self.p(&format!("stack/mhc_{name}"), Some(l))
    }
}

fn norm<B: Backend>(x: Tensor<B, 2>, scale: Tensor<B, 2>) -> Tensor<B, 2> {
    unit(x) * (scale + 1.)
}
fn unit<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.clone() / (x.square().mean_dim(1) + 1e-6).sqrt()
}
fn logsumexp<B: Backend>(x: Tensor<B, 2>, dim: usize) -> Tensor<B, 2> {
    let m = x.clone().max_dim(dim);
    (x - m.clone()).exp().sum_dim(dim).log() + m
}
fn row<B: Backend>(x: Tensor<B, 2>, r: usize) -> Tensor<B, 2> {
    let n = x.dims()[1];
    x.slice([r..r + 1, 0..n])
}
fn rope<B: Backend>(x: Tensor<B, 2>, t: usize) -> Tensor<B, 2> {
    let [heads, d] = x.dims();
    let half = d / 2;
    let device = x.device();
    let angles: Vec<f32> = (0..half)
        .map(|i| t as f32 / 100000f32.powf((2 * i) as f32 / d as f32))
        .collect();
    let c = Tensor::from_data(
        TensorData::new(
            angles.iter().map(|v| v.cos()).collect::<Vec<_>>(),
            [1, half],
        ),
        &device,
    );
    let s = Tensor::from_data(
        TensorData::new(
            angles.iter().map(|v| v.sin()).collect::<Vec<_>>(),
            [1, half],
        ),
        &device,
    );
    let a = x.clone().slice([0..heads, 0..half]);
    let b = x.slice([0..heads, half..d]);
    Tensor::cat(
        vec![a.clone() * c.clone() - b.clone() * s.clone(), b * c + a * s],
        1,
    )
}

/// FNV-style reference Engram index, including wrapping 32-bit arithmetic.
pub fn engram_index(
    tokens: &[usize],
    t: usize,
    order_index: usize,
    order: usize,
    head: usize,
) -> usize {
    let mut acc = 0x9e3779b9u32.wrapping_mul((order_index * 2 + head + 1) as u32);
    for j in 0..order {
        let tok = if j <= t { tokens[t - j] as u32 } else { 0 };
        acc = (acc ^ tok).wrapping_mul(0x01000193);
    }
    ((acc ^ (acc >> 15)) as usize) % 18432
}

#[derive(Clone, Debug)]
struct Cache<B: Backend> {
    raw: [Vec<Tensor<B, 2>>; 3],
    keys: Vec<Tensor<B, 2>>,
    values: Vec<Tensor<B, 2>>,
    engram: Vec<Tensor<B, 2>>,
}
impl<B: Backend> Default for Cache<B> {
    fn default() -> Self {
        Self {
            raw: std::array::from_fn(|_| Vec::new()),
            keys: vec![],
            values: vec![],
            engram: vec![],
        }
    }
}

/// One image-conditioned decoder session. Clone to score alternative continuations.
/// Cache storage grows linearly to [`MAX_CONTEXT`]. No global cache is retained.
#[derive(Clone, Debug)]
pub struct Decoder<B: Backend> {
    weights: DecoderWeights<B>,
    cross_keys: Vec<Vec<Tensor<B, 2>>>,
    cross_values: Vec<Vec<Tensor<B, 2>>>,
    valid: Vec<bool>,
    caches: Vec<Cache<B>>,
    /// Consumed input IDs. Output logits predict the next token.
    tokens: Vec<usize>,
}

impl<B: Backend> Decoder<B> {
    /// Count the actual live cache tensor elements, assuming FP32 payloads.
    pub fn storage(&self) -> DecoderStorage {
        let bytes = |x: &Tensor<B, 2>| x.dims().iter().product::<usize>() * 4;
        DecoderStorage {
            tokens: self.tokens.len(),
            self_attention_bytes: self
                .caches
                .iter()
                .flat_map(|c| c.keys.iter().chain(&c.values))
                .map(bytes)
                .sum(),
            projection_history_bytes: self
                .caches
                .iter()
                .flat_map(|c| c.raw.iter().flatten())
                .map(bytes)
                .sum(),
            engram_history_bytes: self
                .caches
                .iter()
                .flat_map(|c| c.engram.iter())
                .map(bytes)
                .sum(),
            cross_attention_bytes: self
                .cross_keys
                .iter()
                .chain(&self.cross_values)
                .flatten()
                .map(bytes)
                .sum(),
        }
    }
    /// Consumed token IDs. Cache identity cannot be changed by the caller.
    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }
    /// Construct cross-attention caches from `[memory_tokens,512]` memory.
    /// At least one memory token must be valid. Reference-slot masks are applied
    /// separately when selecting output tokens.
    pub fn new(weights: DecoderWeights<B>, memory: Tensor<B, 2>, valid: &[bool]) -> Result<Self> {
        let [n, d] = memory.dims();
        ensure!(
            d == 512 && n == valid.len() && n <= 352 && valid.iter().any(|v| *v),
            "invalid decoder memory"
        );
        let mut cross_keys = Vec::new();
        let mut cross_values = Vec::new();
        for l in 0..8 {
            let k = memory
                .clone()
                .matmul(weights.layer("cross_attn/k_proj/kernel", l))
                .reshape([n, 8, 48])
                .swap_dims(0, 1);
            let v = memory
                .clone()
                .matmul(weights.layer("cross_attn/v_proj/kernel", l))
                .reshape([n, 8, 64])
                .swap_dims(0, 1);
            cross_keys.push(
                (0..8)
                    .map(|h| {
                        norm(
                            k.clone().slice([h..h + 1, 0..n, 0..48]).reshape([n, 48]),
                            weights.layer("cross_attn/k_norm/scale", l),
                        )
                    })
                    .collect(),
            );
            cross_values.push(
                (0..8)
                    .map(|h| v.clone().slice([h..h + 1, 0..n, 0..64]).reshape([n, 64]))
                    .collect(),
            );
        }
        Ok(Self {
            weights,
            cross_keys,
            cross_values,
            valid: valid.to_vec(),
            caches: (0..8).map(|_| Cache::default()).collect(),
            tokens: vec![],
        })
    }

    fn hmlp(&self, x: Tensor<B, 2>, l: usize) -> Tensor<B, 2> {
        let p = |s: &str| self.weights.layer(&format!("hadamard_mlp/{s}"), l);
        let kron = |z: Tensor<B, 2>, a: Tensor<B, 2>, b: Tensor<B, 2>| {
            a.transpose()
                .matmul(z.reshape([16, 32]))
                .matmul(b)
                .reshape([1, 512])
        };
        let perm = |z: Tensor<B, 2>, i: usize| {
            let ids = Tensor::<B, 1, Int>::from_data(
                TensorData::new(self.weights.permutations[i].clone(), [512]),
                &z.device(),
            );
            z.select(1, ids)
        };
        let cond = activation::softmax(x.clone().matmul(p("cond_v")), 1).matmul(p("cond_u")) + 1.;
        let z = perm(kron(p("d1") * x, p("w1a"), p("w1b")), 0);
        let z = perm(
            kron(
                activation::silu(p("d2") * cond * z + p("b2")),
                p("w2a"),
                p("w2b"),
            ),
            1,
        );
        p("d4") * kron(p("d3") * z, p("w3a"), p("w3b"))
    }

    fn block(&mut self, l: usize, u: Tensor<B, 2>, t: usize) -> Tensor<B, 2> {
        let w = &self.weights;
        let mut x = u;
        if l == 3 || l == 7 {
            let site = usize::from(l == 7);
            let pre = format!("engrams_{site}/");
            let table = w.p(&(pre.clone() + "embedding"), None);
            let mut rows = Vec::new();
            for (oi, order) in [2, 3].iter().enumerate() {
                for h in 0..2 {
                    if t + 1 < *order {
                        rows.push(Tensor::zeros([1, 128], &x.device()));
                    } else {
                        rows.push(row(
                            table.clone(),
                            (oi * 2 + h) * 18432 + engram_index(&self.tokens, t, oi, *order, h),
                        ));
                    }
                }
            }
            let e = Tensor::cat(rows, 1);
            let k = e
                .clone()
                .matmul(w.p(&(pre.clone() + "key_proj/kernel"), None));
            let raw = e.matmul(w.p(&(pre.clone() + "value_proj/kernel"), None));
            self.caches[l].engram.push(raw.clone());
            let taps = w.p(&(pre + "taps"), None);
            let mut v = Tensor::zeros_like(&raw);
            for j in 0..4 {
                if t >= 3 * j {
                    v = v + row(taps.clone(), j) * self.caches[l].engram[t - 3 * j].clone();
                }
            }
            let alpha =
                activation::sigmoid((unit(x.clone()) * unit(k)).sum_dim(1) / (512f64).sqrt());
            x = x + alpha * v;
        }
        let skip = x.clone();
        let xn = norm(x, w.layer("ZCRMSNorm_0/scale", l));
        let mut qkv = Vec::new();
        for (i, (name, heads, hd)) in [("q", 8, 48), ("k", 2, 48), ("v", 2, 64)]
            .iter()
            .enumerate()
        {
            let raw = xn
                .clone()
                .matmul(w.layer(&format!("self_attn/{name}_proj/kernel"), l));
            self.caches[l].raw[i].push(raw.clone());
            let taps = w.layer(&format!("self_attn/{name}_taps"), l);
            let mut acc = Tensor::zeros_like(&raw);
            for j in 0..3 {
                if t >= j {
                    acc = acc + row(taps.clone(), j) * self.caches[l].raw[i][t - j].clone();
                }
            }
            qkv.push(acc.reshape([*heads, *hd]));
        }
        let q = rope(
            norm(qkv[0].clone(), w.layer("self_attn/q_norm/scale", l)),
            t,
        );
        let k = rope(
            norm(qkv[1].clone(), w.layer("self_attn/k_norm/scale", l)),
            t,
        );
        self.caches[l].keys.push(k);
        self.caches[l].values.push(qkv[2].clone());
        let mut outputs = Vec::new();
        for h in 0..8 {
            let keys = Tensor::cat(
                self.caches[l]
                    .keys
                    .iter()
                    .map(|k| row(k.clone(), h / 4))
                    .collect(),
                0,
            );
            let values = Tensor::cat(
                self.caches[l]
                    .values
                    .iter()
                    .map(|v| row(v.clone(), h / 4))
                    .collect(),
                0,
            );
            let att = activation::softmax(
                row(q.clone(), h).matmul(keys.transpose()) / (48f64).sqrt(),
                1,
            );
            outputs.push(att.matmul(values));
        }
        let a = (Tensor::cat(outputs, 1)
            * activation::sigmoid(xn.matmul(w.layer("self_attn/gate_proj/kernel", l))))
        .matmul(w.layer("self_attn/out_proj/kernel", l));
        let x = skip
            + activation::sigmoid(w.layer("attn_gate", l))
                * norm(a, w.layer("post_attn_norm/scale", l));
        let xc = norm(x.clone(), w.layer("cross_norm/scale", l));
        let q = norm(
            xc.clone()
                .matmul(w.layer("cross_attn/q_proj/kernel", l))
                .reshape([8, 48]),
            w.layer("cross_attn/q_norm/scale", l),
        );
        let mask = Tensor::<B, 2>::from_data(
            TensorData::new(
                self.valid
                    .iter()
                    .map(|v| if *v { 0. } else { f32::NEG_INFINITY })
                    .collect::<Vec<_>>(),
                [1, self.valid.len()],
            ),
            &x.device(),
        );
        let mut outputs = Vec::new();
        for h in 0..8 {
            let scores = row(q.clone(), h).matmul(self.cross_keys[l][h].clone().transpose())
                / (48f64).sqrt()
                + mask.clone();
            outputs.push(activation::softmax(scores, 1).matmul(self.cross_values[l][h].clone()));
        }
        let ca = (Tensor::cat(outputs, 1)
            * activation::sigmoid(xc.matmul(w.layer("cross_attn/gate_proj/kernel", l))))
        .matmul(w.layer("cross_attn/out_proj/kernel", l));
        let x = x + activation::sigmoid(w.layer("cross_gate", l))
            * norm(ca, w.layer("post_cross_norm/scale", l));
        x.clone() + self.hmlp(norm(x, w.layer("pre_hada_norm/scale", l)), l)
    }

    /// Consume one valid vocabulary ID and return `[1,8299]` next-token logits.
    /// Rejects invalid IDs and context overflow before modifying the cache.
    pub fn step(&mut self, token: usize) -> Result<Tensor<B, 2>> {
        ensure!(
            token < 8299 && self.tokens.len() < MAX_CONTEXT,
            "token or context outside bounds"
        );
        let t = self.tokens.len();
        self.tokens.push(token);
        let emb = row(self.weights.p("embedding/embedding", None), token) * (WIDTH as f64).sqrt();
        let mut x = Tensor::cat(vec![emb; 4], 0);
        for l in 0..8 {
            let nx = unit(x.clone().reshape([1, 2048]));
            let lane: Vec<f32> = (0..4).map(|i| if i == l % 4 { 1. } else { 0. }).collect();
            let lane = Tensor::<B, 2>::from_data(TensorData::new(lane, [1, 4]), &x.device());
            let w = &self.weights;
            let hpre = activation::sigmoid(
                w.mhc("a_pre", l) * (nx.clone().matmul(w.mhc("phi_pre", l)))
                    + w.mhc("b_pre", l)
                    + lane.clone() * 8.
                    - 4.,
            );
            let u = (hpre.transpose() * x.clone()).sum_dim(0);
            let y = self.block(l, u.clone(), t) - u;
            let w = &self.weights;
            let hpost = activation::sigmoid(
                w.mhc("a_post", l) * nx.clone().matmul(w.mhc("phi_post", l))
                    + w.mhc("b_post", l)
                    + (lane - 1.) * 4.,
            ) * 2.;
            let mut r = (w.mhc("a_res", l) * nx.matmul(w.mhc("phi_res", l))).reshape([4, 4])
                + w.mhc("b_res", l);
            for _ in 0..20 {
                r = r.clone() - logsumexp(r, 1);
                r = r.clone() - logsumexp(r, 0);
            }
            x = r.exp().matmul(x) + hpost.transpose() * y;
        }
        Ok(norm(
            x.mean_dim(0),
            self.weights.p("stack/final_norm/scale", None),
        )
        .matmul(self.weights.p("embedding/embedding", None).transpose()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_engram_hash_wraps_and_uses_history() {
        let tokens = [2, 8196, 6, 10, 22, 7900];
        for (t, expected) in [(0, 16327), (1, 13500), (2, 9000), (5, 8793)] {
            assert_eq!(engram_index(&tokens, t, 0, 2, 0), expected);
        }
        assert_ne!(
            engram_index(&tokens, 5, 0, 2, 0),
            engram_index(&tokens, 5, 1, 3, 0)
        );
    }

    #[test]
    #[ignore = "external asset: semantic_capture"]
    fn pretrained_memory_identity_and_cache_controls() -> Result<()> {
        use burn::backend::NdArray;
        type C = NdArray<f32>;
        let capture = crate::test_support::load_verified_json("semantic_capture")?;
        let checkpoint = crate::test_support::load_verified_file("fp32_checkpoint")?;
        let c = &capture.value;
        let mut assertions = 0u64;
        let mut comparisons = 0u64;
        let bytes = std::fs::read(&checkpoint.path)?;
        ensure!(
            crate::semantic::paramend_sha256(&bytes)
                == c["checkpoint_sha256"].as_str().unwrap_or(""),
            "checkpoint identity differs"
        );
        assertions += 3;
        comparisons += 1;
        let weights = DecoderWeights::<C>::from_bytes(&bytes, &Default::default())?;
        let rows: Vec<Vec<f32>> = serde_json::from_value(c["memory"].clone())?;
        let n = rows.len();
        ensure!(n >= 258, "control needs two real slots");
        let values: Vec<_> = rows.into_iter().flatten().collect();
        let valid: Vec<bool> = serde_json::from_value(c["valid"].clone())?;
        let mut prefix: Vec<usize> = serde_json::from_value(c["prefix"].clone())?;
        let generated: Vec<usize> = serde_json::from_value(c["generated"].clone())?;
        prefix.extend(&generated[..24]);
        let run = |input: Vec<f32>, bad_cache: bool| -> Result<Vec<f32>> {
            let mut d = Decoder::new(
                weights.clone(),
                Tensor::from_data(TensorData::new(input, [n, 512]), &Default::default()),
                &valid,
            )?;
            d.step(prefix[0])?;
            if bad_cache {
                d.caches[0].keys[0] = rope(d.caches[0].keys[0].clone(), 9);
            }
            let mut last = None;
            for &t in &prefix[1..] {
                last = Some(d.step(t)?);
            }
            Ok(last
                .ok_or_else(|| anyhow::anyhow!("prefix"))?
                .into_data()
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?
                .to_vec())
        };
        let baseline = run(values.clone(), false)?;
        let mut shuffled = values.clone();
        for j in 0..512 {
            shuffled.swap(256 * 512 + j, 257 * 512 + j);
        }
        let mut wrong_embedding = values.clone();
        let table = weights.p("embedding/embedding", None).into_data();
        let table = table
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let refs: Vec<usize> = serde_json::from_value(c["refs"].clone())?;
        let permuted = run(shuffled.clone(), false)?;
        let permutation_delta = permuted
            .iter()
            .zip(&baseline)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        ensure!(
            permutation_delta < 0.001,
            "whole-row attention permutation lost invariance"
        );
        for j in 0..512 {
            let delta = (512f32).sqrt() * (table[refs[1] * 512 + j] - table[refs[0] * 512 + j]);
            // Preserve slot IDs while moving only image-conditioned content.
            shuffled[256 * 512 + j] -= delta;
            shuffled[257 * 512 + j] += delta;
            wrong_embedding[256 * 512 + j] +=
                (512f32).sqrt() * (table[refs[1] * 512 + j] - table[refs[0] * 512 + j]);
        }
        let mut report = serde_json::Map::new();
        report.insert(
            "whole_row_permutation_invariant_delta".into(),
            serde_json::json!(permutation_delta),
        );
        for (name, input, bad_cache) in [
            ("missing_memory", vec![0.; values.len()], false),
            ("shuffled_slots", shuffled, false),
            ("wrong_reference_embedding", wrong_embedding, false),
            ("wrong_cached_rope_position", values, true),
        ] {
            let actual = run(input, bad_cache)?;
            let max = actual
                .iter()
                .zip(&baseline)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            ensure!(max > 0.001, "{name} control failed to discriminate: {max}");
            report.insert(name.into(), serde_json::json!(max));
            assertions += 1;
            comparisons += 1;
        }
        eprintln!(
            "semantic negative controls: {}",
            serde_json::Value::Object(report)
        );
        assertions += 3;
        comparisons += 3;
        let cases = crate::test_support::case_ids(&[
            "memory_identity",
            "whole_row_permutation",
            "missing_memory",
            "shuffled_slots",
            "wrong_reference_embedding",
            "wrong_cached_rope_position",
        ]);
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: "capture.pretrained_memory_identity_and_cache_controls".to_owned(),
            fixture_ids: vec!["semantic_capture".to_owned(), "fp32_checkpoint".to_owned()],
            fixture_sha256: std::collections::BTreeMap::from([
                ("semantic_capture".to_owned(), capture.sha256.clone()),
                ("fp32_checkpoint".to_owned(), checkpoint.sha256.clone()),
            ]),
            comparator: "capture_control_invariance".to_owned(),
            precision: "f32".to_owned(),
            tolerances: serde_json::json!({
                "whole_row_permutation_invariant_delta_max": 0.001,
                "control_delta_min": 0.001
            }),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: assertions,
            comparison_count: comparisons,
        })?;
        Ok(())
    }
}
