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
//! Full-sequence execution of the original decoder, with no incremental cache.
use super::*;

fn shift<B: Backend>(x: Tensor<B, 2>, delay: usize) -> Tensor<B, 2> {
    let [t, d] = x.dims();
    if delay == 0 {
        x
    } else if delay >= t {
        Tensor::zeros_like(&x)
    } else {
        Tensor::cat(
            vec![
                Tensor::zeros([delay, d], &x.device()),
                x.narrow(0, 0, t - delay),
            ],
            0,
        )
    }
}

fn norm_heads<B: Backend>(x: Tensor<B, 3>, scale: Tensor<B, 2>) -> Tensor<B, 3> {
    let [t, h, d] = x.dims();
    norm(x.reshape([t * h, d]), scale).reshape([t, h, d])
}

fn rotary<B: Backend>(x: Tensor<B, 3>) -> Tensor<B, 3> {
    let [t, h, d] = x.dims();
    let half = d / 2;
    let angles: Vec<_> = (0..t)
        .flat_map(|p| (0..half).map(move |i| p as f32 / 100000f32.powf((2 * i) as f32 / d as f32)))
        .collect();
    let c = Tensor::<B, 3>::from_data(
        TensorData::new(
            angles.iter().map(|a| a.cos()).collect::<Vec<_>>(),
            [t, 1, half],
        ),
        &x.device(),
    );
    let s = Tensor::<B, 3>::from_data(
        TensorData::new(
            angles.iter().map(|a| a.sin()).collect::<Vec<_>>(),
            [t, 1, half],
        ),
        &x.device(),
    );
    let a = x.clone().slice([0..t, 0..h, 0..half]);
    let b = x.slice([0..t, 0..h, half..d]);
    Tensor::cat(
        vec![a.clone() * c.clone() - b.clone() * s.clone(), b * c + a * s],
        2,
    )
}

fn head<B: Backend>(x: Tensor<B, 3>, h: usize) -> Tensor<B, 2> {
    let [t, _, d] = x.dims();
    x.narrow(1, h, 1).reshape([t, d])
}

fn logsumexp3<B: Backend>(x: Tensor<B, 3>, dim: usize) -> Tensor<B, 3> {
    let m = x.clone().max_dim(dim);
    (x - m.clone()).exp().sum_dim(dim).log() + m
}

impl<B: Backend> DecoderWeights<B> {
    fn sequence_hmlp(&self, x: Tensor<B, 2>, l: usize) -> Tensor<B, 2> {
        let t = x.dims()[0];
        let p = |s: &str| self.layer(&format!("hadamard_mlp/{s}"), l);
        let kron = |z: Tensor<B, 2>, a: Tensor<B, 2>, b: Tensor<B, 2>| {
            a.transpose()
                .unsqueeze::<3>()
                .repeat_dim(0, t)
                .matmul(z.reshape([t, 16, 32]))
                .matmul(b.unsqueeze::<3>().repeat_dim(0, t))
                .reshape([t, 512])
        };
        let perm = |z: Tensor<B, 2>, i: usize| {
            let ids = Tensor::<B, 1, Int>::from_data(
                TensorData::new(self.permutations[i].clone(), [512]),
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

    fn sequence_block(
        &self,
        l: usize,
        u: Tensor<B, 2>,
        tokens: &[usize],
        memory: Tensor<B, 2>,
        valid: &[bool],
        causal: Tensor<B, 2>,
    ) -> Tensor<B, 2> {
        let t = tokens.len();
        let device = u.device();
        let mut x = u;
        if l == 3 || l == 7 {
            let pre = format!("engrams_{}/", usize::from(l == 7));
            let table = self.p(&(pre.clone() + "embedding"), None);
            let mut parts = Vec::new();
            for (oi, order) in [2, 3].iter().enumerate() {
                for h in 0..2 {
                    let ids: Vec<i64> = (0..t)
                        .map(|i| {
                            ((oi * 2 + h) * 18432 + engram_index(tokens, i, oi, *order, h)) as i64
                        })
                        .collect();
                    let ids = Tensor::<B, 1, Int>::from_data(TensorData::new(ids, [t]), &device);
                    let ok: Vec<f32> = (0..t)
                        .map(|i| if i + 1 >= *order { 1. } else { 0. })
                        .collect();
                    parts.push(
                        table.clone().select(0, ids)
                            * Tensor::from_data(TensorData::new(ok, [t, 1]), &device),
                    );
                }
            }
            let e = Tensor::cat(parts, 1);
            let k = e
                .clone()
                .matmul(self.p(&(pre.clone() + "key_proj/kernel"), None));
            let raw = e.matmul(self.p(&(pre.clone() + "value_proj/kernel"), None));
            let taps = self.p(&(pre + "taps"), None);
            let mut v = Tensor::zeros_like(&raw);
            for j in 0..4 {
                v = v + row(taps.clone(), j) * shift(raw.clone(), 3 * j);
            }
            let alpha =
                activation::sigmoid((unit(x.clone()) * unit(k)).sum_dim(1) / (512f64).sqrt());
            x = x + alpha * v;
        }
        let skip = x.clone();
        let xn = norm(x, self.layer("ZCRMSNorm_0/scale", l));
        let mut qkv = Vec::new();
        for (name, heads, hd) in [("q", 8, 48), ("k", 2, 48), ("v", 2, 64)] {
            let raw = xn
                .clone()
                .matmul(self.layer(&format!("self_attn/{name}_proj/kernel"), l));
            let taps = self.layer(&format!("self_attn/{name}_taps"), l);
            let mut acc = Tensor::zeros_like(&raw);
            for j in 0..3 {
                acc = acc + row(taps.clone(), j) * shift(raw.clone(), j);
            }
            qkv.push(acc.reshape([t, heads, hd]));
        }
        let q = rotary(norm_heads(
            qkv[0].clone(),
            self.layer("self_attn/q_norm/scale", l),
        ));
        let k = rotary(norm_heads(
            qkv[1].clone(),
            self.layer("self_attn/k_norm/scale", l),
        ));
        let mut outputs = Vec::new();
        for h in 0..8 {
            let scores = head(q.clone(), h).matmul(head(k.clone(), h / 4).transpose())
                / (48f64).sqrt()
                + causal.clone();
            outputs.push(activation::softmax(scores, 1).matmul(head(qkv[2].clone(), h / 4)));
        }
        let a = (Tensor::cat(outputs, 1)
            * activation::sigmoid(xn.matmul(self.layer("self_attn/gate_proj/kernel", l))))
        .matmul(self.layer("self_attn/out_proj/kernel", l));
        let x = skip
            + activation::sigmoid(self.layer("attn_gate", l))
                * norm(a, self.layer("post_attn_norm/scale", l));
        let xc = norm(x.clone(), self.layer("cross_norm/scale", l));
        let n = memory.dims()[0];
        let q = norm_heads(
            xc.clone()
                .matmul(self.layer("cross_attn/q_proj/kernel", l))
                .reshape([t, 8, 48]),
            self.layer("cross_attn/q_norm/scale", l),
        );
        let k = norm_heads(
            memory
                .clone()
                .matmul(self.layer("cross_attn/k_proj/kernel", l))
                .reshape([n, 8, 48]),
            self.layer("cross_attn/k_norm/scale", l),
        );
        let v = memory
            .matmul(self.layer("cross_attn/v_proj/kernel", l))
            .reshape([n, 8, 64]);
        let mask = Tensor::<B, 2>::from_data(
            TensorData::new(
                valid
                    .iter()
                    .map(|v| if *v { 0. } else { f32::NEG_INFINITY })
                    .collect::<Vec<_>>(),
                [1, n],
            ),
            &device,
        );
        let mut outputs = Vec::new();
        for h in 0..8 {
            let scores = head(q.clone(), h).matmul(head(k.clone(), h).transpose()) / (48f64).sqrt()
                + mask.clone();
            outputs.push(activation::softmax(scores, 1).matmul(head(v.clone(), h)));
        }
        let ca = (Tensor::cat(outputs, 1)
            * activation::sigmoid(xc.matmul(self.layer("cross_attn/gate_proj/kernel", l))))
        .matmul(self.layer("cross_attn/out_proj/kernel", l));
        let x = x + activation::sigmoid(self.layer("cross_gate", l))
            * norm(ca, self.layer("post_cross_norm/scale", l));
        x.clone() + self.sequence_hmlp(norm(x, self.layer("pre_hada_norm/scale", l)), l)
    }

    /// Execute all known input tokens without an autoregressive cache.
    ///
    /// `memory` is `[M,512]`, with `1 <= M <= 352`. `valid` masks its rows;
    /// at least one row must be valid. `tokens[..length]` contains valid vocabulary
    /// IDs. The suffix is padding and is never read. Returns `[tokens.len(),8299]`.
    /// Row `i` predicts token `i+1`; padding logits are zero. No output vocabulary
    /// mask is applied here. Apply the tokenizer's occupied-reference mask in the
    /// loss or scorer. All continuous operations preserve autodiff connections,
    /// including memory and the single tied embedding leaf. Hashes are discrete.
    ///
    /// Examples are executed separately. This API does not claim batched training.
    pub fn teacher_force(
        &self,
        memory: Tensor<B, 2>,
        valid: &[bool],
        tokens: &[usize],
        length: usize,
    ) -> Result<Tensor<B, 2>> {
        let [m, d] = memory.dims();
        ensure!(
            d == 512 && m == valid.len() && m <= 352 && valid.iter().any(|v| *v),
            "invalid decoder memory"
        );
        ensure!(
            length > 0 && length <= tokens.len() && tokens.len() <= MAX_CONTEXT,
            "invalid sequence length"
        );
        ensure!(
            tokens[..length].iter().all(|t| *t < 8299),
            "invalid input token"
        );
        let device = memory.device();
        let ids = Tensor::<B, 1, Int>::from_data(
            TensorData::new(
                tokens[..length]
                    .iter()
                    .map(|t| *t as i64)
                    .collect::<Vec<_>>(),
                [length],
            ),
            &device,
        );
        let emb = self.p("embedding/embedding", None).select(0, ids) * (512f64).sqrt();
        let mut x = emb.reshape([length, 1, 512]).repeat_dim(1, 4);
        let causal = Tensor::<B, 2>::from_data(
            TensorData::new(
                (0..length)
                    .flat_map(|i| {
                        (0..length).map(move |j| if j <= i { 0. } else { f32::NEG_INFINITY })
                    })
                    .collect::<Vec<_>>(),
                [length, length],
            ),
            &device,
        );
        for l in 0..8 {
            let nx = unit(x.clone().reshape([length, 2048]));
            let lane = Tensor::<B, 2>::from_data(
                TensorData::new(
                    (0..4)
                        .map(|i| if i == l % 4 { 1. } else { 0. })
                        .collect::<Vec<_>>(),
                    [1, 4],
                ),
                &device,
            );
            let pre = activation::sigmoid(
                self.mhc("a_pre", l) * nx.clone().matmul(self.mhc("phi_pre", l))
                    + self.mhc("b_pre", l)
                    + lane.clone() * 8.
                    - 4.,
            );
            let u = (pre.reshape([length, 4, 1]) * x.clone())
                .sum_dim(1)
                .reshape([length, 512]);
            let y = self.sequence_block(
                l,
                u.clone(),
                &tokens[..length],
                memory.clone(),
                valid,
                causal.clone(),
            ) - u;
            let post = activation::sigmoid(
                self.mhc("a_post", l) * nx.clone().matmul(self.mhc("phi_post", l))
                    + self.mhc("b_post", l)
                    + (lane - 1.) * 4.,
            ) * 2.;
            let mut r = (self.mhc("a_res", l) * nx.matmul(self.mhc("phi_res", l)))
                .reshape([length, 4, 4])
                + self.mhc("b_res", l).unsqueeze::<3>();
            for _ in 0..20 {
                r = r.clone() - logsumexp3(r, 2);
                r = r.clone() - logsumexp3(r, 1);
            }
            x = r.exp().matmul(x) + post.reshape([length, 4, 1]) * y.reshape([length, 1, 512]);
        }
        let logits = norm(
            x.mean_dim(1).reshape([length, 512]),
            self.p("stack/final_norm/scale", None),
        )
        .matmul(self.p("embedding/embedding", None).transpose());
        Ok(if length == tokens.len() {
            logits
        } else {
            Tensor::cat(
                vec![
                    logits,
                    Tensor::zeros([tokens.len() - length, 8299], &device),
                ],
                0,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;
    #[test]
    fn rejects_invalid_lengths_and_empty_memory_before_execution() {
        type B = NdArray<f32>;
        let w = DecoderWeights::<B> {
            tensors: BTreeMap::new(),
            shapes: BTreeMap::new(),
            permutations: [vec![], vec![]],
        };
        let memory = Tensor::zeros([1, 512], &Default::default());
        assert!(w.teacher_force(memory.clone(), &[false], &[2], 1).is_err());
        assert!(w.teacher_force(memory.clone(), &[true], &[], 0).is_err());
        assert!(w.teacher_force(memory.clone(), &[true], &[2], 2).is_err());
        assert!(
            w.teacher_force(memory.clone(), &[true], &[8299], 1)
                .is_err()
        );
        assert!(
            w.teacher_force(memory, &[true], &vec![2; MAX_CONTEXT + 1], MAX_CONTEXT + 1)
                .is_err()
        );
    }
}
