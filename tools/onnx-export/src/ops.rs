//! Operator transcriptions: one function per Mirage operator.
//!
//! Attribution/modification notice: the operator definitions transcribe the
//! Oasis-derived Paramend implementation (`crates/paramend/src/stem.rs`,
//! `hconvglu.rs`, `encoder.rs` and related modules), adapted from the pinned Oasis
//! reference implementation (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb;
//! reference.py SHA-256
//! ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0
//! (see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md). Changes: rewritten as
//! ONNX subgraph builders with exact operand grouping and explicit checks.
//!
//! Every function here is a literal reading of one Paramend call site, named after it, and
//! carries the argument that makes it *exact* rather than approximate. Where an operator has no
//! exact standard-ONNX form the function does not exist — the caller emits a different subgraph
//! and the report records the gap; nothing here silently substitutes an approximation.

use crate::graph::Graph;
use crate::proto::Attr;

pub const CHANNELS: usize = 512;
/// `crate::stem::EPS`, the epsilon of every `zc_norm`.
pub const NORM_EPSILON: f32 = 1e-6;
/// `hconvglu::tanh_gelu`'s `sqrt(2/pi)`. The literal in the crate is `0.797_884_6`.
pub const GELU_COEFFICIENT: f32 = 0.797_884_6;
pub const GELU_CUBIC: f32 = 0.044_715;
/// `rope2`'s frequency base.
pub const ROPE_BASE: f32 = 10_000.0;

/// `zc_norm`'s inverse-RMS factor: `(x^2.mean(axis) + eps)^-0.5`.
///
/// `Sqrt` then `Div(1, ·)` — **not** `Pow(x, -0.5)`. Burn's `recip` is `1.0 / x` and
/// `f32::recip` is correctly rounded; ONNX has no `Recip` op, and `Pow` with an exponent would
/// be a different (libm) evaluation. Division is the exact transcription.
pub fn inverse_rms(g: &mut Graph, prefix: &str, x: &str, axis: i64) -> String {
    let square = g.mul(&format!("{prefix}/square"), x, x);
    let mean = g.reduce_mean(&format!("{prefix}/mean"), &square, &[axis], true);
    let eps = g.scalar("norm_epsilon", NORM_EPSILON);
    let biased = g.add(&format!("{prefix}/epsilon"), &mean, &eps);
    let root = g.unary_op(&format!("{prefix}/sqrt"), "Sqrt", &biased, Vec::new());
    let one = g.scalar("one", 1.0);
    g.div(&format!("{prefix}/recip"), &one, &root)
}

/// `x * (x^2.mean(axis) + eps)^-0.5 * (1 + scale)`, exactly `crate::stem::zc_norm`.
///
/// Operand grouping is preserved: `Mul(Mul(x, inverse), gain)`. Rust's `x * inverse * gain` is
/// left-associative, and `Mul(x, Mul(inverse, gain))` rounds differently.
pub fn zc_norm(
    g: &mut Graph,
    prefix: &str,
    x: &str,
    scale: &str,
    axis: i64,
    rank: usize,
    channels: usize,
) -> String {
    let inverse = inverse_rms(g, prefix, x, axis);
    let scaled = g.mul(&format!("{prefix}/scale_input"), x, &inverse);
    let one = g.scalar("one", 1.0);
    let gain = g.add(&format!("{prefix}/one_plus"), scale, &one);
    let mut dims = vec![1i64; rank];
    dims[axis as usize] = channels as i64;
    let broadcast = g.reshape(&format!("{prefix}/gain_broadcast"), &gain, &dims);
    g.mul(&format!("{prefix}/apply_gain"), &scaled, &broadcast)
}

/// `silu(x) = x * sigmoid(x)`, exactly `burn::tensor::activation::silu`.
pub fn silu(g: &mut Graph, prefix: &str, x: &str) -> String {
    let sig = g.unary_op(&format!("{prefix}/sigmoid"), "Sigmoid", x, Vec::new());
    g.mul(&format!("{prefix}/mul"), x, &sig)
}

/// `0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))`, exactly `hconvglu::tanh_gelu`.
///
/// Node-for-node the crate's expression: `cubic = x*x*x`, `inner = (x + cubic*0.044715) *
/// 0.7978846`, `(tanh(inner) + 1) * x * 0.5`. This is the **tanh** GELU; Burn's
/// `activation::gelu` is the erf variant and is a different function.
pub fn tanh_gelu(g: &mut Graph, prefix: &str, x: &str) -> String {
    let xx = g.mul(&format!("{prefix}/square"), x, x);
    let cubic = g.mul(&format!("{prefix}/cubic"), &xx, x);
    let cubic_coefficient = g.scalar("gelu_cubic", GELU_CUBIC);
    let cubic_scaled = g.mul(&format!("{prefix}/cubic_scaled"), &cubic, &cubic_coefficient);
    let sum = g.add(&format!("{prefix}/inner_sum"), x, &cubic_scaled);
    let coefficient = g.scalar("gelu_coefficient", GELU_COEFFICIENT);
    let inner = g.mul(&format!("{prefix}/inner"), &sum, &coefficient);
    let t = g.unary_op(&format!("{prefix}/tanh"), "Tanh", &inner, Vec::new());
    let one = g.scalar("one", 1.0);
    let biased = g.add(&format!("{prefix}/tanh_plus_one"), &t, &one);
    let gated = g.mul(&format!("{prefix}/gate_x"), &biased, x);
    let half = g.scalar("half", 0.5);
    g.mul(&format!("{prefix}/half"), &gated, &half)
}

/// The band index pattern `[C, taps]`: `index[c, k] = c + k`, addressing the zero-padded
/// channel axis. Identical to `hconvglu_fused::GatherIndex::new`, which that module reports as
/// bit-compatible with `unfold`'s window tensor.
pub fn band_indices(g: &mut Graph, channels: usize, taps: usize) -> String {
    let mut values = Vec::with_capacity(channels * taps);
    for c in 0..channels {
        for k in 0..taps {
            values.push((c + k) as i64);
        }
    }
    let key = format!("band_index_{channels}x{taps}");
    g.i64_matrix(
        &key,
        &format!("const/band_index_{channels}x{taps}"),
        &[channels, taps],
        &values,
    )
}

/// `band(u, w)`: `out[r, c] = Σ_k w[c, k] · u_pad[r, c + k − radius]` over the **channel** axis.
///
/// `Pad → Gather → Mul → ReduceSum` builds the same `[rows, C, taps]` window tensor the
/// reference's `unfold` builds, so the reduction has 65 terms in the same order. A dense
/// `[C, C]` matmul is *not* used: it would sum 512 terms with zeros interleaved, which changes
/// the rounding even though the mathematical value agrees to 1.07e-14
/// (`docs/MIRAGE_ARCHITECTURE.md`).
pub fn band(
    g: &mut Graph,
    prefix: &str,
    x: &str,
    rows: usize,
    kernel: &str,
    channels: usize,
    taps: usize,
) -> String {
    let radius = (taps - 1) / 2;
    // `x` is `[rows, channels]`; pad the channel axis symmetrically with zeros.
    let padded = g.pad(&format!("{prefix}/pad"), x, &[0, radius as i64, 0, radius as i64]);
    let index = band_indices(g, channels, taps);
    let windows = g.gather(&format!("{prefix}/unfold"), &padded, &index, 1);
    let weighted = g.mul(&format!("{prefix}/weighted"), &windows, kernel);
    let summed = g.reduce_sum(&format!("{prefix}/sum"), &weighted, &[2], false);
    g.reshape(&format!("{prefix}/reshape"), &summed, &[rows as i64, channels as i64])
}

/// Bit-reversal of the Gray code, re-derived from the closed form so the emitter does not depend
/// on a crate-internal call; cross-checked against `paramend::sequency_permutation` at
/// start-up, where a mismatch aborts the export.
///
/// The established fact (`hconvglu.rs`, `docs/MIRAGE_ARCHITECTURE.md`): `walsh_sequency(n)` is
/// **exactly** `hadamard(n)[perm, :]` — measured `0.0` row-for-row at n = 512. So the sequency
/// transform is the natural transform followed by an *output* gather, never a dense matrix.
pub fn sequency_permutation(n: usize) -> Vec<usize> {
    let bits = n.trailing_zeros();
    (0..n)
        .map(|j| {
            let gray = j ^ (j >> 1);
            let mut reversed = 0usize;
            for bit in 0..bits {
                reversed = (reversed << 1) | ((gray >> bit) & 1);
            }
            reversed
        })
        .collect()
}

/// The natural-order Hadamard butterfly `(a, b) -> (a + b, a - b)` per radix-2 stage, then the
/// single `1/sqrt(width)` scaling. Exactly `hconvglu::hadamard_transform`.
///
/// The stage order matters for the *bit pattern* of the result even though the transform is
/// mathematically commutative: the crate runs `half = 1, 2, 4, …, width/2` (increasing stride)
/// and this loop reproduces that order, so the operand pairing at every `Add`/`Sub` is the
/// same one the reference performed.
pub fn hadamard_transform(
    g: &mut Graph,
    prefix: &str,
    x: &str,
    rows: usize,
    width: usize,
) -> String {
    if width <= 1 {
        return x.to_owned();
    }
    let mut current = g.reshape(&format!("{prefix}/flatten"), x, &[rows as i64, width as i64]);
    let mut half = 1usize;
    let mut stage = 0usize;
    while half < width {
        let blocks = width / (2 * half);
        let view = g.reshape(
            &format!("{prefix}/stage{stage}/view"),
            &current,
            &[rows as i64, blocks as i64, 2, half as i64],
        );
        // `narrow(2, 0, 1)` and `narrow(2, 1, 1)` are a Split on axis 2 followed by a reshape;
        // they are the same tensor, not an approximation of it.
        let parts = g.split(&format!("{prefix}/stage{stage}/split"), &view, 2, 2);
        let a = g.reshape(
            &format!("{prefix}/stage{stage}/a"),
            &parts[0],
            &[rows as i64, blocks as i64, half as i64],
        );
        let b = g.reshape(
            &format!("{prefix}/stage{stage}/b"),
            &parts[1],
            &[rows as i64, blocks as i64, half as i64],
        );
        let sum = g.add(&format!("{prefix}/stage{stage}/sum"), &a, &b);
        let difference = g.sub(&format!("{prefix}/stage{stage}/difference"), &a, &b);
        let sum4 = g.unsqueeze(&format!("{prefix}/stage{stage}/sum_unsqueeze"), &sum, &[2]);
        let diff4 = g.unsqueeze(&format!("{prefix}/stage{stage}/difference_unsqueeze"), &difference, &[2]);
        let paired = g.concat(&format!("{prefix}/stage{stage}/cat"), &[&sum4, &diff4], 2);
        current = g.reshape(
            &format!("{prefix}/stage{stage}/reshape"),
            &paired,
            &[rows as i64, width as i64],
        );
        half *= 2;
        stage += 1;
    }
    // Exactly one division by sqrt(width): the crate divides once after the loop
    // (`(current / (width as f32).sqrt())`), matching `hadamard()`'s `1/sqrt(n)` normalisation,
    // rather than folding a 1/sqrt(2) into each stage. The divisor is `sqrt(width)`, **not**
    // `1/sqrt(width)` — getting that backwards scales every output by `width`.
    let divisor = g.scalar("walsh_divisor_512", (width as f32).sqrt());
    g.div(&format!("{prefix}/normalise"), &current, &divisor)
}

/// `walsh_transform`: butterfly, then the sequency **output** gather, then restore the shape.
pub fn walsh_transform(
    g: &mut Graph,
    prefix: &str,
    x: &str,
    rows: usize,
    width: usize,
    permutation: &str,
    shape: &[i64],
) -> String {
    let natural = hadamard_transform(g, prefix, x, rows, width);
    let gathered = g.gather(&format!("{prefix}/sequency"), &natural, permutation, 1);
    g.reshape(&format!("{prefix}/restore"), &gathered, shape)
}

/// The four band kernels of one HConvGLU.
pub struct HconvWeights<'a> {
    pub gate_conv: &'a str,
    pub value_conv: &'a str,
    pub out_conv: &'a str,
    pub gate_bias: &'a str,
}

/// One complete HConvGLU on `[rows, channels]`, exactly `hconvglu::band_hconvglu`:
/// `y = ifft(band(gelu(band(fft(x))) * band(fft(x))))`.
pub fn hconvglu(
    g: &mut Graph,
    prefix: &str,
    x: &str,
    rows: usize,
    w: &HconvWeights<'_>,
    permutation: &str,
    channels: usize,
) -> String {
    let shape = [rows as i64, channels as i64];
    let forward_prefix = format!("{prefix}/walsh_fwd");
    let u = walsh_transform(g, &forward_prefix, x, rows, channels, permutation, &shape);
    let gate = band(g, &format!("{prefix}/gate_band"), &u, rows, w.gate_conv, channels, 65);
    let gate = g.add(&format!("{prefix}/gate_bias"), &gate, w.gate_bias);
    let gate = tanh_gelu(g, &format!("{prefix}/gate_gelu"), &gate);
    let value = band(g, &format!("{prefix}/value_band"), &u, rows, w.value_conv, channels, 65);
    let gated = g.mul(&format!("{prefix}/gate_value"), &gate, &value);
    let out = band(g, &format!("{prefix}/out_band"), &gated, rows, w.out_conv, channels, 65);
    let inverse_prefix = format!("{prefix}/walsh_inv");
    walsh_transform(g, &inverse_prefix, &out, rows, channels, permutation, &shape)
}

/// `rope2`'s cos/sin tables, built by the reference's own f32 expression.
///
/// `pos = t / cols` for `j < 8` else `t % cols`; `freq = 10000^(-2*(j % 8)/16)` in **f32**;
/// `a = pos * freq`; `cs.push(a.cos())`, `sn.push(a.sin())`. Computing these in f64 and casting
/// would be a different tensor, so the arithmetic is f32 throughout, matching `encoder.rs`.
pub fn rope_tables(n: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cs = Vec::with_capacity(n * 16);
    let mut sn = Vec::with_capacity(n * 16);
    for t in 0..n {
        for j in 0..16 {
            let pos = if j < 8 { t / cols } else { t % cols };
            let freq = ROPE_BASE.powf(-(((j % 8) * 2) as f32) / 16.);
            let a = pos as f32 * freq;
            cs.push(a.cos());
            sn.push(a.sin());
        }
    }
    (cs, sn)
}

/// `Mirage.top_block`'s attention, exactly `encoder.rs::top_block`'s arithmetic.
///
/// This is **not** opset-23 `Attention` and must not be replaced by it:
///
/// * the softmax masks **keys** with `-inf` (a `Where`, not an additive bias, and not a
///   causal/hierarchical rule the op knows);
/// * `q` has 4 heads of width 32, `k` has 1 head of width 32, `v` has 1 head of width 64, so
///   `k`/`v` are shared across heads by *broadcast*, and `o` is `[4, 32]` per token which is then
///   reshaped to 256 channels — `Attention`'s `q_num_heads`/`kv_num_heads` presuppose the split
///   is `head_dim = C / heads` for both, which is false here;
/// * RoPE is applied after a per-head RMS norm on `q` and `k`, with a 2D (row, col) layout where
///   the first 8 rotary dims use the **row** index and the second 8 the **column** index, and the
///   4 register tokens are deliberately left unrotated (`rope2` only rotates `[:n]`);
/// * a sigmoid gate multiplies `o` **before** `out_proj`, and the residual is `valid`-masked.
///
/// Any of those alone would make the generic op a different function.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    g: &mut Graph,
    prefix: &str,
    z: &str,
    tokens: usize,
    total: usize,
    side: usize,
    valid: &str,
    permutation: &str,
    w: &AttentionWeights<'_>,
    channels: usize,
) -> String {
    let head_dim = 32usize;
    let heads = 4usize;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // zn = zc_norm(z, attn_norm/scale, dim=2)
    let zn = zc_norm(g, &format!("{prefix}/attn_norm"), z, w.attn_norm, 2, 3, channels);

    // q: [1,t,4,32] -> [1,4,t,32]; k: [1,t,1,32] -> [1,1,t,32]; v: [1,t,1,64] -> [1,1,t,64]
    let q = g.matmul(&format!("{prefix}/q_proj"), &zn, w.q_proj);
    let q = g.reshape(&format!("{prefix}/q_heads"), &q, &[1, total as i64, heads as i64, head_dim as i64]);
    let q = g.transpose(&format!("{prefix}/q_transpose"), &q, &[0, 2, 1, 3]);
    let k = g.matmul(&format!("{prefix}/k_proj"), &zn, w.k_proj);
    let k = g.reshape(&format!("{prefix}/k_heads"), &k, &[1, total as i64, 1, head_dim as i64]);
    let k = g.transpose(&format!("{prefix}/k_transpose"), &k, &[0, 2, 1, 3]);
    let v = g.matmul(&format!("{prefix}/v_proj"), &zn, w.v_proj);
    let v = g.reshape(&format!("{prefix}/v_heads"), &v, &[1, total as i64, 1, 64]);
    let v = g.transpose(&format!("{prefix}/v_transpose"), &v, &[0, 2, 1, 3]);

    // Per-head RMS norm over the head axis (dim=3), then 2D RoPE.
    let q = zc_norm(g, &format!("{prefix}/q_norm"), &q, w.q_norm, 3, 4, head_dim);
    let k = zc_norm(g, &format!("{prefix}/k_norm"), &k, w.k_norm, 3, 4, head_dim);
    let q = rope2(g, &format!("{prefix}/q_rope"), &q, tokens, total, side, heads);
    let k = rope2(g, &format!("{prefix}/k_rope"), &k, tokens, total, side, 1);

    // score = q @ k^T / sqrt(32)
    let kt = g.transpose(&format!("{prefix}/k_transpose_back"), &k, &[0, 1, 3, 2]);
    let score = g.matmul(&format!("{prefix}/score_matmul"), &q, &kt);
    let attention_scale = g.scalar("attention_scale", scale);
    let score = g.mul(&format!("{prefix}/score_scale"), &score, &attention_scale);

    // score.mask_fill(valid < 0.5, -inf) — a key-axis mask, applied to the *last* axis.
    let half = g.scalar("half", 0.5);
    let invalid = g.less(&format!("{prefix}/invalid_less"), valid, &half);
    let invalid = g.reshape(&format!("{prefix}/invalid_reshape"), &invalid, &[1, 1, 1, total as i64]);
    let neg_inf = g.scalar("neg_infinity", f32::NEG_INFINITY);
    let masked = g.where_op(&format!("{prefix}/mask_fill"), &invalid, &neg_inf, &score);

    let weights = g.softmax(&format!("{prefix}/softmax"), &masked, 3);
    let o = g.matmul(&format!("{prefix}/value_matmul"), &weights, &v);
    let o = g.transpose(&format!("{prefix}/o_transpose"), &o, &[0, 2, 1, 3]);
    // `[1, t, 4, 64] -> [1, t, 256]`. The head merge width is `heads * 64` (the **value** head
    // width), not `heads * 32`: `v_proj` is `[512, 64]` while `q_proj`/`k_proj` are
    // `[512, 32]`, and `out_proj` is `[256, 512]`, which fixes the merged width at 256.
    let o = g.reshape(
        &format!("{prefix}/o_merge"),
        &o,
        &[1, total as i64, (heads * 64) as i64],
    );

    // gate = sigmoid(zn @ gate_proj); a = (o * gate) @ out_proj
    let gate = g.matmul(&format!("{prefix}/gate_proj"), &zn, w.gate_proj);
    let gate = g.unary_op(&format!("{prefix}/gate_sigmoid"), "Sigmoid", &gate, Vec::new());
    let gated = g.mul(&format!("{prefix}/gated"), &o, &gate);
    let a = g.matmul(&format!("{prefix}/out_proj"), &gated, w.out_proj);

    // zt = z + valid * sigmoid(attn_gate) * zc_norm(a, post_attn_norm/scale, dim=2)
    let post = zc_norm(g, &format!("{prefix}/post_attn_norm"), &a, w.post_attn_norm, 2, 3, channels);
    let gate_scalar = g.unary_op(&format!("{prefix}/attn_gate_sigmoid"), "Sigmoid", w.attn_gate, Vec::new());
    let mv = g.reshape(&format!("{prefix}/valid_column"), valid, &[1, total as i64, 1]);
    let gain = g.mul(&format!("{prefix}/residual_gain"), &mv, &gate_scalar);
    let scaled = g.mul(&format!("{prefix}/residual_scaled"), &gain, &post);
    let zt = g.add(&format!("{prefix}/residual"), z, &scaled);

    // h = hconvglu(zc_norm(zt, hconv_norm/scale, dim=2))
    let normalized = zc_norm(g, &format!("{prefix}/hconv_norm"), &zt, w.hconv_norm, 2, 3, channels);
    let flat = g.reshape(&format!("{prefix}/hconv_flatten"), &normalized, &[total as i64, channels as i64]);
    let h = hconvglu(g, &format!("{prefix}/hconv"), &flat, total, &w.hconv, permutation, channels);
    let h = g.reshape(&format!("{prefix}/hconv_restore"), &h, &[1, total as i64, channels as i64]);
    let masked_h = g.mul(&format!("{prefix}/hconv_masked"), &mv, &h);
    g.add(&format!("{prefix}/output"), &zt, &masked_h)
}

/// The 2D rotary embedding, exactly `encoder.rs::rope2`.
///
/// `x` is `[1, heads, total, 32]`. Only the first `n = rows*cols` tokens are rotated; the four
/// register tokens (`[n .. n+4]`) pass through untouched, which is why the output is a `Concat`
/// of the rotated slice and the original register slice rather than a rotation of the whole
/// tensor.
///
/// The rotation pairs `(x[..., 0:16], x[..., 16:32])` — a **half-split** layout, not the
/// interleaved `(even, odd)` layout `RotaryEmbedding`'s `interleaved=1` uses. With
/// `interleaved=0` the op pairs `(i, i + 16)` and that part matches; but the op also derives
/// positions from a single `position_ids` vector, while Mirage uses a **(row, col) 2D** layout
/// where dims `0..8` of each half carry the row index and dims `8..16` carry the column index.
/// `RotaryEmbedding` has no 2D position input, so it cannot express this.
pub fn rope2(
    g: &mut Graph,
    prefix: &str,
    x: &str,
    n: usize,
    total: usize,
    cols: usize,
    heads: usize,
) -> String {
    let (cs, sn) = rope_tables(n, cols);
    let cs_name = g.weight(
        &format!("const/rope_cos/{n}x{cols}"),
        &[1, 1, n, 16],
        &cs,
    );
    let sn_name = g.weight(
        &format!("const/rope_sin/{n}x{cols}"),
        &[1, 1, n, 16],
        &sn,
    );
    let heads_dim = heads as i64;
    let a = g.slice(
        &format!("{prefix}/first_half"),
        x,
        &[0, 0, 0, 0],
        &[1, heads_dim, n as i64, 16],
        &[0, 1, 2, 3],
    );
    let b = g.slice(
        &format!("{prefix}/second_half"),
        x,
        &[0, 0, 0, 16],
        &[1, heads_dim, n as i64, 32],
        &[0, 1, 2, 3],
    );
    let a_cos = g.mul(&format!("{prefix}/a_cos"), &a, &cs_name);
    let b_sin = g.mul(&format!("{prefix}/b_sin"), &b, &sn_name);
    let first = g.sub(&format!("{prefix}/first_rotated"), &a_cos, &b_sin);
    let b_cos = g.mul(&format!("{prefix}/b_cos"), &b, &cs_name);
    let a_sin = g.mul(&format!("{prefix}/a_sin"), &a, &sn_name);
    let second = g.add(&format!("{prefix}/second_rotated"), &b_cos, &a_sin);
    let rotated = g.concat(&format!("{prefix}/cat_halves"), &[&first, &second], 3);
    let registers = g.slice(
        &format!("{prefix}/registers"),
        x,
        &[0, 0, n as i64, 0],
        &[1, heads_dim, total as i64, 32],
        &[0, 1, 2, 3],
    );
    g.concat(&format!("{prefix}/cat_registers"), &[&rotated, &registers], 2)
}

pub struct AttentionWeights<'a> {
    pub attn_norm: &'a str,
    pub q_proj: &'a str,
    pub k_proj: &'a str,
    pub v_proj: &'a str,
    pub q_norm: &'a str,
    pub k_norm: &'a str,
    pub gate_proj: &'a str,
    pub out_proj: &'a str,
    pub post_attn_norm: &'a str,
    pub attn_gate: &'a str,
    pub hconv_norm: &'a str,
    pub hconv: HconvWeights<'a>,
}

/// One body block, exactly `body.rs::body_block`.
pub struct BodyWeights<'a> {
    pub mix_norm: &'a str,
    pub dw_value: &'a str,
    pub b_value: &'a str,
    pub dw_gate: &'a str,
    pub b_gate: &'a str,
    pub dw_down: &'a str,
    pub hconv_norm: &'a str,
    pub hconv: HconvWeights<'a>,
    pub grn_gamma: &'a str,
    pub grn_beta: &'a str,
}

#[allow(clippy::too_many_arguments)]
pub fn body_block(
    g: &mut Graph,
    prefix: &str,
    x: &str,
    mask: &str,
    height: usize,
    width: usize,
    permutation: &str,
    w: &BodyWeights<'_>,
) -> String {
    let channels = CHANNELS;
    let rows = height * width;
    // Z = cnorm(X, mix_norm)          (channel-axis RMS on NCHW)
    let z = zc_norm(g, &format!("{prefix}/mix_norm"), x, w.mix_norm, 1, 4, channels);
    // value = dwconv(Z, dw_value) + b_value, gate = dwconv(Z, dw_gate) + b_gate.
    // The bias travels through Conv's own bias input, exactly `stem::dwconv_bias`.
    let value = dwconv(g, &format!("{prefix}/dw_value"), &z, w.dw_value, Some(w.b_value), 1, channels);
    let gate = dwconv(g, &format!("{prefix}/dw_gate"), &z, w.dw_gate, Some(w.b_gate), 1, channels);
    let activated = silu(g, &format!("{prefix}/silu"), &gate);
    let product = g.mul(&format!("{prefix}/value_silu"), &value, &activated);
    let mixed = dwconv(g, &format!("{prefix}/dw_down"), &product, w.dw_down, None, 1, channels);
    let scaled = g.mul(&format!("{prefix}/mask_mixed"), mask, &mixed);
    let xt = g.add(&format!("{prefix}/residual"), x, &scaled);

    // xt.permute(0, 2, 3, 1): from here the channel axis is last.
    let hwc = g.transpose(&format!("{prefix}/to_nhwc"), &xt, &[0, 2, 3, 1]);
    let normalized = zc_norm(g, &format!("{prefix}/hconv_norm"), &hwc, w.hconv_norm, 3, 4, channels);
    let flat = g.reshape(&format!("{prefix}/hconv_flatten"), &normalized, &[rows as i64, channels as i64]);
    let h = hconvglu(g, &format!("{prefix}/hconv"), &flat, rows, &w.hconv, permutation, channels);
    let h = g.reshape(&format!("{prefix}/hconv_restore"), &h, &[1, height as i64, width as i64, channels as i64]);

    // GRN: a masked *global* reduction over (H, W), then a per-channel scale.
    let mask_hwc = g.transpose(&format!("{prefix}/mask_nhwc"), mask, &[0, 2, 3, 1]);
    let flat_h = g.reshape(&format!("{prefix}/flat_h"), &h, &[1, rows as i64, channels as i64]);
    let flat_mask = g.reshape(&format!("{prefix}/flat_mask"), &mask_hwc, &[1, rows as i64, 1]);
    let masked = g.mul(&format!("{prefix}/masked"), &flat_mask, &flat_h);
    let squared = g.mul(&format!("{prefix}/squared"), &masked, &masked);
    let total = g.reduce_sum(&format!("{prefix}/sum_tokens"), &squared, &[1], true);
    let eps = g.scalar("norm_epsilon", NORM_EPSILON);
    let biased = g.add(&format!("{prefix}/grn_epsilon"), &total, &eps);
    let r = g.unary_op(&format!("{prefix}/grn_sqrt"), "Sqrt", &biased, Vec::new());
    let mean = g.reduce_mean(&format!("{prefix}/grn_mean"), &r, &[2], true);
    let mean = g.add(&format!("{prefix}/grn_mean_epsilon"), &mean, &eps);
    let ratio = g.div(&format!("{prefix}/grn_ratio"), &r, &mean);
    let scaled_h = g.mul(&format!("{prefix}/gamma_h"), w.grn_gamma, &flat_h);
    let grn = g.mul(&format!("{prefix}/gamma_h_ratio"), &scaled_h, &ratio);
    let grn = g.add(&format!("{prefix}/grn_beta"), &grn, w.grn_beta);
    let g_out = g.add(&format!("{prefix}/grn"), &flat_h, &grn);
    let combined = g.mul(&format!("{prefix}/mask_g"), &flat_mask, &g_out);
    // `hwc.reshape([1, H*W, C]) + flat_mask * g`: the residual is the *flattened* pre-HConvGLU
    // tensor, not the rank-4 one. Broadcasting a rank-4 `[1,H,W,C]` against a rank-3
    // `[1,H*W,C]` happens to work when `W == H*W` (a 1×1 feature map) and is wrong everywhere
    // else, which `onnx.shape_inference(strict_mode=True)` rejects — so it is emitted as the
    // reshape the source actually performs.
    let hwc_flat = g.reshape(
        &format!("{prefix}/hwc_flatten"),
        &hwc,
        &[1, rows as i64, channels as i64],
    );
    let combined = g.add(&format!("{prefix}/combined"), &hwc_flat, &combined);
    let combined = g.reshape(
        &format!("{prefix}/to_image"),
        &combined,
        &[1, height as i64, width as i64, channels as i64],
    );
    g.transpose(&format!("{prefix}/to_nchw"), &combined, &[0, 3, 1, 2])
}

/// `dwconv` / `dwconv_bias`: HW1C weights (already permuted to O1HW), `groups = channels`,
/// symmetric zero pad of one, explicit stride.
pub fn dwconv(
    g: &mut Graph,
    prefix: &str,
    x: &str,
    weight: &str,
    bias: Option<&str>,
    stride: usize,
    channels: usize,
) -> String {
    let out = format!("{prefix}/out");
    let mut inputs = vec![x, weight];
    if let Some(b) = bias {
        inputs.push(b);
    }
    g.node(
        &format!("{prefix}/conv"),
        "Conv",
        &inputs,
        &[out.clone()],
        vec![
            ("pads", Attr::Ints(vec![1, 1, 1, 1])),
            ("strides", Attr::Ints(vec![stride as i64, stride as i64])),
            ("dilations", Attr::Ints(vec![1, 1])),
            ("group", Attr::Int(channels as i64)),
        ],
    );
    out
}
