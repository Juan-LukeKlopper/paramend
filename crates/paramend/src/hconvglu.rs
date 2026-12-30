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
//! Mirage HConvGLU: a Walsh-sequency transform, banded channel filters, tanh-GELU gate,
//! and the inverse transform.
//!
//! Semantics are taken from the pinned public Oasis reference
//! (`reference.py` revision `3d7967510c10fcdbca48a6ab325287ce3307d9fb`, `Mirage.hconvglu`):
//!
//! ```text
//! u = x @ W
//! g = tanh_gelu(band(u, gate_conv) + gate_bias)
//! v = band(u, value_conv)
//! y = band(g * v, out_conv) @ W
//! ```
//!
//! Two structural facts make this composable from ordinary tensor primitives, and both
//! are asserted against the reference rather than assumed:
//!
//! 1. `walsh_sequency(n)` is exactly a row permutation of `hadamard(n)`: `W = H[s, :]`.
//!    Applying it is therefore the fast butterfly followed by an output gather, never a
//!    dense 512x512 matmul.
//! 2. `band` is not a convolution over tokens. It is banded mixing over *channels*:
//!    `out[t, c] = sum_k w[c, k] * u_pad[t, c + k - r]` with the pad on the channel axis.
//!    It costs `C * taps` instead of `C * C`.
use crate::data::{atomic_json, file_hash};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData, activation::tanh, backend::Backend},
};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, time::Instant};
type B = Autodiff<NdArray<f32>>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    schema_version: u32,
    model_sha256: String,
    reference_sha256: String,
    #[allow(dead_code)]
    reference_revision: String,
    #[allow(dead_code)]
    torch_version: String,
    #[allow(dead_code)]
    seed: u64,
    #[allow(dead_code)]
    dtype: String,
    #[allow(dead_code)]
    component: String,
    walsh: Walsh,
    band: Bands,
    gelu: Gelu,
    case: Case,
    case_second: Second,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Walsh {
    n: usize,
    sequency_permutation: Vec<usize>,
    natural_rows_first4: Vec<f32>,
    sequency_rows_first4: Vec<f32>,
    #[allow(dead_code)]
    identity: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bands {
    cases: Vec<BandCase>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BandCase {
    input_shape: [usize; 3],
    kernel_shape: [usize; 2],
    input: Vec<f32>,
    kernel: Vec<f32>,
    output: Vec<f32>,
    output_shape: [usize; 3],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Gelu {
    input: Vec<f32>,
    output: Vec<f32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    walsh: String,
    input_shape: [usize; 3],
    input: Vec<f32>,
    output: Vec<f32>,
    output_shape: [usize; 3],
    target: Vec<f32>,
    loss: f64,
    parameter_shapes: Parameters,
    input_gradient: Vec<f32>,
    gate_conv_gradient: Vec<f32>,
    value_conv_gradient: Vec<f32>,
    out_conv_gradient: Vec<f32>,
    gate_bias_gradient: Vec<f32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    gate_conv: [usize; 2],
    value_conv: [usize; 2],
    out_conv: [usize; 2],
    gate_bias: [usize; 1],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Second {
    #[allow(dead_code)]
    name: String,
    input_shape: [usize; 3],
    input: Vec<f32>,
    output: Vec<f32>,
    output_shape: [usize; 3],
    loss_kind: String,
    input_gradient: Vec<f32>,
}
#[derive(Debug, Clone)]
/// The HConvGLU tensors: two Walsh band filters and the gate projection.
pub struct HconvParams<C: Backend> {
    /// Gate projection weights, `[C, 2]`.
    pub gate_conv: Tensor<C, 2>,
    /// Value projection weights, `[C, 2]`.
    pub value_conv: Tensor<C, 2>,
    /// Output projection weights, `[C, 2]`.
    pub out_conv: Tensor<C, 2>,
    /// Gate bias, `[C]`.
    pub gate_bias: Tensor<C, 1>,
}
#[derive(Debug, Serialize)]
struct Errors {
    max_absolute: f64,
    mean_absolute: f64,
    max_relative: f64,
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
fn values<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data: {e:?}"))?
        .to_vec())
}
fn weight(archive: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let tensor = archive
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    ensure!(tensor.dtype() == Dtype::F32, "{name}: F32 required");
    let data = tensor
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect::<Vec<_>>();
    ensure!(
        data.iter().all(|v| v.is_finite()),
        "nonfinite tensor {name}"
    );
    Ok((tensor.shape().to_vec(), data))
}
/// Bit-reversal of the Gray code: `walsh_sequency(n) == hadamard(n)[perm, :]`.
///
/// `n` must be a power of two. The returned vector is a permutation of `0..n`.
pub fn sequency_permutation(n: usize) -> Result<Vec<usize>> {
    ensure!(
        n.is_power_of_two() && n >= 2,
        "n must be a power of two >= 2"
    );
    let bits = n.trailing_zeros();
    let mut permutation = Vec::with_capacity(n);
    for j in 0..n {
        let gray = j ^ (j >> 1);
        let mut reversed = 0usize;
        for bit in 0..bits {
            reversed = (reversed << 1) | ((gray >> bit) & 1);
        }
        permutation.push(reversed);
    }
    Ok(permutation)
}
/// Natural-order normalised Walsh-Hadamard matrix, row-major `n * n` f32.
///
/// `H[i][j] = (-1)^popcount(i & j) / sqrt(n)`. Materialised only for verification and for
/// small `n`; the operator itself uses [`hadamard_transform`].
pub fn hadamard(n: usize) -> Result<Vec<f32>> {
    ensure!(
        n.is_power_of_two() && n >= 2,
        "n must be a power of two >= 2"
    );
    let scale = 1.0 / (n as f64).sqrt();
    let mut matrix = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let negative = (i & j).count_ones() % 2 == 1;
            matrix.push(if negative {
                -(scale as f32)
            } else {
                scale as f32
            });
        }
    }
    Ok(matrix)
}
/// Sequency-order Walsh matrix, `hadamard(n)[perm, :]` row-major.
pub fn walsh_sequency(n: usize) -> Result<Vec<f32>> {
    let natural = hadamard(n)?;
    let permutation = sequency_permutation(n)?;
    let mut matrix = Vec::with_capacity(n * n);
    for row in permutation {
        matrix.extend_from_slice(&natural[row * n..(row + 1) * n]);
    }
    Ok(matrix)
}
/// Apply the normalised natural-order Hadamard transform along the last axis.
///
/// Standard in-place radix-2 butterfly: for `h = 1, 2, 4, ...` replace every pair
/// `(a, b)` that sits `h` apart inside each block of `2h` by `(a+b, a-b)`. After
/// `log2(n)` stages this equals `x @ H` for the `H` of [`hadamard`], up to the final
/// `1/sqrt(n)` normalisation. Every step is a reshape plus addition/subtraction, so the
/// whole transform is differentiable.
pub fn hadamard_transform<C: Backend, const D: usize>(x: Tensor<C, D>) -> Tensor<C, D> {
    let width = x.dims()[D - 1];
    if width <= 1 {
        return x;
    }
    let shape = x.dims();
    let rows = shape[..D - 1].iter().product();
    let mut current = x.reshape([rows, width]);
    let mut half = 1;
    while half < width {
        let blocks = width / (2 * half);
        let view = current.reshape([rows, blocks, 2, half]);
        let a = view.clone().narrow(2, 0, 1).reshape([rows, blocks, half]);
        let b = view.narrow(2, 1, 1).reshape([rows, blocks, half]);
        let sum = a.clone() + b.clone();
        let difference = a - b;
        let paired = Tensor::cat(
            vec![sum.unsqueeze_dim::<4>(2), difference.unsqueeze_dim::<4>(2)],
            2,
        );
        current = paired.reshape([rows, width]);
        half *= 2;
    }
    (current / (width as f32).sqrt()).reshape(shape)
}
/// Apply the sequency-order Walsh transform along the last axis.
///
/// Equivalent to `x @ walsh_sequency(n)`, i.e. `(x @ H)[..., perm]`, implemented as the
/// butterfly plus an output gather.
pub fn walsh_transform<C: Backend, const D: usize>(x: Tensor<C, D>) -> Result<Tensor<C, D>> {
    let width = x.dims()[D - 1];
    if width == 1 {
        return Ok(x);
    }
    let permutation = sequency_permutation(width)?;
    let device = x.device();
    let indices = Tensor::<C, 1, burn::tensor::Int>::from_data(
        TensorData::new(
            permutation.iter().map(|v| *v as i64).collect::<Vec<_>>(),
            [width],
        ),
        &device,
    );
    Ok(hadamard_transform(x).select(D - 1, indices))
}
/// tanh-approximated GELU, matching `F.gelu(x, approximate="tanh")`.
///
/// `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. Burn's `activation::gelu` is the
/// exact-erf variant, which is a different function, so it must not be used here.
pub fn tanh_gelu<C: Backend, const D: usize>(x: Tensor<C, D>) -> Tensor<C, D> {
    const COEFFICIENT: f32 = 0.797_884_6; // sqrt(2 / pi)
    let cubic = x.clone() * x.clone() * x.clone();
    let inner = (x.clone() + cubic.mul_scalar(0.044_715)).mul_scalar(COEFFICIENT);
    (tanh(inner).add_scalar(1.0) * x).mul_scalar(0.5)
}
/// Equivalent original tanh-GELU with bounded exponential arithmetic.
///
/// Uses `x * sigmoid(2*u)` with the original polynomial and constants. Separate
/// positive and negative branches avoid `1 + tanh(u)` cancellation and avoid
/// reconstructing a derivative from a rounded saturated tanh. Both exponential
/// arguments are nonpositive, including the inactive branch. This is an explicit
/// numerical intervention; [`tanh_gelu`] retains historical arithmetic.
pub fn tanh_gelu_stable<C: Backend, const D: usize>(x: Tensor<C, D>) -> Tensor<C, D> {
    let cubic = x.clone() * x.clone() * x.clone();
    let inner = (x.clone() + cubic.mul_scalar(0.044_715)).mul_scalar(0.797_884_6f32);
    let negative = inner.clone().lower_elem(0.0);
    let positive_exp = (-inner.clone().clamp_min(0.0).mul_scalar(2.0)).exp();
    let negative_exp = inner.clamp_max(0.0).mul_scalar(2.0).exp();
    let positive = x.clone() / positive_exp.add_scalar(1.0);
    let negative_value = x * negative_exp.clone() / negative_exp.add_scalar(1.0);
    positive.mask_where(negative, negative_value)
}
/// Logistic sigmoid with bounded exponentials and dtype-preserving derivatives.
///
/// Both branch exponentials have nonpositive arguments. Tensor division retains
/// the backend's scalar precision. Unlike Burn 0.20.1's default sigmoid, this
/// expression does not cast FP64 inputs to FP32 or reconstruct its derivative
/// from a saturated rounded sigmoid output. Original sigmoid defaults elsewhere
/// remain unchanged unless the explicit stable activation policy is selected.
pub fn sigmoid_stable<C: Backend, const D: usize>(x: Tensor<C, D>) -> Tensor<C, D> {
    let negative = x.clone().lower_elem(0.0);
    let pos = (-x.clone().clamp_min(0.0)).exp();
    let neg = x.clamp_max(0.0).exp();
    let ones = Tensor::ones_like(&pos);
    let positive = ones / pos.add_scalar(1.0);
    let negative_value = neg.clone() / neg.add_scalar(1.0);
    positive.mask_where(negative, negative_value)
}
/// Banded mixing over the last (channel) axis.
///
/// `out[..., c] = sum_k kernel[c, k] * padded[..., c + k - r]`, `r = (taps - 1) / 2`,
/// where the pad is symmetric zero padding on the last axis. `kernel` is `[C, taps]`.
///
/// Implemented as pad -> unfold -> broadcast multiply -> sum, which is `C * taps`
/// multiply-adds and remains differentiable in both arguments. `unfold` raises the rank,
/// so the leading axes are flattened to one and restored afterwards.
pub fn band<C: Backend, const D: usize>(
    u: Tensor<C, D>,
    kernel: Tensor<C, 2>,
) -> Result<Tensor<C, D>> {
    let [channels, taps] = kernel.dims();
    ensure!(taps % 2 == 1 && taps >= 1, "band kernel must have odd taps");
    let shape = u.dims();
    ensure!(
        shape[D - 1] == channels,
        "band kernel rows must match the channel axis"
    );
    let rows = shape[..D - 1].iter().product();
    let radius = (taps - 1) / 2;
    let flat = u.reshape([rows, channels]);
    let padded = flat.pad(
        (radius, radius, 0, 0),
        burn::tensor::ops::PadMode::Constant(0.0),
    );
    let windows = padded.unfold(1, taps, 1); // [rows, channels, taps]
    let kernel = kernel.reshape([1, channels, taps]);
    let mixed = (windows * kernel).sum_dim(2); // [rows, channels]
    Ok(mixed.reshape(shape))
}
/// Full Mirage HConvGLU over `[.., tokens, channels]` with the channel axis last.
///
/// `walsh` selects the transform used by the reference's `OPTS["walsh"]`: `"sequency"`
/// (the pinned default) or `"natural"`.
pub fn hconvglu<C: Backend, const D: usize>(
    x: Tensor<C, D>,
    params: &HconvParams<C>,
    walsh: WalshOrder,
) -> Result<Tensor<C, D>> {
    let channels = x.dims()[D - 1];
    ensure!(
        channels == params.gate_conv.dims()[0] && channels == params.gate_bias.dims()[0],
        "hconvglu parameter width does not match the input"
    );
    band_hconvglu(x, params, walsh, channels, false)
}
/// Original HConvGLU with the explicit [`tanh_gelu_stable`] intervention.
///
/// # Errors
/// Rejects input/parameter width mismatches and invalid band or Walsh shapes,
/// using the same checks as [`hconvglu`]. Historical arithmetic stays selectable.
pub fn hconvglu_stable<C: Backend, const D: usize>(
    x: Tensor<C, D>,
    params: &HconvParams<C>,
    walsh: WalshOrder,
) -> Result<Tensor<C, D>> {
    ensure!(
        D > 0 && x.dims().iter().all(|n| *n > 0),
        "empty HConvGLU input"
    );
    let channels = x.dims()[D - 1];
    ensure!(
        channels == params.gate_conv.dims()[0] && channels == params.gate_bias.dims()[0],
        "hconvglu parameter width does not match the input"
    );
    band_hconvglu(x, params, walsh, channels, true)
}
/// Rank-agnostic core: `bias` is broadcast by reshaping to the input's leading rank.
fn band_hconvglu<C: Backend, const D: usize>(
    x: Tensor<C, D>,
    params: &HconvParams<C>,
    walsh: WalshOrder,
    channels: usize,
    stable: bool,
) -> Result<Tensor<C, D>> {
    let forward = |t: Tensor<C, D>| -> Result<Tensor<C, D>> {
        match walsh {
            WalshOrder::Sequency => walsh_transform(t),
            WalshOrder::Natural => Ok(hadamard_transform(t)),
        }
    };
    let u = forward(x)?;
    let gate_input =
        band(u.clone(), params.gate_conv.clone())? + broadcast_bias(&params.gate_bias, channels)?;
    let gate = if stable {
        tanh_gelu_stable(gate_input)
    } else {
        tanh_gelu(gate_input)
    };
    let value = band(u, params.value_conv.clone())?;
    band(gate * value, params.out_conv.clone()).and_then(forward)
}
/// Broadcast a `[C]` bias over the leading axes of a `[.., C]` tensor.
///
/// `reshape` to `[1, ..., 1, C]` keeps the bias on the autodiff graph; recopying the
/// values through `TensorData` would drop its gradient silently.
fn broadcast_bias<C: Backend, const D: usize>(
    bias: &Tensor<C, 1>,
    channels: usize,
) -> Result<Tensor<C, D>> {
    ensure!(bias.dims()[0] == channels, "bias width mismatch");
    ensure!(bias.shape().num_dims() == 1, "bias must be rank 1");
    let mut leading = [1usize; D];
    leading[D - 1] = channels;
    Ok(bias.clone().reshape(leading))
}
/// Which Walsh ordering the reference uses, from `OPTS["walsh"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalshOrder {
    /// `OPTS["walsh"] == "sequency"`, the pinned default.
    Sequency,
    /// `OPTS["walsh"] == "natural"`.
    Natural,
}
impl WalshOrder {
    /// Parse the reference's option string.
    pub fn parse(value: &str) -> Result<Self> {
        Ok(match value {
            "sequency" => Self::Sequency,
            "natural" => Self::Natural,
            other => anyhow::bail!("unsupported Walsh order {other}"),
        })
    }
}
/// Verify the operator against the pinned-reference fixture.
pub fn verify(
    fixture_path: &Path,
    checkpoint_path: &Path,
    output_path: &Path,
) -> Result<serde_json::Value> {
    let start = Instant::now();
    let f: Fixture = serde_json::from_slice(&fs::read(fixture_path)?)?;
    ensure!(
        f.schema_version == 1,
        "unsupported hconvglu fixture version"
    );
    ensure!(
        file_hash(checkpoint_path)? == f.model_sha256,
        "hconvglu checkpoint hash mismatch"
    );
    let n = f.walsh.n;
    let permutation = sequency_permutation(n)?;
    ensure!(
        permutation == f.walsh.sequency_permutation,
        "sequency permutation differs from the reference"
    );
    let natural = hadamard(n)?;
    let sequency = walsh_sequency(n)?;
    let first_four = 4 * n;
    let natural_error = errors(&natural[..first_four], &f.walsh.natural_rows_first4)?;
    let sequency_error = errors(&sequency[..first_four], &f.walsh.sequency_rows_first4)?;
    // The identity itself: every row of the sequency matrix equals a row of the natural one.
    let mut row_identity = true;
    for (row, permuted) in permutation.iter().enumerate() {
        let a = &sequency[row * n..(row + 1) * n];
        let b = &natural[permuted * n..(permuted + 1) * n];
        if a.iter().zip(b).any(|(x, y)| x != y) {
            row_identity = false;
        }
    }
    ensure!(row_identity, "sequency matrix is not a row permutation");
    let device = Default::default();
    B::seed(&device, 0);
    // --- band unit cases
    let mut band_errors = Vec::new();
    for case in &f.band.cases {
        let u = Tensor::<B, 3>::from_data(
            TensorData::new(case.input.clone(), case.input_shape),
            &device,
        )
        .require_grad();
        let k = Tensor::<B, 2>::from_data(
            TensorData::new(case.kernel.clone(), case.kernel_shape),
            &device,
        )
        .require_grad();
        let actual = band(u, k)?;
        ensure!(actual.dims() == case.output_shape, "band output shape");
        band_errors.push(errors(&values(actual)?, &case.output)?);
    }
    // --- gelu unit case
    let gx = Tensor::<B, 1>::from_data(
        TensorData::new(f.gelu.input.clone(), [f.gelu.input.len()]),
        &device,
    );
    let gelu_error = errors(&values(tanh_gelu(gx))?, &f.gelu.output)?;
    // --- full operator, real body_0 weights loaded from the checkpoint
    let bytes = fs::read(checkpoint_path)?;
    let archive = SafeTensors::deserialize(&bytes)?;
    let (gate_shape, gate_conv) = weight(&archive, "body_0/hconv/gate_conv")?;
    let (value_shape, value_conv) = weight(&archive, "body_0/hconv/value_conv")?;
    let (out_shape, out_conv) = weight(&archive, "body_0/hconv/out_conv")?;
    let (bias_shape, gate_bias) = weight(&archive, "body_0/hconv/gate_bias")?;
    ensure!(
        gate_shape == f.case.parameter_shapes.gate_conv
            && value_shape == f.case.parameter_shapes.value_conv
            && out_shape == f.case.parameter_shapes.out_conv
            && bias_shape == f.case.parameter_shapes.gate_bias,
        "hconvglu parameter shapes differ from the fixture"
    );
    let make = |data: Vec<f32>, shape: [usize; 2]| {
        Tensor::<B, 2>::from_data(TensorData::new(data, shape), &device).require_grad()
    };
    let gate = make(gate_conv.clone(), f.case.parameter_shapes.gate_conv);
    let value = make(value_conv.clone(), f.case.parameter_shapes.value_conv);
    let out = make(out_conv.clone(), f.case.parameter_shapes.out_conv);
    let bias = Tensor::<B, 1>::from_data(
        TensorData::new(gate_bias.clone(), f.case.parameter_shapes.gate_bias),
        &device,
    )
    .require_grad();
    let params = HconvParams {
        gate_conv: gate.clone(),
        value_conv: value.clone(),
        out_conv: out.clone(),
        gate_bias: bias.clone(),
    };
    let order = WalshOrder::parse(&f.case.walsh)?;
    let x = Tensor::<B, 3>::from_data(
        TensorData::new(f.case.input.clone(), f.case.input_shape),
        &device,
    )
    .require_grad();
    let y = hconvglu(x.clone(), &params, order)?;
    ensure!(y.dims() == f.case.output_shape, "hconvglu output shape");
    let forward = errors(&values(y.clone())?, &f.case.output)?;
    let target = Tensor::<B, 3>::from_data(
        TensorData::new(f.case.target.clone(), f.case.output_shape),
        &device,
    );
    let loss = (y * target).mean();
    let scalar = loss.clone().into_scalar() as f64;
    let grads = loss.backward();
    let gx_in = values(x.grad(&grads).context("missing input gradient")?)?;
    let gg = values(gate.grad(&grads).context("missing gate gradient")?)?;
    let gv = values(value.grad(&grads).context("missing value gradient")?)?;
    let go = values(out.grad(&grads).context("missing out gradient")?)?;
    let gb = values(bias.grad(&grads).context("missing bias gradient")?)?;
    let input_error = errors(&gx_in, &f.case.input_gradient)?;
    let gate_error = errors(&gg, &f.case.gate_conv_gradient)?;
    let value_error = errors(&gv, &f.case.value_conv_gradient)?;
    let out_error = errors(&go, &f.case.out_conv_gradient)?;
    let bias_error = errors(&gb, &f.case.gate_bias_gradient)?;
    // --- second shape through the same weights (catches token-axis layout errors)
    let x2 = Tensor::<B, 3>::from_data(
        TensorData::new(f.case_second.input.clone(), f.case_second.input_shape),
        &device,
    )
    .require_grad();
    let y2 = hconvglu(x2.clone(), &params, order)?;
    ensure!(
        y2.dims() == f.case_second.output_shape,
        "hconvglu second output shape"
    );
    let second_forward = errors(&values(y2.clone())?, &f.case_second.output)?;
    ensure!(
        f.case_second.loss_kind == "mean_square",
        "unexpected second-case loss kind"
    );
    let second_loss = y2.powf_scalar(2.0).mean();
    let second_graph = second_loss.backward();
    let second_input = errors(
        &values(x2.grad(&second_graph).context("missing second gradient")?)?,
        &f.case_second.input_gradient,
    )?;
    // The Walsh variants must agree with the permutation relation: applying the sequency
    // transform equals applying the natural transform then selecting the output columns.
    let probe = Tensor::<B, 3>::from_data(
        TensorData::new(f.case.input.clone(), f.case.input_shape),
        &device,
    );
    let permuted = Tensor::<B, 1, burn::tensor::Int>::from_data(
        TensorData::new(
            permutation.iter().map(|v| *v as i64).collect::<Vec<_>>(),
            [n],
        ),
        &device,
    );
    let via_sequency = values(walsh_transform(probe.clone())?)?;
    let via_natural = values(hadamard_transform(probe.clone()).select(2, permuted))?;
    let variant_error = errors(&via_sequency, &via_natural)?;
    let tolerance = serde_json::json!({"forward_absolute":2e-5,"input_gradient_absolute":2e-5,
        "gate_gradient_absolute":2e-5,"value_gradient_absolute":2e-5,
        "out_gradient_absolute":2e-5,"bias_gradient_absolute":2e-6,
        "loss_absolute":1e-6,"walsh_absolute":0.0,"variant_absolute":1e-5});
    let passed = forward.max_absolute <= 2e-5
        && input_error.max_absolute <= 2e-5
        && gate_error.max_absolute <= 2e-5
        && value_error.max_absolute <= 2e-5
        && out_error.max_absolute <= 2e-5
        && bias_error.max_absolute <= 2e-6
        && (scalar - f.case.loss).abs() <= 1e-6
        && second_forward.max_absolute <= 2e-5
        && second_input.max_absolute <= 2e-5
        && natural_error.max_absolute == 0.0
        && sequency_error.max_absolute == 0.0
        && variant_error.max_absolute <= 1e-5
        && band_errors.iter().all(|e| e.max_absolute <= 2e-5)
        && gelu_error.max_absolute <= 1e-6;
    let report = serde_json::json!({
        "schema_version":1,
        "component":"Mirage HConvGLU (Walsh-sequency transform, banded channel filters, tanh-GELU)",
        "backend":"Burn0.20.1 NdArray Autodiff F32 CPU",
        "fixture_sha256":file_hash(fixture_path)?,
        "checkpoint_sha256":f.model_sha256,
        "reference_sha256":f.reference_sha256,
        "case_name":f.case.name,
        "walsh_order":f.case.walsh,
        "input_shape":f.case.input_shape,
        "output_shape":f.case.output_shape,
        "walsh_matrix_errors":{"natural":natural_error,"sequency":sequency_error,
            "row_permutation_identity":row_identity},
        "band_unit_errors":band_errors,
        "gelu_error":gelu_error,
        "forward_errors":forward,
        "input_gradient_errors":input_error,
        "gate_conv_gradient_errors":gate_error,
        "value_conv_gradient_errors":value_error,
        "out_conv_gradient_errors":out_error,
        "gate_bias_gradient_errors":bias_error,
        "second_shape":{"input_shape":f.case_second.input_shape,
            "forward_errors":second_forward,"input_gradient_errors":second_input},
        "walsh_variant_cross_check":variant_error,
        "rust_loss":scalar,
        "reference_loss":f.case.loss,
        "seconds":start.elapsed().as_secs_f64(),
        "tolerances":tolerance,
        "passed":passed,
        "limitation":"Operator parity only. No body block, no encoder, and no training or fine-tune claim."
    });
    atomic_json(output_path, &report)?;
    ensure!(
        passed,
        "hconvglu numerical parity failed; inspect {}",
        output_path.display()
    );
    Ok(report)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_gelu_has_independent_scalar_derivatives() -> Result<()> {
        use burn::backend::{Autodiff, NdArray};
        type Ad = Autodiff<NdArray<f32>>;
        let mut input = vec![
            -40., -15., -8., -5., -3., -1., -0.75246, -0.1, 0., 0.1, 1., 3., 5., 8., 15., 40.,
        ];
        input.extend((0..1024).map(|i| ((i as f32 + 0.5) * 0.173).sin() * 10.));
        let upstream: Vec<f32> = (0..input.len())
            .map(|i| if i % 2 == 0 { 0.7 } else { -1.3 })
            .collect();
        let x = Tensor::<Ad, 1>::from_data(
            TensorData::new(input.clone(), [input.len()]),
            &Default::default(),
        )
        .require_grad();
        let y = tanh_gelu_stable(x.clone());
        let output = values(y.clone())?;
        let dy = Tensor::<Ad, 1>::from_data(
            TensorData::new(upstream.clone(), [input.len()]),
            &Default::default(),
        );
        let grads = (y * dy).sum().backward();
        let gradient = values(
            x.grad(&grads)
                .ok_or_else(|| anyhow::anyhow!("missing activation gradient"))?,
        )?;
        for (i, &v) in input.iter().enumerate() {
            let v = f64::from(v);
            let a = f64::from(0.797_884_6f32);
            let c = f64::from(0.044_715f32);
            let u = a * (v + c * v.powi(3));
            let e = (-2. * u.abs()).exp();
            let s = if u < 0. { e / (1. + e) } else { 1. / (1. + e) };
            let derivative = s + 2. * v * e / (1. + e).powi(2) * a * (1. + 3. * c * v * v);
            let expected = f64::from(upstream[i]) * derivative;
            assert!((f64::from(output[i]) - v * s).abs() < 2e-6, "forward {v}");
            assert!(
                (f64::from(gradient[i]) - expected).abs() < 2e-6,
                "backward {v}: {} != {expected}",
                gradient[i]
            );
            // Deliberate identity-gradient corruption must fail on the curved region.
            if (-1.0..=-0.1).contains(&v) {
                assert!((f64::from(upstream[i]) - expected).abs() > 0.1);
            }
        }
        Ok(())
    }
    #[test]
    fn fp64_tensor_division_avoids_scalar_backward_cast() -> Result<()> {
        use burn::backend::{Autodiff, NdArray};
        type Ad = Autodiff<NdArray<f64>>;
        let divisor = f64::from(512f32.sqrt());
        let x = Tensor::<Ad, 1>::from_data([2f64, -3f64], &Default::default()).require_grad();
        let scalar_grads = x.clone().div_scalar(divisor).sum().backward();
        let tensor_grads = (x.clone() / Tensor::<Ad, 1>::from_data([divisor], &Default::default()))
            .sum()
            .backward();
        let read = |t: Tensor<NdArray<f64>, 1>| -> Result<Vec<f64>> {
            Ok(t.into_data()
                .as_slice::<f64>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?
                .to_vec())
        };
        let scalar = read(
            x.grad(&scalar_grads)
                .ok_or_else(|| anyhow::anyhow!("missing scalar gradient"))?,
        )?;
        let tensor = read(
            x.grad(&tensor_grads)
                .ok_or_else(|| anyhow::anyhow!("missing tensor gradient"))?,
        )?;
        for (&s, &t) in scalar.iter().zip(&tensor) {
            assert!(
                (s - 1. / divisor).abs() > 1e-10,
                "pinned Burn issue changed; inspect reference"
            );
            assert!((t - 1. / divisor).abs() < 1e-16);
            assert_eq!(s, f64::from(1f32 / divisor as f32));
        }
        Ok(())
    }
    #[test]
    fn stable_sigmoid_preserves_fp64_gate_derivatives() -> Result<()> {
        use burn::backend::{Autodiff, NdArray};
        type Ad = Autodiff<NdArray<f64>>;
        let input: Vec<f64> = vec![
            -40.,
            -15.,
            -7.066959857940674,
            -1.,
            0.,
            1.,
            7.066959857940674,
            15.,
            40.,
        ];
        let x = Tensor::<Ad, 1>::from_data(
            TensorData::new(input.clone(), [input.len()]),
            &Default::default(),
        )
        .require_grad();
        let y = sigmoid_stable(x.clone());
        let output = y
            .clone()
            .into_data()
            .as_slice::<f64>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .to_vec();
        let gradients = y.sum().backward();
        let derivative = x
            .grad(&gradients)
            .ok_or_else(|| anyhow::anyhow!("missing sigmoid gradient"))?
            .into_data()
            .as_slice::<f64>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .to_vec();
        for (i, v) in input.into_iter().enumerate() {
            let t = (v * 0.5).tanh();
            let expected_output = 0.5 * (1. + t);
            let exp = (-v.abs()).exp();
            let expected_derivative = exp / (1. + exp).powi(2);
            assert!((output[i] - expected_output).abs() < 2e-16);
            assert!((derivative[i] - expected_derivative).abs() < 1e-16);
        }
        Ok(())
    }
    #[test]
    fn sequency_permutation_is_a_permutation() -> Result<()> {
        for n in [2usize, 4, 16, 512] {
            let permutation = sequency_permutation(n)?;
            let mut sorted = permutation.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>());
        }
        Ok(())
    }
    #[test]
    fn sequency_is_a_row_permutation_of_natural() -> Result<()> {
        let n = 8;
        let natural = hadamard(n)?;
        let sequency = walsh_sequency(n)?;
        for (row, source) in sequency_permutation(n)?.iter().enumerate() {
            assert_eq!(
                &sequency[row * n..(row + 1) * n],
                &natural[source * n..(source + 1) * n]
            );
        }
        Ok(())
    }
    #[test]
    fn butterfly_equals_dense_natural_transform() -> Result<()> {
        // Small dense check: the butterfly must be exactly x @ H.
        let n = 8;
        let matrix = hadamard(n)?;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.375) - 1.0).collect();
        let device = Default::default();
        let tensor = Tensor::<B, 2>::from_data(TensorData::new(x.clone(), [1, n]), &device);
        let actual = values(hadamard_transform(tensor))?;
        let expected: Vec<f32> = (0..n)
            .map(|j| (0..n).map(|i| x[i] * matrix[i * n + j]).sum())
            .collect();
        let error = errors(&actual, &expected)?;
        assert!(error.max_absolute <= 1e-6, "{error:?}");
        Ok(())
    }
    #[test]
    fn band_rejects_even_taps() {
        let device = Default::default();
        let u = Tensor::<B, 2>::from_data(TensorData::new(vec![0.0; 4], [1, 4]), &device);
        let k = Tensor::<B, 2>::from_data(TensorData::new(vec![0.0; 8], [4, 2]), &device);
        assert!(band(u, k).is_err());
    }
    #[test]
    fn gelu_is_zero_at_the_origin() -> Result<()> {
        let device = Default::default();
        let x = Tensor::<B, 1>::from_data(TensorData::new(vec![0.0f32], [1]), &device);
        assert_eq!(values(tanh_gelu(x))?, vec![0.0]);
        Ok(())
    }
    #[test]
    fn walsh_order_parsing_is_strict() -> Result<()> {
        assert_eq!(WalshOrder::parse("sequency")?, WalshOrder::Sequency);
        assert_eq!(WalshOrder::parse("natural")?, WalshOrder::Natural);
        assert!(WalshOrder::parse("fast").is_err());
        Ok(())
    }
}
