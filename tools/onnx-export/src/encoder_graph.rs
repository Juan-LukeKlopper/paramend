//! Emit the Mirage **encoder** (image → `E`, `S16`, `S8`) as an ONNX graph.
//!
//! Attribution/modification notice: this emitter transcribes operations from the
//! Oasis-derived Paramend encoder (`crates/paramend/src/encoder.rs`, `body.rs`,
//! `hconvglu.rs`, `stem.rs`), adapted from the pinned Oasis reference implementation
//! (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
//! ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0
//! (see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md). Changes: graph-building
//! rewrite to an ONNX emitter with explicit node names and shape/identity checks;
//! arithmetic/operator conventions follow the pinned implementation.
//!
//! **Provenance.** This module is `tools/onnx-verify/encoder-emit/src/main.rs` with its `main()`
//! replaced by [`emit_encoder`]; the graph-building code is unchanged. That emitter is the one
//! nodes, 874 initializers, `onnx.checker` pass, independent ONNX Runtime). `crates/paramend`
//! is **read-only** here: nothing in this crate writes into it, and the emitter it copies is not
//! modified either — `src/proto.rs`, `src/graph.rs` and `src/ops.rs` are byte-identical copies
//! whose sha256 the package manifest records against the upstream files.
//!
//! Every node is named after the Paramend call it transcribes
//! (`body_3/hconv/walsh_fwd/stage4/sum`, `top_7/attn/softmax`, …) so the artifact can be audited
//! against `encoder.rs`, `body.rs`, `hconvglu.rs` and `stem.rs` line by line.
//!
//! # The three operator facts this emitter depends on
//!
//! 1. `band()` mixes over the **channel** axis, not tokens: `[rows, C] × [C, taps] → [rows, C]`
//!    with a zero pad of `radius` on each side. It is `Pad → Gather → Mul → ReduceSum`, which
//!    materialises exactly `unfold`'s `[rows, C, taps]` window tensor.
//! 2. `walsh_sequency(n) == hadamard(n)[s, :]` exactly (`hconvglu.rs`, measured 0.0 at n = 512),
//!    so the sequency transform is the radix-2 butterfly plus an **output** gather.
//! 3. `tanh_gelu` is the tanh approximation, never Burn's erf `gelu`.
//!
//! # What this emitter deliberately does **not** do
//!
//! It does not replace attention with the opset-23 `Attention` op (`ops::attention`'s doc comment
//! says why that would be a different function), and it does not substitute a dense Walsh matrix
//! (`ops::hadamard_transform` keeps the butterfly's stage order and its single final scaling).

use crate::graph::Graph;
use crate::ops;
use crate::proto::{self, Attr, Node};
use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};
use std::{collections::BTreeMap, fs, path::Path};

const CHANNELS: usize = 512;
const STEM_WIDTHS: [(usize, usize); 4] = [(32, 64), (64, 128), (128, 256), (256, 512)];
const STEM_STRIDES: [usize; 5] = [2, 4, 8, 16, 32];
const STEM_CHANNELS: [usize; 5] = [32, 64, 128, 256, 512];

// =============================================================================================
// Weights
// =============================================================================================

#[derive(Debug, Clone)]
struct Weight {
    shape: Vec<usize>,
    data: Vec<f32>,
}

type Weights = BTreeMap<String, Weight>;

fn load_weights(path: &Path) -> Result<Weights> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let archive = SafeTensors::deserialize(&bytes)?;
    let mut out = BTreeMap::new();
    for (name, shape) in paramend::encoder::parameter_shapes() {
        let view = archive
            .tensor(&name)
            .with_context(|| format!("missing encoder tensor {name}"))?;
        ensure!(
            view.dtype() == Dtype::F32,
            "{name}: expected F32, found {:?}",
            view.dtype()
        );
        ensure!(
            view.shape() == shape.as_slice(),
            "{name}: checkpoint shape {:?} differs from the public shape map {shape:?}",
            view.shape()
        );
        let data: Vec<f32> = view
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "{name}: non-finite weight"
        );
        out.insert(name, Weight { shape, data });
    }
    ensure!(
        out.len() == 417,
        "encoder is 417 tensors, loaded {}",
        out.len()
    );
    Ok(out)
}

/// Row-major permutation of a dense f32 buffer. Used only for the two documented layout
/// transforms (HWIO → OIHW, HW1C → O1HW), which are pure index permutations of a *constant*.
fn permute(data: &[f32], shape: &[usize], axes: &[usize]) -> (Vec<usize>, Vec<f32>) {
    let rank = shape.len();
    assert_eq!(axes.len(), rank, "permutation rank");
    let out_shape: Vec<usize> = axes.iter().map(|a| shape[*a]).collect();
    let count: usize = shape.iter().product();
    let mut stride = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
    let mut out = vec![0.0f32; count];
    let mut index = vec![0usize; rank];
    for slot in out.iter_mut() {
        // Position along each *output* axis maps to the corresponding *input* axis.
        let mut source = 0usize;
        for (output_axis, position) in index.iter().enumerate() {
            source += stride[axes[output_axis]] * *position;
        }
        *slot = data[source];
        for axis in (0..rank).rev() {
            index[axis] += 1;
            if index[axis] < out_shape[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    (out_shape, out)
}

// =============================================================================================
// Configuration
// =============================================================================================

/// How much of the encoder to emit.
///
/// The ladder exists so the report can state the *largest* subgraph that actually runs, rather
/// than assuming the whole graph works because its parts do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ladder {
    /// The stem alone: image → `silu(feats[32])` `[1,512,side,side]`.
    Stem,
    /// All five masked stage outputs: image → `feats[2..32]`.
    Stages,
    /// The stem plus one body block: image → `body_0(silu(feats[32]))`.
    Body1,
    /// The stem plus all 16 body blocks: image → `X16`.
    Body16,
    /// Stem + body + attention: the full encoder → `E`, `S16`, `S8`.
    Encoder,
}

impl Ladder {
    fn as_str(self) -> &'static str {
        match self {
            Self::Stem => "stem",
            Self::Stages => "stages",
            Self::Body1 => "body1",
            Self::Body16 => "body16",
            Self::Encoder => "encoder",
        }
    }

    fn body_depth(self) -> usize {
        match self {
            Self::Stem | Self::Stages => 0,
            Self::Body1 => 1,
            Self::Body16 | Self::Encoder => 16,
        }
    }
}

struct Config {
    canvas: usize,
    ladder: Ladder,
}

impl Config {
    fn side(&self) -> usize {
        self.canvas / 32
    }
    fn tokens(&self) -> usize {
        self.side() * self.side()
    }
}

// =============================================================================================
// Stem
// =============================================================================================

/// `conv3`: HWIO weights (permuted offline to OIHW), symmetric zero pad of one, explicit stride,
/// `pads = [1,1,1,1]`. Exactly `crate::stem::conv3`.
fn conv3(g: &mut Graph, prefix: &str, x: &str, weight: &str, stride: usize) -> String {
    let out = format!("{prefix}/out");
    g.node(
        &format!("{prefix}/conv"),
        "Conv",
        &[x, weight],
        &[out.clone()],
        vec![
            ("pads", Attr::Ints(vec![1, 1, 1, 1])),
            ("strides", Attr::Ints(vec![stride as i64, stride as i64])),
            ("dilations", Attr::Ints(vec![1, 1])),
            ("group", Attr::Int(1)),
        ],
    );
    out
}

/// `pw`: `[1,C,H,W] → NHWC → [H*W, C] @ kernel → NHWC → NCHW`, exactly `crate::stem::pw`.
fn pointwise(
    g: &mut Graph,
    prefix: &str,
    x: &str,
    kernel: &str,
    rows: usize,
    in_channels: usize,
    out_channels: usize,
    extent: usize,
) -> String {
    let last = g.transpose(&format!("{prefix}/to_nhwc"), x, &[0, 2, 3, 1]);
    let flat = g.reshape(
        &format!("{prefix}/flatten"),
        &last,
        &[rows as i64, in_channels as i64],
    );
    let projected = g.matmul(&format!("{prefix}/matmul"), &flat, kernel);
    let as_image = g.reshape(
        &format!("{prefix}/to_image"),
        &projected,
        &[1, extent as i64, extent as i64, out_channels as i64],
    );
    g.transpose(&format!("{prefix}/to_nchw"), &as_image, &[0, 3, 1, 2])
}

/// The five masked, pre-silu stem stage outputs, exactly `crate::stem::stem_stages`.
fn stem_stages(g: &mut Graph, canvas: usize) -> Result<[String; 5]> {
    let mut stages: Vec<String> = Vec::with_capacity(5);
    let first = conv3(g, "stem/stride2", "image", "stem/w0", 2);
    let first = ops::zc_norm(
        g,
        "stem/stride2/cnorm",
        &first,
        "stem/norm_0/scale",
        1,
        4,
        32,
    );
    stages.push(g.mul("stem/stride2/mask", &first, "mask_2"));
    for (j, (cin, cout)) in STEM_WIDTHS.into_iter().enumerate() {
        let stride = STEM_STRIDES[j + 1];
        let extent = canvas / stride;
        let source = stages[j].clone();
        let activated = ops::silu(g, &format!("stem/stage{j}/silu"), &source);
        let down = ops::dwconv(
            g,
            &format!("stem/stage{j}/dwconv"),
            &activated,
            &format!("stem/dw_{}", j + 1),
            None,
            2,
            cin,
        );
        let projected = pointwise(
            g,
            &format!("stem/stage{j}/pw"),
            &down,
            &format!("stem/pw_{}/kernel", j + 1),
            extent * extent,
            cin,
            cout,
            extent,
        );
        let normed = ops::zc_norm(
            g,
            &format!("stem/stage{j}/cnorm"),
            &projected,
            &format!("stem/norm_{}/scale", j + 1),
            1,
            4,
            cout,
        );
        stages.push(g.mul(
            &format!("stem/stage{j}/mask"),
            &normed,
            &format!("mask_{stride}"),
        ));
    }
    Ok([
        stages[0].clone(),
        stages[1].clone(),
        stages[2].clone(),
        stages[3].clone(),
        stages[4].clone(),
    ])
}

// =============================================================================================
// Per-block weight name sets
// =============================================================================================

/// The thirteen `body_i` tensors, in the order `body.rs::KEYS` declares them.
fn body_weights(index: usize) -> (ops::BodyWeights<'static>, Vec<String>) {
    let p = format!("body_{index}");
    let names: Vec<String> = [
        format!("{p}/mix_norm/scale"),
        format!("{p}/mix/dw_value"),
        format!("{p}/mix/b_value"),
        format!("{p}/mix/dw_gate"),
        format!("{p}/mix/b_gate"),
        format!("{p}/mix/dw_down"),
        format!("{p}/hconv_norm/scale"),
        format!("{p}/hconv/gate_conv"),
        format!("{p}/hconv/gate_bias"),
        format!("{p}/hconv/value_conv"),
        format!("{p}/hconv/out_conv"),
        format!("{p}/grn/gamma"),
        format!("{p}/grn/beta"),
    ]
    .to_vec();
    let leaked = leak(&names);
    let weights = ops::BodyWeights {
        mix_norm: leaked[0],
        dw_value: leaked[1],
        b_value: leaked[2],
        dw_gate: leaked[3],
        b_gate: leaked[4],
        dw_down: leaked[5],
        hconv_norm: leaked[6],
        hconv: ops::HconvWeights {
            gate_conv: leaked[7],
            gate_bias: leaked[8],
            value_conv: leaked[9],
            out_conv: leaked[10],
        },
        grn_gamma: leaked[11],
        grn_beta: leaked[12],
    };
    (weights, names)
}

/// The fifteen `top_i` tensors, in the order `encoder.rs::parameter_shapes` declares them.
fn top_weights(index: usize) -> (ops::AttentionWeights<'static>, Vec<String>) {
    let p = format!("top_{index}");
    let names: Vec<String> = [
        format!("{p}/attn_norm/scale"),
        format!("{p}/attn_gate"),
        format!("{p}/post_attn_norm/scale"),
        format!("{p}/hconv_norm/scale"),
        format!("{p}/self_attn/q_norm/scale"),
        format!("{p}/self_attn/k_norm/scale"),
        format!("{p}/self_attn/q_proj/kernel"),
        format!("{p}/self_attn/k_proj/kernel"),
        format!("{p}/self_attn/v_proj/kernel"),
        format!("{p}/self_attn/gate_proj/kernel"),
        format!("{p}/self_attn/out_proj/kernel"),
        format!("{p}/hconv/gate_conv"),
        format!("{p}/hconv/gate_bias"),
        format!("{p}/hconv/value_conv"),
        format!("{p}/hconv/out_conv"),
    ]
    .to_vec();
    let leaked = leak(&names);
    let weights = ops::AttentionWeights {
        attn_norm: leaked[0],
        attn_gate: leaked[1],
        post_attn_norm: leaked[2],
        hconv_norm: leaked[3],
        q_norm: leaked[4],
        k_norm: leaked[5],
        q_proj: leaked[6],
        k_proj: leaked[7],
        v_proj: leaked[8],
        gate_proj: leaked[9],
        out_proj: leaked[10],
        hconv: ops::HconvWeights {
            gate_conv: leaked[11],
            gate_bias: leaked[12],
            value_conv: leaked[13],
            out_conv: leaked[14],
        },
    };
    (weights, names)
}

/// One-shot process: every emitted name is `&'static str` by construction, so the leak is
/// bounded by the 444 per-block names and never grows.
fn leak(names: &[String]) -> Vec<&'static str> {
    names
        .iter()
        .map(|n| Box::leak(n.clone().into_boxed_str()) as &'static str)
        .collect()
}

// =============================================================================================
// The graph
// =============================================================================================

/// All 417 encoder tensors as initializers, with the two layout transforms applied at export
/// time. Both are pure index permutations of a constant, so doing them here is exact.
fn register_weights(g: &mut Graph, weights: &Weights) -> Result<()> {
    for (name, weight) in weights {
        let is_depthwise = name.starts_with("stem/dw_")
            || name.ends_with("/dw_value")
            || name.ends_with("/dw_gate")
            || name.ends_with("/dw_down");
        if is_depthwise {
            ensure!(
                weight.shape.len() == 4 && weight.shape[2] == 1,
                "{name}: depthwise HW1C expected, found {:?}",
                weight.shape
            );
            let (dims, data) = permute(&weight.data, &weight.shape, &[3, 2, 0, 1]);
            g.weight(name, &dims, &data);
        } else if name == "stem/w0" {
            ensure!(
                weight.shape == vec![3, 3, 3, 32],
                "stem/w0: HWIO expected, found {:?}",
                weight.shape
            );
            let (dims, data) = permute(&weight.data, &weight.shape, &[3, 2, 0, 1]);
            g.weight(name, &dims, &data);
        } else {
            g.weight(name, &weight.shape, &weight.data);
        }
    }
    Ok(())
}

fn identity(g: &mut Graph, name: &str, input: &str, output: &str) {
    g.nodes.push(Node {
        name: name.to_owned(),
        op: "Identity".to_owned(),
        inputs: vec![input.to_owned()],
        outputs: vec![output.to_owned()],
        attrs: Vec::new(),
    });
}

fn build(weights: &Weights, config: &Config) -> Result<Graph> {
    let canvas = config.canvas;
    ensure!(
        canvas >= 32 && canvas % 32 == 0,
        "canvas must be a positive multiple of 32"
    );
    let side = config.side();
    let tokens = config.tokens();
    let mut g = Graph::new();

    // The emitter's sequency permutation must be the crate's, or the Walsh gather is wrong.
    let permutation = ops::sequency_permutation(CHANNELS);
    let reference = paramend::sequency_permutation(CHANNELS)?;
    ensure!(
        permutation == reference,
        "emitter sequency permutation differs from paramend::sequency_permutation"
    );
    let perm_values: Vec<i64> = permutation.iter().map(|v| *v as i64).collect();
    let perm_name = g.i64_values("walsh_perm_512", &perm_values);

    register_weights(&mut g, weights)?;

    // ---- inputs: the image and the five scale masks. `canvas` is baked in. ------------------
    g.inputs
        .push(("image".to_owned(), vec![1, 3, canvas as i64, canvas as i64]));
    for stride in STEM_STRIDES {
        let extent = canvas / stride;
        g.inputs.push((
            format!("mask_{stride}"),
            vec![1, 1, extent as i64, extent as i64],
        ));
    }

    let stages = stem_stages(&mut g, canvas)?;

    match config.ladder {
        Ladder::Stem => {
            let out = ops::silu(&mut g, "output/silu", &stages[4]);
            identity(&mut g, "output/features32_identity", &out, "features32");
            g.outputs.push((
                "features32".to_owned(),
                vec![1, CHANNELS as i64, side as i64, side as i64],
            ));
        }
        Ladder::Stages => {
            for (index, stride) in STEM_STRIDES.into_iter().enumerate() {
                let extent = canvas / stride;
                let name = format!("stage_{stride}");
                identity(
                    &mut g,
                    &format!("output/stage_{stride}_identity"),
                    &stages[index],
                    &name,
                );
                g.outputs.push((
                    name,
                    vec![1, STEM_CHANNELS[index] as i64, extent as i64, extent as i64],
                ));
            }
        }
        _ => {
            // `X = silu(feats[32])`, then `depth` body blocks on `[1, 512, side, side]`.
            let activated = ops::silu(&mut g, "body_input/silu", &stages[4]);
            let mut current = activated;
            for index in 0..config.ladder.body_depth() {
                let (body, _) = body_weights(index);
                current = ops::body_block(
                    &mut g,
                    &format!("body_{index}"),
                    &current,
                    "mask_32",
                    side,
                    side,
                    &perm_name,
                    &body,
                );
            }
            match config.ladder {
                Ladder::Body1 | Ladder::Body16 => {
                    identity(&mut g, "output/body_identity", &current, "body_output");
                    g.outputs.push((
                        "body_output".to_owned(),
                        vec![1, CHANNELS as i64, side as i64, side as i64],
                    ));
                }
                Ladder::Encoder => {
                    encoder_tail(&mut g, &current, &stages, side, tokens, &perm_name)?
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(g)
}

/// `Encoder::attention_from` plus the skips: registers, 12 top blocks, the level-gate mixture,
/// `enc_norm`, then `S16 = silu(feats[16])` and `S8 = silu(feats[8])`.
fn encoder_tail(
    g: &mut Graph,
    body_output: &str,
    stages: &[String; 5],
    side: usize,
    tokens: usize,
    permutation: &str,
) -> Result<()> {
    let total = tokens + 4;
    // Z = cat([X.reshape(1,512,n).swap_dims(1,2), registers.unsqueeze()]) — spatial tokens
    // first, then the four register tokens. `registers` is stored `[4, 512]`, so the
    // `unsqueeze()` the reference performs is an explicit `Unsqueeze` node here.
    let flat = g.reshape(
        "enc/z_flatten",
        body_output,
        &[1, CHANNELS as i64, tokens as i64],
    );
    let spatial = g.transpose("enc/z_swap", &flat, &[0, 2, 1]);
    let registers = g.unsqueeze("enc/registers_unsqueeze", "registers", &[0]);
    let z = g.concat("enc/z_cat", &[&spatial, &registers], 1);

    // valid = cat([mask32.reshape(n), ones(4)])
    let flat_mask = g.reshape("enc/valid_mask", "mask_32", &[tokens as i64]);
    let ones = g.weight("const/valid_ones", &[4], &[1.0f32; 4]);
    let valid = g.concat("enc/valid", &[&flat_mask, &ones], 0);

    let mut levels: Vec<String> = vec![z.clone()];
    let mut current = z;
    for index in 0..12 {
        let (weights, _) = top_weights(index);
        current = ops::attention(
            g,
            &format!("top_{index}"),
            &current,
            tokens,
            total,
            side,
            &valid,
            permutation,
            &weights,
            CHANNELS,
        );
        levels.push(current.clone());
    }
    ensure!(
        levels.len() == 13,
        "levels must be the input plus 12 blocks"
    );

    // e = zc_norm(levels[12][:, :n], enc_norm)
    let last = g.slice(
        "enc/e_slice",
        &levels[12],
        &[0, 0, 0],
        &[1, tokens as i64, CHANNELS as i64],
        &[0, 1, 2],
    );
    let mut e = ops::zc_norm(g, "enc/enc_norm", &last, "enc_norm/scale", 2, 3, CHANNELS);

    // for i in 0..12: e += level_gates[i] * zc_norm(levels[i][:, :n], level_norm_i)
    for index in 0..12 {
        let level = g.slice(
            &format!("enc/level{index}_slice"),
            &levels[index],
            &[0, 0, 0],
            &[1, tokens as i64, CHANNELS as i64],
            &[0, 1, 2],
        );
        let normalized = ops::zc_norm(
            g,
            &format!("enc/level{index}_norm"),
            &level,
            &format!("level_norm_{index}/scale"),
            2,
            3,
            CHANNELS,
        );
        // level_gates.slice([i..i+1, 0..512]).reshape([1, 1, 512])
        let row = g.slice(
            &format!("enc/level_gate{index}"),
            "level_gates",
            &[index as i64, 0],
            &[index as i64 + 1, CHANNELS as i64],
            &[0, 1],
        );
        let gain = g.reshape(
            &format!("enc/level_gate{index}_broadcast"),
            &row,
            &[1, 1, CHANNELS as i64],
        );
        let term = g.mul(&format!("enc/level{index}_term"), &gain, &normalized);
        e = g.add(&format!("enc/level{index}_accumulate"), &e, &term);
    }

    // E = e * mask.reshape([1, n, 1])
    let mask3 = g.reshape("enc/e_mask", "mask_32", &[1, tokens as i64, 1]);
    let e = g.mul("enc/e", &e, &mask3);
    identity(g, "output/E_identity", &e, "E");
    g.outputs
        .push(("E".to_owned(), vec![1, tokens as i64, CHANNELS as i64]));

    // S16 = silu(feats[16]) `[1,256,side*2,side*2]`, S8 = silu(feats[8]) `[1,128,side*4,side*4]`
    let s16 = ops::silu(g, "skip/s16/silu", &stages[3]);
    let s8 = ops::silu(g, "skip/s8/silu", &stages[2]);
    identity(g, "output/S16_identity", &s16, "S16");
    identity(g, "output/S8_identity", &s8, "S8");
    g.outputs.push((
        "S16".to_owned(),
        vec![1, 256, (side * 2) as i64, (side * 2) as i64],
    ));
    g.outputs.push((
        "S8".to_owned(),
        vec![1, 128, (side * 4) as i64, (side * 4) as i64],
    ));
    Ok(())
}

/// The bytes and the structural counts of one emitted encoder graph.
pub struct EncoderGraph {
    pub bytes: Vec<u8>,
    pub nodes: usize,
    pub initializers: usize,
    pub inputs: Vec<(String, Vec<i64>)>,
    pub outputs: Vec<(String, Vec<i64>)>,
}

/// Emit the **full encoder** graph: `image` + five scale masks -> `E`, `S16`, `S8`.
///
/// `load_weights`, identical `build`, identical `prune_unused`, identical `proto::model_proto`
/// arguments (opset 13, IR 8, same graph name and metadata keys), so the graph this produces for
/// a given `(checkpoint, canvas)` is the graph that produced
/// `doc_string` and the `producer_name` — and both are named in the package manifest.
pub fn emit_encoder(checkpoint: &Path, canvas: usize) -> Result<EncoderGraph> {
    let ladder = Ladder::Encoder;
    let weights = load_weights(checkpoint)?;
    let config = Config { canvas, ladder };
    let mut graph = build(&weights, &config)?;
    graph.prune_unused();

    let doc = format!(
        "Paramend Mirage encoder at canvas {canvas}. Emitted by tools/onnx-export, which \
         vendors the reference encoder emitter as byte-identical \
         `src/proto.rs`, `src/graph.rs`, `src/ops.rs`; crates/paramend is read-only. Inputs are \
         the letterboxed image plus the five scale masks; `canvas` is baked in, so one artifact \
         serves one canvas."
    );
    let bytes = proto::model_proto(
        &graph.nodes,
        &graph.inits,
        &graph.inputs,
        &graph.outputs,
        "mirage-encoder-encoder",
        &doc,
        "paramend-onnx-export",
        13,
        8,
        &[
            (
                "paramend.reference_revision".to_owned(),
                "3d7967510c10fcdbca48a6ab325287ce3307d9fb".to_owned(),
            ),
            ("paramend.canvas".to_owned(), canvas.to_string()),
            ("paramend.ladder".to_owned(), ladder.as_str().to_owned()),
        ],
    );
    Ok(EncoderGraph {
        bytes,
        nodes: graph.nodes.len(),
        initializers: graph.inits.len(),
        inputs: graph.inputs,
        outputs: graph.outputs,
    })
}
