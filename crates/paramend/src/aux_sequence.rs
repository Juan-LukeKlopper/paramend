//! Training-only auxiliary autoregressive sequence supervision for the reader.
//!
//! # Why this module exists
//!
//! CTC factorises the sequence probability as a sum over alignments under a
//! **conditional-independence** assumption: given the input, the frame labels are
//! treated as independent. CTC sums over alignments and has no explicit
//! autoregressive character-history factor. CTC still penalises
//! incorrect complete transcripts through their alignment-summed likelihood. Its
//! shared visual encoder can learn dependencies; frame factorisation alone does
//! not prove that the representation cannot carry sequence information.
//!
//! The mechanism here is the training-side counterpart of the guide branch in
//! PP-OCRv3/v4 ("guided training of CTC by attention"; the v4 mobile recognition
//! config is a `MultiHead` of `CTCHead` + `NRTRHead` under `MultiLoss`, and
//! inference decodes with `CTCLabelDecode` only). An auxiliary autoregressive
//! decoder consumes the same visual sequence the CTC head consumes and predicts
//! each character given the previous ones. Its gradient reaches the shared reader
//! parameters, so it can shape the representation that the original CTC head reads
//! at inference. Nothing here is deployed: [`AuxDecoder`](crate::aux_sequence::AuxDecoder) and every parameter named
//! `aux/*` are removed by composition, and the exported artifact keeps the original
//! 30-tensor reader inventory.
//!
//! # What is implemented, and what is deliberately not
//!
//! * One decoder layer, one cross-attention block, one causal self-attention
//!   block, one gated position-wise feed-forward block. Width [`AUX_WIDTH`](crate::aux_sequence::AUX_WIDTH).
//! * A learned position embedding over the character axis, a beginning-of-sequence
//!   token, an end-of-sequence token, and the reader's own 306-character alphabet
//!   plus blank. The vocabulary is `1 + 306 + 2 = 309`, indexed as
//!   `0 = BOS`, `1..=306 = charset`, `307 = EOS`, `308 = padding`.
//! * Causal self-attention with an explicit additive mask, and a visual
//!   cross-attention mask driven by the reader's *real* frame count, so a padded
//!   frame is outside the attention distribution rather than merely down-weighted.
//! * Teacher-forced next-character prediction with an exactly declared target
//!   shift, and a loss normalised over valid characters only.
//!
//! There is no architecture search here and there is exactly one mechanism. The
//! size is the smallest credible capacity that can express a joint character
//! prior over the reader's own alphabet.
//!
//! # What this module does not establish
//!
//! Teacher-forced auxiliary accuracy is **not** reader quality. A decoder that
//! predicts the next character well may be exploiting the language prior plus the
//! characters it has already seen, with little or no visual information. That is
//! why the training path requires a blanked-visual control
//! ([`VisualCondition::Blank`](crate::aux_sequence::VisualCondition::Blank)) and why the principal endpoint is the standalone
//! CTC reader after the auxiliary parameters are removed.
use anyhow::{Result, ensure};
use burn::tensor::{Int, Tensor, TensorData, activation, backend::Backend};
use serde::{Deserialize, Serialize};

use crate::reader::{READER_CHANNELS, READER_CLASSES, READER_TOKENS};

/// Reserved beginning-of-sequence token.
pub const AUX_BOS: usize = 0;
/// Reserved end-of-sequence token, one past the reader's last real class.
pub const AUX_EOS: usize = READER_CLASSES;
/// Padding token, never supervised and never read as a target.
pub const AUX_PAD: usize = READER_CLASSES + 1;
/// Vocabulary size: BOS, the reader's 307 classes, EOS, padding.
pub const AUX_VOCAB: usize = READER_CLASSES + 2;
/// Decoder width. 128 keeps the auxiliary block cheap relative to the reader's
/// own 384-wide token stream while leaving room for 8x16 heads.
pub const AUX_WIDTH: usize = 128;
/// Attention heads. `AUX_WIDTH % AUX_HEADS == 0`.
pub const AUX_HEADS: usize = 8;
/// Per-head width.
pub const AUX_HEAD_WIDTH: usize = AUX_WIDTH / AUX_HEADS;
/// Feed-forward inner width, twice the model width.
pub const AUX_FEED_FORWARD: usize = 2 * AUX_WIDTH;
/// Longest supervised character sequence, including BOS and EOS.
pub const AUX_MAX_SEQUENCE: usize = 128;

const _: () = {
    assert!(AUX_HEAD_WIDTH * AUX_HEADS == AUX_WIDTH);
    assert!(AUX_EOS == 307 && AUX_PAD == 308 && AUX_VOCAB == 309);
    assert!(AUX_MAX_SEQUENCE <= READER_TOKENS * 2 - 16);
};

/// Which visual signal the auxiliary decoder is allowed to see.
///
/// `Original` is the training condition. `Blank` is the control that decides
/// whether the decoder is actually reading the image: with the visual stream
/// zeroed it can still fit a language prior from the character prefix alone, and
/// the loss difference measures sensitivity to these visual values. Frame counts
/// remain available through the mask. Similar learning curves alone do not prove
/// that the reader receives no useful gradient.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualCondition {
    /// The real reader token sequence `[B,80,384]`.
    #[default]
    Original,
    /// The same tensor with every value zero. Shapes and masks are unchanged.
    Blank,
}

/// Declared shape of every auxiliary parameter, in [`AUX_PARAM_NAMES`] order.
///
/// The names are prefixed `aux/` so a composition or an export that is asked to
/// keep only original tensors drops all of them without a special case.
pub const AUX_PARAM_NAMES: [&str; 13] = [
    "aux/token_embedding",
    "aux/position_embedding",
    "aux/in_proj/kernel",
    "aux/in_proj/bias",
    "aux/cross_q/kernel",
    "aux/cross_kv/kernel",
    "aux/self_qkv/kernel",
    "aux/self_out/kernel",
    "aux/ff_up/kernel",
    "aux/ff_down/kernel",
    "aux/norm_in/scale",
    "aux/norm_out/scale",
    "aux/out/kernel",
];

/// Exact shapes, parallel to [`AUX_PARAM_NAMES`].
pub const AUX_PARAM_SHAPES: [&[usize]; 13] = [
    &[AUX_VOCAB, AUX_WIDTH],
    &[AUX_MAX_SEQUENCE, AUX_WIDTH],
    &[READER_CHANNELS, AUX_WIDTH],
    &[AUX_WIDTH],
    &[AUX_WIDTH, AUX_WIDTH],
    &[AUX_WIDTH, 2 * AUX_WIDTH],
    &[AUX_WIDTH, 3 * AUX_WIDTH],
    &[AUX_WIDTH, AUX_WIDTH],
    &[AUX_WIDTH, AUX_FEED_FORWARD],
    &[AUX_FEED_FORWARD, AUX_WIDTH],
    &[AUX_WIDTH],
    &[AUX_WIDTH],
    &[AUX_WIDTH, AUX_VOCAB],
];

/// Every auxiliary parameter with its exact shape.
pub fn parameter_shapes() -> Vec<(&'static str, Vec<usize>)> {
    AUX_PARAM_NAMES
        .iter()
        .zip(AUX_PARAM_SHAPES)
        .map(|(name, shape)| (*name, shape.to_vec()))
        .collect()
}

/// Total trainable auxiliary scalars.
pub fn parameter_count() -> usize {
    AUX_PARAM_SHAPES
        .iter()
        .map(|shape| shape.iter().product::<usize>())
        .sum()
}

/// Deterministic initial values for every auxiliary parameter.
///
/// A fixed, self-contained recipe rather than an RNG the caller must seed: the
/// auxiliary initialisation must not perturb the training data order or any other
/// stochastic state, so it is a pure function of the parameter name and index.
/// Weights use a scaled uniform draw in `[-1, 1)` times a per-tensor gain
/// (`1/sqrt(fan_in)`), biases and norm scales start at zero and one respectively.
pub fn initial_values(name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let count: usize = shape.iter().product();
    let index = AUX_PARAM_NAMES
        .iter()
        .position(|candidate| *candidate == name)
        .ok_or_else(|| anyhow::anyhow!("unknown auxiliary parameter {name}"))?;
    ensure!(
        AUX_PARAM_SHAPES[index] == shape,
        "auxiliary parameter {name} shape {shape:?} differs from {:?}",
        AUX_PARAM_SHAPES[index]
    );
    if name.ends_with("/scale") {
        return Ok(vec![1.0; count]);
    }
    if name.ends_with("/bias") {
        return Ok(vec![0.0; count]);
    }
    let fan_in = if name == "aux/token_embedding" || name == "aux/position_embedding" {
        AUX_WIDTH
    } else {
        *shape.first().unwrap_or(&1)
    };
    let gain = 1.0 / (fan_in.max(1) as f32).sqrt();
    // A low-discrepancy sequence: xorshift over the (index, element) pair. Not a
    // statistical claim, only a reproducible non-constant start that cannot be
    // confused with a pretrained value.
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (index as u64).wrapping_mul(0x0100_0000_01B3);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let unit = (state >> 40) as f32 / (1u32 << 24) as f32;
        out.push((unit * 2.0 - 1.0) * gain);
    }
    Ok(out)
}

/// The auxiliary decoder's parameters, bound to the reader's own vocabulary.
///
/// Every field is a `[..]` tensor in the shape [`AUX_PARAM_SHAPES`] declares, so a
/// caller that substitutes selected leaves keeps the same graph the trainer sees.
#[derive(Debug)]
pub struct AuxDecoder<B: Backend> {
    /// Character embedding, also the output projection's input basis.
    pub token_embedding: Tensor<B, 2>,
    /// Learned position embedding over the character axis.
    pub position_embedding: Tensor<B, 2>,
    /// Visual stream projection `384 -> W`.
    pub in_proj: Tensor<B, 2>,
    /// Visual stream projection bias.
    pub in_proj_bias: Tensor<B, 1>,
    /// Cross-attention queries from the character stream.
    pub cross_q: Tensor<B, 2>,
    /// Cross-attention keys and values from the visual stream.
    pub cross_kv: Tensor<B, 2>,
    /// Causal self-attention fused query/key/value projection.
    pub self_qkv: Tensor<B, 2>,
    /// Causal self-attention output projection.
    pub self_out: Tensor<B, 2>,
    /// Feed-forward up projection.
    pub ff_up: Tensor<B, 2>,
    /// Feed-forward down projection.
    pub ff_down: Tensor<B, 2>,
    /// Input normalisation scale.
    pub norm_in: Tensor<B, 1>,
    /// Output normalisation scale.
    pub norm_out: Tensor<B, 1>,
    /// Output projection to the auxiliary vocabulary.
    pub out: Tensor<B, 2>,
}

/// One auxiliary decoder result: the per-position logits and the sequence summary.
#[derive(Debug)]
pub struct AuxOutput<B: Backend> {
    /// `[batch, sequence, AUX_VOCAB]` logits at every predicted position.
    pub logits: Tensor<B, 3>,
    /// Mean cross-attention probability placed on the single most-attended real
    /// visual frame, averaged over query positions, heads and samples.
    ///
    /// This is a concentration measure, not a correctness check. Uniform attention
    /// over `F` real frames gives `1/F`; a decoder that reads one frame gives close
    /// to `1`. A value near `1/F` indicates nearly uniform frame weighting.
    /// Uniform pooling can still carry visual information. This statistic alone
    /// cannot distinguish a language prior from useful visual features.
    /// It is reported, never optimised.
    pub visual_peak_mass: Tensor<B, 1>,
}

fn shape2<B: Backend>(t: Tensor<B, 1>, shape: &[usize], name: &str) -> Result<Tensor<B, 2>> {
    let dims: [usize; 2] = shape
        .try_into()
        .map_err(|_| anyhow::anyhow!("auxiliary parameter {name} is not rank 2"))?;
    Ok(t.reshape(dims))
}

fn shape1<B: Backend>(t: Tensor<B, 1>, shape: &[usize], name: &str) -> Result<Tensor<B, 1>> {
    ensure!(shape.len() == 1, "auxiliary parameter {name} is not rank 1");
    Ok(t.reshape([shape[0]]))
}

impl<B: Backend> AuxDecoder<B> {
    /// Build the decoder from one flat column per [`AUX_PARAM_NAMES`] entry.
    ///
    /// The columns are host values, so the result carries no autodiff history. A
    /// trainer must use [`Self::from_leaves`] instead: rebuilding parameters from
    /// host values between the reader forward and the auxiliary loss detaches the
    /// graph, and the optimizer then reports every auxiliary parameter as
    /// disconnected. That defect was measured once and is why this distinction is
    /// documented rather than left to the caller.
    pub fn from_columns(columns: Vec<Vec<f32>>, device: &B::Device) -> Result<Self> {
        ensure!(
            columns.len() == AUX_PARAM_NAMES.len(),
            "auxiliary decoder needs {} columns, found {}",
            AUX_PARAM_NAMES.len(),
            columns.len()
        );
        let tensor = |index: usize| -> Result<Tensor<B, 1>> {
            let shape = AUX_PARAM_SHAPES[index];
            let count: usize = shape.iter().product();
            ensure!(
                columns[index].len() == count,
                "auxiliary parameter {} holds {} values, {count} expected",
                AUX_PARAM_NAMES[index],
                columns[index].len()
            );
            ensure!(
                columns[index].iter().all(|v| v.is_finite()),
                "auxiliary parameter {} is not finite",
                AUX_PARAM_NAMES[index]
            );
            Ok(Tensor::from_data(
                TensorData::new(columns[index].clone(), [count]),
                device,
            ))
        };
        let name = |index: usize| AUX_PARAM_NAMES[index];
        let shape = |index: usize| AUX_PARAM_SHAPES[index];
        Ok(Self {
            token_embedding: shape2(tensor(0)?, shape(0), name(0))?,
            position_embedding: shape2(tensor(1)?, shape(1), name(1))?,
            in_proj: shape2(tensor(2)?, shape(2), name(2))?,
            in_proj_bias: shape1(tensor(3)?, shape(3), name(3))?,
            cross_q: shape2(tensor(4)?, shape(4), name(4))?,
            cross_kv: shape2(tensor(5)?, shape(5), name(5))?,
            self_qkv: shape2(tensor(6)?, shape(6), name(6))?,
            self_out: shape2(tensor(7)?, shape(7), name(7))?,
            ff_up: shape2(tensor(8)?, shape(8), name(8))?,
            ff_down: shape2(tensor(9)?, shape(9), name(9))?,
            norm_in: shape1(tensor(10)?, shape(10), name(10))?,
            norm_out: shape1(tensor(11)?, shape(11), name(11))?,
            out: shape2(tensor(12)?, shape(12), name(12))?,
        })
    }

    /// Build the decoder from live autodiff leaves, preserving their graph edges.
    ///
    /// Every leaf is a flat `[n]` tensor that the caller obtained with
    /// `require_grad()`. Reshaping a leaf is a tensor operation, so the returned
    /// parameters are still the ones the backward pass reports on. This is the
    /// only constructor a trainer may use.
    pub fn from_leaves(leaves: &std::collections::BTreeMap<String, Tensor<B, 1>>) -> Result<Self> {
        let mut picked: Vec<Tensor<B, 1>> = Vec::with_capacity(AUX_PARAM_NAMES.len());
        for (name, shape) in AUX_PARAM_NAMES.iter().zip(AUX_PARAM_SHAPES) {
            let leaf = leaves
                .get(*name)
                .ok_or_else(|| anyhow::anyhow!("auxiliary parameter {name} is not selected"))?;
            let count: usize = shape.iter().product();
            ensure!(
                leaf.dims()[0] == count,
                "auxiliary parameter {name} holds {} values, {count} expected",
                leaf.dims()[0]
            );
            picked.push(leaf.clone());
        }
        let pick = |index: usize| -> Tensor<B, 1> { picked[index].clone() };
        let name = |index: usize| AUX_PARAM_NAMES[index];
        let shape = |index: usize| AUX_PARAM_SHAPES[index];
        Ok(Self {
            token_embedding: shape2(pick(0), shape(0), name(0))?,
            position_embedding: shape2(pick(1), shape(1), name(1))?,
            in_proj: shape2(pick(2), shape(2), name(2))?,
            in_proj_bias: shape1(pick(3), shape(3), name(3))?,
            cross_q: shape2(pick(4), shape(4), name(4))?,
            cross_kv: shape2(pick(5), shape(5), name(5))?,
            self_qkv: shape2(pick(6), shape(6), name(6))?,
            self_out: shape2(pick(7), shape(7), name(7))?,
            ff_up: shape2(pick(8), shape(8), name(8))?,
            ff_down: shape2(pick(9), shape(9), name(9))?,
            norm_in: shape1(pick(10), shape(10), name(10))?,
            norm_out: shape1(pick(11), shape(11), name(11))?,
            out: shape2(pick(12), shape(12), name(12))?,
        })
    }
}

/// Root-mean-square normalisation over the last axis, evaluated through the
/// project's own [`crate::stem::zc_norm`] so the auxiliary branch shares the
/// reader's normalisation convention instead of introducing a second family.
fn rms<B: Backend, const D: usize>(x: Tensor<B, D>, scale: Tensor<B, 1>) -> Tensor<B, D> {
    crate::stem::zc_norm(x, scale, D - 1)
}

/// Additive attention mask from a per-column validity vector.
fn mask_of<B: Backend>(valid: &[bool], device: &B::Device) -> Tensor<B, 2> {
    Tensor::<B, 2>::from_data(
        TensorData::new(
            valid
                .iter()
                .map(|v| if *v { 0.0f32 } else { f32::NEG_INFINITY })
                .collect::<Vec<_>>(),
            [1, valid.len()],
        ),
        device,
    )
}

impl<B: Backend> AuxDecoder<B> {
    /// Teacher-forced forward pass.
    ///
    /// `visual` is the reader's token sequence `[B, 80, 384]` and `frames[b]` is
    /// how many of sample `b`'s 80 frames are real. `tokens` is `[B, S]` row-major
    /// and holds the *input* sequence: position `i` is the token the decoder is
    /// given at step `i`, and its logits predict step `i + 1`'s token. `lengths[b]`
    /// is how many of sample `b`'s positions are real; positions at or beyond it
    /// are padding and never contribute.
    ///
    /// The beginning-of-sequence token is the caller's declared `tokens[b][0]`;
    /// this function does not insert it, so a caller cannot accidentally train a
    /// shift where every target equals its own input.
    pub fn forward(
        &self,
        visual: Tensor<B, 3>,
        frames: &[usize],
        tokens: &[Vec<usize>],
        lengths: &[usize],
        condition: VisualCondition,
    ) -> Result<AuxOutput<B>> {
        let [batch, visual_tokens, visual_width] = visual.dims();
        ensure!(
            batch == frames.len() && batch == tokens.len() && batch == lengths.len(),
            "auxiliary batch shape mismatch"
        );
        ensure!(
            visual_tokens == READER_TOKENS && visual_width == READER_CHANNELS,
            "auxiliary visual stream is {visual_tokens}x{visual_width}, expected {READER_TOKENS}x{READER_CHANNELS}"
        );
        let sequence = tokens.iter().map(Vec::len).max().unwrap_or(0);
        ensure!(
            sequence > 0 && sequence <= AUX_MAX_SEQUENCE,
            "auxiliary sequence {sequence} outside 1..={AUX_MAX_SEQUENCE}"
        );
        for (b, row) in tokens.iter().enumerate() {
            ensure!(
                row.len() == lengths[b],
                "auxiliary sample {b} declares length {} but holds {} tokens",
                lengths[b],
                row.len()
            );
            ensure!(
                lengths[b] >= 2 && lengths[b] <= sequence,
                "auxiliary sample {b} length {} cannot predict a next token",
                lengths[b]
            );
            ensure!(
                frames[b] >= 1 && frames[b] <= visual_tokens,
                "auxiliary sample {b} frame count {} outside 1..={visual_tokens}",
                frames[b]
            );
            ensure!(
                row.iter().all(|t| *t < AUX_VOCAB),
                "auxiliary sample {b} holds a token outside the vocabulary"
            );
        }

        let device = visual.device();
        let visual = match condition {
            VisualCondition::Original => visual,
            // The control. Zeroing keeps every shape and every mask identical to
            // the original arm so the only difference is the visual information.
            VisualCondition::Blank => visual.zeros_like(),
        };

        // ---- character stream: embedding + position ------------------------------
        let mut ids = Vec::with_capacity(batch * sequence);
        for row in tokens.iter() {
            ids.extend(row.iter().map(|t| *t as i64));
            ids.extend(std::iter::repeat_n(AUX_PAD as i64, sequence - row.len()));
        }
        let ids = Tensor::<B, 1, Int>::from_data(TensorData::new(ids, [batch * sequence]), &device);
        // One position index per sequence slot, repeated across the batch by the
        // reshape below rather than by a second gather.
        let positions = Tensor::<B, 1, Int>::from_data(
            TensorData::new(
                (0..batch * sequence)
                    .map(|p| (p % sequence) as i64)
                    .collect::<Vec<_>>(),
                [batch * sequence],
            ),
            &device,
        );
        // `[V, W]` gathered to `[B*S, W]`, then viewed as `[B, S, W]`.
        let token_rows: Tensor<B, 2> = self.token_embedding.clone().select(0, ids);
        let position_rows: Tensor<B, 2> = self.position_embedding.clone().select(0, positions);
        let embedded: Tensor<B, 3> =
            (token_rows + position_rows).reshape([batch, sequence, AUX_WIDTH]);
        let x: Tensor<B, 3> = rms(embedded, self.norm_in.clone());

        // ---- visual stream: project and mask -------------------------------------
        let projected = visual
            .reshape([batch * visual_tokens, READER_CHANNELS])
            .matmul(self.in_proj.clone())
            + self.in_proj_bias.clone().reshape([1, AUX_WIDTH]);
        let memory: Tensor<B, 3> = projected.reshape([batch, visual_tokens, AUX_WIDTH]);
        // Cross-attention keys and values: `[B, N, 2W] -> [B, N, 2, H, Dh]`.
        let kv: Tensor<B, 5> = memory
            .clone()
            .reshape([batch * visual_tokens, AUX_WIDTH])
            .matmul(self.cross_kv.clone())
            .reshape([batch, visual_tokens, 2, AUX_HEADS, AUX_HEAD_WIDTH]);

        // A padded frame is outside the attention distribution. `frames[b]` is the
        // reader's own real count, so the mask is the deployed sequence length and
        // not a declared constant.
        let valid_frames: Vec<Vec<bool>> = frames
            .iter()
            .map(|f| (0..visual_tokens).map(|t| t < *f).collect())
            .collect();
        let valid_positions: Vec<bool> = (0..sequence).map(|p| p < sequence).collect();

        let mut total_mass: Option<Tensor<B, 1>> = None;
        let mut per_sample = Vec::with_capacity(batch);
        for (b, frame_mask) in valid_frames.iter().enumerate() {
            let sample = x.clone().narrow(0, b, 1).reshape([sequence, AUX_WIDTH]);
            // Query: `[S, W] @ [W, W] -> [S, H, Dh]`
            let q = sample.clone().matmul(self.cross_q.clone()).reshape([
                sequence,
                AUX_HEADS,
                AUX_HEAD_WIDTH,
            ]);
            let kb =
                kv.clone()
                    .narrow(0, b, 1)
                    .reshape([visual_tokens, 2, AUX_HEADS, AUX_HEAD_WIDTH]);
            let key =
                kb.clone()
                    .narrow(1, 0, 1)
                    .reshape([visual_tokens, AUX_HEADS, AUX_HEAD_WIDTH]);
            let value = kb
                .narrow(1, 1, 1)
                .reshape([visual_tokens, AUX_HEADS, AUX_HEAD_WIDTH]);
            // One cross-attention mask row per query position, identical across
            // positions because every character may read the whole visual stream.
            let mask = mask_of::<B>(frame_mask, &device)
                .reshape([1, visual_tokens])
                .repeat_dim(0, sequence)
                .reshape([sequence, 1, visual_tokens]);
            // `attend` expects a `[T, N]`-broadcastable `[1, N]` or `[T, N]`; hand
            // it the `[T, N]` form so both attention paths share one implementation.
            let flat_mask = mask.reshape([sequence, visual_tokens]);
            let mut attended = Vec::with_capacity(AUX_HEADS);
            let mut masses = Vec::with_capacity(AUX_HEADS);
            for h in 0..AUX_HEADS {
                let qh = q
                    .clone()
                    .narrow(1, h, 1)
                    .reshape([sequence, AUX_HEAD_WIDTH]);
                let kh = key
                    .clone()
                    .narrow(1, h, 1)
                    .reshape([visual_tokens, AUX_HEAD_WIDTH]);
                let vh = value
                    .clone()
                    .narrow(1, h, 1)
                    .reshape([visual_tokens, AUX_HEAD_WIDTH]);
                let scores =
                    qh.matmul(kh.transpose()) / (AUX_HEAD_WIDTH as f64).sqrt() + flat_mask.clone();
                let weights = activation::softmax(scores, 1);
                // Concentration on the best-attended real frame. Uniform attention
                // over F real frames reads 1/F; this reads the peak, so a decoder
                // that is not discriminating between frames cannot hide behind a
                // falling loss.
                masses.push(weights.clone().max_dim(1).mean());
                attended.push(weights.matmul(vh));
            }
            let crossed = Tensor::cat(attended, 1);
            let mass = Tensor::cat(masses.into_iter().map(|m| m.reshape([1])).collect(), 0).mean();
            total_mass = Some(match total_mass {
                Some(previous) => previous + mass,
                None => mass,
            });
            per_sample.push(sample + crossed);
        }

        // ---- causal self-attention ----------------------------------------------
        let stacked: Tensor<B, 3> = Tensor::stack(per_sample, 0);
        let flat = stacked.clone().reshape([batch * sequence, AUX_WIDTH]);
        let qkv: Tensor<B, 5> = flat.matmul(self.self_qkv.clone()).reshape([
            batch,
            sequence,
            3,
            AUX_HEADS,
            AUX_HEAD_WIDTH,
        ]);
        // Additive causal mask: position `i` may read `j <= i` only. This is the
        // "no access to future target tokens" guarantee made explicit rather than
        // implied by the shift.
        let causal: Vec<f32> = (0..sequence)
            .flat_map(|i| (0..sequence).map(move |j| if j <= i { 0.0 } else { f32::NEG_INFINITY }))
            .collect();
        let causal =
            Tensor::<B, 2>::from_data(TensorData::new(causal, [sequence, sequence]), &device);
        let mut attended_samples = Vec::with_capacity(batch);
        for b in 0..batch {
            let sample_qkv =
                qkv.clone()
                    .narrow(0, b, 1)
                    .reshape([sequence, 3, AUX_HEADS, AUX_HEAD_WIDTH]);
            let q =
                sample_qkv
                    .clone()
                    .narrow(1, 0, 1)
                    .reshape([sequence, AUX_HEADS, AUX_HEAD_WIDTH]);
            let k =
                sample_qkv
                    .clone()
                    .narrow(1, 1, 1)
                    .reshape([sequence, AUX_HEADS, AUX_HEAD_WIDTH]);
            let v = sample_qkv
                .narrow(1, 2, 1)
                .reshape([sequence, AUX_HEADS, AUX_HEAD_WIDTH]);
            let mut heads = Vec::with_capacity(AUX_HEADS);
            for h in 0..AUX_HEADS {
                let qh = q
                    .clone()
                    .narrow(1, h, 1)
                    .reshape([sequence, AUX_HEAD_WIDTH]);
                let kh = k
                    .clone()
                    .narrow(1, h, 1)
                    .reshape([sequence, AUX_HEAD_WIDTH]);
                let vh = v
                    .clone()
                    .narrow(1, h, 1)
                    .reshape([sequence, AUX_HEAD_WIDTH]);
                let scores =
                    qh.matmul(kh.transpose()) / (AUX_HEAD_WIDTH as f64).sqrt() + causal.clone();
                heads.push(activation::softmax(scores, 1).matmul(vh));
            }
            let joined = Tensor::cat(heads, 1).matmul(self.self_out.clone());
            attended_samples.push(
                stacked
                    .clone()
                    .narrow(0, b, 1)
                    .reshape([sequence, AUX_WIDTH])
                    + joined,
            );
        }

        // ---- gated feed-forward and output --------------------------------------
        let stacked: Tensor<B, 3> = Tensor::stack(attended_samples, 0);
        let hidden = activation::silu(
            stacked
                .clone()
                .reshape([batch * sequence, AUX_WIDTH])
                .matmul(self.ff_up.clone()),
        );
        let projected = hidden
            .matmul(self.ff_down.clone())
            .reshape([batch, sequence, AUX_WIDTH]);
        let gated = stacked + projected.clone() * activation::sigmoid(projected);
        let normalised = rms(gated, self.norm_out.clone());
        let logits = normalised
            .reshape([batch * sequence, AUX_WIDTH])
            .matmul(self.out.clone())
            .reshape([batch, sequence, AUX_VOCAB]);

        validate_positions(&valid_positions, sequence)?;
        let visual_peak_mass = total_mass.unwrap_or_else(|| {
            Tensor::<B, 1>::from_data(TensorData::new(vec![0.0f32], [1]), &device)
        }) / (batch as f32);
        Ok(AuxOutput {
            logits,
            visual_peak_mass,
        })
    }
}

fn validate_positions(valid: &[bool], sequence: usize) -> Result<()> {
    ensure!(
        valid.len() == sequence && valid.iter().all(|v| *v),
        "auxiliary position mask differs from the declared sequence"
    );
    Ok(())
}

/// One teacher-forced auxiliary sequence-loss result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuxLoss {
    /// Mean cross-entropy over valid character positions.
    pub mean: f64,
    /// Sum of the valid positions' cross-entropies.
    pub total: f64,
    /// How many character positions were supervised (the denominator).
    pub positions: usize,
    /// Per-sample valid character counts, in sample order.
    pub per_sample: Vec<usize>,
}

/// Independent, host-side teacher-forced cross entropy for the auxiliary branch.
///
/// This is the **verification oracle**, deliberately not the maintained training
/// path: it takes raw logits and explicit target ids and recomputes both the loss
/// and its gradient in `f64`, so a test can compare the Burn graph against code
/// that shares no tensor operation with it. The training path uses
/// [`aux_sequence_loss_graph`].
///
/// `logits` is `[batch, sequence, AUX_VOCAB]` row-major. `targets[b][i]` is the
/// token position `i` must predict; only entries at `i < lengths[b] - 1` are read,
/// because position `i` predicts `i + 1`.
pub fn reference_teacher_forced_loss(
    logits: &[f64],
    shape: [usize; 3],
    targets: &[Vec<usize>],
    lengths: &[usize],
) -> Result<(AuxLoss, Vec<f64>)> {
    let [batch, sequence, vocab] = shape;
    ensure!(
        batch == targets.len() && batch == lengths.len(),
        "reference auxiliary batch shape mismatch"
    );
    ensure!(
        logits.len() == batch * sequence * vocab,
        "reference auxiliary logits length differs"
    );
    let mut gradient = vec![0.0f64; logits.len()];
    let mut total = 0.0f64;
    let mut positions = 0usize;
    let mut per_sample = Vec::with_capacity(batch);
    for b in 0..batch {
        ensure!(
            lengths[b] <= sequence && lengths[b] >= 2 && targets[b].len() == lengths[b],
            "reference auxiliary sample {b} length differs"
        );
        let supervised = lengths[b] - 1;
        per_sample.push(supervised);
        for i in 0..supervised {
            let target = targets[b][i + 1];
            ensure!(
                target < vocab && target != AUX_PAD,
                "reference auxiliary target {target} at ({b},{i}) is not a real class"
            );
            let base = (b * sequence + i) * vocab;
            let row = &logits[base..base + vocab];
            let mut maximum = f64::NEG_INFINITY;
            for value in row {
                if *value > maximum {
                    maximum = *value;
                }
            }
            let mut normaliser = 0.0f64;
            for value in row {
                normaliser += (value - maximum).exp();
            }
            let log_normaliser = maximum + normaliser.ln();
            for (k, value) in row.iter().enumerate() {
                let probability = (value - log_normaliser).exp();
                gradient[base + k] = probability - if k == target { 1.0 } else { 0.0 };
            }
            total += -(row[target] - log_normaliser);
            positions += 1;
        }
        // Positions past the supervised prefix carry no target and no gradient.
        for i in supervised..sequence {
            let base = (b * sequence + i) * vocab;
            gradient[base..base + vocab].fill(0.0);
        }
    }
    ensure!(positions > 0, "reference auxiliary loss has no positions");
    for value in &mut gradient {
        *value /= positions as f64;
    }
    Ok((
        AuxLoss {
            mean: total / positions as f64,
            total,
            positions,
            per_sample,
        },
        gradient,
    ))
}

/// The maintained training objective: teacher-forced mean cross entropy over the
/// valid character positions, attached to the Burn graph.
///
/// The value is computed by [`reference_teacher_forced_loss`]'s arithmetic on the
/// logits' own values, and the gradient is attached with the same zero-valued
/// linear node the CTC objective uses (`logits - logits.detach()` is exactly zero
/// in the forward pass and contributes its unit derivative in the backward pass).
/// One implementation of the mathematics serves both the loss and the oracle, so
/// the oracle is not an independent check of itself: the test suite compares the
/// **graph's** gradient against `f64` central differences of
/// [`reference_teacher_forced_loss`], which is a genuinely different computation.
pub fn aux_sequence_loss_graph<B: Backend>(
    logits: Tensor<B, 3>,
    targets: &[Vec<usize>],
    lengths: &[usize],
) -> Result<(Tensor<B, 1>, AuxLoss)> {
    let shape = logits.dims();
    let device = logits.device();
    let flat = logits
        .clone()
        .try_into_data()
        .map_err(|error| anyhow::anyhow!("auxiliary logits: {error:?}"))?
        .convert::<f64>()
        .to_vec::<f64>()
        .map_err(|error| anyhow::anyhow!("auxiliary logits: {error:?}"))?;
    ensure!(
        flat.iter().all(|v| v.is_finite()),
        "auxiliary logits hold a non-finite value"
    );
    let (loss, gradient) = reference_teacher_forced_loss(&flat, shape, targets, lengths)?;
    let gradient = Tensor::<B, 3>::from_data(
        TensorData::new(
            gradient.iter().map(|v| *v as f32).collect::<Vec<f32>>(),
            shape,
        ),
        &device,
    );
    let attachment = ((logits.clone() - logits.detach()) * gradient).sum();
    let scalar = Tensor::<B, 1>::from_data(TensorData::new(vec![loss.mean as f32], [1]), &device);
    Ok((scalar + attachment, loss))
}

/// Shift a decoded character sequence into teacher-forced input/target rows.
///
/// Given the reader's own target ids (`1..=306`, no blank) this produces the
/// combined row `[BOS, c0, c1, ..., c(n-1), EOS]` and the matching length
/// `n + 2`, whose supervision covers `n` characters plus `EOS`. The target at
/// position `i` is the row at position `i + 1`. Repeated characters may have
/// equal adjacent ids. The shift and causal mask prevent access to the target slot.
pub fn teacher_forcing_row(ids: &[u32]) -> Result<Vec<usize>> {
    ensure!(!ids.is_empty(), "auxiliary target sequence is empty");
    ensure!(
        ids.len() + 2 <= AUX_MAX_SEQUENCE,
        "auxiliary target {} characters exceeds the {AUX_MAX_SEQUENCE}-position budget",
        ids.len()
    );
    ensure!(
        ids.iter()
            .all(|c| (*c as usize) >= 1 && (*c as usize) < READER_CLASSES),
        "auxiliary target holds a class outside the charset"
    );
    let mut row = Vec::with_capacity(ids.len() + 2);
    row.push(AUX_BOS);
    row.extend(ids.iter().map(|c| *c as usize));
    row.push(AUX_EOS);
    Ok(row)
}

#[cfg(test)]
mod tests;
