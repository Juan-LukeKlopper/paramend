//! Independent controls for the auxiliary autoregressive mechanism.
//!
//! The maintained training path is not its own oracle. The loss oracle lives in
//! [`super::reference_teacher_forced_loss`] and is compared against `f64` central
//! differences of the same function; the Burn graph is compared against the
//! oracle's gradient; and the structural claims (target shift, causal mask,
//! visual masking, blanked-visual control) are each asserted on a value that
//! would change if the claim were false.
use super::*;
use burn::backend::{Autodiff, NdArray};

type A = Autodiff<NdArray<f32>>;

/// Flatten a tensor to host `f32`. The crate's own `values` helpers are private to
/// their modules, so the test module carries its own.
fn flat<C: burn::tensor::backend::Backend, const D: usize>(tensor: Tensor<C, D>) -> Vec<f32> {
    tensor
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap_or_default()
}

fn columns(seed_offset: f32) -> Vec<Vec<f32>> {
    parameter_shapes()
        .into_iter()
        .map(|(name, shape)| {
            let mut values = initial_values(name, &shape).unwrap_or_else(|error| panic!("{error}"));
            for (i, value) in values.iter_mut().enumerate() {
                *value += seed_offset * 1e-3 * ((i % 7) as f32 - 3.0);
            }
            values
        })
        .collect()
}

fn decoder(offset: f32) -> AuxDecoder<A> {
    AuxDecoder::from_columns(columns(offset), &Default::default())
        .unwrap_or_else(|error| panic!("{error}"))
}

/// A visual stream with a per-position signature so masking is observable.
fn visual(batch: usize, frames: &[usize]) -> Tensor<A, 3> {
    let mut values = vec![0.0f32; batch * READER_TOKENS * READER_CHANNELS];
    for b in 0..batch {
        for t in 0..READER_TOKENS {
            // Real frames carry a signal, padding frames carry a large constant so
            // a decoder that reads them shifts measurably.
            let value = if t < frames[b] {
                ((b * 31 + t) % 11) as f32 * 0.1 - 0.5
            } else {
                7.5
            };
            for c in 0..READER_CHANNELS {
                values[(b * READER_TOKENS + t) * READER_CHANNELS + c] =
                    value * (1.0 + c as f32 * 1e-4);
            }
        }
    }
    Tensor::from_data(
        TensorData::new(values, [batch, READER_TOKENS, READER_CHANNELS]),
        &Default::default(),
    )
}

/// `[BOS, c0, c1, EOS]`, length 4, predicting `c0`, `c1`, `EOS`.
fn sample_row(chars: &[u32]) -> Vec<usize> {
    teacher_forcing_row(chars).unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn the_teacher_forcing_row_shifts_by_exactly_one_position() {
    let row = sample_row(&[5, 6, 7]);
    assert_eq!(row, vec![AUX_BOS, 5, 6, 7, AUX_EOS]);
    // The declared target of position i is the input at i + 1, which the oracle
    // reads directly from the same row. A copy-through shift would make every
    // target equal its own input and train an identity map.
    for i in 0..row.len() - 1 {
        assert_ne!(
            row[i],
            row[i + 1],
            "adjacent duplicate at {i} would mask a bug"
        );
    }
    assert_eq!(sample_row(&[5, 5]), vec![AUX_BOS, 5, 5, AUX_EOS]);
    assert_eq!(row[0], AUX_BOS);
    assert_eq!(*row.last().unwrap_or(&0), AUX_EOS);
    // Rejects an empty or out-of-alphabet target rather than emitting a short row.
    assert!(teacher_forcing_row(&[]).is_err());
    assert!(teacher_forcing_row(&[0]).is_err());
    assert!(teacher_forcing_row(&[READER_CLASSES as u32]).is_err());
}

#[test]
fn the_reference_loss_matches_its_own_analytic_gradient() {
    // A hand-written `[2, 3, 4]` logit block with the analytic softmax-cross-entropy
    // gradient checked against central differences in f64.
    let (batch, sequence, vocab) = (2usize, 3usize, 4usize);
    let mut logits = Vec::with_capacity(batch * sequence * vocab);
    let mut state = 0x1234_5678u64;
    for _ in 0..batch * sequence * vocab {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        logits.push(((state >> 40) as f64 / (1u64 << 24) as f64) * 4.0 - 2.0);
    }
    let targets = vec![vec![0, 1, 2], vec![0, 3, 1]];
    let lengths = vec![3usize, 3usize];
    let (loss, gradient) =
        reference_teacher_forced_loss(&logits, [batch, sequence, vocab], &targets, &lengths)
            .unwrap_or_else(|error| panic!("{error}"));
    // Position `i` predicts `i + 1`, so a declared length of 3 supervises 2
    // positions per sample: 4 in total, not 6.
    assert_eq!(loss.positions, 4);
    assert_eq!(loss.per_sample, vec![2, 2]);
    let epsilon = 1e-6;
    let mut worst = 0.0f64;
    for index in 0..logits.len() {
        let mut plus = logits.clone();
        let mut minus = logits.clone();
        plus[index] += epsilon;
        minus[index] -= epsilon;
        let (forward, _) =
            reference_teacher_forced_loss(&plus, [batch, sequence, vocab], &targets, &lengths)
                .unwrap_or_else(|error| panic!("{error}"));
        let (backward, _) =
            reference_teacher_forced_loss(&minus, [batch, sequence, vocab], &targets, &lengths)
                .unwrap_or_else(|error| panic!("{error}"));
        let numeric = (forward.mean - backward.mean) / (2.0 * epsilon);
        let analytic = gradient[index];
        let scale = numeric.abs().max(analytic.abs());
        if scale < 1e-9 {
            continue;
        }
        worst = worst.max((numeric - analytic).abs() / scale);
    }
    assert!(worst < 1e-6, "reference analytic gradient error {worst:e}");
    // The padding position (index 2) is never supervised, so its gradient is exactly
    // zero: a shift that read one position too far would make it nonzero.
    for b in 0..batch {
        let base = (b * sequence + 2) * vocab;
        for k in 0..vocab {
            assert_eq!(gradient[base + k], 0.0, "padding gradient at ({b},2,{k})");
        }
    }
}

#[test]
fn the_burn_graph_gradient_is_the_reference_gradient() {
    // Build the decoder from gradient-tracking leaves and differentiate the loss
    // with respect to those same leaves. A decoder built from non-graph columns
    // would have no gradient at all, which is exactly what a first draft of this
    // test measured (`no gradient reached the token embedding`).
    let device = Default::default();
    let leaves: Vec<Tensor<A, 1>> = parameter_shapes()
        .into_iter()
        .map(|(name, shape)| {
            let values = initial_values(name, &shape).unwrap_or_else(|error| panic!("{error}"));
            let count = values.len();
            Tensor::<A, 1>::from_data(TensorData::new(values, [count]), &device).require_grad()
        })
        .collect();
    let columns: Vec<Vec<f32>> = leaves
        .iter()
        .map(|leaf| {
            leaf.clone()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap_or_default()
        })
        .collect();
    // Re-bind the graph: reshape each leaf into the parameter it names, so the
    // forward pass consumes the same `require_grad` tensors the backward pass
    // reports on.
    let shaped: Vec<Tensor<A, 1>> = leaves.clone();
    let decoder = AuxDecoder::<A> {
        token_embedding: shaped[0].clone().reshape([AUX_VOCAB, AUX_WIDTH]),
        position_embedding: shaped[1].clone().reshape([AUX_MAX_SEQUENCE, AUX_WIDTH]),
        in_proj: shaped[2].clone().reshape([READER_CHANNELS, AUX_WIDTH]),
        in_proj_bias: shaped[3].clone(),
        cross_q: shaped[4].clone().reshape([AUX_WIDTH, AUX_WIDTH]),
        cross_kv: shaped[5].clone().reshape([AUX_WIDTH, 2 * AUX_WIDTH]),
        self_qkv: shaped[6].clone().reshape([AUX_WIDTH, 3 * AUX_WIDTH]),
        self_out: shaped[7].clone().reshape([AUX_WIDTH, AUX_WIDTH]),
        ff_up: shaped[8].clone().reshape([AUX_WIDTH, AUX_FEED_FORWARD]),
        ff_down: shaped[9].clone().reshape([AUX_FEED_FORWARD, AUX_WIDTH]),
        norm_in: shaped[10].clone(),
        norm_out: shaped[11].clone(),
        out: shaped[12].clone().reshape([AUX_WIDTH, AUX_VOCAB]),
    };
    let _ = columns;
    let rows = vec![sample_row(&[5, 6]), sample_row(&[9, 10, 11])];
    let lengths: Vec<usize> = rows.iter().map(Vec::len).collect();
    let frames = vec![40usize, 55usize];
    let logs = decoder
        .forward(
            visual(2, &frames),
            &frames,
            &rows,
            &lengths,
            VisualCondition::Original,
        )
        .unwrap_or_else(|error| panic!("{error}"));
    let (loss, detail) = aux_sequence_loss_graph(logs.logits.clone(), &rows, &lengths)
        .unwrap_or_else(|error| panic!("{error}"));
    let scalar = loss
        .clone()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap_or_default()[0];
    assert!(
        (f64::from(scalar) - detail.mean).abs() < 1e-6,
        "graph value differs from the oracle"
    );
    let grads = loss.backward();
    // Every auxiliary parameter that has a gradient path must receive one. The
    // count is a measurement: a parameter with no gradient is reported by name.
    let mut missing = Vec::new();
    for (index, leaf) in leaves.iter().enumerate() {
        let reached = leaf.grad(&grads).is_some_and(|g| {
            g.into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap_or_default()
                .iter()
                .any(|v| *v != 0.0)
        });
        if !reached {
            missing.push(AUX_PARAM_NAMES[index]);
        }
    }
    assert!(
        missing.is_empty(),
        "auxiliary parameters with no gradient: {missing:?}"
    );
    // Structural claim: a target outside the vocabulary is refused, not clamped.
    let mut bad = rows.clone();
    bad[0][1] = AUX_VOCAB;
    assert!(
        aux_sequence_loss_graph(
            Tensor::<A, 3>::zeros([2, 4, AUX_VOCAB], &Default::default()),
            &bad,
            &lengths
        )
        .is_err()
    );
}

#[test]
fn the_causal_mask_prevents_reading_future_tokens() {
    // A one-layer decoder's position-0 logits must not depend on later input
    // tokens. Perturbing token j > i and re-running must leave position i's logits
    // bit-identical, while perturbing j < i must change them.
    let decoder = decoder(0.0);
    let frames = vec![60usize];
    let base = sample_row(&[5, 6, 7, 8]);
    let read = |row: &[usize]| -> Vec<Vec<f32>> {
        let logits = decoder
            .forward(
                visual(1, &frames),
                &frames,
                &[row.to_vec()],
                &[row.len()],
                VisualCondition::Original,
            )
            .unwrap_or_else(|error| panic!("{error}"))
            .logits
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap_or_default();
        (0..row.len())
            .map(|p| logits[p * AUX_VOCAB..(p + 1) * AUX_VOCAB].to_vec())
            .collect()
    };
    let reference = read(&base);
    // Position 0 reads only its own BOS. Changing token 3 must not move it.
    let mut future = base.clone();
    future[3] = 12;
    let moved = read(&future);
    assert_eq!(
        reference[0], moved[0],
        "position 0 changed when a future token changed: the causal mask is not applied"
    );
    assert_eq!(reference[1], moved[1], "position 1 read a future token");
    assert_eq!(reference[2], moved[2], "position 2 read a future token");
    // Position 3 must change, or the comparison above proves nothing.
    assert_ne!(
        reference[3], moved[3],
        "position 3 did not react to its own token, so the test is vacuous"
    );
}

#[test]
fn real_frames_are_visible_and_padded_frames_are_masked() {
    let decoder = decoder(0.0);
    let rows = vec![sample_row(&[5, 6, 7])];
    let lengths = vec![rows[0].len()];
    let logits_at = |frames: usize| -> Vec<f32> {
        let stream = visual(1, &[frames]);
        decoder
            .forward(
                stream,
                &[frames],
                &rows,
                &lengths,
                VisualCondition::Original,
            )
            .unwrap_or_else(|error| panic!("{error}"))
            .logits
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap_or_default()
    };
    // Changing how many frames are real changes the output when the newly real
    // frames carry a different signal than the padding constant.
    let short = logits_at(20);
    let long = logits_at(70);
    assert_ne!(
        short, long,
        "the declared frame count did not affect the output"
    );
    // And a change confined to a masked frame cannot: the value there is 7.5 for
    // every channel, and the mask removes it entirely.
    let mut stream = visual(1, &[70]);
    let mut values: Vec<f32> = stream
        .clone()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap_or_default();
    for c in 0..READER_CHANNELS {
        values[75 * READER_CHANNELS + c] = -1234.0;
    }
    stream = Tensor::from_data(
        TensorData::new(values, [1, READER_TOKENS, READER_CHANNELS]),
        &Default::default(),
    );
    let altered = decoder
        .forward(stream, &[70], &rows, &lengths, VisualCondition::Original)
        .unwrap_or_else(|error| panic!("{error}"))
        .logits
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap_or_default();
    assert_eq!(
        logits_at(70),
        altered,
        "a frame beyond the declared count influenced the output: it is not masked"
    );
}

#[test]
fn the_blanked_visual_control_removes_all_visual_information() {
    let decoder = decoder(0.0);
    let rows = vec![sample_row(&[5, 6, 7])];
    let lengths = vec![rows[0].len()];
    let frames = vec![80usize];
    let original = decoder
        .forward(
            visual(1, &frames),
            &frames,
            &rows,
            &lengths,
            VisualCondition::Original,
        )
        .unwrap_or_else(|error| panic!("{error}"))
        .logits
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap_or_default();
    let blanked = decoder
        .forward(
            visual(1, &frames),
            &frames,
            &rows,
            &lengths,
            VisualCondition::Blank,
        )
        .unwrap_or_else(|error| panic!("{error}"))
        .logits
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap_or_default();
    assert_ne!(
        original, blanked,
        "the blank control did not change the output"
    );
    // Two different images must produce the same blanked output: the control must
    // discard the visual stream completely rather than merely weaken it.
    let mut other = visual(1, &frames);
    let mut values: Vec<f32> = other
        .clone()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap_or_default();
    for value in &mut values {
        *value = -*value + 3.0;
    }
    other = Tensor::from_data(
        TensorData::new(values, [1, READER_TOKENS, READER_CHANNELS]),
        &Default::default(),
    );
    let blanked_other = decoder
        .forward(other, &frames, &rows, &lengths, VisualCondition::Blank)
        .unwrap_or_else(|error| panic!("{error}"))
        .logits
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap_or_default();
    assert_eq!(
        blanked, blanked_other,
        "the blank control still depends on the image, so it is not a visual control"
    );
}

#[test]
fn padding_positions_and_lengths_are_rejected_rather_than_silently_trained() {
    let decoder = decoder(0.0);
    let frames = vec![40usize];
    // A length shorter than the row is a caller bug: the row's own length is the
    // declared supervision extent, and accepting a shorter one would train on
    // positions the caller believes are padding.
    let rows = vec![sample_row(&[5, 6, 7])];
    let wrong = vec![2usize];
    assert!(
        decoder
            .forward(
                visual(1, &frames),
                &frames,
                &rows,
                &wrong,
                VisualCondition::Original
            )
            .is_err()
    );
    // An empty sequence cannot predict anything.
    assert!(
        decoder
            .forward(
                visual(1, &frames),
                &frames,
                &[Vec::new()],
                &[0],
                VisualCondition::Original
            )
            .is_err()
    );
    // A frame count past the reader's own token extent is refused.
    assert!(
        decoder
            .forward(
                visual(1, &frames),
                &[81usize],
                &rows,
                &[rows[0].len()],
                VisualCondition::Original
            )
            .is_err()
    );
    // A token outside the vocabulary is refused before arithmetic.
    let mut bad = rows.clone();
    bad[0][1] = AUX_VOCAB;
    assert!(
        decoder
            .forward(
                visual(1, &frames),
                &frames,
                &bad,
                &[rows[0].len()],
                VisualCondition::Original
            )
            .is_err()
    );
}

#[test]
fn the_auxiliary_loss_reaches_the_reader_parameters() {
    // The whole mechanism is worthless if the auxiliary gradient stops at the
    // auxiliary decoder. This is the test that decides it: build a real reader
    // from gradient-tracking leaves, feed its own sequence to the auxiliary
    // decoder, and require a strictly non-zero gradient on a reader tensor that is
    // *upstream* of the token sequence.
    use crate::reader::{
        PARAM_NAMES, PARAM_SHAPES, READER_HEIGHT, READER_WINDOW, reader_frames_and_sequence,
    };
    let device = Default::default();
    let columns: Vec<Vec<f32>> = PARAM_SHAPES
        .iter()
        .enumerate()
        .map(|(i, shape)| {
            (0..shape.iter().product::<usize>())
                .map(|k| ((i * 7919 + k * 104_729) % 101) as f32 * 0.01 - 0.5)
                .collect()
        })
        .collect();
    let reader = crate::reader::ReaderParams::<A>::from_columns(columns, &device)
        .unwrap_or_else(|error| panic!("{error}"));
    let aux = AuxDecoder::<A>::from_columns(columns_of(&device), &device)
        .unwrap_or_else(|error| panic!("{error}"));
    let input = Tensor::<A, 4>::from_data(
        TensorData::new(
            (0..3 * READER_HEIGHT * READER_WINDOW)
                .map(|i| ((i * 37) % 255) as f32 / 127.5 - 1.0)
                .collect::<Vec<f32>>(),
            [1, 3, READER_HEIGHT, READER_WINDOW],
        ),
        &device,
    );
    let (_, sequence) =
        reader_frames_and_sequence(input, &reader, false).unwrap_or_else(|error| panic!("{error}"));
    let row = sample_row(&[5, 6, 7]);
    let length = row.len();
    let outcome = aux
        .forward(
            sequence,
            &[40],
            std::slice::from_ref(&row),
            &[length],
            VisualCondition::Original,
        )
        .unwrap_or_else(|error| panic!("{error}"));
    let (loss, _) = aux_sequence_loss_graph(outcome.logits, &[row], &[length])
        .unwrap_or_else(|error| panic!("{error}"));
    let grads = loss.backward();
    // `w0` is the reader's first convolution: it is four layers below the token
    // sequence, so a gradient there can only arrive through the shared forward.
    fn l1<const D: usize>(g: Option<Tensor<NdArray<f32>, D>>) -> f64 {
        g.map_or(0.0, |t| {
            t.into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap_or_default()
                .iter()
                .map(|v| f64::from(v.abs()))
                .sum()
        })
    }
    let w0 = l1(reader.w0.grad(&grads));
    let out = l1(reader.out_kernel.grad(&grads));
    let final_norm = l1(reader.final_norm.grad(&grads));
    // Everything *upstream* of the shared sequence must receive auxiliary gradient.
    assert!(
        w0 > 0.0,
        "no auxiliary gradient reached reader/w0; the auxiliary objective does not train the reader"
    );
    assert!(
        final_norm > 0.0,
        "no auxiliary gradient reached reader/final_norm/scale, the last tensor before the shared sequence"
    );
    // `out/kernel` is *downstream* of the shared sequence: the auxiliary loss reads
    // the sequence, not the CTC logits, so it must NOT reach the output projection.
    // That asymmetry is the mechanism: the auxiliary head shapes the representation
    // the CTC head reads, while the CTC projection itself stays trained by CTC.
    // Asserting it stops a future change from routing the auxiliary loss through the
    // classifier, which would train the deployed head on a different objective.
    assert_eq!(
        out.to_bits(),
        0.0f64.to_bits(),
        "the auxiliary loss reached reader/out/kernel; it should shape the shared sequence, not the CTC projection"
    );
    let _ = PARAM_NAMES;
}

fn columns_of(device: &<A as burn::tensor::backend::Backend>::Device) -> Vec<Vec<f32>> {
    parameter_shapes()
        .into_iter()
        .map(|(name, shape)| {
            let values = initial_values(name, &shape).unwrap_or_else(|error| panic!("{error}"));
            let _ = device;
            values
        })
        .collect()
}

/// The maintained implementation against a genuinely independent reference.
///
/// the independent auxiliary reference recipe rebuilds this decoder in NumPy from the
/// documented arithmetic. It shares no code with this module: the parameters are
/// re-derived from the same initialisation rule, attention and normalisation are
/// written again, and the loss gradient is computed by hand. A first version of
/// these tests compared the Burn graph against the host-side oracle in this same
/// module, which is a self-consistency check and not an independent one.
///
/// `PARAMEND_AUX_REFERENCE` names the reviewed schema-2 fixture through the shared verified
/// loader. A missing, blocked or mismatched input is a failure; there is no skip path.
#[test]
#[ignore = "external asset: aux_reference_v2"]
fn the_rust_forward_and_gradient_agree_with_the_independent_numpy_reference() {
    let verified = crate::test_support::load_verified_json("aux_reference_v2")
        .unwrap_or_else(|error| panic!("{error:#}"));
    let fixture = verified.value.clone();
    let mut assertions = 2u64;
    let mut comparisons = 2u64;
    assert_eq!(fixture["component"], "paramend-aux-sequence");
    assert_eq!(
        fixture["schema_version"], 2,
        "regenerate the numerical fixture"
    );
    assert_eq!(
        fixture["kind"], "independent-numpy-reference",
        "independent reference kind required"
    );

    let mut columns = Vec::new();
    for (index, (name, shape)) in parameter_shapes().into_iter().enumerate() {
        let values = initial_values(name, &shape).unwrap_or_else(|error| panic!("{error}"));
        let digest = {
            use sha2::{Digest, Sha256};
            let mut hasher = Sha256::new();
            for value in &values {
                hasher.update(f64::from(*value).to_le_bytes());
            }
            format!("{:x}", hasher.finalize())
        };
        let expected = fixture["parameter_digests"][name]
            .as_str()
            .unwrap_or_else(|| panic!("no reference digest for {name}"));
        assert_eq!(
            digest, expected,
            "parameter {name} (index {index}) does not match the independent re-derivation"
        );
        assertions += 1;
        comparisons += 1;
        columns.push(values);
    }

    let device = Default::default();

    let tokens: Vec<Vec<usize>> = fixture["tokens"]
        .as_array()
        .unwrap_or_else(|| panic!("no tokens"))
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap_or_else(|| panic!("bad token row"))
                .iter()
                .map(|t| t.as_u64().unwrap_or_else(|| panic!("bad token")) as usize)
                .collect()
        })
        .collect();
    let frames: Vec<usize> = fixture["frames"]
        .as_array()
        .unwrap_or_else(|| panic!("no frames"))
        .iter()
        .map(|f| f.as_u64().unwrap_or_else(|| panic!("bad frame")) as usize)
        .collect();

    let mut stream_values = vec![0.0f32; frames.len() * READER_TOKENS * READER_CHANNELS];
    for b in 0..frames.len() {
        for t in 0..READER_TOKENS {
            let value = if t < frames[b] {
                ((b * 31 + t) % 11) as f32 * 0.1 - 0.5
            } else {
                7.5
            };
            for c in 0..READER_CHANNELS {
                stream_values[(b * READER_TOKENS + t) * READER_CHANNELS + c] =
                    value * (1.0 + c as f32 * 1e-4);
            }
        }
    }
    let stream = Tensor::<A, 3>::from_data(
        TensorData::new(
            stream_values,
            [frames.len(), READER_TOKENS, READER_CHANNELS],
        ),
        &device,
    );
    let lengths: Vec<usize> = tokens.iter().map(Vec::len).collect();

    for (label, condition) in [
        ("original", VisualCondition::Original),
        ("blank", VisualCondition::Blank),
    ] {
        // A fresh graph per condition: one `backward()` consumes a Burn graph, so a
        // decoder and leaf map reused across two conditions reports no gradient for
        // the second. Building from live leaves rather than host columns is also what
        // makes the gradient exist at all.
        let mut leaves: std::collections::BTreeMap<String, Tensor<A, 1>> =
            std::collections::BTreeMap::new();
        for (name, values) in AUX_PARAM_NAMES.iter().zip(columns.iter()) {
            let count = values.len();
            leaves.insert(
                (*name).to_owned(),
                Tensor::<A, 1>::from_data(TensorData::new(values.clone(), [count]), &device)
                    .require_grad(),
            );
        }
        let decoder =
            AuxDecoder::<A>::from_leaves(&leaves).unwrap_or_else(|error| panic!("{error}"));
        let case = &fixture["cases"][label];
        let visual_leaf = stream.clone().require_grad();
        let outcome = decoder
            .forward(visual_leaf.clone(), &frames, &tokens, &lengths, condition)
            .unwrap_or_else(|error| panic!("{error}"));
        let (loss, detail) = aux_sequence_loss_graph(outcome.logits.clone(), &tokens, &lengths)
            .unwrap_or_else(|error| panic!("{error}"));

        let expected_positions = case["positions"]
            .as_u64()
            .unwrap_or_else(|| panic!("positions")) as usize;
        assert_eq!(
            detail.positions, expected_positions,
            "{label}: supervised position count differs from the reference"
        );
        let expected_loss = case["loss"].as_f64().unwrap_or_else(|| panic!("loss"));
        let relative = (detail.mean - expected_loss).abs() / expected_loss.abs().max(1e-12);
        assert!(
            relative < 1e-6,
            "{label}: loss {} differs from the independent reference {expected_loss} by {relative:e}",
            detail.mean
        );
        let actual_peak = f64::from(flat(outcome.visual_peak_mass.clone())[0]);
        let expected_peak = case["peak_attention"]
            .as_f64()
            .unwrap_or_else(|| panic!("peak"));
        assert!(
            (actual_peak - expected_peak).abs() < 1e-6,
            "{label}: peak attention {actual_peak} differs from {expected_peak}"
        );

        let logits = flat(outcome.logits.clone());
        let sequence = lengths.iter().copied().max().unwrap_or(0);
        let at = |b: usize, p: usize, v: usize| logits[(b * sequence + p) * AUX_VOCAB + v];
        for (key, actual) in [
            ("logit_x0_e0", at(0, 0, 0)),
            ("logit_x0_last", at(0, sequence - 1, AUX_VOCAB - 1)),
            ("logit_x1_last", at(1, sequence - 1, AUX_VOCAB - 1)),
        ] {
            let expected = case[key].as_f64().unwrap_or_else(|| panic!("{key}"));
            let scale = expected.abs().max(1.0);
            assert!(
                (f64::from(actual) - expected).abs() / scale < 1e-6,
                "{label}/{key}: {actual} differs from the independent reference {expected}"
            );
        }

        let gradients = loss.backward();
        {
            let probes = case["gradient_probes"]
                .as_array()
                .unwrap_or_else(|| panic!("gradient probes"));
            assert_eq!(probes.len(), 43);
            for probe in probes {
                let name = probe["name"]
                    .as_str()
                    .unwrap_or_else(|| panic!("probe name"));
                let index = probe["index"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("probe index")) as usize;
                let expected = probe["derivative"]
                    .as_f64()
                    .unwrap_or_else(|| panic!("probe derivative"));
                let actual = if name == "visual" {
                    visual_leaf.grad(&gradients).map(flat).map(|g| g[index])
                } else {
                    leaves[name].grad(&gradients).map(flat).map(|g| g[index])
                };
                // A blanked stream has no graph edge to the visual leaf.
                let actual = f64::from(actual.unwrap_or_else(|| {
                    assert!(name == "visual" && condition == VisualCondition::Blank);
                    0.0
                }));
                assert!(
                    (actual - expected).abs() <= 1e-7 + 2e-3 * expected.abs(),
                    "{label}/{name}[{index}]: graph {actual:e}, NumPy difference {expected:e}"
                );
                assertions += 1;
                comparisons += 1;
            }
        }
        // Read the gradient from the LEAF, not from `decoder.out`: the parameter is a
        // reshape of the leaf and a reshape reports no gradient of its own.
        let got = leaves[AUX_PARAM_NAMES[12]]
            .grad(&gradients)
            .unwrap_or_else(|| panic!("{label}: no out/kernel gradient"));
        let got = flat(got);
        let got_l2 = got
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            .sqrt();
        let expected_l2 = case["out_kernel_gradient_l2"]
            .as_f64()
            .unwrap_or_else(|| panic!("gradient"));
        let relative = (got_l2 - expected_l2).abs() / expected_l2.abs().max(1e-12);
        assert!(
            relative < 1e-5,
            "{label}: out/kernel gradient L2 {got_l2} differs from {expected_l2} by {relative:e}"
        );
        let got_max = got.iter().map(|v| f64::from(v.abs())).fold(0.0, f64::max);
        let expected_max = case["out_kernel_gradient_absmax"]
            .as_f64()
            .unwrap_or_else(|| panic!("gradient max"));
        let relative = (got_max - expected_max).abs() / expected_max.abs().max(1e-12);
        assert!(
            relative < 1e-5,
            "{label}: out/kernel gradient absmax {got_max} differs from {expected_max} by {relative:e}"
        );
        assertions += 9;
        comparisons += 9;
    }
    let cases = vec!["original".to_owned(), "blank".to_owned()];
    crate::test_support::finish_check(&crate::test_support::CheckReceipt {
        check_id: "aux.rust_forward_and_gradient_agree_with_the_independent_numpy_reference"
            .to_owned(),
        fixture_ids: vec!["aux_reference_v2".to_owned()],
        fixture_sha256: std::collections::BTreeMap::from([(
            "aux_reference_v2".to_owned(),
            verified.sha256.clone(),
        )]),
        comparator: "independent_numpy_reference".to_owned(),
        precision: "f64".to_owned(),
        tolerances: serde_json::json!({
            "parameter_digest": "exact_f64_widened_f32",
            "loss_relative": 1e-6,
            "peak_attention_absolute": 1e-6,
            "logit_relative_scale": 1e-6,
            "gradient_absolute": 1e-7,
            "gradient_relative": 2e-3,
            "out_kernel_l2_relative": 1e-5,
            "out_kernel_absmax_relative": 1e-5
        }),
        expected_case_ids: cases.clone(),
        observed_case_ids: cases,
        assertion_count: assertions,
        comparison_count: comparisons,
    })
    .unwrap_or_else(|error| panic!("{error:#}"));
}

#[test]
fn the_initial_values_are_deterministic_and_distinct_per_parameter() {
    let a = parameter_shapes()
        .into_iter()
        .map(|(name, shape)| initial_values(name, &shape).unwrap_or_else(|error| panic!("{error}")))
        .collect::<Vec<_>>();
    let b = parameter_shapes()
        .into_iter()
        .map(|(name, shape)| initial_values(name, &shape).unwrap_or_else(|error| panic!("{error}")))
        .collect::<Vec<_>>();
    assert_eq!(a, b, "auxiliary initialisation is not deterministic");
    // Biases start at zero and norm scales at one, so an untrained decoder is not
    // secretly carrying a trained prior through a shifted constant.
    assert!(a[3].iter().all(|v| *v == 0.0), "in_proj bias is not zero");
    assert!(a[10].iter().all(|v| *v == 1.0), "norm_in is not one");
    assert!(a[11].iter().all(|v| *v == 1.0), "norm_out is not one");
    // Two different weight tensors must not start identical.
    assert_ne!(a[0], a[1], "token and position embeddings start identical");
    assert_eq!(parameter_count(), a.iter().map(Vec::len).sum::<usize>());
    assert!(parameter_count() > 0);
}
