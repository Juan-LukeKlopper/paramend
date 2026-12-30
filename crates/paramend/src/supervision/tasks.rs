//! Real original-model objectives and separate task metrics.
use super::data::{Cached, tensor};
use super::engine::{Config, Runtime, Task};
use super::*;
use crate::{
    mask,
    semantic::{self, SemanticParams},
    semantic_decoder::{DecoderWeights, token_loss},
};
use anyhow::Context;
type Leaves<C> = BTreeMap<String, Tensor<C, 1>>;
#[path = "mask_teacher.rs"]
mod mask_teacher;
#[cfg(test)]
#[path = "retention_tests.rs"]
mod retention_tests;
#[derive(Clone)]
pub(super) struct Visual<C: Backend> {
    e: Tensor<C, 2>,
    d: Tensor<C, 4>,
    s4: Tensor<C, 4>,
}
pub(super) struct EvaluationCache<C: Backend> {
    identity: String,
    images: BTreeMap<String, (Cached, Visual<C>)>,
}
impl<C: Backend> Default for EvaluationCache<C> {
    fn default() -> Self {
        Self {
            identity: String::new(),
            images: BTreeMap::new(),
        }
    }
}
impl<C: Backend> EvaluationCache<C> {
    fn bind(&mut self, manifest_sha256: &str, weights_sha256: &str) {
        let identity = format!("{manifest_sha256}:{weights_sha256}");
        if self.identity != identity {
            self.images.clear();
            self.identity = identity;
        }
    }
}
pub(super) fn evaluation_visual<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    record: &Record,
    leaves: &Leaves<C>,
    identity: &str,
) -> Result<(Cached, Visual<C>)> {
    evaluation_visual_from(c.run_cache()?, r, record, leaves, &r.manifest, identity)
}

/// Evaluation features loaded from an explicit cache bound to an explicit manifest
/// hash. A mixed run evaluates each source against its own cache and identity, so a
/// shared record ID cannot silently read another source's features.
pub(super) fn evaluation_visual_from<C: Backend>(
    cache: &Path,
    r: &Runtime<C>,
    record: &Record,
    leaves: &Leaves<C>,
    manifest_sha256: &str,
    weights_sha256: &str,
) -> Result<(Cached, Visual<C>)> {
    let key = format!("{:?}:{}", r.control, record.id);
    {
        let mut cache = r.evaluation.borrow_mut();
        cache.bind(manifest_sha256, weights_sha256);
        if let Some(features) = cache.images.get(&key) {
            return Ok(features.clone());
        }
    }
    let (mut meta, features) = Cached::load(cache, record, &r.origin, manifest_sha256)?;
    let features = visual(r, record, &mut meta, &features, leaves)?;
    // Evaluation leaves never require gradients. The cache is per Runtime,
    // bound to exact selected-weight bits and image/control identities. Training
    // calls joint_loss directly and never reads this cache.
    let mut cache = r.evaluation.borrow_mut();
    if cache.images.len() >= 128 {
        cache.images.clear();
    }
    cache.images.insert(key, (meta.clone(), features.clone()));
    Ok((meta, features))
}
fn neck_parameters<C: Backend>(
    r: &Runtime<C>,
    leaves: &Leaves<C>,
) -> Result<crate::neck::NeckParams<C>> {
    let n = r
        .neck
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing neck parameters"))?;
    let mut n = crate::neck::NeckParams {
        project: n.project.clone(),
        norm: n.norm.clone(),
        dw: n.dw.clone(),
        pw: n.pw.clone(),
        head_out: n.head_out.clone(),
        head_bias: n.head_bias.clone(),
    };
    macro_rules! replace {
        ($field:ident,$names:expr) => {
            for (name, t) in $names.iter().zip(&mut n.$field) {
                if r.selections.iter().any(|s| s.name == *name) {
                    *t = r.parameter(name, leaves)?.reshape(t.dims());
                }
            }
        };
    }
    replace!(project, crate::neck::PROJECT_NAMES);
    replace!(norm, crate::neck::NORM_NAMES);
    replace!(dw, crate::neck::DW_NAMES);
    replace!(pw, crate::neck::PW_NAMES);
    n.head_out = r.parameter("dense/out/kernel", leaves)?.reshape([128, 10]);
    n.head_bias = r.parameter("dense/bias", leaves)?.reshape([10]);
    Ok(n)
}
fn raw_detector<C: Backend>(
    r: &Runtime<C>,
    f: &Visual<C>,
    leaves: &Leaves<C>,
) -> Result<Tensor<C, 4>> {
    Ok(crate::neck::raw_head(
        f.d.clone(),
        r.parameter("dense/out/kernel", leaves)?.reshape([128, 10]),
        r.parameter("dense/bias", leaves)?.reshape([10]),
    )?)
}
fn canvas_box(i: &data::InstanceAnnotation, r: &Record, meta: &Cached) -> [f32; 4] {
    std::array::from_fn(|j| {
        i.bbox[j]
            * if j % 2 == 0 {
                meta.w as f32 / r.size[0] as f32 / 512.
            } else {
                meta.h as f32 / r.size[1] as f32 / 512.
            }
    })
}
fn visual_uncontrolled<C: Backend>(
    r: &Runtime<C>,
    record: &Record,
    meta: &mut Cached,
    features: &ParamMap,
    leaves: &Leaves<C>,
) -> Result<Visual<C>> {
    if !r.selections.iter().any(|s| {
        super::engine::encoder_tensor(&s.name)
            || (crate::neck::parameter_shapes()
                .iter()
                .any(|(n, _)| *n == s.name)
                && !crate::neck::HEAD_NAMES.contains(&s.name.as_str()))
    }) {
        return Ok(Visual {
            e: tensor(features, "E")?,
            d: tensor(features, "D")?,
            s4: tensor(features, "S4")?,
        });
    }
    use crate::{
        detection,
        encoder::{Encoder, TrainableGroups, spatial_mask},
        neck, preprocess,
    };
    let device = Default::default();
    let f = if r
        .selections
        .iter()
        .any(|s| super::engine::encoder_tensor(&s.name))
    {
        let mut encoder =
            Encoder::<C>::from_checkpoint(&r.model, &device, TrainableGroups { prefixes: vec![] })?;
        for selection in r
            .selections
            .iter()
            .filter(|s| super::engine::encoder_tensor(&s.name))
        {
            encoder.weights.insert(
                selection.name.clone(),
                r.parameter(&selection.name, leaves)?,
            );
        }
        let image = image::open(&record.image)?.to_rgb8();
        let input = preprocess::letterbox(preprocess::Mode::Rgb, image.as_raw(), record.size)?;
        ensure!(
            input.geometry.height == meta.h && input.geometry.width == meta.w,
            "visual geometry changed"
        );
        encoder.forward_perception(
            Tensor::from_data(TensorData::new(input.data, input.shape), &device),
            meta.h,
            meta.w,
        )?
    } else {
        crate::encoder::PerceptionFeatures {
            encoded: tensor::<C, 2>(features, "E")?.reshape([1, 256, 512]),
            s16: tensor(features, "S16")?,
            s8: tensor(features, "S8")?,
            s4: tensor(features, "S4")?,
        }
    };
    let neck = neck_parameters(r, leaves)?;
    let d = neck::neck(
        f.encoded.clone(),
        f.s16,
        f.s8,
        spatial_mask(512, 512, meta.h, meta.w, 16, &device),
        spatial_mask(512, 512, meta.h, meta.w, 8, &device),
        &neck,
    )?;
    let raw = neck::head(d.clone(), &neck)?;
    let proposals = |kind, threshold| -> Result<Vec<data::Proposal>> {
        let mut p = detection::decode_grounded(
            raw.clone(),
            threshold,
            0.5,
            [meta.h as f32 / 512., meta.w as f32 / 512.],
            kind,
        )?;
        p.truncate(20);
        Ok(p.into_iter()
            .map(|p| data::Proposal {
                bbox: p.canvas_box,
                cell: p.cell,
                score: p.score,
            })
            .collect())
    };
    meta.objects = proposals(detection::BoxKind::Object, 0.5)?;
    meta.texts = proposals(detection::BoxKind::Text, 0.35)?;
    Ok(Visual {
        e: f.encoded.reshape([256, 512]),
        d,
        s4: f.s4,
    })
}
fn visual<C: Backend>(
    r: &Runtime<C>,
    record: &Record,
    meta: &mut Cached,
    features: &ParamMap,
    leaves: &Leaves<C>,
) -> Result<Visual<C>> {
    use super::engine::Control;
    let mut f = visual_uncontrolled(r, record, meta, features, leaves)?;
    match r.control {
        Control::ZeroVisual => {
            f.e = Tensor::zeros_like(&f.e);
            f.d = Tensor::zeros_like(&f.d);
            f.s4 = Tensor::zeros_like(&f.s4);
        }
        Control::NoRegions => {
            meta.objects.clear();
            meta.texts.clear();
        }
        Control::CorruptVisual => {
            f.e = f.e.flip([0]);
            f.d = f.d.flip([2, 3]);
            f.s4 = f.s4.flip([2, 3]);
        }
        Control::ZeroCoarse => {
            f.e = Tensor::zeros_like(&f.e);
        }
        Control::ZeroRegionFeatures => {
            f.d = Tensor::zeros_like(&f.d);
        }
        Control::Original
        | Control::SwapLabel
        | Control::SwapRegionMemory
        | Control::SwapCoarseMemory
        | Control::ZeroCoarseMemory
        | Control::ZeroRegionMemory => {}
    }
    Ok(f)
}
pub(super) fn semantic_model<C: Backend>(
    r: &Runtime<C>,
    meta: &Cached,
    features: &Visual<C>,
    leaves: &Leaves<C>,
) -> Result<(DecoderWeights<C>, semantic::Memory<C>)> {
    let mut decoder = r.decoder.clone();
    for s in &r.selections {
        if decoder.tensors.contains_key(&s.name) {
            decoder
                .tensors
                .insert(s.name.clone(), r.parameter(&s.name, leaves)?);
        }
    }
    let params = SemanticParams {
        pe_gate: r.parameter("pe_gate", leaves)?.reshape([1]),
        slot_norm: r.parameter("slot_norm/scale", leaves)?.reshape([512]),
        slot_pool: r.parameter("slot_pool/kernel", leaves)?.reshape([512, 512]),
        slot_proj: r.parameter("slot_proj/kernel", leaves)?.reshape([192, 512]),
        embeddings: decoder.tensors["embedding/embedding"]
            .clone()
            .reshape([8299, 512]),
    };
    let instances = |p: &[data::Proposal]| {
        p.iter()
            .map(|b| semantic::Instance {
                canvas_box: b.bbox,
                cell: b.cell,
            })
            .collect::<Vec<_>>()
    };
    let valid: Vec<bool> = (0..256)
        .map(|i| i / 16 < meta.h.div_ceil(32) && i % 16 < meta.w.div_ceil(32))
        .collect();
    let supplied = if r.supplied_semantic_region {
        match meta.box_canvas {
            Some(bbox) if r.control != super::engine::Control::NoRegions => {
                vec![semantic::Instance {
                    canvas_box: bbox,
                    cell: mask::centre_cell(bbox),
                }]
            }
            _ => Vec::new(),
        }
    } else {
        instances(&meta.objects)
    };
    let texts = if r.supplied_semantic_region {
        Vec::new()
    } else {
        instances(&meta.texts)
    };
    let memory = semantic::memory(
        features.e.clone(),
        features.d.clone().reshape([128, 64, 64]),
        &valid,
        &supplied,
        &texts,
        &params,
    )?;
    Ok((decoder, memory))
}
fn prefix<C: Backend>(r: &Runtime<C>, m: &Manifest) -> Result<Vec<usize>> {
    let mut p = vec![r.vocab.bos, r.vocab.id("<|en|>")?];
    p.extend(r.vocab.encode(&crate::forms::prompt(&m.fields)?)?);
    p.extend(r.vocab.encode(&format!("{}=", m.fields[0].name()))?);
    Ok(p)
}
fn answer_loss<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    prefix: &[usize],
    answer: &str,
) -> Result<Tensor<C, 1>> {
    let mut answer = r.vocab.encode(answer)?;
    answer.push(r.vocab.eos);
    let mut tokens = prefix.to_vec();
    tokens.extend(&answer);
    let t = tokens.len() - 1;
    ensure!(t <= c.max_sequence, "target exceeds max sequence");
    let logits = decoder.teacher_force(memory.matrix(), &memory.mvalid, &tokens[..t], t)?;
    let supervised: Vec<bool> = (0..t).map(|i| i + 1 >= prefix.len()).collect();
    token_loss(
        logits,
        &tokens[1..],
        &supervised,
        &r.vocab.generation_mask(&memory.refs)?,
        c.label_smoothing,
    )
}
fn masks<C: Backend>(
    r: &Runtime<C>,
    meta: &Cached,
    features: &Visual<C>,
    leaves: &Leaves<C>,
) -> Result<mask::Masks<C>> {
    let head = |name: &str| -> Result<mask::HeadParams<C>> {
        let n = mask::head_names(name);
        Ok(mask::HeadParams {
            norm: [
                r.parameter(&n[0], leaves)?.reshape([128]),
                r.parameter(&n[1], leaves)?.reshape([128]),
            ],
            dw: [
                r.parameter(&n[2], leaves)?.reshape([3, 3, 1, 128]),
                r.parameter(&n[3], leaves)?.reshape([3, 3, 1, 128]),
            ],
            pw: [
                r.parameter(&n[4], leaves)?.reshape([128, 128]),
                r.parameter(&n[5], leaves)?.reshape([128, 128]),
            ],
            final_norm: r.parameter(&n[6], leaves)?.reshape([128]),
            kernel: r.parameter(&n[7], leaves)?.reshape([128, 32]),
        })
    };
    let p = mask::MaskParams {
        proto: head("proto")?,
        coef: head("coef")?,
        edge: r.parameter(mask::EDGE_KERNEL, leaves)?.reshape([64, 128]),
    };
    let device = Default::default();
    Ok(mask::masks(
        features.d.clone(),
        features.s4.clone(),
        crate::encoder::spatial_mask(512, 512, meta.h, meta.w, 4, &device),
        crate::encoder::spatial_mask(512, 512, meta.h, meta.w, 8, &device),
        &p,
    )?)
}
/// True only when this selected leaf has a continuous path from a present,
/// positive-weight task. Missing head derivatives are zero only in this case.
pub(super) fn expected(c: &Config, record: &Record, name: &str) -> bool {
    c.objectives().iter().any(|o| {
        let present = match o.task {
            Task::Mask => record.mask_supervised(),
            Task::Detection => record.detection_supervised(),
            Task::Text => record.text_supervised(),
            Task::Semantic => record.semantic_supervised(),
            Task::Reader => record.reader_supervised(),
            Task::Count => record.count_supervised(),
            Task::TextValue => record.text_value_supervised(),
            Task::BoxReference => record.box_supervised(),
        };
        let connected = if super::engine::reader_tensor(name) {
            o.task == Task::Reader
        } else if super::engine::aux_tensor(name) {
            // An auxiliary parameter is connected exactly when the reader objective
            // that builds its graph is active. A run that declares the mechanism but
            // reaches a microstep where the reader does not contribute has no
            // auxiliary gradient, and must not report itself as disconnected.
            o.task == Task::Reader
        } else if super::engine::encoder_tensor(name) {
            o.task != Task::Reader
        } else {
            match o.task {
                Task::Reader => false,
                Task::Mask => {
                    name.starts_with("dense/") && !crate::neck::HEAD_NAMES.contains(&name)
                }
                Task::Detection | Task::Text => crate::neck::parameter_shapes()
                    .iter()
                    .any(|(n, _)| *n == name),
                Task::Count | Task::TextValue | Task::BoxReference => {
                    super::engine::decoder_name(name)
                }
                Task::Semantic => {
                    let slot = [
                        "pe_gate",
                        "slot_proj/kernel",
                        "slot_pool/kernel",
                        "slot_norm/scale",
                    ]
                    .contains(&name);
                    if slot && c.supplied_semantic_region {
                        // An absent supplied target has no region slots, so these
                        // tensors are legitimately absent, not disconnected.
                        record.foreground_box.is_some()
                    } else {
                        !name.starts_with("dense/")
                    }
                }
            }
        };
        o.weight > 0. && present && connected
    })
}

/// Declared ownership, independent of whether the numeric derivative is zero.
pub(super) fn value_active(c: &Config, record: &Record, name: &str, index: usize) -> bool {
    // An auxiliary parameter belongs to the reader step that produces its
    // gradient, and to nothing else. Declaring it active on a record with no
    // feasible reader crop would let decay move a parameter the graph never
    // touched, which is a silent, unaudited update.
    if super::engine::aux_tensor(name) {
        return record.reader_supervised() && c.aux_supervision.is_some();
    }
    let head = crate::neck::HEAD_NAMES.contains(&name);
    if head
        && c.trainable_columns
            .as_ref()
            .is_some_and(|cols| !cols.contains(&(index % 10)))
    {
        return false;
    }
    if !c.freeze_inactive {
        return true;
    }
    c.objectives().iter().any(|o| {
        let present = match o.task {
            Task::Detection => record.detection_supervised(),
            Task::Text => record.text_supervised(),
            Task::Mask => record.mask_supervised(),
            Task::Semantic => record.semantic_supervised(),
            Task::Reader => record.reader_supervised(),
            Task::Count => record.count_supervised(),
            Task::TextValue => record.text_value_supervised(),
            Task::BoxReference => record.box_supervised(),
        };
        if o.weight == 0. || !present {
            return false;
        }
        if head {
            match o.task {
                Task::Detection => [0, 2, 3, 6, 7].contains(&(index % 10)),
                Task::Text => [1, 4, 5, 8, 9].contains(&(index % 10)),
                _ => false,
            }
        } else {
            let mut single = c.clone();
            single.objectives = vec![o.clone()];
            expected(&single, record, name)
        }
    })
}

fn text_loss<C: Backend>(
    raw: Tensor<C, 4>,
    record: &Record,
    meta: &Cached,
    policy: crate::detection::AssignmentPolicy,
) -> Result<Tensor<C, 1>> {
    ensure!(record.text_supervised(), "text annotation missing");
    let frame = crate::pipeline::Frame::new(record.size, 512)?;
    ensure!(
        frame.extent == [meta.w, meta.h],
        "text frame differs from cache"
    );
    let boxes = record
        .texts
        .iter()
        .map(|i| crate::detection::BoxTarget {
            canvas_box: frame.forward(i.bbox),
            kind: crate::detection::BoxKind::Text,
        })
        .collect::<Vec<_>>();
    let geometry = crate::preprocess::geometry(record.size)?;
    let targets =
        crate::detection::encode_targets_with(&boxes, &geometry, 64, &Default::default(), policy)?;
    let config = crate::detection::DetectionConfig {
        object_weight: 0.,
        text_weight: 1.,
        ..Default::default()
    };
    Ok(crate::detection::detection_loss(raw, &targets, &config)?.0)
}

/// Supplied-geometry reader crops. The crop boundary is fixed and carries no
/// derivative. Infeasible windows are excluded, never truncated; missing
/// transcriptions are not negative labels.
pub(super) fn load_reader_crops(record: &Record) -> Result<Vec<super::engine::ReaderCrop>> {
    let transcribed = record
        .texts
        .iter()
        .filter(|t| t.text.is_some())
        .collect::<Vec<_>>();
    if transcribed.is_empty() {
        return Ok(Vec::new());
    }
    let charset = crate::ocr_pipeline::MIRAGE_CHARSET
        .chars()
        .enumerate()
        .map(|(i, ch)| (ch, i as u32 + 1))
        .collect::<BTreeMap<_, _>>();
    let image = image::open(&record.image)?.to_rgb8();
    let mut out = Vec::new();
    for text in transcribed {
        let truth = text.text.clone().unwrap_or_default();
        let ids = truth
            .chars()
            .map(|ch| {
                charset.get(&ch).copied().ok_or_else(|| {
                    anyhow::anyhow!("unsupported reader character {ch:?} in {}", record.id)
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let crop =
            crate::ocr_pipeline::crop(image.as_raw(), record.size[0], record.size[1], text.bbox)?;
        let frames = crop.strip.width.div_ceil(4);
        if crop.strip.width > crate::reader::READER_WINDOW
            || crate::ctc::minimum_frames(&ids) > frames
        {
            continue;
        }
        out.push(super::engine::ReaderCrop {
            id: text.id.clone(),
            input: crate::reader::window_input(&crop.strip, 0)?,
            frames,
            ids,
            truth,
        });
    }
    Ok(out)
}

fn reader_shape<C: Backend, const D: usize>(t: Tensor<C, 1>, index: usize) -> Result<Tensor<C, D>> {
    let shape: [usize; D] = crate::reader::PARAM_SHAPES[index].try_into().map_err(|_| {
        anyhow::anyhow!(
            "reader rank differs at {}",
            crate::reader::PARAM_NAMES[index]
        )
    })?;
    Ok(t.reshape(shape))
}

/// Original 30-tensor reader graph. Every tensor is substituted from the current
/// leaf map, so a selected reader tensor is differentiable and an unselected one
/// is the immutable base constant.
fn reader_model<C: Backend>(
    r: &Runtime<C>,
    leaves: &Leaves<C>,
) -> Result<crate::reader::ReaderParams<C>> {
    let p = |i: usize| r.parameter(crate::reader::PARAM_NAMES[i], leaves);
    Ok(crate::reader::ReaderParams {
        w0: reader_shape::<C, 4>(p(0)?, 0)?,
        stage_norm: [
            reader_shape::<C, 1>(p(1)?, 1)?,
            reader_shape::<C, 1>(p(4)?, 4)?,
            reader_shape::<C, 1>(p(7)?, 7)?,
            reader_shape::<C, 1>(p(10)?, 10)?,
        ],
        dw: [
            reader_shape::<C, 4>(p(2)?, 2)?,
            reader_shape::<C, 4>(p(5)?, 5)?,
            reader_shape::<C, 4>(p(8)?, 8)?,
        ],
        pw: [
            reader_shape::<C, 2>(p(3)?, 3)?,
            reader_shape::<C, 2>(p(6)?, 6)?,
            reader_shape::<C, 2>(p(9)?, 9)?,
        ],
        norm: [
            reader_shape::<C, 1>(p(11)?, 11)?,
            reader_shape::<C, 1>(p(15)?, 15)?,
            reader_shape::<C, 1>(p(19)?, 19)?,
            reader_shape::<C, 1>(p(23)?, 23)?,
        ],
        mix: [
            reader_shape::<C, 4>(p(12)?, 12)?,
            reader_shape::<C, 4>(p(16)?, 16)?,
            reader_shape::<C, 4>(p(20)?, 20)?,
            reader_shape::<C, 4>(p(24)?, 24)?,
        ],
        up: [
            reader_shape::<C, 2>(p(13)?, 13)?,
            reader_shape::<C, 2>(p(17)?, 17)?,
            reader_shape::<C, 2>(p(21)?, 21)?,
            reader_shape::<C, 2>(p(25)?, 25)?,
        ],
        down: [
            reader_shape::<C, 2>(p(14)?, 14)?,
            reader_shape::<C, 2>(p(18)?, 18)?,
            reader_shape::<C, 2>(p(22)?, 22)?,
            reader_shape::<C, 2>(p(26)?, 26)?,
        ],
        final_norm: reader_shape::<C, 1>(p(27)?, 27)?,
        out_kernel: reader_shape::<C, 2>(p(28)?, 28)?,
        out_bias: reader_shape::<C, 1>(p(29)?, 29)?,
    })
}

/// The original 30-tensor reader objective, optionally with training-only
/// auxiliary autoregressive supervision.
///
/// The CTC term is unchanged. When `aux_supervision` is declared, the same forward
/// pass that produces the reader's `[1,80,307]` logits also yields the
/// `[1,80,384]` token sequence the output projection reads, and an auxiliary
/// decoder consumes that sequence to predict each character given the previous
/// ones. The combined objective is `ctc + weight * auxiliary`, where each term is
/// already normalised over its own valid extent: CTC over the crops in this record,
/// auxiliary over the valid character positions.
fn reader_loss<C: Backend>(
    r: &Runtime<C>,
    record: &Record,
    leaves: &Leaves<C>,
    aux: Option<(
        &AuxDecoderParams<C>,
        f64,
        crate::aux_sequence::VisualCondition,
    )>,
) -> Result<Option<(Tensor<C, 1>, usize, serde_json::Value)>> {
    let crops = r.reader_crops(record)?;
    if crops.is_empty() {
        return Ok(None);
    }
    let params = reader_model(r, leaves)?;
    let device = Default::default();
    let mut sum: Option<Tensor<C, 1>> = None;
    let mut characters = 0usize;
    let mut aux_sum: Option<Tensor<C, 1>> = None;
    let mut aux_positions = 0usize;
    let mut aux_samples = 0usize;
    let mut visual_mass = Vec::new();
    for crop in crops.iter() {
        let input = Tensor::<C, 4>::from_data(
            TensorData::new(crop.input.clone(), [1, 3, 48, 320]),
            &device,
        );
        // One forward pass serves both heads. `reader_frames_and_sequence` returns
        // the logits and the exact tensor they were projected from, so the
        // auxiliary loss cannot attach to a different representation.
        let (logits, sequence) = if aux.is_some() {
            let (logits, sequence) =
                crate::reader::reader_frames_and_sequence(input, &params, false)?;
            (logits, Some(sequence))
        } else {
            (crate::reader::reader_frames(input, &params, false)?, None)
        };
        let targets = crate::ctc::CtcTargets::from_rows(&[&crop.ids], &[crop.frames])?;
        let (loss, parts) = crate::ctc::ctc_loss_graph(
            logits,
            &targets,
            crate::ctc::CtcOptions::new().with_infeasibility(crate::ctc::Infeasibility::Reject),
        )?;
        ensure!(parts.total.is_finite(), "nonfinite CTC loss");
        sum = Some(if let Some(previous) = sum {
            previous + loss
        } else {
            loss
        });
        characters += crop.ids.len();
        if let (Some((decoder, _, condition)), Some(sequence)) = (aux, sequence) {
            let row = crate::aux_sequence::teacher_forcing_row(&crop.ids)?;
            let length = row.len();
            let outcome = decoder.forward(
                sequence,
                &[crop.frames],
                std::slice::from_ref(&row),
                &[length],
                condition,
            )?;
            let (aux_loss, detail) =
                crate::aux_sequence::aux_sequence_loss_graph(outcome.logits, &[row], &[length])?;
            ensure!(detail.mean.is_finite(), "nonfinite auxiliary sequence loss");
            aux_sum = Some(if let Some(previous) = aux_sum {
                previous + aux_loss
            } else {
                aux_loss
            });
            aux_positions += detail.positions;
            aux_samples += 1;
            visual_mass.push(
                values(outcome.visual_peak_mass)?
                    .first()
                    .copied()
                    .unwrap_or(0.0) as f64,
            );
        }
    }
    let count = crops.len();
    let ctc = sum
        .ok_or_else(|| anyhow::anyhow!("no feasible reader crop"))?
        .div_scalar(count as f32);
    let mut total = ctc.clone();
    let mut detail = serde_json::json!({"task":"reader_assignment","crops":count,"characters":characters,
        "excluded_infeasible":record.texts.iter().filter(|t|t.text.is_some()).count() - count,
        "truth":crops.iter().map(|c|c.truth.clone()).collect::<Vec<_>>(),
        "policy":"supplied text box; fixed non-differentiable crop; one 48x320 window; infeasible crops excluded"});
    if let (Some((_, weight, condition)), Some(aux_loss)) = (aux, aux_sum) {
        ensure!(
            aux_samples > 0 && aux_positions > 0,
            "auxiliary loss has no positions"
        );
        // Each term is already a mean over its own valid extent, so the declared
        // weight means the same thing at any sequence length and crop count. The
        // sum is divided by the crop count only to keep the reported scalar on the
        // same scale as the historical CTC term.
        let auxiliary = aux_loss.div_scalar(count as f32);
        total = ctc + auxiliary.clone().mul_scalar(weight as f32);
        detail["auxiliary"] = serde_json::json!({
            "condition": match condition {
                crate::aux_sequence::VisualCondition::Original => "original",
                crate::aux_sequence::VisualCondition::Blank => "blank",
            },
            "weight": weight,
            "samples": aux_samples,
            "positions": aux_positions,
            "loss_mean": serde_json::to_value(values(auxiliary)?.first().copied().unwrap_or(0.0))?,
            "mean_visual_peak_attention": if visual_mass.is_empty() { serde_json::Value::Null } else {
                serde_json::to_value(visual_mass.iter().sum::<f64>() / visual_mass.len() as f64)?
            },
            "normalisation": "mean cross entropy over valid character positions; the CTC term remains the mean over crops",
        });
    } else if aux.is_some() {
        anyhow::bail!("auxiliary supervision was declared but produced no loss");
    }
    Ok(Some((total, count, detail)))
}

/// The auxiliary decoder bound to the current parameter values.
///
/// Built from the same live leaf map the reader reads, through
/// [`crate::aux_sequence::AuxDecoder::from_leaves`]: rebuilding these parameters
/// from host values would detach the graph and every auxiliary parameter would
/// report as disconnected. Both heads therefore read one optimiser step's
/// parameters and the auxiliary gradient reaches `aux/*` through the ordinary
/// AdamW update rather than a separate rule.
fn aux_decoder<C: Backend>(leaves: &Leaves<C>) -> Result<AuxDecoderParams<C>> {
    crate::aux_sequence::AuxDecoder::from_leaves(leaves)
}

type AuxDecoderParams<C> = crate::aux_sequence::AuxDecoder<C>;

/// One leaf map covering both heads, and the reader graph that consumes it.
///
/// The reader and the auxiliary decoder must read the **same** leaves. Building
/// two maps would give the diagnostic two independent graphs, so one backward pass
/// could only report on the head that produced it. This is also how the trainer
/// works: one parameter map, one update.
///
/// Gradients are read from the leaves rather than from the graph's parameter
/// tensors. A `ReaderParams` field is a reshape of a leaf, and asking a reshape for
/// `.grad()` returns nothing, which produced an all-zero CTC column in a first
/// version of this diagnostic.
pub(super) fn reader_graph_for_probe<C: burn::tensor::backend::AutodiffBackend>(
    r: &Runtime<C>,
    params: &ParamMap,
) -> Result<(crate::reader::ReaderParams<C>, Leaves<C>)> {
    let mut merged: ParamMap = params.clone();
    for (name, tensor) in super::engine::aux_parameters_from(params)? {
        merged.entry(name).or_insert(tensor);
    }
    let leaves = r.leaves(&merged, true)?;
    let reader = reader_model(r, &leaves)?;
    Ok((reader, leaves))
}

/// The auxiliary decoder bound to the same leaves the reader graph uses.
pub(super) fn aux_decoder_from_leaves<C: Backend>(
    leaves: &Leaves<C>,
) -> Result<AuxDecoderParams<C>> {
    crate::aux_sequence::AuxDecoder::from_leaves(leaves)
}

/// One named reader tensor's gradient, read from its leaf.
///
/// `None` when the graph did not reach that leaf at all, which is a real
/// measurement and not zero: an unreached leaf and a leaf whose gradient is
/// numerically zero are different facts, and this diagnostic reports them
/// separately rather than folding both into `0.0`.
pub(super) fn reader_leaf_gradient<C: burn::tensor::backend::AutodiffBackend>(
    leaves: &Leaves<C>,
    name: &str,
    grads: &C::Gradients,
) -> Option<Vec<f32>> {
    leaves
        .get(name)
        .and_then(|leaf| leaf.grad(grads))
        .and_then(|gradient| values(gradient).ok())
}

/// Summed log probability of one complete candidate under the exact deployed
/// generation mask, evaluated teacher-forced over prefix + candidate + EOS.
fn candidate_log_probability<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    prefix: &[usize],
    candidate: &str,
    allowed: &[bool],
) -> Result<Tensor<C, 1>> {
    candidate_log_probability_terminated(
        c,
        r,
        decoder,
        memory,
        prefix,
        candidate,
        allowed,
        &[r.vocab.eos],
    )
}

#[allow(clippy::too_many_arguments)]
fn candidate_log_probability_terminated<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    prefix: &[usize],
    candidate: &str,
    allowed: &[bool],
    terminator: &[usize],
) -> Result<Tensor<C, 1>> {
    let mut tokens = prefix.to_vec();
    tokens.extend(r.vocab.encode(candidate)?);
    tokens.extend_from_slice(terminator);
    let t = tokens.len() - 1;
    ensure!(t <= c.max_sequence, "candidate exceeds max sequence");
    let logits = decoder.teacher_force(memory.matrix(), &memory.mvalid, &tokens[..t], t)?;
    let columns = (0..allowed.len())
        .filter(|i| allowed[*i])
        .collect::<Vec<_>>();
    let rows = (prefix.len()..tokens.len())
        .map(|i| i - 1)
        .collect::<Vec<_>>();
    let mut labels = Vec::with_capacity(rows.len());
    for &token in &tokens[prefix.len()..] {
        ensure!(allowed[token], "candidate token is masked");
        labels.push(
            columns
                .binary_search(&token)
                .map_err(|_| anyhow::anyhow!("candidate token map"))? as i64,
        );
    }
    let device = logits.device();
    let ids = |x: &[usize]| {
        Tensor::<C, 1, burn::tensor::Int>::from_data(
            TensorData::new(x.iter().map(|i| *i as i64).collect::<Vec<_>>(), [x.len()]),
            &device,
        )
    };
    let logp = burn::tensor::activation::log_softmax(
        logits.select(0, ids(&rows)).select(1, ids(&columns)),
        1,
    );
    let labels = Tensor::<C, 2, burn::tensor::Int>::from_data(
        TensorData::new(labels, [rows.len(), 1]),
        &device,
    );
    Ok(logp.gather(1, labels).sum())
}

/// Candidate-level negative log likelihood over the deployed candidate set,
/// including abstention. This is the decision the deployed form scorer makes.
fn candidate_loss<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    prefix: &[usize],
    fields: &[crate::forms::FormField],
    answer: &str,
) -> Result<Tensor<C, 1>> {
    let crate::forms::FormField::Choice { choices, .. } = fields
        .first()
        .ok_or_else(|| anyhow::anyhow!("candidate objective requires a choice field"))?
    else {
        anyhow::bail!("candidate objective requires a choice field");
    };
    candidate_loss_with_choices(c, r, decoder, memory, prefix, choices, answer)
}

/// Candidate cross-entropy for an explicitly ordered candidate list. The target
/// is located by value, so reversing the list does not change the label.
fn candidate_loss_with_choices<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    prefix: &[usize],
    choices: &[String],
    answer: &str,
) -> Result<Tensor<C, 1>> {
    let mut candidates = choices.to_vec();
    if !candidates.iter().any(|v| v == "-") {
        candidates.push("-".into());
    }
    let target = candidates
        .iter()
        .position(|v| v == answer)
        .ok_or_else(|| anyhow::anyhow!("answer outside the declared candidate set"))?;
    let allowed = r.vocab.generation_mask(&memory.refs)?;
    let mut scores = Vec::with_capacity(candidates.len());
    for candidate in &candidates {
        scores.push(candidate_log_probability(
            c, r, decoder, memory, prefix, candidate, &allowed,
        )?);
    }
    let n = scores.len();
    let stacked = Tensor::cat(scores, 0).reshape([1, n]);
    let logp = burn::tensor::activation::log_softmax(stacked, 1);
    let index = Tensor::<C, 2, burn::tensor::Int>::from_data(
        TensorData::new(vec![target as i64], [1, 1]),
        &logp.device(),
    );
    Ok(logp.gather(1, index).neg().sum())
}

/// Outcome of the evidence-specific paired counterfactual margin.
enum PairedMargin<C: Backend> {
    /// Weight zero. No donor graph was built and the objective is unchanged.
    Absent,
    /// The term was evaluated on a real answer-changing pair.
    Applied {
        row: serde_json::Value,
        term: Tensor<C, 1>,
    },
}

/// Per-token candidate log-probability of ONE candidate under ONE memory.
///
/// `candidate_log_probability` returns the summed log-probability of the
/// candidate plus its terminator. The deployed scorer compares those sums, which
/// is measurably length-biased (a 5-piece candidate wins over a 2-piece one at
/// equal per-token quality), so anything that compares candidates across
/// different sequences must normalise. This returns `sum / n` with `n` the
/// scored token count including the terminator.
fn candidate_mean_log_probability<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    prefix: &[usize],
    candidate: &str,
    allowed: &[bool],
) -> Result<(Tensor<C, 1>, f64)> {
    let sum = candidate_log_probability(c, r, decoder, memory, prefix, candidate, allowed)?;
    let n = r.vocab.encode(candidate)?.len() + 1;
    ensure!(n > 0, "empty candidate");
    Ok((sum.div_scalar(n as f32), n as f64))
}

/// Evidence-driven paired counterfactual candidate margin.
///
/// For the training record `a` and a partner `b` of a *different* family with a
/// *different* independent label, both memories are built from their own images
/// through the same four selected tensors. With `s(c | m)` the per-token
/// candidate log-probability:
///
/// ```text
/// L = max(0, margin + s(y_a|m_b) - s(y_a|m_a) + s(y_b|m_a) - s(y_b|m_b))
/// ```
///
/// so each image's own memory must prefer its own correct label more strongly
/// than the partner's memory does, by `margin` nats per token. The sign comes
/// from two independent annotations, so the term cannot be satisfied by
/// strengthening a margin whose direction is free.
///
/// The partner must not collapse onto one record. A first version took the
/// lexicographically first eligible record and every training sample paired with
/// partner is now the eligible record whose id hashes together with the
/// consumed sample id (`sha256("{sample}|{partner}")`): uniform over the
/// eligible set, independent of both labels, and reproducible with no hidden
/// state.
fn paired_margin<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    m: &Manifest,
    record: &Record,
    leaves: &Leaves<C>,
) -> Result<PairedMargin<C>> {
    if c.semantic_paired_weight == 0. {
        return Ok(PairedMargin::Absent);
    }
    let margin = c
        .semantic_paired_margin
        .ok_or_else(|| anyhow::anyhow!("paired margin weight declared without a margin"))?;
    let answer = record
        .answer
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("paired margin needs a choice target"))?;
    ensure!(
        matches!(
            m.fields.first(),
            Some(crate::forms::FormField::Choice { .. })
        ),
        "paired margin requires a choice field"
    );
    // Candidate order is decided by the consumed sample's own id order, never by
    // its label, so position cannot encode the answer.
    let partner = m
        .records
        .iter()
        .filter(|other| {
            other.split == record.split
                && other.group != record.group
                && other.semantic_supervised()
                && other.answer.as_deref() != Some(answer)
                && other.answer.as_deref() != Some("-")
                && other.answer.is_some()
        })
        .min_by_key(|other| {
            crate::semantic::paramend_sha256(format!("{}|{}", record.id, other.id).as_bytes())
        })
        .ok_or_else(|| anyhow::anyhow!("no answer-changing partner for {}", record.id))?;
    let partner_answer = partner
        .answer
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("partner target absent"))?;
    let (partner_meta, partner_features) = evaluation_visual(c, r, partner, leaves, "")?;
    let (_, partner_memory) = semantic_model(r, &partner_meta, &partner_features, leaves)?;
    let prefix = prefix(r, m)?;
    let allowed = r.vocab.generation_mask(&memory.refs)?;
    let partner_allowed = r.vocab.generation_mask(&partner_memory.refs)?;
    ensure!(
        allowed == partner_allowed,
        "paired memories expose different generation masks"
    );
    // `own` is this image's memory, `other` is the partner image's memory.
    let (own_own, n_own) =
        candidate_mean_log_probability(c, r, decoder, memory, &prefix, answer, &allowed)?;
    let (own_partner, n_partner) = candidate_mean_log_probability(
        c,
        r,
        decoder,
        &partner_memory,
        &prefix,
        partner_answer,
        &allowed,
    )?;
    let (cross_partner, _) =
        candidate_mean_log_probability(c, r, decoder, memory, &prefix, partner_answer, &allowed)?;
    let (cross_own, _) =
        candidate_mean_log_probability(c, r, decoder, &partner_memory, &prefix, answer, &allowed)?;
    // own_own and own_partner are the correct labels under their own memories;
    // cross_own and cross_partner are the same correct labels under the wrong
    // memory. The margin is the amount by which correct beats swapped.
    let correct = own_own + own_partner;
    let swapped = cross_own + cross_partner;
    let raw = correct.clone() - swapped.clone();
    let hinge = burn::tensor::activation::relu(raw.clone().add_scalar(-margin));
    let term = hinge.clone().mul_scalar(c.semantic_paired_weight);
    let value = |t: &Tensor<C, 1>| -> Result<f64> {
        Ok(*values(t.clone())?
            .first()
            .ok_or_else(|| anyhow::anyhow!("empty scalar tensor"))? as f64)
    };
    Ok(PairedMargin::Applied {
        row: serde_json::json!({
            "task": "semantic_paired_margin",
            "partner": partner.id,
            "partner_group": partner.group,
            "own_label": answer,
            "partner_label": partner_answer,
            "own_label_tokens": n_own,
            "partner_label_tokens": n_partner,
            "correct_own_memory_mean_logp": value(&correct)?,
            "correct_wrong_memory_mean_logp": value(&swapped)?,
            "margin_raw": value(&raw)?,
            "margin_target": f64::from(margin),
            "margin_weight": f64::from(c.semantic_paired_weight),
            "hinge": value(&hinge)?,
            "policy": "per-token normalised; sign fixed by two independent labels; partner is different-family and different-label",
        }),
        term,
    })
}

/// The bounded COUNT field this manifest supervises, if exactly one exists.
fn count_field(m: &Manifest) -> Result<&crate::forms::FormField> {
    let counts: Vec<_> = m
        .fields
        .iter()
        .filter(|f| matches!(f, crate::forms::FormField::Count { .. }))
        .collect();
    ensure!(
        counts.len() == 1,
        "count supervision requires exactly one count field"
    );
    Ok(counts[0])
}

/// The bounded TEXT field this manifest supervises, if exactly one exists.
fn text_field(m: &Manifest) -> Result<&crate::forms::FormField> {
    let texts: Vec<_> = m
        .fields
        .iter()
        .filter(|f| matches!(f, crate::forms::FormField::Text { .. }))
        .collect();
    ensure!(
        texts.len() == 1,
        "text-value supervision requires exactly one text field"
    );
    Ok(texts[0])
}

/// The bounded BOX field this manifest supervises, if exactly one exists.
fn box_field(m: &Manifest) -> Result<&crate::forms::FormField> {
    let boxes: Vec<_> = m
        .fields
        .iter()
        .filter(|f| matches!(f, crate::forms::FormField::Box { .. }))
        .collect();
    ensure!(
        boxes.len() == 1,
        "box supervision requires exactly one box field"
    );
    Ok(boxes[0])
}

/// The exact token prefix the deployed scorer has consumed when it reaches one
/// field: BOS, language, the complete request line, then every earlier field's
/// `name=` and answer.
///
/// Earlier answers are **teacher-forced from their independent annotations**, never
/// from a decode. The supervised field's own target is therefore still an independent
/// label; only its conditioning history is supplied, which is what makes the deployed
/// multi-field grammar addressable at training time. A field with no annotated
/// predecessor answer is rejected rather than conditioned on a guess.
fn field_prefix<C: Backend>(
    r: &Runtime<C>,
    m: &Manifest,
    record: &Record,
    index: usize,
) -> Result<Vec<usize>> {
    field_prefix_tokens(&r.vocab, m, record, index)
}

fn field_prefix_tokens(
    vocab: &crate::compact::Vocabulary,
    m: &Manifest,
    record: &Record,
    index: usize,
) -> Result<Vec<usize>> {
    ensure!(index < m.fields.len(), "field index outside request");
    let mut prefix = vec![vocab.bos, vocab.id("<|en|>")?];
    prefix.extend(vocab.encode(&crate::forms::prompt(&m.fields)?)?);
    for earlier in &m.fields[..index] {
        let answer = match earlier {
            crate::forms::FormField::Choice { .. } => record
                .answer
                .clone()
                .ok_or_else(|| anyhow::anyhow!("earlier choice field has no annotation"))?,
            crate::forms::FormField::Count { .. } => record
                .count
                .ok_or_else(|| anyhow::anyhow!("earlier count field has no annotation"))?
                .to_string(),
            crate::forms::FormField::Text { .. } => record
                .text_value
                .clone()
                .ok_or_else(|| anyhow::anyhow!("earlier text field has no annotation"))?,
            crate::forms::FormField::Box { .. } => anyhow::bail!(
                "a box field cannot condition a later field: it emits a reference token, not text"
            ),
        };
        prefix.extend(vocab.encode(&format!("{}=", earlier.name()))?);
        prefix.extend(vocab.encode(&answer)?);
        prefix.extend(crate::forms::field_terminator(vocab, false)?);
    }
    prefix.extend(vocab.encode(&format!("{}=", m.fields[index].name()))?);
    Ok(prefix)
}

/// Index of the single field the objective supervises.
fn field_index(m: &Manifest, kind: &str) -> Result<usize> {
    let matches: Vec<usize> = m
        .fields
        .iter()
        .enumerate()
        .filter(|(_, f)| {
            matches!(
                (kind, f),
                ("count", crate::forms::FormField::Count { .. })
                    | ("text", crate::forms::FormField::Text { .. })
                    | ("box", crate::forms::FormField::Box { .. })
            )
        })
        .map(|(i, _)| i)
        .collect();
    ensure!(
        matches.len() == 1,
        "{kind} supervision requires exactly one {kind} field"
    );
    Ok(matches[0])
}

/// Deployed COUNT objective: candidate cross-entropy over the declared integer range.
///
/// The candidates are exactly the integers the deployed form scorer enumerates, and
/// the score of each is its summed token-plus-terminator log probability under the
/// same generation mask. There is no extra abstention candidate, matching
/// `forms::fill`. This is not deterministic object enumeration: the model must
/// produce the count from its own features.
#[allow(clippy::too_many_arguments)]
fn count_loss<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    prefix: &[usize],
    minimum: i32,
    maximum: i32,
    target: i32,
    terminator: &[usize],
) -> Result<Tensor<C, 1>> {
    ensure!(
        target >= minimum && target <= maximum,
        "count target outside the declared range"
    );
    let candidates = (minimum..=maximum)
        .map(|v| v.to_string())
        .collect::<Vec<_>>();
    let allowed = r.vocab.generation_mask(&memory.refs)?;
    let mut scores = Vec::with_capacity(candidates.len());
    for candidate in &candidates {
        scores.push(candidate_log_probability_terminated(
            c, r, decoder, memory, prefix, candidate, &allowed, terminator,
        )?);
    }
    let n = scores.len();
    let logp = burn::tensor::activation::log_softmax(Tensor::cat(scores, 0).reshape([1, n]), 1);
    let index = Tensor::<C, 2, burn::tensor::Int>::from_data(
        TensorData::new(vec![i64::from(target - minimum)], [1, 1]),
        &logp.device(),
    );
    Ok(logp.gather(1, index).neg().sum())
}

/// Deployed TEXT objective: teacher-forced cross-entropy on the value tokens and the
/// field terminator, under the deployed no-reference generation mask.
///
/// The deployed scorer generates greedily and stops at EOS or the newline; the
/// training objective therefore supervises the value followed by EOS. An empty
/// target is a real target (the field emits the terminator immediately), which is
/// how "the value is absent" is expressed; it is not a missing label.
#[allow(clippy::too_many_arguments)]
fn text_value_loss<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    prefix: &[usize],
    value: &str,
    max_length: usize,
    terminator: &[usize],
) -> Result<Tensor<C, 1>> {
    ensure!(
        value.chars().count() <= max_length,
        "structured text target exceeds the declared field length"
    );
    let mut answer = r.vocab.encode(value)?;
    answer.extend_from_slice(terminator);
    let mut tokens = prefix.to_vec();
    tokens.extend(&answer);
    let t = tokens.len() - 1;
    ensure!(t <= c.max_sequence, "target exceeds max sequence");
    let logits = decoder.teacher_force(memory.matrix(), &memory.mvalid, &tokens[..t], t)?;
    // The deployed text field forbids region-reference tokens but allows every other
    // token, including EOS and the newline terminator.
    let mut allowed = r.vocab.generation_mask(&[])?;
    allowed[8203..].fill(false);
    let supervised: Vec<bool> = (0..t).map(|i| i + 1 >= prefix.len()).collect();
    token_loss(
        logits,
        &tokens[1..],
        &supervised,
        &allowed,
        c.label_smoothing,
    )
}

/// Deployed BOX objective: cross-entropy over the region-reference tokens the decoder
/// can emit, conditioned on the field name and the earlier field's answer.
///
/// The original form decoder predicts a region reference, not a coordinate pair, so
/// this objective scores the reference token. The target is an independently
/// annotated instance identity, which the caller has already mapped to the reference
/// of that instance in the proposal order. If the target instance produced no
/// proposal, the objective cannot be scored and fails rather than silently skipping.
fn box_reference_loss<C: Backend>(
    c: &Config,
    decoder: &DecoderWeights<C>,
    memory: &semantic::Memory<C>,
    prefix: &[usize],
    reference: usize,
) -> Result<Tensor<C, 1>> {
    ensure!(
        (8203..8299).contains(&reference) && memory.refs.contains(&reference),
        "box target reference is not an emitted region of this image"
    );
    let t = prefix.len();
    ensure!(t <= c.max_sequence, "prefix exceeds max sequence");
    let logits = decoder.teacher_force(memory.matrix(), &memory.mvalid, prefix, t)?;
    let row = t - 1;
    reference_logit_loss(logits, row, &memory.refs, reference)
}

fn reference_logit_loss<C: Backend>(
    logits: Tensor<C, 2>,
    row: usize,
    references: &[usize],
    reference: usize,
) -> Result<Tensor<C, 1>> {
    let [rows, vocab] = logits.dims();
    ensure!(
        row < rows
            && !references.is_empty()
            && references
                .iter()
                .all(|id| (8203..8299).contains(id) && *id < vocab),
        "invalid box reference logits"
    );
    let mut columns = references.to_vec();
    columns.sort_unstable();
    columns.dedup();
    let label = columns
        .binary_search(&reference)
        .map_err(|_| anyhow::anyhow!("box reference is masked out"))? as i64;
    let device = logits.device();
    let selected = logits
        .select(
            0,
            Tensor::<C, 1, burn::tensor::Int>::from_data(
                TensorData::new(vec![row as i64], [1]),
                &device,
            ),
        )
        .select(
            1,
            Tensor::<C, 1, burn::tensor::Int>::from_data(
                TensorData::new(
                    columns.iter().map(|i| *i as i64).collect::<Vec<_>>(),
                    [columns.len()],
                ),
                &device,
            ),
        );
    let logp = burn::tensor::activation::log_softmax(selected, 1);
    Ok(logp
        .gather(
            1,
            Tensor::<C, 2, burn::tensor::Int>::from_data(
                TensorData::new(vec![label], [1, 1]),
                &device,
            ),
        )
        .neg()
        .sum())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn joint_loss<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    m: &Manifest,
    record: &Record,
    meta: &Cached,
    features: &ParamMap,
    leaves: &Leaves<C>,
) -> Result<(Tensor<C, 1>, Vec<serde_json::Value>)> {
    let mut meta = meta.clone();
    let teacher = if c.proposal_retention_weight > 0. && record.split == "train" {
        let original = r
            .neck
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("original proposal head absent"))?;
        Some(
            crate::neck::raw_head(
                tensor(features, "D")?,
                original.head_out.clone(),
                original.head_bias.clone(),
            )?
            .detach(),
        )
    } else {
        None
    };
    // One visual graph and one leaf union. Both losses retain these features.
    // A reader-only microstep does not build the visual graph.
    let needs_visual = c
        .objectives()
        .iter()
        .any(|o| o.weight > 0. && o.task != Task::Reader);
    let visual_features = if needs_visual {
        Some(visual(r, record, &mut meta, features, leaves)?)
    } else {
        None
    };
    let mut total: Option<Tensor<C, 1>> = None;
    let mut rows = Vec::new();
    for objective in c.objectives() {
        let present = match objective.task {
            Task::Semantic => record.semantic_supervised(),
            Task::Mask => record.mask_supervised(),
            Task::Detection => record.detection_supervised(),
            Task::Text => record.text_supervised(),
            Task::Reader => record.reader_supervised(),
            Task::Count => record.count_supervised(),
            Task::TextValue => record.text_value_supervised(),
            Task::BoxReference => record.box_supervised(),
        };
        if !present || objective.weight == 0. {
            rows.push(serde_json::json!({"task":objective.task,"weight":objective.weight,"present":present,"denominator":0,"loss":null}));
            continue;
        }
        let (loss, denominator) = match objective.task {
            Task::Semantic => {
                let features = visual_features.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("semantic objective requires visual features")
                })?;
                if c.supplied_semantic_region {
                    let bbox = meta.box_canvas;
                    rows.push(serde_json::json!({"task":"semantic_region","box_canvas":bbox,"cell":bbox.map(mask::centre_cell),"reference":8203,"present":bbox.is_some(),"policy":"independent supplied foreground; original centre-cell pool; geometry fixed; absent target means no supplied region"}));
                }
                let (decoder, memory) = semantic_model(r, &meta, features, leaves)?;
                let answer = record
                    .answer
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("semantic target absent"))?;
                let mut loss = match c.semantic_objective {
                    super::engine::SemanticObjective::Token => {
                        answer_loss(c, r, &decoder, &memory, &prefix(r, m)?, answer)?
                    }
                    super::engine::SemanticObjective::CandidateNll => {
                        candidate_loss(c, r, &decoder, &memory, &prefix(r, m)?, &m.fields, answer)?
                    }
                    super::engine::SemanticObjective::CandidatePaired => {
                        let crate::forms::FormField::Choice { choices, .. } = &m.fields[0] else {
                            anyhow::bail!("paired candidate objective requires a choice field");
                        };
                        let base_prefix = prefix(r, m)?;
                        let forward = candidate_loss_with_choices(
                            c,
                            r,
                            &decoder,
                            &memory,
                            &base_prefix,
                            choices,
                            answer,
                        )?;
                        // Same image, memory and label. Only the serialized
                        // candidate order changes, which is exactly the
                        // dependence this objective penalises.
                        let mut reversed = choices.clone();
                        reversed.reverse();
                        let mut reverse_fields = m.fields.clone();
                        if let crate::forms::FormField::Choice {
                            choices: swapped, ..
                        } = &mut reverse_fields[0]
                        {
                            *swapped = reversed.clone();
                        }
                        let reverse_prefix = prefix(
                            r,
                            &Manifest {
                                fields: reverse_fields,
                                ..m.clone()
                            },
                        )?;
                        let backward = candidate_loss_with_choices(
                            c,
                            r,
                            &decoder,
                            &memory,
                            &reverse_prefix,
                            &reversed,
                            answer,
                        )?;
                        (forward + backward).div_scalar(2.)
                    }
                };
                // Evidence-specific term. Absent weight builds no second graph and
                // leaves `loss` bit-identical to the historical objective. The
                // marker row is what makes the realised objective auditable from
                // the observations rather than from the config string.
                match paired_margin(c, r, &decoder, &memory, m, record, leaves)? {
                    PairedMargin::Absent => {}
                    PairedMargin::Applied { row, term } => {
                        rows.push(row);
                        loss = loss + term;
                    }
                }
                (loss, r.vocab.encode(answer)?.len() + 1)
            }
            Task::Text => {
                let features = visual_features
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("text objective requires visual features"))?;
                (
                    text_loss(
                        raw_detector(r, features, leaves)?,
                        record,
                        &meta,
                        crate::detection::AssignmentPolicy {
                            positive_radius: r.positive_radius,
                        },
                    )?,
                    1,
                )
            }
            Task::Count | Task::TextValue | Task::BoxReference => {
                let features = visual_features.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("structured objective requires visual features")
                })?;
                let (decoder, memory) = semantic_model(r, &meta, features, leaves)?;
                match objective.task {
                    Task::Count => {
                        let field = count_field(m)?;
                        let index = field_index(m, "count")?;
                        let crate::forms::FormField::Count {
                            minimum, maximum, ..
                        } = field
                        else {
                            unreachable!()
                        };
                        let target = record
                            .count
                            .ok_or_else(|| anyhow::anyhow!("count target absent"))?;
                        rows.push(serde_json::json!({
                            "task": "count_assignment",
                            "field": field.name(),
                            "target": target,
                            "range": [minimum, maximum],
                            "policy": "deployed integer candidates; candidate softmax cross entropy; no derived object enumeration",
                        }));
                        (
                            count_loss(
                                c,
                                r,
                                &decoder,
                                &memory,
                                &field_prefix(r, m, record, index)?,
                                *minimum,
                                *maximum,
                                target,
                                &crate::forms::field_terminator(
                                    &r.vocab,
                                    index + 1 == m.fields.len(),
                                )?,
                            )?,
                            1,
                        )
                    }
                    Task::TextValue => {
                        let field = text_field(m)?;
                        let index = field_index(m, "text")?;
                        let crate::forms::FormField::Text { max_length, .. } = field else {
                            unreachable!()
                        };
                        let value = record
                            .text_value
                            .clone()
                            .ok_or_else(|| anyhow::anyhow!("structured text target absent"))?;
                        rows.push(serde_json::json!({
                            "task": "text_value_assignment",
                            "field": field.name(),
                            "value": value,
                            "max_length": max_length,
                            "policy": "teacher-forced value tokens plus field terminator under the deployed no-reference mask",
                        }));
                        (
                            text_value_loss(
                                c,
                                r,
                                &decoder,
                                &memory,
                                &field_prefix(r, m, record, index)?,
                                &value,
                                *max_length,
                                &crate::forms::field_terminator(
                                    &r.vocab,
                                    index + 1 == m.fields.len(),
                                )?,
                            )?,
                            value.chars().count().max(1),
                        )
                    }
                    Task::BoxReference => {
                        let field = box_field(m)?;
                        let index = field_index(m, "box")?;
                        let target_id = record
                            .box_reference
                            .as_deref()
                            .ok_or_else(|| anyhow::anyhow!("box target absent"))?;
                        // Map the independent instance identity to the reference of
                        // the proposal that occupies that instance's centre cell. No
                        // coordinate is regressed and no target box is compared.
                        let reference = box_target_reference(record, &meta)?.ok_or_else(|| {
                            anyhow::anyhow!("box target has no proposal at IoU >= 0.5")
                        })?;
                        rows.push(serde_json::json!({
                            "task": "box_reference_assignment",
                            "field": field.name(),
                            "instance_id": target_id,
                            "reference": reference,
                            "policy": "region reference predicted by the original form decoder; target is an independent instance identity mapped through the proposal order; no coordinate regression",
                        }));
                        (
                            box_reference_loss(
                                c,
                                &decoder,
                                &memory,
                                &field_prefix(r, m, record, index)?,
                                reference,
                            )?,
                            1,
                        )
                    }
                    _ => unreachable!(),
                }
            }
            Task::Reader => {
                // Bind the auxiliary decoder once per microstep, from the same leaf
                // map the reader reads. `None` is the historical CTC-only path and
                // builds no auxiliary graph at all.
                let aux = match (c.aux_supervision, c.aux_weight) {
                    (Some(condition), Some(weight)) => {
                        Some((aux_decoder(leaves)?, weight, condition.condition()))
                    }
                    _ => None,
                };
                let Some((loss, count, row)) =
                    reader_loss(r, record, leaves, aux.as_ref().map(|(d, w, c)| (d, *w, *c)))?
                else {
                    rows.push(serde_json::json!({"task":objective.task,"weight":objective.weight,"present":true,"denominator":0,"loss":null,"reason":"no feasible supplied crop"}));
                    continue;
                };
                rows.push(row);
                (loss, count)
            }
            Task::Detection => {
                let features = visual_features.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("detection objective requires visual features")
                })?;
                let boxes = record
                    .instances
                    .iter()
                    .filter(|i| !i.crowd && !i.ignored)
                    .map(|i| crate::detection::BoxTarget {
                        canvas_box: canvas_box(i, record, &meta),
                        kind: crate::detection::BoxKind::Object,
                    })
                    .collect::<Vec<_>>();
                let geometry = crate::preprocess::geometry(record.size)?;
                let targets = crate::detection::encode_targets_with(
                    &boxes,
                    &geometry,
                    64,
                    &Default::default(),
                    crate::detection::AssignmentPolicy {
                        positive_radius: r.positive_radius,
                    },
                )?;
                let (loss, parts) = crate::detection::scoped_detection_loss(
                    raw_detector(r, features, leaves)?,
                    &targets,
                    &Default::default(),
                    &record.known_negatives,
                )?;
                let active_instances = record
                    .instances
                    .iter()
                    .filter(|i| !i.crowd && !i.ignored)
                    .collect::<Vec<_>>();
                let assignments=targets.assignments.iter().map(|a|Ok(serde_json::json!({"instance_id":active_instances.get(a.source).ok_or_else(||anyhow::anyhow!("detector source identity absent"))?.id,"cell":a.cell,"kind":a.kind}))).collect::<Result<Vec<_>>>()?;
                rows.push(serde_json::json!({"assignments":assignments,"task":"detection_assignment","instances":boxes.len(),"positives":parts.positives,"collisions":parts.collisions,"known_negatives":record.known_negatives.iter().map(Vec::len).collect::<Vec<_>>(),"policy":"original centre cell; minimum-distance collision winner; other cells unknown"}));
                (loss, 1)
            }
            Task::Mask if !record.instances.is_empty() => {
                let features = visual_features
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("mask objective requires visual features"))?;
                rows.push(serde_json::json!({"task":"mask_assignment","instance_ids":record.instances.iter().filter(|i|!i.crowd && !i.ignored && i.mask.is_some()).map(|i|&i.id).collect::<Vec<_>>(),"coefficient_policy":"supplied box centre cell; no gradient through cell selection"}));
                let outputs = masks(r, &meta, features, leaves)?;
                let mut sum = None;
                let mut count = 0;
                for i in record
                    .instances
                    .iter()
                    .filter(|i| !i.crowd && !i.ignored && i.mask.is_some())
                {
                    let bbox = canvas_box(i, record, &meta);
                    let instance = mask::instance(
                        outputs.proto.clone(),
                        outputs.coef.clone(),
                        bbox,
                        mask::centre_cell(bbox),
                    )?;
                    let (target, valid) = data::instance_gold(i, record.size, &meta)?;
                    let scope: Vec<_> = valid
                        .iter()
                        .zip(instance.region.inside())
                        .map(|(a, b)| a * b)
                        .collect();
                    let l = mask::bce_with_logits(instance.logits.clone(), &target, Some(&scope))?;
                    let l = if c.mask_teacher_weight > 0. {
                        let coefficients = mask_teacher::load(c, r, record, i, &meta, bbox)?;
                        let column = Tensor::<C, 4>::from_data(
                            TensorData::new(coefficients.to_vec(), [1, mask::PROTOTYPES, 1, 1]),
                            &outputs.proto.device(),
                        );
                        let teacher = (outputs.proto.clone().detach() * column)
                            .sum_dim(1)
                            .reshape([mask::MASK_RESOLUTION, mask::MASK_RESOLUTION]);
                        l + mask::reconstructed_logit_loss(
                            instance.logits.clone(),
                            teacher,
                            &scope,
                        )?
                        .mul_scalar(c.mask_teacher_weight)
                    } else {
                        l
                    };
                    let l = if c.mask_dice_weight > 0. {
                        l + crate::segment::scoped_dice_with_logits(
                            instance.logits,
                            &target,
                            &scope,
                            1e-6,
                        )?
                        .mul_scalar(c.mask_dice_weight)
                    } else {
                        l
                    };
                    sum = Some(if let Some(prev) = sum { prev + l } else { l });
                    count += 1;
                }
                (
                    sum.ok_or_else(|| anyhow::anyhow!("no independent instance masks"))?
                        .div_scalar(count as f32),
                    count,
                )
            }
            Task::Mask => {
                let features = visual_features
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("mask objective requires visual features"))?;
                let masks = masks(r, &meta, features, leaves)?;
                let bbox = meta
                    .box_canvas
                    .ok_or_else(|| anyhow::anyhow!("mask geometry absent"))?;
                let instance =
                    mask::instance(masks.proto, masks.coef, bbox, mask::centre_cell(bbox))?;
                let (target, valid) = data::gold(record, &meta)?;
                let scope: Vec<_> = valid
                    .iter()
                    .zip(instance.region.inside())
                    .map(|(a, b)| a * b)
                    .collect();
                let denominator = scope.iter().filter(|v| **v > 0.).count();
                let loss = mask::bce_with_logits(instance.logits.clone(), &target, Some(&scope))?;
                let loss = if c.mask_dice_weight > 0. {
                    loss + crate::segment::scoped_dice_with_logits(
                        instance.logits,
                        &target,
                        &scope,
                        1e-6,
                    )?
                    .mul_scalar(c.mask_dice_weight)
                } else {
                    loss
                };
                (loss, denominator)
            }
        };
        ensure!(denominator > 0, "empty supervised objective");
        let scalar = values(loss.clone())?[0];
        ensure!(scalar.is_finite(), "nonfinite objective");
        rows.push(serde_json::json!({"task":objective.task,"weight":objective.weight,"present":true,"loss":scalar,"denominator":denominator,"loss_sum":f64::from(scalar)*denominator as f64}));
        let weighted = loss.mul_scalar(objective.weight);
        total = Some(if let Some(sum) = total {
            sum + weighted
        } else {
            weighted
        });
    }
    // A behavioural reference is separate from task labels. It contributes only
    // on training inputs after at least one annotated task has contributed.
    let mut total = total.ok_or_else(|| anyhow::anyhow!("no positive-weight annotated task"))?;
    if let Some(teacher) = teacher {
        let features = visual_features
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("proposal retention requires visual features"))?;
        let (loss, denominator) =
            proposal_retention_loss(raw_detector(r, features, leaves)?, teacher, meta.h, meta.w)?;
        let scalar = values(loss.clone())?[0];
        ensure!(scalar.is_finite(), "nonfinite proposal retention loss");
        rows.push(serde_json::json!({"task":"proposal_retention","weight":c.proposal_retention_weight,
            "present":true,"loss":scalar,"denominator":denominator,
            "reference":"original Mirage FP32 cached D and original head; behaviour, not ground truth",
            "scope":"training-only; equal raw-channel MSE; valid stride8 cells; padding excluded"}));
        total = total + loss.mul_scalar(c.proposal_retention_weight);
    }
    Ok((total, rows))
}

/// Original raw confidence/geometry retention on the valid image grid.
/// Padding contributes neither loss nor derivative. Teacher values are detached.
fn proposal_retention_loss<C: Backend>(
    student: Tensor<C, 4>,
    teacher: Tensor<C, 4>,
    height: usize,
    width: usize,
) -> Result<(Tensor<C, 1>, usize)> {
    ensure!(
        student.dims() == [1, 64, 64, 10] && teacher.dims() == student.dims(),
        "proposal retention requires original512 ten-channel grid"
    );
    ensure!(
        (1..=512).contains(&height) && (1..=512).contains(&width),
        "proposal retention extent outside original512 canvas"
    );
    let rows = height.div_ceil(8);
    let cols = width.div_ceil(8);
    let denominator = rows * cols * 10;
    let delta = student.slice([0..1, 0..rows, 0..cols, 0..10])
        - teacher.detach().slice([0..1, 0..rows, 0..cols, 0..10]);
    Ok((
        delta
            .clone()
            .mul(delta)
            .sum()
            .div_scalar(denominator as f32),
        denominator,
    ))
}

pub(super) fn reference_proposal_loss<C: Backend>(
    r: &Runtime<C>,
    record: &Record,
    meta: &Cached,
    features: &ParamMap,
    leaves: &Leaves<C>,
) -> Result<(Tensor<C, 1>, usize)> {
    ensure!(
        record.split == "train",
        "proposal retention diagnostics require training-only inputs"
    );
    let original = r
        .neck
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("original head absent"))?;
    let teacher = crate::neck::raw_head(
        tensor(features, "D")?,
        original.head_out.clone(),
        original.head_bias.clone(),
    )?
    .detach();
    let mut local_meta = meta.clone();
    let student = visual(r, record, &mut local_meta, features, leaves)?;
    proposal_retention_loss(raw_detector(r, &student, leaves)?, teacher, meta.h, meta.w)
}

fn metric(prob: &[f32], gold: &[f32], valid: &[f32]) -> Result<serde_json::Value> {
    ensure!(
        prob.len() == gold.len() && prob.len() == valid.len(),
        "mask metric shape differs"
    );
    ensure!(
        prob.iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "nonfinite or invalid mask probability"
    );
    let (mut intersection, mut union, mut predicted, mut truth) = (0, 0, 0, 0);
    for ((p, g), v) in prob.iter().zip(gold).zip(valid) {
        if *v == 0. {
            continue;
        }
        let p = *p > 0.5;
        let g = *g == 1.;
        intersection += usize::from(p && g);
        union += usize::from(p || g);
        predicted += usize::from(p);
        truth += usize::from(g);
    }
    Ok(
        serde_json::json!({"iou":if union==0{1.}else{intersection as f64/union as f64},"dice":if predicted+truth==0{1.}else{2.*intersection as f64/(predicted+truth) as f64},"intersection":intersection,"union":union}),
    )
}
fn box_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let area = |b: [f32; 4]| (b[2] - b[0]).max(0.) * (b[3] - b[1]).max(0.);
    let i = (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
    i / (area(a) + area(b) - i).max(1e-20)
}

// Restore the existing probability grid before thresholding. Pixel centres and
// rounded per-axis canvas extents match the maintained native mask contract.
fn instance_metrics(
    probability: &[f32],
    gold: &[f32],
    valid: &[f32],
    record: &Record,
    instance: &data::InstanceAnnotation,
    meta: &Cached,
) -> Result<serde_json::Value> {
    ensure!(
        probability.len() == 128 * 128,
        "mask probability grid differs"
    );
    let mut result = metric(probability, gold, valid)?;
    let path = instance
        .mask
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("instance mask absent"))?;
    ensure!(
        instance.mask_sha256.as_deref() == Some(crate::data::file_hash(path)?.as_str()),
        "instance mask identity differs"
    );
    let mask = image::open(path)?.to_luma8();
    let [width, height] = record.size;
    ensure!(
        [mask.width() as usize, mask.height() as usize] == record.size,
        "instance mask extent differs"
    );
    let (mut intersection, mut union, mut predicted, mut truth) = (0usize, 0usize, 0usize, 0usize);
    for y in 0..height {
        let iy =
            (((y as f64 + 0.5) * meta.h as f64 / height as f64 / 4.).floor() as usize).min(127);
        for x in 0..width {
            let value = mask.get_pixel(x as u32, y as u32).0[0];
            ensure!((1..=3).contains(&value), "invalid instance trimap value");
            if value == 3 {
                continue;
            }
            let ix =
                (((x as f64 + 0.5) * meta.w as f64 / width as f64 / 4.).floor() as usize).min(127);
            let p = probability[iy * 128 + ix] > 0.5;
            let g = value == 1;
            intersection += usize::from(p && g);
            union += usize::from(p || g);
            predicted += usize::from(p);
            truth += usize::from(g);
        }
    }
    result["pixel_iou"] = serde_json::json!(if union == 0 {
        1.
    } else {
        intersection as f64 / union as f64
    });
    result["pixel_dice"] = serde_json::json!(if predicted + truth == 0 {
        1.
    } else {
        2. * intersection as f64 / (predicted + truth) as f64
    });
    result["pixel_intersection"] = serde_json::json!(intersection);
    result["pixel_union"] = serde_json::json!(union);
    Ok(result)
}
/// Score one manifest with the run cache and the run's manifest identity.
pub(super) fn score<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    m: &Manifest,
    params: &ParamMap,
    split: &str,
) -> Result<serde_json::Value> {
    score_bound(c, r, m, params, split, None)
}

/// A cache binding for one independent source. A mixed run passes this so a shared
/// record ID cannot read another source's frozen features.
#[derive(Clone, Copy)]
pub(super) struct SourceBinding<'a> {
    pub cache: &'a Path,
    pub sha256: &'a str,
}

/// Score one manifest against an explicit source cache and identity.
pub(super) fn score_bound<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    m: &Manifest,
    params: &ParamMap,
    split: &str,
    binding: Option<SourceBinding<'_>>,
) -> Result<serde_json::Value> {
    // The run cache and the run identity are the default. A mixed run supplies the
    // source's own cache and manifest hash, so a shared record ID cannot read another
    // source's frozen features.
    let cache = binding
        .map(|b| b.cache)
        .or(c.cache.as_deref())
        .unwrap_or_else(|| Path::new(""));
    let hash_for = binding.map_or(r.manifest.as_str(), |b| b.sha256);
    if !c.objectives.is_empty() {
        let mut results = serde_json::Map::new();
        for objective in c.objectives() {
            if !m.records.iter().any(|r| {
                r.split == split
                    && match objective.task {
                        Task::Mask => r.mask_supervised(),
                        Task::Detection => r.detection_supervised(),
                        Task::Text => r.text_supervised(),
                        Task::Semantic => r.semantic_supervised(),
                        Task::Reader => r.reader_supervised(),
                        Task::Count => r.count_supervised(),
                        Task::TextValue => r.text_value_supervised(),
                        Task::BoxReference => r.box_supervised(),
                    }
            }) {
                continue;
            }
            let mut single = c.clone();
            single.objectives.clear();
            single.task = objective.task;
            single.alternate_choice_order =
                c.alternate_choice_order && objective.task == Task::Semantic;
            let key = match objective.task {
                Task::Mask => "mask",
                Task::Detection => "detection",
                Task::Text => "text",
                Task::Semantic => "semantic",
                Task::Reader => "reader",
                Task::Count => "count",
                Task::TextValue => "text_value",
                Task::BoxReference => "box_reference",
            };
            results.insert(
                key.into(),
                score_bound(
                    &single,
                    r,
                    m,
                    params,
                    split,
                    Some(SourceBinding {
                        cache,
                        sha256: hash_for,
                    }),
                )?,
            );
        }
        return Ok(
            serde_json::json!({"split":split,"tasks":results,"scope":"separate per-task metrics; no aggregate capability score"}),
        );
    }
    if c.task == Task::Reader {
        return score_reader(r, m, params, split);
    }
    if matches!(c.task, Task::Count | Task::TextValue | Task::BoxReference) {
        return score_fields(c, cache, hash_for, r, m, params, split);
    }
    if c.task == Task::Text {
        return score_text(c, cache, hash_for, r, m, params, split);
    }
    if m.schema_version == 2 && c.task != Task::Semantic {
        return score_instances(c, cache, hash_for, r, m, params, split);
    }
    if c.task == Task::Semantic && c.alternate_choice_order {
        ensure!(
            m.fields.len() == 1 && matches!(m.fields[0], crate::forms::FormField::Choice { .. }),
            "choice-order evaluation requires one choice field"
        );
        let mut fixed = c.clone();
        fixed.alternate_choice_order = false;
        let normal = score_bound(
            &fixed,
            r,
            m,
            params,
            split,
            Some(SourceBinding {
                cache,
                sha256: hash_for,
            }),
        )?;
        let mut reverse = m.clone();
        let crate::forms::FormField::Choice { choices, .. } = &mut reverse.fields[0] else {
            unreachable!()
        };
        choices.reverse();
        let swapped = score_bound(
            &fixed,
            r,
            &reverse,
            params,
            split,
            Some(SourceBinding {
                cache,
                sha256: hash_for,
            }),
        )?;
        let mut predictions = Vec::new();
        for (order, result) in [("original", &normal), ("reversed", &swapped)] {
            for row in result["predictions"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("predictions missing"))?
            {
                let mut row = row.clone();
                row["choice_order"] = serde_json::json!(order);
                predictions.push(row);
            }
        }
        let mut summary = serde_json::Map::new();
        for metric in ["accuracy", "token_loss", "abstention_rate"] {
            let a = normal["summary"][metric]
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("metric missing"))?;
            let b = swapped["summary"][metric]
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("metric missing"))?;
            summary.insert(metric.into(), serde_json::json!((a + b) / 2.));
        }
        return Ok(
            serde_json::json!({"split":split,"samples":normal["samples"],"requests":predictions.len(),"seconds":normal["seconds"].as_f64().unwrap_or(0.)+swapped["seconds"].as_f64().unwrap_or(0.),"summary":summary,"orders":{"original":normal["summary"],"reversed":swapped["summary"]},"predictions":predictions,"scope":"same images evaluated in both valid candidate orders; correlated requests, not independent samples"}),
        );
    }
    let start = Instant::now();
    let leaves = r.leaves(params, false)?;
    let identity = crate::resume::model_tensor_sha256(params)?;
    let mut rows = Vec::new();
    for record in m.records.iter().filter(|x| x.split == split) {
        if (c.task == Task::Mask && !record.mask_supervised())
            || (c.task == Task::Semantic && !record.semantic_supervised())
        {
            continue;
        }
        let donor = if r.control == super::engine::Control::SwapLabel {
            m.records
                .iter()
                .filter(|other| {
                    other.split == split
                        && other.semantic_supervised()
                        && other.answer != record.answer
                        && (!c.supplied_semantic_region || other.answer.as_deref() != Some("-"))
                })
                .min_by_key(|other| (other.group != record.group, &other.id))
                .ok_or_else(|| anyhow::anyhow!("no opposite-label donor"))?
        } else {
            record
        };
        let (meta, features) =
            evaluation_visual_from(cache, r, donor, &leaves, hash_for, &identity)?;
        let mut row = match c.task {
            Task::Detection | Task::Text => anyhow::bail!("detection requires schema2 annotations"),
            Task::Reader => anyhow::bail!("reader uses the dedicated reader scorer"),
            Task::Count | Task::TextValue | Task::BoxReference => {
                anyhow::bail!("structured field objectives use the dedicated field scorer")
            }
            Task::Semantic => {
                let (decoder, mut memory) = semantic_model(r, &meta, &features, &leaves)?;
                let mut region_source = donor.id.as_str();
                let mut coarse_source = donor.id.as_str();
                match r.control {
                    super::engine::Control::ZeroCoarseMemory => {
                        memory.cells = Tensor::zeros_like(&memory.cells);
                        coarse_source = "zero_memory";
                    }
                    super::engine::Control::ZeroRegionMemory => {
                        memory.slots = memory.slots.as_ref().map(Tensor::zeros_like);
                        region_source = "zero_memory";
                    }
                    super::engine::Control::SwapRegionMemory
                    | super::engine::Control::SwapCoarseMemory => {
                        ensure!(
                            c.supplied_semantic_region,
                            "partial memory swap requires supplied geometry"
                        );
                        let opposite = m
                            .records
                            .iter()
                            .filter(|other| {
                                other.split == split
                                    && other.semantic_supervised()
                                    && other.answer != record.answer
                                    && other.answer.as_deref() != Some("-")
                            })
                            .min_by_key(|other| (other.group != record.group, &other.id))
                            .ok_or_else(|| anyhow::anyhow!("no opposite-class memory donor"))?;
                        let (other_meta, other_features) = evaluation_visual_from(
                            cache, r, opposite, &leaves, hash_for, &identity,
                        )?;
                        // Coarse memory is image-global: it does not depend on the
                        // supplied box, so a donor with a different box remains a
                        // clean coarse-only intervention. Region slots are
                        // region-indexed and do require matched geometry.
                        if r.control == super::engine::Control::SwapRegionMemory {
                            ensure!(
                                other_meta.box_canvas == meta.box_canvas,
                                "region-memory swap requires matched supplied geometry"
                            );
                        }
                        let (_, other_memory) =
                            semantic_model(r, &other_meta, &other_features, &leaves)?;
                        ensure!(
                            other_memory.refs == memory.refs
                                && other_memory.mvalid == memory.mvalid,
                            "memory-swap identities or valid extents differ"
                        );
                        if r.control == super::engine::Control::SwapRegionMemory {
                            memory.slots = other_memory.slots;
                            region_source = opposite.id.as_str();
                        } else {
                            memory.cells = other_memory.cells;
                            coarse_source = opposite.id.as_str();
                        }
                    }
                    _ => {}
                }
                let prefix = prefix(r, m)?;
                let crate::forms::FormField::Choice { choices, .. } = &m.fields[0] else {
                    unreachable!()
                };
                let mut alternatives = choices.clone();
                alternatives.push("-".into());
                let mut scores = Vec::new();
                for choice in alternatives {
                    // Candidate scoring is unsmoothed summed token log probability,
                    // including EOS. It has the original inference conditioning.
                    let mut eval = c.clone();
                    eval.label_smoothing = 0.;
                    let loss =
                        values(answer_loss(&eval, r, &decoder, &memory, &prefix, &choice)?)?[0];
                    let n = r.vocab.encode(&choice)?.len() + 1;
                    scores.push(serde_json::json!({"value":choice,"log_probability":-f64::from(loss)*n as f64}));
                }
                let best = scores
                    .iter()
                    .max_by(|a, b| {
                        a["log_probability"]
                            .as_f64()
                            .unwrap_or(f64::NEG_INFINITY)
                            .total_cmp(&b["log_probability"].as_f64().unwrap_or(f64::NEG_INFINITY))
                    })
                    .ok_or_else(|| anyhow::anyhow!("no choices"))?;
                let answer = record
                    .answer
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("no answer"))?;
                let loss = values(answer_loss(c, r, &decoder, &memory, &prefix, answer)?)?[0];
                serde_json::json!({"id":record.id,"visual_source":donor.id,"coarse_memory_source":coarse_source,"region_memory_source":region_source,"target":answer,"prediction":best["value"],"correct":best["value"]==answer.as_str(),"abstained":best["value"]=="-","token_loss":loss,"candidates":scores,"grounding":if c.supplied_semantic_region {"independent supplied foreground; original centre-cell pool"}else{"not annotated for choice field"}})
            }
            Task::Mask => {
                let outputs = masks(r, &meta, &features, &leaves)?;
                let bbox = meta
                    .box_canvas
                    .ok_or_else(|| anyhow::anyhow!("no mask geometry"))?;
                let (target, valid) = data::gold(record, &meta)?;
                let supplied = mask::instance(
                    outputs.proto.clone(),
                    outputs.coef.clone(),
                    bbox,
                    mask::centre_cell(bbox),
                )?;
                let supplied = metric(&values(supplied.probability)?, &target, &valid)?;
                let best = meta
                    .objects
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (i, box_iou(bbox, p.bbox)))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .filter(|(_, iou)| *iou >= 0.5);
                let predicted = if let Some((i, _)) = best {
                    let p = &meta.objects[i];
                    metric(
                        &values(
                            mask::instance(outputs.proto, outputs.coef, p.bbox, p.cell)?
                                .probability,
                        )?,
                        &target,
                        &valid,
                    )
                } else {
                    metric(&vec![0.; 128 * 128], &target, &valid)
                }?;
                serde_json::json!({"id":record.id,"supplied":supplied,"predicted":predicted,"matching":"max GT-box IoU >= 0.5; original proposal peak cell; absent is empty mask","matched_proposal":best.map(|p|p.0),"box_iou":best.map(|p|p.1),"unmatched_proposals":meta.objects.len()-usize::from(best.is_some()),"scope":"single annotated foreground; other proposals are not assumed false"})
            }
        };
        row["objects"] = serde_json::to_value(&meta.objects)?;
        row["texts"] = serde_json::to_value(&meta.texts)?;
        rows.push(row);
    }
    ensure!(!rows.is_empty(), "split has no task annotations");
    let mean = |key: &str| {
        rows.iter()
            .map(|v| v[key].as_f64().unwrap_or(0.))
            .sum::<f64>()
            / rows.len() as f64
    };
    let summary = match c.task {
        Task::Detection | Task::Text => anyhow::bail!("detection requires schema2 annotations"),
        Task::Reader => anyhow::bail!("reader uses the dedicated reader scorer"),
        Task::Count | Task::TextValue | Task::BoxReference => {
            anyhow::bail!("structured field objectives use the dedicated field scorer")
        }
        Task::Semantic => {
            serde_json::json!({"accuracy":rows.iter().filter(|v|v["correct"]==true).count() as f64/rows.len() as f64,"abstention_rate":rows.iter().filter(|v|v["abstained"]==true).count() as f64/rows.len() as f64,"token_loss":mean("token_loss")})
        }
        Task::Mask => {
            let mean_nested = |key: &str, metric: &str| {
                rows.iter()
                    .map(|v| v[key][metric].as_f64().unwrap_or(0.))
                    .sum::<f64>()
                    / rows.len() as f64
            };
            serde_json::json!({"supplied_iou":mean_nested("supplied","iou"),"supplied_dice":mean_nested("supplied","dice"),"predicted_iou":mean_nested("predicted","iou"),"predicted_dice":mean_nested("predicted","dice"),"missing_proposals":rows.iter().filter(|v|v["matched_proposal"].is_null()).count()})
        }
    };
    Ok(
        serde_json::json!({"split":split,"samples":rows.len(),"seconds":start.elapsed().as_secs_f64(),"summary":summary,"predictions":rows}),
    )
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b = b.chars().collect::<Vec<_>>();
    let mut row = (0..=b.len()).collect::<Vec<_>>();
    for (i, x) in a.chars().enumerate() {
        let mut next = vec![i + 1];
        for (j, y) in b.iter().enumerate() {
            next.push(
                (row[j + 1] + 1)
                    .min(next[j] + 1)
                    .min(row[j] + usize::from(x != *y)),
            );
        }
        row = next;
    }
    row[b.len()]
}

/// Reader CER and exact-match on the supplied text boxes. Feasible crops only;
/// exclusions are counted, never silently dropped.
fn score_reader<C: Backend>(
    r: &Runtime<C>,
    m: &Manifest,
    params: &ParamMap,
    split: &str,
) -> Result<serde_json::Value> {
    let started = Instant::now();
    let leaves = r.leaves(params, false)?;
    let model = reader_model(r, &leaves)?;
    let device = Default::default();
    let mut rows = Vec::new();
    let (mut errors, mut characters, mut exact, mut crops, mut excluded) = (0, 0, 0, 0, 0);
    let mut records = 0usize;
    let mut ctc_total = 0.;
    for record in m
        .records
        .iter()
        .filter(|x| x.split == split && x.reader_supervised())
    {
        records += 1;
        let available = record.texts.iter().filter(|t| t.text.is_some()).count();
        let feasible = r.reader_crops(record)?;
        excluded += available - feasible.len();
        if feasible.is_empty() {
            rows.push(serde_json::json!({"id":record.id,"crops":0,"excluded":available}));
            continue;
        }
        for crop in feasible.iter() {
            let logits = crate::reader::reader_frames(
                Tensor::<C, 4>::from_data(
                    TensorData::new(crop.input.clone(), [1, 3, 48, 320]),
                    &device,
                ),
                &model,
                false,
            )?;
            let flat = values(logits.clone())?;
            let path = crate::reader::argmax_frames(
                &flat[..crop.frames * crate::reader::READER_CLASSES],
                crop.frames,
                crate::reader::READER_CLASSES,
            )?;
            let text = crate::reader::ctc_text(&path, crate::ocr_pipeline::MIRAGE_CHARSET)?;
            let targets = crate::ctc::CtcTargets::from_rows(&[&crop.ids], &[crop.frames])?;
            let (_, parts) = crate::ctc::ctc_loss_graph(
                logits,
                &targets,
                crate::ctc::CtcOptions::new().with_infeasibility(crate::ctc::Infeasibility::Reject),
            )?;
            ensure!(parts.total.is_finite(), "nonfinite CTC loss");
            ctc_total += parts.total;
            errors += edit_distance(&crop.truth, &text);
            characters += crop.truth.chars().count();
            exact += usize::from(crop.truth == text);
            crops += 1;
            rows.push(serde_json::json!({"id":record.id,"crop":crop.id,"truth":crop.truth,"text":text,"ctc":parts.total}));
        }
    }
    ensure!(crops > 0, "split has no feasible reader crops");
    Ok(
        serde_json::json!({"split":split,"samples":crops,"records":records,"seconds":started.elapsed().as_secs_f64(),"summary":{"cer":errors as f64/characters as f64,"char_errors":errors,"reference_chars":characters,"exact_match":exact as f64/crops as f64,"mean_ctc":ctc_total/crops as f64,"excluded_infeasible":excluded},"predictions":rows}),
    )
}

/// Compare the training-side teacher-forced candidate score with the deployed
/// incremental `forms::fill` score on the same decoder memory and candidates.
/// One field only, because the deployed scorer conditions later fields on the
/// earlier answer.
pub(super) fn contract_audit(
    c: &Config,
    r: &Runtime<B>,
    m: &Manifest,
    decoder: &DecoderWeights<B>,
    memory: &semantic::Memory<B>,
) -> Result<serde_json::Value> {
    ensure!(
        m.fields.len() == 1 && matches!(m.fields[0], crate::forms::FormField::Choice { .. }),
        "contract audit requires one choice field"
    );
    let prefix = prefix(r, m)?;
    let crate::forms::FormField::Choice { choices, .. } = &m.fields[0] else {
        unreachable!()
    };
    let mut candidates = choices.clone();
    if !candidates.iter().any(|v| v == "-") {
        candidates.push("-".into());
    }
    let allowed = r.vocab.generation_mask(&memory.refs)?;
    let empty = r.vocab.generation_mask(&[])?;
    let mut session = crate::semantic_decoder::Decoder::<B>::new(
        decoder.clone(),
        memory.matrix(),
        &memory.mvalid,
    )?;
    let mut logits = None;
    for token in &prefix {
        logits = Some(session.step(*token)?);
    }
    let prefix_logits = values(logits.ok_or_else(|| anyhow::anyhow!("empty form prefix"))?)?;
    let mut rows = Vec::new();
    for candidate in &candidates {
        let teacher_forced = values(candidate_log_probability(
            c, r, decoder, memory, &prefix, candidate, &allowed,
        )?)?[0] as f64;
        let teacher_forced_empty = values(candidate_log_probability(
            c, r, decoder, memory, &prefix, candidate, &empty,
        )?)?[0] as f64;
        let mut tokens = r.vocab.encode(candidate)?;
        tokens.push(r.vocab.eos);
        let mut lg = prefix_logits.clone();
        let mut fork = session.clone();
        let mut incremental = 0f64;
        for (i, &token) in tokens.iter().enumerate() {
            incremental += crate::forms::logprob(&lg, &empty, token);
            if i + 1 < tokens.len() {
                lg = values(fork.step(token)?)?;
            }
        }
        rows.push(serde_json::json!({
            "value": candidate,
            "teacher_forced_generation_mask": teacher_forced,
            "teacher_forced_empty_mask": teacher_forced_empty,
            "incremental_empty_mask": incremental,
            "absolute_difference": (teacher_forced_empty - incremental).abs(),
            "tokens": tokens,
        }));
    }
    let deployed = crate::forms::fill(
        crate::semantic_decoder::Decoder::<B>::new(
            decoder.clone(),
            memory.matrix(),
            &memory.mvalid,
        )?,
        &r.vocab,
        "en",
        &m.fields,
        &[],
    )?;
    let deployed_rows = deployed
        .first()
        .ok_or_else(|| anyhow::anyhow!("deployed field absent"))?
        .candidates
        .iter()
        .map(|x| {
            serde_json::json!({
                "value": x.value,
                "log_probability": x.log_probability,
                "conditional_probability": x.conditional_probability,
                "tokens": x.tokens,
            })
        })
        .collect::<Vec<_>>();
    let ranking = |values: Vec<(String, f64)>| {
        let mut sorted = values;
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        sorted.into_iter().map(|v| v.0).collect::<Vec<_>>()
    };
    let deployed_map = deployed_rows
        .iter()
        .map(|x| {
            (
                x["value"].as_str().unwrap_or_default().to_owned(),
                x["log_probability"].as_f64().unwrap_or(f64::NEG_INFINITY),
            )
        })
        .collect::<Vec<_>>();
    let teacher_map = rows
        .iter()
        .map(|x| {
            (
                x["value"].as_str().unwrap_or_default().to_owned(),
                x["teacher_forced_empty_mask"]
                    .as_f64()
                    .unwrap_or(f64::NEG_INFINITY),
            )
        })
        .collect::<Vec<_>>();
    let deployed_ranking = ranking(deployed_map);
    let teacher_ranking = ranking(teacher_map);
    let max_absolute = rows
        .iter()
        .filter_map(|x| x["absolute_difference"].as_f64())
        .fold(0f64, f64::max);
    Ok(serde_json::json!({
        "prefix_tokens": prefix,
        "generation_mask_occupied_references": memory.refs,
        "candidates": rows,
        "deployed": deployed_rows,
        "deployed_ranking": deployed_ranking,
        "teacher_forced_ranking": teacher_ranking,
        "ranking_agrees": deployed_ranking == teacher_ranking,
        "max_absolute_teacher_forced_vs_incremental": max_absolute,
        "scope": "one choice field; teacher-forced full sequence versus incremental cached decoder on identical memory, tokens and empty-region generation mask; no model inference over the corpus",
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn export_masks<C: Backend>(
    _c: &Config,
    cache: &Path,
    manifest_sha256: &str,
    r: &Runtime<C>,
    m: &Manifest,
    params: &ParamMap,
    split: &str,
    output: &Path,
) -> Result<()> {
    fs::create_dir_all(output)?;
    let leaves = r.leaves(params, false)?;
    let identity = crate::resume::model_tensor_sha256(params)?;
    for record in m
        .records
        .iter()
        .filter(|x| x.split == split && x.mask_supervised())
    {
        let (meta, features) =
            evaluation_visual_from(cache, r, record, &leaves, manifest_sha256, &identity)?;
        let outputs = masks(r, &meta, &features, &leaves)?;
        let bbox = meta
            .box_canvas
            .ok_or_else(|| anyhow::anyhow!("no mask geometry"))?;
        let supplied = mask::instance(
            outputs.proto.clone(),
            outputs.coef.clone(),
            bbox,
            mask::centre_cell(bbox),
        )?;
        let best = meta
            .objects
            .iter()
            .map(|p| (p, box_iou(bbox, p.bbox)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, iou)| *iou >= 0.5);
        let predicted = if let Some((p, _)) = best {
            values(mask::instance(outputs.proto, outputs.coef, p.bbox, p.cell)?.probability)?
        } else {
            vec![0.; 128 * 128]
        };
        let mut arrays = ParamMap::new();
        arrays.insert(
            "supplied".into(),
            FlatTensor::new(vec![128, 128], values(supplied.probability)?)?,
        );
        arrays.insert(
            "predicted".into(),
            FlatTensor::new(vec![128, 128], predicted)?,
        );
        crate::resume::save_model_weights(
            &arrays,
            &output.join(format!("{}.safetensors", record.id)),
        )?;
        crate::data::atomic_json(
            &output.join(format!("{}.json", record.id)),
            &serde_json::json!({"id":record.id,"canvas_extent":[meta.w,meta.h],"original_size":record.size,"image":record.image,"trimap":record.trimap,"box_canvas":bbox,"matched_box":best.map(|(p,_)|p.bbox),"matched_cell":best.map(|(p,_)|p.cell),"assignment":"maximum annotated-foreground-box IoU, minimum 0.5; no gradient through assignment"}),
        )?;
    }
    Ok(())
}

fn score_instances<C: Backend>(
    c: &Config,
    cache: &Path,
    manifest_sha256: &str,
    r: &Runtime<C>,
    m: &Manifest,
    params: &ParamMap,
    split: &str,
) -> Result<serde_json::Value> {
    ensure!(
        c.task != Task::Semantic,
        "schema2 semantic labels are not defined"
    );
    let start = Instant::now();
    let leaves = r.leaves(params, false)?;
    let identity = crate::resume::model_tensor_sha256(params)?;
    let _ = identity;
    let mut rows = Vec::new();
    let (mut targets_total, mut matches_total, mut unknown) = (0, 0, 0);
    let (mut masks_total, mut matched_masks) = (0, 0);
    let (mut supplied_sum, mut predicted_sum, mut raw_sum) = (0., 0., 0.);
    let mut budget_totals: Vec<super::grounding::BudgetCoverage> = Vec::new();
    for record in m.records.iter().filter(|i| {
        i.split == split
            && match c.task {
                Task::Detection => i.detection_supervised(),
                Task::Mask => i.mask_supervised(),
                _ => false,
            }
    }) {
        let (meta, f) =
            evaluation_visual_from(cache, r, record, &leaves, manifest_sha256, &identity)?;
        let raw = raw_detector(r, &f, &leaves)?;
        let proposals = crate::detection::decode_grounded(
            raw.clone(),
            0.5,
            0.5,
            [meta.h as f32 / 512., meta.w as f32 / 512.],
            crate::detection::BoxKind::Object,
        )?;
        let frame = crate::pipeline::Frame::new(record.size, 512)?;
        let instances = record
            .instances
            .iter()
            .filter(|i| !i.crowd && !i.ignored)
            .collect::<Vec<_>>();
        let targets = instances
            .iter()
            .map(|i| super::grounding::Target {
                id: i.id.clone(),
                bbox: i.bbox,
            })
            .collect::<Vec<_>>();
        let predictions = proposals
            .iter()
            .enumerate()
            .map(|(j, p)| super::grounding::Prediction {
                reference: 8203 + j,
                bbox: frame.restore(p.canvas_box),
            })
            .collect::<Vec<_>>();
        let assignment = super::grounding::assign(&targets, &predictions, 0.5, 0.05)?;
        let budget_rows = super::grounding::budget_coverage(
            raw.clone(),
            [meta.h as f32 / 512., meta.w as f32 / 512.],
            &frame,
            &targets,
        )?;
        if budget_totals.is_empty() {
            budget_totals = budget_rows.clone();
        } else {
            for (total, row) in budget_totals.iter_mut().zip(&budget_rows) {
                total.targets += row.targets;
                total.predictions += row.predictions;
                total.matched += row.matched;
                total.ambiguous += row.ambiguous;
                total.unknown += row.unknown;
            }
        }
        let raw_candidates = crate::detection::dense_candidates(
            raw,
            [meta.h as f32 / 512., meta.w as f32 / 512.],
            crate::detection::BoxKind::Object,
        )?;
        targets_total += targets.len();
        matches_total += assignment.matches.len();
        unknown += assignment.unmatched_predictions.len();
        let mut measurements = Vec::new();
        if c.task == Task::Mask {
            let outputs = masks(r, &meta, &f, &leaves)?;
            for i in instances.iter().filter(|i| i.mask.is_some()) {
                let bbox = canvas_box(i, record, &meta);
                let (gold, valid) = data::instance_gold(i, record.size, &meta)?;
                let supplied = mask::instance(
                    outputs.proto.clone(),
                    outputs.coef.clone(),
                    bbox,
                    mask::centre_cell(bbox),
                )?;
                let supplied = instance_metrics(
                    &values(supplied.probability)?,
                    &gold,
                    &valid,
                    record,
                    i,
                    &meta,
                )?;
                // Diagnostic oracle geometry only: coefficient remains from that
                // original dense cell, never selected using the target mask.
                let raw_best = raw_candidates
                    .iter()
                    .filter(|p| {
                        p.valid
                            && p.canvas_box[2] > p.canvas_box[0]
                            && p.canvas_box[3] > p.canvas_box[1]
                    })
                    .map(|p| (p, box_iou(frame.restore(p.canvas_box), i.bbox)))
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cell.cmp(&a.0.cell)));
                let raw_metric = if let Some((p, _)) = raw_best {
                    let x = mask::instance(
                        outputs.proto.clone(),
                        outputs.coef.clone(),
                        p.canvas_box,
                        p.cell,
                    )?;
                    instance_metrics(&values(x.probability)?, &gold, &valid, record, i, &meta)?
                } else {
                    serde_json::json!({"iou":0.,"dice":0.,"pixel_iou":0.,"pixel_dice":0.,"missing_target":true})
                };
                raw_sum += raw_metric["iou"]
                    .as_f64()
                    .ok_or_else(|| anyhow::anyhow!("missing raw IoU"))?;
                let matched = assignment.matches.iter().find(|p| p.target == i.id);
                let predicted = if let Some(m) = matched {
                    let p = &proposals[m.prediction - 8203];
                    let x = mask::instance(
                        outputs.proto.clone(),
                        outputs.coef.clone(),
                        p.canvas_box,
                        p.cell,
                    )?;
                    instance_metrics(&values(x.probability)?, &gold, &valid, record, i, &meta)?
                } else {
                    serde_json::json!({"iou":0.,"dice":0.,"pixel_iou":0.,"pixel_dice":0.,"missing_target":true})
                };
                supplied_sum += supplied["iou"]
                    .as_f64()
                    .ok_or_else(|| anyhow::anyhow!("missing supplied IoU"))?;
                predicted_sum += predicted["iou"]
                    .as_f64()
                    .ok_or_else(|| anyhow::anyhow!("missing predicted IoU"))?;
                masks_total += 1;
                matched_masks += usize::from(matched.is_some());
                measurements.push(serde_json::json!({"instance_id":i.id,"supplied":supplied,"raw_best":raw_metric,"raw_best_box_iou":raw_best.map(|p|p.1),"raw_best_cell":raw_best.map(|p|p.0.cell),"predicted":predicted,"reference":matched.map(|m|m.prediction),"coefficient_policy":"supplied: original centre cell; raw_best: best GT-box IoU with that original cell's coefficients; predicted: original peak cell"}));
            }
        }
        rows.push(serde_json::json!({"id":record.id,"targets":targets,"assignment":assignment,"budget_coverage":budget_rows,"masks":measurements,"proposals":predictions}));
    }
    ensure!(
        !rows.is_empty() && targets_total > 0,
        "empty instance evaluation"
    );
    Ok(
        serde_json::json!({"split":split,"samples":rows.len(),"seconds":start.elapsed().as_secs_f64(),"summary":{"proposal_recall_iou50":matches_total as f64/targets_total as f64,"targets":targets_total,"matched":matches_total,"missing":targets_total-matches_total,"unmatched_unknown":unknown,"mask_targets":masks_total,"supplied_iou":if masks_total>0 {Some(supplied_sum/masks_total as f64)} else {None},"all_target_iou":if masks_total>0 {Some(predicted_sum/masks_total as f64)} else {None},"raw_best_iou":if masks_total>0 {Some(raw_sum/masks_total as f64)} else {None},"matched_iou":if matched_masks>0 {Some(predicted_sum/matched_masks as f64)} else {None}},"budget_coverage":budget_totals,"predictions":rows,"scope":"partial scene; unmatched predictions unknown; missing mask targets zero; mask-grid metric, not original-pixel metric"}),
    )
}

/// Match an independent object identity to an occupied object reference.
/// A disjoint or low-overlap proposal is not evidence that this target is present.
fn box_target_reference(record: &Record, meta: &Cached) -> Result<Option<usize>> {
    let id = record
        .box_reference
        .as_deref()
        .context("box target absent")?;
    let instance = record
        .instances
        .iter()
        .find(|i| i.id == id && !i.crowd && !i.ignored)
        .context("box target instance absent")?;
    let canvas = std::array::from_fn(|j| {
        instance.bbox[j]
            * if j % 2 == 0 {
                meta.w as f32 / record.size[0] as f32 / 512.
            } else {
                meta.h as f32 / record.size[1] as f32 / 512.
            }
    });
    Ok(meta
        .objects
        .iter()
        .enumerate()
        .map(|(k, p)| (k, box_iou(canvas, p.bbox)))
        .filter(|(_, iou)| *iou >= 0.5)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(k, _)| 8203 + k))
}

/// Score one structured form field with the deployed decoder.
///
/// COUNT selects the argmax integer in the declared range by summed token log
/// probability. TEXT generates greedily under the deployed no-reference mask until
/// EOS or the declared length. BOX selects the region reference with the highest
/// logit. All three read a session conditioned exactly as deployed `forms::fill`
/// conditions it, so the metric is the deployed contract, not a training proxy.
fn score_fields<C: Backend>(
    c: &Config,
    cache: &Path,
    manifest_sha256: &str,
    r: &Runtime<C>,
    m: &Manifest,
    params: &ParamMap,
    split: &str,
) -> Result<serde_json::Value> {
    let start = Instant::now();
    let leaves = r.leaves(params, false)?;
    let identity = crate::resume::model_tensor_sha256(params)?;
    let mut rows = Vec::new();
    for record in m.records.iter().filter(|x| x.split == split) {
        let supervised = match c.task {
            Task::Count => record.count_supervised(),
            Task::TextValue => record.text_value_supervised(),
            Task::BoxReference => record.box_supervised(),
            _ => false,
        };
        if !supervised {
            continue;
        }
        let (meta, features) =
            evaluation_visual_from(cache, r, record, &leaves, manifest_sha256, &identity)?;
        let (decoder, memory) = semantic_model(r, &meta, &features, &leaves)?;
        let field = match c.task {
            Task::Count => count_field(m)?,
            Task::TextValue => text_field(m)?,
            Task::BoxReference => box_field(m)?,
            _ => unreachable!(),
        };
        let index = match c.task {
            Task::Count => field_index(m, "count")?,
            Task::TextValue => field_index(m, "text")?,
            Task::BoxReference => field_index(m, "box")?,
            _ => unreachable!(),
        };
        let prefix = field_prefix(r, m, record, index)?;
        let mut session =
            crate::semantic_decoder::Decoder::<C>::new(decoder, memory.matrix(), &memory.mvalid)?;
        let mut logits: Option<Vec<f32>> = None;
        for token in &prefix {
            logits = Some(super::values(session.step(*token)?)?);
        }
        let logits = logits.ok_or_else(|| anyhow::anyhow!("empty field prefix"))?;
        let row = match field {
            crate::forms::FormField::Count {
                minimum, maximum, ..
            } => {
                let allowed = r.vocab.generation_mask(&memory.refs)?;
                let mut best: Option<(i32, f64)> = None;
                for value in *minimum..=*maximum {
                    let tokens = r.vocab.encode(&value.to_string())?;
                    // The deployed count candidate ends at the field terminator.
                    let mut tokens = tokens;
                    tokens.extend(crate::forms::field_terminator(
                        &r.vocab,
                        index + 1 == m.fields.len(),
                    )?);
                    let mut fork = session.clone();
                    let mut lg = logits.clone();
                    let mut score = 0f64;
                    for (i, &token) in tokens.iter().enumerate() {
                        score += crate::forms::logprob(&lg, &allowed, token);
                        if i + 1 < tokens.len() {
                            lg = super::values(fork.step(token)?)?;
                        }
                    }
                    if best.is_none_or(|(_, s)| score > s) {
                        best = Some((value, score));
                    }
                }
                let (prediction, _) = best.ok_or_else(|| anyhow::anyhow!("empty count range"))?;
                let target = record
                    .count
                    .ok_or_else(|| anyhow::anyhow!("count target absent"))?;
                serde_json::json!({
                    "id": record.id,
                    "field": field.name(),
                    "target": target,
                    "prediction": prediction,
                    "correct": prediction == target,
                    "absolute_error": (prediction - target).abs(),
                })
            }
            crate::forms::FormField::Text { max_length, .. } => {
                let mut allowed = r.vocab.generation_mask(&[])?;
                allowed[8203..].fill(false);
                let term = crate::forms::field_terminator(&r.vocab, index + 1 == m.fields.len())?;
                let (prediction, _) = crate::forms::decode_text_with(
                    &mut session,
                    |decoder, token| super::values(decoder.step(token)?),
                    &r.vocab,
                    logits,
                    &allowed,
                    &term,
                    *max_length,
                )?;
                let target = record.text_value.clone().unwrap_or_default();
                serde_json::json!({
                    "id": record.id,
                    "field": field.name(),
                    "target": target,
                    "prediction": prediction,
                    "exact": prediction == target,
                    "edit_distance": edit_distance(&target, &prediction),
                })
            }
            crate::forms::FormField::Box { .. } => {
                let reference = memory
                    .refs
                    .iter()
                    .copied()
                    .max_by(|a, b| logits[*a].total_cmp(&logits[*b]));
                let target_id = record.box_reference.clone().unwrap_or_default();
                let target = box_target_reference(record, &meta)?;
                serde_json::json!({
                    "id": record.id,
                    "field": field.name(),
                    "target_instance": target_id,
                    "target_reference": target,
                    "prediction": reference,
                    "correct": target.is_some() && target == reference,
                    "available_regions": memory.refs.len(),
                    "target_match_policy": "highest object-proposal IoU >= 0.5; unavailable targets count as incorrect",
                })
            }
            _ => unreachable!(),
        };
        rows.push(row);
    }
    ensure!(
        !rows.is_empty(),
        "split has no structured field annotations"
    );
    let summary = match c.task {
        Task::Count => {
            let errors: f64 = rows
                .iter()
                .map(|x| x["absolute_error"].as_f64().unwrap_or(f64::INFINITY))
                .sum();
            serde_json::json!({
                "exact_accuracy": rows.iter().filter(|x| x["correct"] == true).count() as f64 / rows.len() as f64,
                "mean_absolute_error": errors / rows.len() as f64,
            })
        }
        Task::TextValue => {
            let errors: f64 = rows
                .iter()
                .map(|x| x["edit_distance"].as_f64().unwrap_or(f64::INFINITY))
                .sum();
            let characters: f64 = rows
                .iter()
                .map(|x| x["target"].as_str().map(|s| s.chars().count()).unwrap_or(0) as f64)
                .sum();
            serde_json::json!({
                "exact_accuracy": rows.iter().filter(|x| x["exact"] == true).count() as f64 / rows.len() as f64,
                "cer": errors / characters.max(1.),
                "char_errors": errors,
                "reference_chars": characters,
            })
        }
        Task::BoxReference => serde_json::json!({
            "reference_accuracy": rows.iter().filter(|x| x["correct"] == true).count() as f64 / rows.len() as f64,
        }),
        _ => unreachable!(),
    };
    Ok(serde_json::json!({
        "split": split,
        "samples": rows.len(),
        "seconds": start.elapsed().as_secs_f64(),
        "summary": summary,
        "predictions": rows,
        "scope": "deployed decoder session and generation mask; the conditioning prefix contains only the supervised field",
    }))
}

fn score_text<C: Backend>(
    _c: &Config,
    cache: &Path,
    manifest_sha256: &str,
    r: &Runtime<C>,
    m: &Manifest,
    params: &ParamMap,
    split: &str,
) -> Result<serde_json::Value> {
    use crate::detection_metrics::{Image, Object};
    let start = Instant::now();
    let leaves = r.leaves(params, false)?;
    let identity = crate::resume::model_tensor_sha256(params)?;
    let mut images = Vec::new();
    let mut loss = 0.;
    for record in m
        .records
        .iter()
        .filter(|i| i.split == split && i.text_supervised())
    {
        let (meta, features) =
            evaluation_visual_from(cache, r, record, &leaves, manifest_sha256, &identity)?;
        let raw = raw_detector(r, &features, &leaves)?;
        loss += f64::from(
            values(text_loss(
                raw.clone(),
                record,
                &meta,
                crate::detection::AssignmentPolicy {
                    positive_radius: r.positive_radius,
                },
            )?)?[0],
        );
        let frame = crate::pipeline::Frame::new(record.size, 512)?;
        let proposals =
            crate::detection::decode_text(raw, 0., 0.5, [meta.h.div_ceil(8), meta.w.div_ceil(8)])?;
        let predictions = proposals
            .into_iter()
            .filter(|b| !frame.in_padding(b.canvas_box))
            .map(|b| Object {
                bbox: frame.restore(b.canvas_box),
                class_id: 0,
                score: b.score,
            })
            .filter(|b| b.bbox[2] > b.bbox[0] && b.bbox[3] > b.bbox[1])
            .collect();
        images.push(Image {
            id: record.id.clone(),
            truth: record
                .texts
                .iter()
                .map(|i| Object {
                    bbox: i.bbox,
                    class_id: 0,
                    score: 1.,
                })
                .collect(),
            predictions,
        });
    }
    ensure!(
        !images.is_empty(),
        "text evaluation has no annotated images"
    );
    let metrics = crate::detection_metrics::evaluate(
        &images,
        1,
        &[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    )?;
    Ok(
        serde_json::json!({"split":split,"samples":images.len(),"seconds":start.elapsed().as_secs_f64(),"summary":{"loss":loss/images.len() as f64,"proposal_ap50":metrics.ap50},"metric_identity":"text_training_valid_text_conf0_nms0.5_cap32_global101point_pixel_iou0.5","metrics":metrics,"predictions":images,"scope":"complete word annotations; training metric, separate from complete compact confidence.35/cap32 AP"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn visual_cache_invalidates_changed_weights_and_source() {
        let mut cache = EvaluationCache::<B>::default();
        let example = || {
            (
                Cached {
                    model_sha256: String::new(),
                    manifest_sha256: String::new(),
                    image_sha256: String::new(),
                    features_sha256: String::new(),
                    h: 1,
                    w: 1,
                    objects: vec![],
                    texts: vec![],
                    box_canvas: None,
                    seconds: 0.,
                },
                Visual {
                    e: Tensor::zeros([1, 1], &Default::default()),
                    d: Tensor::zeros([1, 1, 1, 1], &Default::default()),
                    s4: Tensor::zeros([1, 1, 1, 1], &Default::default()),
                },
            )
        };
        cache.bind("source-a", "weights-1");
        cache.images.insert("same_record".into(), example());
        cache.bind("source-a", "weights-1");
        assert_eq!(
            cache.images.len(),
            1,
            "same model/source may reuse features"
        );
        cache.bind("source-a", "weights-2");
        assert!(
            cache.images.is_empty(),
            "updated visual weights must recompute features"
        );
        cache.images.insert("same_record".into(), example());
        cache.bind("source-b", "weights-2");
        assert!(
            cache.images.is_empty(),
            "another source must not reuse this record ID"
        );
    }
    #[test]
    fn box_probability_and_derivative_use_only_occupied_references() -> Result<()> {
        let mut input = vec![100.; 8299];
        input[8203] = 1.;
        input[8267] = 3.;
        let logits =
            Tensor::<A, 2>::from_data(TensorData::new(input, [1, 8299]), &Default::default())
                .require_grad();
        let loss = reference_logit_loss(logits.clone(), 0, &[8203, 8267], 8203)?;
        let expected = (1f64 + 2f64.exp()).ln();
        assert!((f64::from(values(loss.clone())?[0]) - expected).abs() < 1e-6);
        let backward = loss.backward();
        let gradient = values(logits.grad(&backward).context("missing logit gradient")?)?;
        let p = 1. / (1. + 2f64.exp());
        assert!((f64::from(gradient[8203]) - (p - 1.)).abs() < 1e-7);
        assert!((f64::from(gradient[8267]) - (1. - p)).abs() < 1e-7);
        assert!(
            gradient
                .iter()
                .enumerate()
                .all(|(i, value)| [8203, 8267].contains(&i) || *value == 0.)
        );
        assert!(reference_logit_loss(logits.clone(), 0, &[8203], 8267).is_err());
        assert!(reference_logit_loss(logits, 0, &[1], 1).is_err());
        Ok(())
    }

    fn structured_record() -> Result<Record> {
        Ok(serde_json::from_value(serde_json::json!({
            "id":"structured", "group":"fixture", "split":"train",
            "image":"unused.png", "image_sha256":"", "rgb_sha256":"", "size":[512,512],
            "count":0, "text_value":"A", "box_reference":"target",
            "instances":[{"id":"target", "bbox":[10.,10.,30.,30.]}]
        }))?)
    }

    #[test]
    fn box_target_requires_a_matching_region() -> Result<()> {
        let record = structured_record()?;
        let mut meta = Cached {
            model_sha256: String::new(),
            manifest_sha256: String::new(),
            image_sha256: String::new(),
            features_sha256: String::new(),
            h: 512,
            w: 512,
            objects: vec![],
            texts: vec![],
            box_canvas: None,
            seconds: 0.,
        };
        assert_eq!(box_target_reference(&record, &meta)?, None);
        meta.objects.push(super::super::data::Proposal {
            bbox: [0.5, 0.5, 0.6, 0.6],
            cell: [0, 0],
            score: 1.,
        });
        assert_eq!(box_target_reference(&record, &meta)?, None);
        meta.objects.push(super::super::data::Proposal {
            bbox: [10. / 512., 10. / 512., 30. / 512., 30. / 512.],
            cell: [2, 2],
            score: 1.,
        });
        assert_eq!(box_target_reference(&record, &meta)?, Some(8204));
        Ok(())
    }

    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn structured_prefix_matches_deployed_multifield_history() -> Result<()> {
        let archive = crate::test_support::load_verified_bytes("canonical_archive")?;
        let bytes = archive.bytes.clone();
        ensure!(
            hash(&bytes) == crate::specialist::CANONICAL_ARCHIVE_SHA256,
            "tokenizer archive identity differs"
        );
        let vocab =
            crate::compact::Vocabulary::from_archive(&crate::compact::Archive::parse(&bytes)?)?;
        let m = Manifest {
            schema_version: 2,
            fields: vec![
                crate::forms::FormField::Count {
                    name: "n".into(),
                    minimum: 0,
                    maximum: 0,
                },
                crate::forms::FormField::Text {
                    name: "label".into(),
                    max_length: 4,
                },
                crate::forms::FormField::Box {
                    name: "where".into(),
                    of: "label".into(),
                },
            ],
            records: vec![],
        };
        let label = vocab.encode("label=")?;
        let answer = vocab.encode("A")?;
        let newline = vocab.encode("\n")?;
        assert_eq!(answer.len(), 1);
        let observed = std::cell::RefCell::new(Vec::new());
        crate::forms::fill_with(
            Vec::<usize>::new(),
            |history, token| {
                history.push(token);
                *observed.borrow_mut() = history.clone();
                let mut logits = vec![-100.; 8299];
                logits[if history.ends_with(&label) {
                    answer[0]
                } else {
                    newline[0]
                }] = 10.;
                Ok(logits)
            },
            &vocab,
            "en",
            &m.fields,
            &[],
        )?;
        assert_eq!(
            field_prefix_tokens(&vocab, &m, &structured_record()?, 2)?,
            *observed.borrow()
        );
        assert_eq!(crate::forms::field_terminator(&vocab, false)?, newline);
        assert_eq!(crate::forms::field_terminator(&vocab, true)?, [vocab.eos]);
        // Immediate newline is an empty TEXT result, including on the last field.
        let mut logits = vec![-100.; 8299];
        logits[newline[0]] = 10.;
        let (text, _) = crate::forms::decode_text_with(
            &mut (),
            |_, _| anyhow::bail!("terminator must not execute"),
            &vocab,
            logits,
            &vocab.generation_mask(&[])?,
            &[vocab.eos],
            4,
        )?;
        assert_eq!(text, "");
        let cases = crate::test_support::case_ids(&["structured_prefix_multifield"]);
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: "tokenizer.structured_prefix_matches_deployed_multifield_history".to_owned(),
            fixture_ids: vec!["canonical_archive".to_owned()],
            fixture_sha256: crate::test_support::BTreeMap::from([(
                "canonical_archive".to_owned(),
                archive.sha256,
            )]),
            comparator: "tokenizer_prefix_exact".to_owned(),
            precision: "token_ids".to_owned(),
            tolerances: serde_json::json!({"tokens": "exact"}),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: 6,
            comparison_count: 5,
        })?;
        Ok(())
    }
    #[test]
    fn reader_feasibility_keeps_missing_labels_separate() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "paramend-reader-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        let path = dir.join("reader.png");
        image::RgbImage::new(1000, 48).save(&path)?;
        let record: Record = serde_json::from_value(serde_json::json!({
            "id":"reader-feasibility", "group":"fixture", "split":"validation",
            "image":path, "image_sha256":"", "rgb_sha256":"", "size":[1000,48],
            "text_state":"complete",
            "texts":[
                {"id":"short", "bbox":[0.,0.,40.,48.], "text":"A"},
                {"id":"wide", "bbox":[0.,0.,1000.,48.], "text":"A"},
                {"id":"too-few-frames", "bbox":[0.,0.,4.,48.], "text":"AAAAAAAAAA"},
                {"id":"unknown", "bbox":[0.,0.,40.,48.]}
            ]
        }))?;
        let crops = load_reader_crops(&record)?;
        assert_eq!(crops.len(), 1);
        assert_eq!(crops[0].id, "short");
        assert_eq!(record.texts.iter().filter(|t| t.text.is_some()).count(), 3);
        std::fs::remove_file(path)?;
        std::fs::remove_dir(dir)?;
        Ok(())
    }
    #[test]
    fn metrics_follow_original_strict_threshold_and_ignore_pixels() -> Result<()> {
        let m = metric(&[0.5, 0.51, 1.], &[0., 1., 0.], &[1., 1., 0.])?;
        assert_eq!(m["iou"], 1.);
        assert_eq!(m["dice"], 1.);
        assert!(metric(&[f32::NAN], &[0.], &[1.]).is_err());
        Ok(())
    }
}

#[cfg(test)]
#[path = "paired_tests.rs"]
mod paired_tests;
#[cfg(test)]
#[path = "text_tests.rs"]
mod text_tests;
