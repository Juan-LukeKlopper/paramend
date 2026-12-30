//! Short-line reader adaptation using the supported optimizer, RNG and training-state lifecycle.
//! Bounded original reader groups share one trainer. Long-line training is rejected explicitly.
use super::*;
use crate::{ctc, reader};

struct Sample {
    id: String,
    input: Vec<f32>,
    frames: usize,
    text: String,
    ids: Vec<u32>,
}
fn samples(c: &Config, records: &[&Record]) -> Result<(Vec<Sample>, usize)> {
    let mut out = Vec::new();
    let mut excluded = 0;
    let charset = crate::ocr_pipeline::MIRAGE_CHARSET
        .chars()
        .enumerate()
        .map(|(i, ch)| (ch, i as u32 + 1))
        .collect::<BTreeMap<_, _>>();
    for r in records {
        let im = image::open(image_path(&c.dataset_root, r)?)?.to_rgb8();
        for (index, (bbox, text)) in r.boxes.iter().zip(&r.transcriptions).enumerate() {
            ensure!(!text.is_empty(), "empty reader transcription in {}", r.id);
            let ids = text
                .chars()
                .map(|ch| {
                    charset
                        .get(&ch)
                        .copied()
                        .with_context(|| format!("unsupported character {ch:?} in {}", r.id))
                })
                .collect::<Result<Vec<_>>>()?;
            let crop = crate::ocr_pipeline::crop(im.as_raw(), r.width, r.height, *bbox)?;
            let frames = crop.strip.width.div_ceil(4);
            if crop.strip.width > 320 || ctc::minimum_frames(&ids) > frames {
                excluded += 1;
                continue;
            }
            out.push(Sample {
                id: format!("{}:{index}", r.id),
                input: reader::window_input(&crop.strip, 0)?,
                frames,
                text: text.clone(),
                ids,
            });
        }
    }
    ensure!(!out.is_empty(), "no feasible short-line reader samples");
    Ok((out, excluded))
}
fn columns(path: &Path) -> Result<Vec<Vec<f32>>> {
    let all = resume::load_model_weights(path)?;
    reader::PARAM_NAMES
        .iter()
        .zip(reader::PARAM_SHAPES)
        .map(|(name, shape)| {
            let t = all
                .get(*name)
                .with_context(|| format!("missing reader tensor {name}"))?;
            ensure!(t.shape == *shape, "wrong shape for {name}");
            Ok(t.values.clone())
        })
        .collect()
}
fn indices(group: ReaderGroup) -> &'static [usize] {
    match group {
        ReaderGroup::Output => &[28, 29],
        ReaderGroup::OutputNorm => &[27, 28, 29],
        ReaderGroup::LastBlock => &[23, 24, 25, 26, 27, 28, 29],
    }
}
fn model<C: Backend>(base: &[Vec<f32>], params: &ParamMap) -> Result<reader::ReaderParams<C>> {
    let mut columns = base.to_vec();
    for (name, t) in params {
        let i = reader::PARAM_NAMES
            .iter()
            .position(|n| n == name)
            .context("unknown reader parameter")?;
        ensure!(
            t.shape == reader::PARAM_SHAPES[i],
            "reader projection shape mismatch"
        );
        columns[i] = t.values.clone();
    }
    Ok(reader::ReaderParams::from_columns(
        columns,
        &C::Device::default(),
    )?)
}
fn distance(a: &str, b: &str) -> usize {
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
fn evaluate(base: &[Vec<f32>], params: &ParamMap, samples: &[Sample]) -> Result<Value> {
    let p = model::<NdArray<f32>>(base, params)?;
    let mut errors = 0;
    let mut chars = 0;
    let mut exact = 0;
    let mut rows = Vec::new();
    for s in samples {
        let logits = reader::reader_frames(
            Tensor::<NdArray<f32>, 4>::from_data(
                TensorData::new(s.input.clone(), [1, 3, 48, 320]),
                &NdArrayDevice::Cpu,
            ),
            &p,
            false,
        )?;
        let flat = inner_values(logits)?;
        let path = reader::argmax_frames(&flat[..s.frames * 307], s.frames, 307)?;
        let text = reader::ctc_text(&path, crate::ocr_pipeline::MIRAGE_CHARSET)?;
        errors += distance(&s.text, &text);
        chars += s.text.chars().count();
        exact += usize::from(s.text == text);
        rows.push(json!({"id":s.id,"truth":s.text,"text":text}));
    }
    ensure!(chars > 0, "empty reference characters");
    Ok(
        json!({"cer":errors as f64/chars as f64,"char_errors":errors,"reference_chars":chars,"exact_match":exact as f64/samples.len() as f64,"samples":samples.len(),"predictions":rows}),
    )
}
pub(super) fn train(c: Config, stop_after: Option<u64>) -> Result<PathBuf> {
    ensure!(
        file_hash(&c.checkpoint)? == c.checkpoint_sha256,
        "reader base hash mismatch"
    );
    ensure!(!c.output.exists(), "output already exists");
    let manifest = validate_dataset(&c)?;
    let train_records = manifest
        .records
        .iter()
        .filter(|r| r.split == c.train_split)
        .collect::<Vec<_>>();
    let val_records = manifest
        .records
        .iter()
        .filter(|r| r.split == c.validation_split)
        .collect::<Vec<_>>();
    let (training, train_excluded) = samples(&c, &train_records)?;
    let (validation, val_excluded) = samples(&c, &val_records)?;
    let dataset = dataset_identity(&c, &manifest, &train_records, &val_records)?;
    let config = c.lifecycle(training.len());
    let base = columns(&c.checkpoint)?;
    let mut original = ParamMap::new();
    for &i in indices(c.reader_group) {
        original.insert(
            reader::PARAM_NAMES[i].into(),
            FlatTensor::new(reader::PARAM_SHAPES[i].to_vec(), base[i].clone())?,
        );
    }
    let mut params = original.clone();
    let selection = crate::encoder::resolve_adaptation(&[])?;
    let encoder = Encoder::<NdArray<f32>>::from_checkpoint(
        &c.checkpoint,
        &NdArrayDevice::Cpu,
        TrainableGroups::default(),
    )?;
    let mut order = resume::Order::new(c.seed);
    let mut optimizer: Box<dyn ParameterUpdate> =
        Box::new(AdamW::new(optimizer_groups(&c, &selection)));
    if let Some(path) = &c.resume {
        let state = life::TrainingState::load(path)?;
        ensure!(
            state.config == config
                && state.model.checkpoint_sha256 == c.checkpoint_sha256
                && state.dataset.manifest_sha256 == dataset.manifest_sha256,
            "reader resume identity differs"
        );
        params = state.load_weights()?;
        ensure!(
            params.keys().eq(original.keys()),
            "reader resume tensor set differs"
        );
        let resumed = life::resume(path, &params)?;
        order = resume::Order::restore(resumed.state.rng());
        optimizer = resumed.optimizer;
    }
    let end = stop_after.unwrap_or(c.max_steps).min(c.max_steps);
    ensure!(end > optimizer.step_count(), "stop must exceed resume step");
    fs::create_dir_all(&c.output)?;
    fs::write(c.output.join("config.toml"), toml::to_string_pretty(&c)?)?;
    write_json(&c.output.join("manifest.json"), &manifest)?;
    let baseline = evaluate(&base, &original, &validation)?;
    let mut best_selection = selection::restore(&c)?;
    let mut history = fs::File::create(c.output.join("history.jsonl"))?;
    let started = Instant::now();
    for step in optimizer.step_count() + 1..=end {
        let s = &training[order.next_index(training.len()).context("empty train")?];
        let p = model::<B>(&base, &params)?;
        let logits = reader::reader_frames(
            Tensor::<B, 4>::from_data(
                TensorData::new(s.input.clone(), [1, 3, 48, 320]),
                &NdArrayDevice::Cpu,
            ),
            &p,
            false,
        )?;
        let saved_logits = if step == 1 {
            Some(inner_values(logits.clone())?)
        } else {
            None
        };
        let targets = ctc::CtcTargets::from_rows(&[&s.ids], &[s.frames])?;
        let (loss, parts) = ctc::ctc_loss_graph(
            logits,
            &targets,
            ctc::CtcOptions::new().with_infeasibility(ctc::Infeasibility::Reject),
        )?;
        ensure!(parts.total.is_finite(), "nonfinite CTC loss");
        let grads = loss.backward();
        let mut gradients = GradMap::new();
        for &i in indices(c.reader_group) {
            let values = match i {
                23 => inner_values(
                    p.norm[3]
                        .grad(&grads)
                        .context("reader norm gradient absent")?,
                )?,
                24 => inner_values(
                    p.mix[3]
                        .grad(&grads)
                        .context("reader mix gradient absent")?,
                )?,
                25 => inner_values(p.up[3].grad(&grads).context("reader up gradient absent")?)?,
                26 => inner_values(
                    p.down[3]
                        .grad(&grads)
                        .context("reader down gradient absent")?,
                )?,
                27 => inner_values(
                    p.final_norm
                        .grad(&grads)
                        .context("reader final norm gradient absent")?,
                )?,
                28 => inner_values(
                    p.out_kernel
                        .grad(&grads)
                        .context("reader weight gradient absent")?,
                )?,
                29 => inner_values(
                    p.out_bias
                        .grad(&grads)
                        .context("reader bias gradient absent")?,
                )?,
                _ => anyhow::bail!("unsupported reader parameter index"),
            };
            gradients.insert(
                reader::PARAM_NAMES[i].into(),
                FlatTensor::new(reader::PARAM_SHAPES[i].to_vec(), values)?,
            );
        }
        let norm = gradients
            .values()
            .flat_map(|v| &v.values)
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        ensure!(
            norm.is_finite() && norm > 0.,
            "nonfinite/zero reader gradient"
        );
        optimizer.step(&mut params, &gradients, &Scheduler::Constant)?;
        if let Some(logits) = saved_logits {
            let mut probe = ParamMap::new();
            probe.insert(
                "input".into(),
                FlatTensor::new(vec![1, 3, 48, 320], s.input.clone())?,
            );
            probe.insert("logits".into(), FlatTensor::new(vec![1, 80, 307], logits)?);
            resume::save_model_weights(&probe, &c.output.join("step1-probe.safetensors"))?;
            resume::save_model_weights(&gradients, &c.output.join("step1-gradients.safetensors"))?;
            resume::save_model_weights(&params, &c.output.join("step1-weights.safetensors"))?;
            write_json(
                &c.output.join("step1-mechanics.json"),
                &json!({"sample":s.id,"truth":s.text,"ids":s.ids,"frames":s.frames,"loss":parts.total,"group":c.reader_group,"optimizer":optimizer.state(),"gradients":gradients.iter().map(|(n,g)|json!({"name":n,"values":g.numel(),"nonzero":g.values.iter().filter(|v|**v!=0.).count()})).collect::<Vec<_>>()}),
            )?;
        }
        let mut row = json!({"step":step,"sample":s.id,"loss":parts.total,"gradient_norm":norm,"seconds":started.elapsed().as_secs_f64(),"rss_kib":memory_kib("VmRSS:")});
        if step % c.eval_interval == 0 || step == end {
            let evaluation = evaluate(&base, &params, &validation)?;
            let path = save(
                &c,
                &encoder,
                &params,
                optimizer.as_ref(),
                &order,
                &dataset,
                &config,
                &selection,
            )?;
            let cer = evaluation["cer"].as_f64().context("CER missing")?;
            row["validation_cer"] = json!(cer);
            row["checkpoint"] = json!(path);
            selection::observe(&mut best_selection, &c.primary_metric, Some(cer), &path)?;
            selection::save(&best_selection, &path)?;
            row["selection_metric"] = json!("validation.recognition_cer");
            row["selection_value"] = json!(cer);
            println!(
                "step {step}: CTC {:.4}, validation CER {cer:.4}",
                parts.total
            );
        }
        writeln!(history, "{}", row)?;
        history.flush()?;
    }
    let selected = best_selection.context("no reader checkpoint selected")?;
    let best_path = &selected.state;
    let state = life::TrainingState::load(best_path)?;
    let selected_weights = state.load_weights()?;
    let trained = evaluate(&base, &selected_weights, &validation)?;
    write_json(
        &c.output.join("metrics.json"),
        &json!({"original":baseline,"trained":trained,"best_state":best_path,"selection":selected,"last_state":c.output.join(format!("checkpoints/state-step{end:06}.json")),"train_samples":training.len(),"validation_samples":validation.len(),"excluded_train_long_or_infeasible":train_excluded,"excluded_validation_long_or_infeasible":val_excluded,"completed_steps":end,"trainable_tensors":params.len(),"trainable_parameters":params.values().map(FlatTensor::numel).sum::<usize>(),"frozen_reader_tensors":30-params.len(),"base_sha256":c.checkpoint_sha256,"dataset":dataset,"seconds":started.elapsed().as_secs_f64(),"peak_rss_kib":memory_kib("VmHWM:"),"long_line_training":false,"test_records_used":0,"reader_group":c.reader_group,"scope":"declared original reader group only; remaining original model tensors inherited unchanged"}),
    )?;
    report(&c.output)?;
    Ok(c.output)
}
pub(super) fn evaluate_checkpoint(c: &Config, state: &Path, output: &Path) -> Result<()> {
    let manifest = validate_dataset(c)?;
    let s = life::TrainingState::load(state)?;
    ensure!(
        s.model.checkpoint_sha256 == file_hash(&c.checkpoint)?
            && s.dataset.manifest_sha256 == file_hash(&c.manifest)?
            && s.config.scope == c.lifecycle(1).scope,
        "reader evaluation identity differs"
    );
    let records = manifest
        .records
        .iter()
        .filter(|r| r.split == c.validation_split)
        .collect::<Vec<_>>();
    let (samples, _) = samples(c, &records)?;
    let params = s.load_weights()?;
    let expected = indices(c.reader_group)
        .iter()
        .map(|&i| reader::PARAM_NAMES[i])
        .collect::<BTreeSet<_>>();
    ensure!(
        params.keys().map(String::as_str).collect::<BTreeSet<_>>() == expected,
        "reader evaluation parameter group differs"
    );
    write_json(
        output,
        &evaluate(&columns(&c.checkpoint)?, &params, &samples)?,
    )
}

pub(super) fn report(run: &Path) -> Result<()> {
    let metrics = fs::read_to_string(run.join("metrics.json"))?;
    fs::write(
        run.join("report.html"),
        format!(
            "<!doctype html><meta charset=utf-8><title>Reader adaptation</title><h1>Original reader adaptation</h1><p>Real short-line CTC training. Long and infeasible crops are excluded and counted. The declared original reader group changes.</p><pre>{}</pre>",
            escape(&metrics)
        ),
    )?;
    Ok(())
}
