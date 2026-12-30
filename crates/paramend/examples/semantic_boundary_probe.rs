//! Matched original-memory/precision diagnostic. No optimisation or labels enter inference.
use anyhow::{Context, Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use paramend::{
    compact::{Archive, Session, VisualWeights, Vocabulary},
    forms::{self, FormField},
    perception::{DescribeOptions, Mirage, PerceptionTrace, Region},
    semantic::{self, Instance, SemanticParams},
    semantic_decoder::{Decoder, DecoderWeights},
    supervision::{Manifest, Record},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
type B = NdArray<f32>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model: PathBuf,
    archive: PathBuf,
    selected: PathBuf,
    trained_archive: PathBuf,
    manifest: PathBuf,
    output: PathBuf,
    #[serde(default)]
    interventions: bool,
    #[serde(default)]
    full_matrix: bool,
}
struct Capture {
    id: String,
    target: String,
    group: String,
    size: [usize; 2],
    bbox: [f32; 4],
    e: Vec<f32>,
    d: Vec<f32>,
    valid: Vec<bool>,
    regions: Vec<Region>,
    automatic: Vec<f32>,
    raw_proposals: Vec<f32>,
    canvas_extent: [usize; 2],
}
struct Built {
    matrix: Vec<f32>,
    valid: Vec<bool>,
    regions: Vec<Region>,
    details: Vec<Value>,
}
fn vals<const D: usize>(t: Tensor<B, D>) -> Result<Vec<f32>> {
    t.into_data()
        .to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))
}
fn tensor<const D: usize>(v: Vec<f32>, s: [usize; D]) -> Tensor<B, D> {
    Tensor::from_data(TensorData::new(v, s), &Default::default())
}
fn save(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    serde_json::to_writer(f, value)?;
    Ok(())
}
fn compact_params(source: &VisualWeights, a: &Archive<'_>) -> Result<SemanticParams<B>> {
    let p = |n: &str| -> Result<Vec<f32>> { Ok(source.parameter(n)?.values) };
    let refs = (8203..8299)
        .map(|id| a.cq_row(0, id))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    Ok(SemanticParams {
        pe_gate: tensor(p("pe_gate")?, [1]),
        slot_norm: tensor(p("slot_norm/scale")?, [512]),
        slot_pool: tensor(p("slot_pool/kernel")?, [512, 512]),
        slot_proj: tensor(p("slot_proj/kernel")?, [192, 512]),
        embeddings: tensor(refs, [96, 512]),
    })
}
fn clone_params(p: &SemanticParams<B>, slot: Option<&[f32]>) -> SemanticParams<B> {
    SemanticParams {
        pe_gate: p.pe_gate.clone(),
        slot_norm: p.slot_norm.clone(),
        slot_pool: p.slot_pool.clone(),
        slot_proj: slot.map_or_else(|| p.slot_proj.clone(), |v| tensor(v.to_vec(), [192, 512])),
        embeddings: p.embeddings.clone(),
    }
}
fn capture(model: &Mirage, r: &Record, options: &DescribeOptions) -> Result<Capture> {
    let im = image::open(&r.image)?.to_rgb8();
    ensure!(
        im.width() as usize == r.size[0] && im.height() as usize == r.size[1],
        "image size differs"
    );
    let result = model.describe(im.as_raw(), r.size, options)?;
    let PerceptionTrace {
        encoded,
        dense,
        memory,
        valid,
        raw_proposals,
        canvas_extent,
        ..
    } = result.trace.context("trace missing")?;
    ensure!(
        dense.len() == 128 * 64 * 64
            && encoded.len() == 256 * 512
            && valid.len() == 256 + result.regions.len(),
        "capture shape differs"
    );
    let b = r.foreground_box.context("supplied diagnostic box absent")?;
    let [h, w] = canvas_extent;
    let bbox = [
        b[0] as f32 * w as f32 / r.size[0] as f32 / 512.,
        b[1] as f32 * h as f32 / r.size[1] as f32 / 512.,
        b[2] as f32 * w as f32 / r.size[0] as f32 / 512.,
        b[3] as f32 * h as f32 / r.size[1] as f32 / 512.,
    ];
    Ok(Capture {
        id: r.id.clone(),
        target: r.answer.clone().context("answer missing")?,
        group: r.group.clone(),
        size: r.size,
        bbox,
        e: encoded,
        d: dense,
        valid: valid[..256].to_vec(),
        regions: result.regions,
        automatic: memory,
        raw_proposals,
        canvas_extent,
    })
}
fn regions(c: &Capture, supplied: bool, perturb: bool) -> Vec<Region> {
    if !supplied {
        return c.regions.clone();
    }
    let mut b = c.bbox;
    if perturb {
        b = [
            (b[0] + 0.2).min(0.75),
            (b[1] + 0.2).min(0.75),
            (b[2] + 0.2).min(1.),
            (b[3] + 0.2).min(1.),
        ];
    }
    vec![Region {
        reference: 8203,
        kind: "object".into(),
        box_pixels: [
            b[0] * c.size[0] as f32,
            b[1] * c.size[1] as f32,
            b[2] * c.size[0] as f32,
            b[3] * c.size[1] as f32,
        ],
        box_canvas: b,
        cell: paramend::mask::centre_cell(b),
        score: 1.,
        mask: None,
        mask_outlines: Vec::new(),
        ocr: None,
    }]
}
fn build(c: &Capture, p: &SemanticParams<B>, regions: Vec<Region>) -> Result<Built> {
    let get = |kind: &str| {
        regions
            .iter()
            .filter(|r| r.kind == kind)
            .map(|r| Instance {
                canvas_box: r.box_canvas,
                cell: r.cell,
            })
            .collect::<Vec<_>>()
    };
    let m = semantic::memory(
        tensor(c.e.clone(), [256, 512]),
        tensor(c.d.clone(), [128, 64, 64]),
        &c.valid,
        &get("object"),
        &get("text"),
        p,
    )?;
    let matrix = vals(m.matrix())?;
    let mut details = Vec::new();
    for (i, (r, resolved)) in regions.iter().zip(&m.regions).enumerate() {
        // Record the maintained tensor mean and projection separately from scalar instrumentation.
        let indexes = Tensor::<B, 1, burn::tensor::Int>::from_data(
            TensorData::new(
                resolved
                    .tokens
                    .iter()
                    .map(|v| *v as i64)
                    .collect::<Vec<_>>(),
                [resolved.tokens.len()],
            ),
            &Default::default(),
        );
        let pooled = vals(
            tensor(c.e.clone(), [256, 512])
                .select(0, indexes)
                .mean_dim(0)
                .reshape([512]),
        )?;
        let dense = (0..128)
            .map(|j| c.d[j * 4096 + r.cell[0] * 64 + r.cell[1]])
            .collect::<Vec<_>>();
        let mut feature = dense.clone();
        feature.extend(semantic::fourier(r.box_canvas));
        let projection = vals(
            tensor(feature, [1, 192])
                .matmul(p.slot_proj.clone())
                .reshape([512])
                + tensor(pooled.clone(), [1, 512])
                    .matmul(p.slot_pool.clone())
                    .reshape([512]),
        )?;
        details.push(json!({"reference":r.reference,"kind":r.kind,"score":r.score,"canvas_box":r.box_canvas,"cell":r.cell,"membership":resolved.tokens,"centre_token":resolved.centre_token,"forced_centre":resolved.forced_centre,"dense_center":dense,"coarse_pooled":pooled,"pre_normalisation_projection":projection,"final_slot":matrix[(256+i)*512..(257+i)*512]}));
    }
    Ok(Built {
        matrix,
        valid: m.mvalid,
        regions,
        details,
    })
}
fn remove_regions(b: &mut Built) {
    b.matrix.truncate(256 * 512);
    b.valid.truncate(256);
    b.regions.clear();
    b.details.clear();
}
fn score(
    b: &Built,
    v: &Vocabulary,
    fields: &[FormField],
    weights: Option<&DecoderWeights<B>>,
    archive: &Archive<'_>,
) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for reversed in [false, true] {
        let mut form = fields.to_vec();
        if reversed && let FormField::Choice { choices, .. } = &mut form[0] {
            choices.reverse();
        }
        let result = if let Some(w) = weights {
            forms::fill(
                Decoder::new(
                    w.clone(),
                    tensor(b.matrix.clone(), [b.valid.len(), 512]),
                    &b.valid,
                )?,
                v,
                "en",
                &form,
                &b.regions,
            )?
        } else {
            forms::fill_packed(
                Session::new(archive, &b.matrix, &b.valid)?,
                v,
                "en",
                &form,
                &b.regions,
            )?
        };
        // Token-level decomposition uses the same original serialized context and allowed mask.
        let mut prefix = vec![v.bos, v.id("<|en|>")?];
        prefix.extend(v.encode(&forms::prompt(&form)?)?);
        prefix.extend(v.encode(&format!("{}=", form[0].name()))?);
        let allowed =
            v.generation_mask(&b.regions.iter().map(|r| r.reference).collect::<Vec<_>>())?;
        let mut token_scores = Vec::new();
        if let Some(w) = weights {
            let mut session = Decoder::new(
                w.clone(),
                tensor(b.matrix.clone(), [b.valid.len(), 512]),
                &b.valid,
            )?;
            let mut logits = Vec::new();
            for &t in &prefix {
                logits = vals(session.step(t)?)?;
            }
            for candidate in &result[0].candidates {
                let mut branch = session.clone();
                let mut lg = logits.clone();
                let mut contributions = Vec::new();
                for (i, &t) in candidate.tokens.iter().enumerate() {
                    contributions.push(logprob(&lg, &allowed, t)?);
                    if i + 1 < candidate.tokens.len() {
                        lg = vals(branch.step(t)?)?;
                    }
                }
                ensure!(
                    contributions.iter().sum::<f64>() == candidate.log_probability,
                    "dense scorer detail differs"
                );
                token_scores.push(json!({"value":candidate.value,"tokens":candidate.tokens,"token_log_probabilities":contributions,"eos_contribution":contributions.last()}));
            }
        } else {
            let mut session = Session::new(archive, &b.matrix, &b.valid)?;
            let mut logits = Vec::new();
            for &t in &prefix {
                logits = session.step(t)?;
            }
            for candidate in &result[0].candidates {
                let mut branch = session.clone();
                let mut lg = logits.clone();
                let mut contributions = Vec::new();
                for (i, &t) in candidate.tokens.iter().enumerate() {
                    contributions.push(logprob(&lg, &allowed, t)?);
                    if i + 1 < candidate.tokens.len() {
                        lg = branch.step(t)?;
                    }
                }
                ensure!(
                    contributions.iter().sum::<f64>() == candidate.log_probability,
                    "packed scorer detail differs"
                );
                token_scores.push(json!({"value":candidate.value,"tokens":candidate.tokens,"token_log_probabilities":contributions,"eos_contribution":contributions.last()}));
            }
        }
        rows.push(json!({"choice_order":if reversed{"reversed"}else{"original"},"prediction":result[0].value.as_str().unwrap_or("-"),"fields":result,"context":prefix,"token_scores":token_scores}));
    }
    Ok(rows)
}
fn logprob(logits: &[f32], allowed: &[bool], id: usize) -> Result<f64> {
    ensure!(
        logits.len() == allowed.len()
            && id < logits.len()
            && allowed[id]
            && logits.iter().all(|v| v.is_finite()),
        "invalid score logits"
    );
    let peak = logits
        .iter()
        .zip(allowed)
        .filter(|(_, a)| **a)
        .map(|(v, _)| f64::from(*v))
        .fold(f64::NEG_INFINITY, f64::max);
    let den = logits
        .iter()
        .zip(allowed)
        .filter(|(_, a)| **a)
        .map(|(v, _)| (f64::from(*v) - peak).exp())
        .sum::<f64>();
    Ok(f64::from(logits[id]) - peak - den.ln())
}
fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    ensure!(args.len() == 2, "semantic_boundary_probe CONFIG.json");
    let cp = Path::new(&args[1]);
    let c: Config = serde_json::from_slice(&fs::read(cp)?)?;
    ensure!(!c.output.exists(), "new output required");
    fs::create_dir(&c.output)?;
    ensure!(
        semantic::paramend_sha256(&fs::read(&c.model)?)
            == "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd",
        "original FP32 identity differs"
    );
    let manifest = Manifest::load(&c.manifest)?;
    ensure!(
        manifest.fields.len() == 1 && matches!(manifest.fields[0], FormField::Choice { .. }),
        "one choice required"
    );
    let original_bytes: Arc<[u8]> = fs::read(&c.archive)?.into();
    let trained_bytes: Arc<[u8]> = fs::read(&c.trained_archive)?.into();
    let original = Archive::parse(&original_bytes)?;
    let trained = Archive::parse(&trained_bytes)?;
    let source = VisualWeights::new(original_bytes.clone())?;
    let adapted_source = VisualWeights::composed(trained_bytes.clone(), &original_bytes, &[771])?;
    let vocab = Vocabulary::from_archive(&original)?;
    let fp32 = SemanticParams::<B>::from_checkpoint(&c.model, &Default::default())?;
    let compact = compact_params(&source, &original)?;
    let packed_trained = compact_params(&adapted_source, &trained)?;
    let selected = paramend::resume::load_model_weights(&c.selected)?;
    ensure!(selected.len() == 1, "slot-only selected weights required");
    let slot = &selected
        .get("slot_proj/kernel")
        .context("selected slot missing")?
        .values;
    ensure!(slot.len() == 192 * 512, "slot shape differs");
    let fp32_slot = vals(fp32.slot_proj.clone())?;
    let decoder = DecoderWeights::<B>::from_bytes(&fs::read(&c.model)?, &Default::default())?;
    let fp_model = Mirage::load(&c.model, &c.archive)?;
    let compact_model = Mirage::load_compact(&c.archive)?;
    let adapted_model = Mirage::load_composed_compact(&c.trained_archive, &c.archive, &[771])?;
    let options = DescribeOptions {
        semantics: true,
        masks: false,
        text: false,
        max_tokens: 0,
        max_text: 0,
        trace: true,
        ..Default::default()
    };
    let records = manifest
        .records
        .iter()
        .filter(|r| r.split == "validation" && r.semantic_supervised())
        .collect::<Vec<_>>();
    ensure!(
        !records.is_empty() && records.len() <= 300,
        "bounded open validation only"
    );
    let mut trace_checks = Vec::new();
    for answer_blank in [false, true] {
        if let Some(r) = records
            .iter()
            .find(|r| (r.answer.as_deref() == Some("-")) == answer_blank)
        {
            let im = image::open(&r.image)?.to_rgb8();
            for (label, model) in [
                ("fp32", &fp_model),
                ("compact", &compact_model),
                ("actual_trained_packed", &adapted_model),
            ] {
                let mut with = options.clone();
                with.form = manifest.fields.clone();
                let mut without = with.clone();
                without.trace = false;
                let observed = model.describe(im.as_raw(), r.size, &with)?;
                let plain = model.describe(im.as_raw(), r.size, &without)?;
                ensure!(
                    serde_json::to_value(&observed.fields)? == serde_json::to_value(&plain.fields)?
                        && serde_json::to_value(&observed.regions)?
                            == serde_json::to_value(&plain.regions)?,
                    "trace changes original inference"
                );
                trace_checks.push(json!({"id":r.id,"boundary":label,"actual_blank":answer_blank,"fields_and_regions_bits_equal":true}));
            }
        }
    }
    save(&c.output.join("trace-plain-checks.json"), &trace_checks)?;
    let mut captures = Vec::new();
    for r in records {
        let f = capture(&fp_model, r, &options)?;
        let q = capture(&compact_model, r, &options)?;
        save(
            &c.output.join(format!("capture-{}.json", r.id)),
            &json!({"id":r.id,"fp32":{"regions":f.regions,"raw_proposals":f.raw_proposals,"canvas_extent":f.canvas_extent,"coarse":f.e,"dense":f.d,"valid":f.valid,"automatic_memory":f.automatic},"compact":{"regions":q.regions,"raw_proposals":q.raw_proposals,"canvas_extent":q.canvas_extent,"coarse":q.e,"dense":q.d,"valid":q.valid,"automatic_memory":q.automatic}}),
        )?;
        captures.push((f, q));
        eprintln!("captured {}", r.id);
    }
    let mut output = Vec::new();
    let mut checks = Vec::new();
    for (index, (f, q)) in captures.iter().enumerate() {
        let mut conditions = vec![
            ("fp32_original", f, &fp32, None, Some(&decoder), &original),
            (
                "fp32_trained",
                f,
                &fp32,
                Some(slot.as_slice()),
                Some(&decoder),
                &original,
            ),
            ("compact_original", q, &compact, None, None, &original),
            (
                "compact_original_fp32_master",
                q,
                &compact,
                Some(fp32_slot.as_slice()),
                None,
                &original,
            ),
            (
                "compact_trained_fp32_master",
                q,
                &compact,
                Some(slot.as_slice()),
                None,
                &original,
            ),
            (
                "actual_trained_packed",
                q,
                &packed_trained,
                None,
                None,
                &trained,
            ),
        ];
        // Bounded crossed diagnostics isolate frozen decoder precision from visual
        // features and memory-parameter precision. All share the same image IDs.
        if c.full_matrix && index < 6 {
            conditions.extend([
                (
                    "fp32_decoder_compact_visual_original",
                    q,
                    &fp32,
                    None,
                    Some(&decoder),
                    &original,
                ),
                (
                    "fp32_decoder_compact_visual_trained",
                    q,
                    &fp32,
                    Some(slot.as_slice()),
                    Some(&decoder),
                    &original,
                ),
                (
                    "compact_decoder_fp32_memory_original",
                    f,
                    &fp32,
                    None,
                    None,
                    &original,
                ),
                (
                    "compact_decoder_fp32_memory_trained",
                    f,
                    &fp32,
                    Some(slot.as_slice()),
                    None,
                    &original,
                ),
                (
                    "compact_decoder_compact_visual_fp32_memory_original",
                    q,
                    &fp32,
                    None,
                    None,
                    &original,
                ),
                (
                    "compact_decoder_compact_visual_fp32_memory_trained",
                    q,
                    &fp32,
                    Some(slot.as_slice()),
                    None,
                    &original,
                ),
            ]);
        }
        for (condition, cap, params, override_slot, weights, archive) in conditions {
            for supplied in [true, false] {
                if !c.full_matrix
                    && !["compact_original", "actual_trained_packed"].contains(&condition)
                {
                    continue;
                }
                let began = Instant::now();
                let p = clone_params(params, override_slot);
                let b = build(cap, &p, regions(cap, supplied, false))?;
                if !supplied && ["fp32_original", "compact_original"].contains(&condition) {
                    ensure!(
                        b.matrix == cap.automatic,
                        "automatic memory reconstruction differs"
                    );
                    checks.push(json!({"condition":condition,"id":cap.id,"automatic_memory_bits_equal":true}));
                }
                let scores = score(&b, &vocab, &manifest.fields, weights, archive)?;
                let blank = cap.target == "-";
                let first_of_kind = captures[..index]
                    .iter()
                    .all(|(_, prior)| (prior.target == "-") != blank);
                if condition == "actual_trained_packed" && !supplied && first_of_kind {
                    let record = manifest
                        .records
                        .iter()
                        .find(|r| r.id == cap.id)
                        .context("record missing")?;
                    let im = image::open(&record.image)?.to_rgb8();
                    for scored in &scores {
                        let mut opts = options.clone();
                        opts.trace = false;
                        opts.form = manifest.fields.clone();
                        if scored["choice_order"] == "reversed"
                            && let FormField::Choice { choices, .. } = &mut opts.form[0]
                        {
                            choices.reverse();
                        }
                        let full = adapted_model.describe(im.as_raw(), record.size, &opts)?;
                        ensure!(
                            serde_json::to_value(full.fields)? == scored["fields"],
                            "staged packed differs from actual full image inference"
                        );
                        checks.push(json!({"condition":condition,"id":cap.id,"order":scored["choice_order"],"staged_actual_full_pipeline_fields_bits_equal":true}));
                    }
                }

                let name = format!(
                    "{}-{}-{}",
                    cap.id,
                    condition,
                    if supplied { "supplied" } else { "automatic" }
                );
                save(
                    &c.output.join(format!("{name}-memory.json")),
                    &json!({"id":cap.id,"condition":condition,"supplied":supplied,"rows":b.valid.len(),"refs":b.regions.iter().map(|r|r.reference).collect::<Vec<_>>(),"slots":b.details,"memory_sha256":semantic::paramend_sha256(&b.matrix.iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>())}),
                )?;
                for s in scores {
                    output.push(json!({"id":cap.id,"group":cap.group,"target":cap.target,"condition":condition,"memory_policy":if supplied{"supplied"}else{"automatic"},"intervention":"correct","slot_count":b.regions.len(),"selected_slot_participates":!b.regions.is_empty(),"scores":s,"seconds_both_orders_with_token_details":began.elapsed().as_secs_f64()}));
                }
            }
        }
        if c.interventions && index < 12 {
            let params = clone_params(&compact, Some(slot));
            let donor = captures
                .iter()
                .find(|(a, _)| {
                    a.group == f.group && a.target != f.target && a.target != "-" && f.target != "-"
                })
                .or_else(|| {
                    captures
                        .iter()
                        .find(|(a, _)| a.target != f.target && a.target != "-")
                })
                .context("donor missing")?;
            for control in [
                "remove_supplied_slot",
                "automatic_memory",
                "opposite_region",
                "opposite_coarse",
                "wrong_image",
                "perturb_geometry",
                "add_distractor",
            ] {
                let mut b = build(q, &params, regions(q, true, control == "perturb_geometry"))?;
                let donor_b = build(&donor.1, &params, regions(&donor.1, true, false))?;
                match control {
                    "remove_supplied_slot" => remove_regions(&mut b),
                    "automatic_memory" => b = build(q, &params, regions(q, false, false))?,
                    "opposite_region" => {
                        b.matrix[256 * 512..].copy_from_slice(&donor_b.matrix[256 * 512..])
                    }
                    "opposite_coarse" => {
                        b.matrix[..256 * 512].copy_from_slice(&donor_b.matrix[..256 * 512])
                    }
                    "wrong_image" => b = donor_b,
                    "add_distractor" => {
                        let mut rr = regions(q, true, false);
                        let mut r = rr[0].clone();
                        r.reference = 8204;
                        r.box_canvas = [0.05, 0.05, 0.15, 0.15];
                        r.cell = paramend::mask::centre_cell(r.box_canvas);
                        rr.push(r);
                        b = build(q, &params, rr)?;
                    }
                    _ => {}
                }
                for s in score(&b, &vocab, &manifest.fields, None, &original)? {
                    output.push(json!({"id":q.id,"group":q.group,"target":q.target,"donor_id":donor.1.id,"donor_target":donor.1.target,"condition":"compact_trained_fp32_master","memory_policy":"diagnostic_supplied_base","intervention":control,"slot_count":b.regions.len(),"scores":s}));
                }
            }
        }
        save(&c.output.join(format!("partial-{index:03}.json")), &output)?;
        eprintln!("completed {} / {}", index + 1, captures.len());
    }
    save(
        &c.output.join("results.json"),
        &json!({"source_sha256":env!("PARAMEND_SOURCE_SHA256"),"probe_source_sha256":semantic::paramend_sha256(include_bytes!("semantic_boundary_probe.rs")),"config_sha256":semantic::paramend_sha256(&fs::read(cp)?),"rows":output,"checks":checks,"scope":"Original model; supplied geometry diagnostic separate from automatic packed execution; FP32 selected masters are dense interventions in otherwise compact arithmetic."}),
    )?;
    Ok(())
}
