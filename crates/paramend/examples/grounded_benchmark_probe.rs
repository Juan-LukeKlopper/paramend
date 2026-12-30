//! Evaluate original proposals/masks on train and validation; sealed test is refused.
use anyhow::{Context, Result, ensure};
use paramend::{
    perception::{DescribeOptions, Mirage},
    supervision::grounding::{self, Prediction, Target},
};
use std::{fs, io::Write, path::Path};
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        [4, 5, 6, 7].contains(&a.len()),
        "grounded_benchmark_probe MODEL ARCHIVE BENCHMARK NEW_OUTPUT [MAX_OBJECTS] [train|validation|train_validation]"
    );
    let b: serde_json::Value = serde_json::from_slice(&fs::read(&a[2])?)?;
    let model = if a[0] == "-" {
        if let Some(receipt) = a.get(6) {
            Mirage::load_compact_receipt(Path::new(&a[1]), Path::new(receipt))?
        } else {
            Mirage::load_compact(Path::new(&a[1]))?
        }
    } else {
        ensure!(a.len() < 7, "composition requires compact model marker");
        Mirage::load(Path::new(&a[0]), Path::new(&a[1]))?
    };
    let max_objects: usize = if a.len() >= 5 { a[4].parse()? } else { 20 };
    ensure!(
        max_objects > 0 && max_objects <= 64,
        "invalid proposal budget"
    );
    let options = DescribeOptions {
        max_objects,
        semantics: false,
        text: false,
        masks: true,
        trace: true,
        max_text: 0,
        ..Default::default()
    };
    let split = a.get(5).map_or("train_validation", String::as_str);
    ensure!(
        ["train", "validation", "train_validation"].contains(&split),
        "sealed or unknown split refused"
    );
    let mut rows = Vec::new();
    for r in b["records"].as_array().context("records missing")? {
        if r["split"] == "test" || (split != "train_validation" && r["split"] != split) {
            continue;
        }
        let path = r["image"].as_str().context("image missing")?;
        let bytes = fs::read(path)?;
        ensure!(
            paramend::semantic::paramend_sha256(&bytes)
                == r["image_sha256"].as_str().context("hash missing")?,
            "image changed"
        );
        let rgb = image::load_from_memory(&bytes)?.to_rgb8();
        let result = model.describe(
            rgb.as_raw(),
            [rgb.width() as usize, rgb.height() as usize],
            &options,
        )?;
        let targets = r["instances"]
            .as_array()
            .context("instances missing")?
            .iter()
            .map(|t| {
                Ok(Target {
                    id: t["instance_id"].as_str().context("ID missing")?.into(),
                    bbox: serde_json::from_value(t["box_xyxy"].clone())?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let predictions = result
            .regions
            .iter()
            .filter(|p| p.kind == "object")
            .map(|p| Prediction {
                reference: p.reference,
                bbox: p.box_pixels,
            })
            .collect::<Vec<_>>();
        let assignment = grounding::assign(&targets, &predictions, 0.5, 0.05)?;
        let mut masks = Vec::new();
        for matched in &assignment.matches {
            let t = r["instances"]
                .as_array()
                .context("instances missing")?
                .iter()
                .find(|t| t["instance_id"] == matched.target)
                .context("target identity missing")?;
            let gold_path = t["mask"].as_str().context("mask path missing")?;
            let mask_bytes = fs::read(gold_path)?;
            ensure!(
                paramend::semantic::paramend_sha256(&mask_bytes)
                    == t["mask_sha256"].as_str().context("mask hash missing")?,
                "mask changed"
            );
            let gold = image::load_from_memory(&mask_bytes)?.to_luma8();
            let p = result
                .regions
                .iter()
                .find(|p| p.reference == matched.prediction)
                .context("reference missing")?;
            let bitmap = p
                .mask
                .as_ref()
                .context("predicted mask missing")?
                .decode()?;
            ensure!(bitmap.len() == gold.as_raw().len(), "mask extent mismatch");
            let intersection = bitmap
                .iter()
                .zip(gold.as_raw())
                .filter(|(p, g)| **p && **g == 1)
                .count();
            let union = bitmap
                .iter()
                .zip(gold.as_raw())
                .filter(|(p, g)| **p || **g == 1)
                .count();
            masks.push(serde_json::json!({"instance_id":matched.target,"reference":matched.prediction,"intersection":intersection,"union":union,"iou":intersection as f64/union.max(1) as f64}));
        }
        eprintln!(
            "{}: {} targets, {} matched",
            r["id"],
            targets.len(),
            assignment.matches.len()
        );
        let trace = result.trace.as_ref().context("proposal trace missing")?;
        let column_hash = |columns: &[usize]| {
            let bytes: Vec<u8> = trace
                .raw_proposals
                .chunks_exact(10)
                .flat_map(|row| columns.iter().flat_map(|&i| row[i].to_le_bytes()))
                .collect();
            paramend::semantic::paramend_sha256(&bytes)
        };
        let raw_head_hashes = serde_json::json!({
            "object_columns": column_hash(&[0, 2, 3, 6, 7]),
            "text_columns": column_hash(&[1, 4, 5, 8, 9]),
            "policy": "row-major raw FP32 head values, little-endian bits; before task decoding"
        });
        let raw = burn::tensor::Tensor::<burn::backend::NdArray<f32>, 4>::from_data(
            burn::tensor::TensorData::new(trace.raw_proposals.clone(), [1, 64, 64, 10]),
            &Default::default(),
        );
        let extent = [
            trace.canvas_extent[0] as f32 / 512.,
            trace.canvas_extent[1] as f32 / 512.,
        ];
        let candidates = paramend::detection::dense_candidates(
            raw.clone(),
            extent,
            paramend::detection::BoxKind::Object,
        )?;
        let frame = paramend::Frame::new([rgb.width() as usize, rgb.height() as usize], 512)?;
        let budget_rows = grounding::budget_coverage(raw.clone(), extent, &frame, &targets)?;
        let mut diagnostics = Vec::new();
        for target in &targets {
            let frame = paramend::Frame::new([rgb.width() as usize, rgb.height() as usize], 512)?;
            let iou = |b: [f32; 4]| {
                let b = frame.restore(b);
                let a = target.bbox;
                let area = |q: [f32; 4]| (q[2] - q[0]).max(0.) * (q[3] - q[1]).max(0.);
                let i = (a[2].min(b[2]) - a[0].max(b[0])).max(0.)
                    * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
                i / (area(a) + area(b) - i).max(1e-20)
            };
            let best = |peak: bool, threshold: f32, budget: usize| {
                let mut c: Vec<_> = candidates
                    .iter()
                    .filter(|c| c.valid && (!peak || c.peak) && c.score >= threshold)
                    .collect();
                c.sort_by(|a, b| {
                    b.score
                        .total_cmp(&a.score)
                        .then_with(|| a.cell.cmp(&b.cell))
                });
                c.truncate(budget);
                c.into_iter()
                    .map(|c| iou(c.canvas_box))
                    .fold(0f32, f32::max)
            };
            let mut grid = Vec::new();
            for threshold in [0., 0.01, 0.05, 0.1, 0.25, 0.5] {
                let deployed = paramend::detection::decode_grounded(
                    raw.clone(),
                    threshold,
                    0.5,
                    extent,
                    paramend::detection::BoxKind::Object,
                )?;
                for budget in [20, 64] {
                    let post = deployed
                        .iter()
                        .take(budget)
                        .map(|p| iou(p.canvas_box))
                        .fold(0f32, f32::max);
                    grid.push(serde_json::json!({"confidence":threshold,"budget":budget,"threshold_peak_best_iou":best(true,threshold,usize::MAX),"pre_nms_topk_best_iou":best(true,threshold,budget),"post_nms_best_iou":post,"predictions":deployed.len().min(budget)}));
                }
            }
            diagnostics.push(serde_json::json!({"instance_id":target.id,"area_pixels":(target.bbox[2]-target.bbox[0])*(target.bbox[3]-target.bbox[1]),"dense_best_iou":best(false,0.,usize::MAX),"peak_best_iou":best(true,0.,usize::MAX),"operating_points":grid}));
        }
        let mask_predictions = result.regions.iter().filter(|p| p.kind == "object")
            .map(|p| serde_json::json!({"reference":p.reference,"box_pixels":p.box_pixels,"mask":p.mask}))
            .collect::<Vec<_>>();
        rows.push(serde_json::json!({"raw_head_hashes":raw_head_hashes,"budget_coverage":budget_rows,"precision_restoration":result.precision_restoration,"diagnostics":diagnostics,"dense_candidates":candidates,"canvas_extent":trace.canvas_extent,"id":r["id"],"split":r["split"],"targets":targets,"predictions":predictions,"mask_predictions":mask_predictions,"assignment":assignment,"matched_masks":masks,"seconds":result.seconds}));
    }
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&a[3])?;
    writeln!(
        out,
        "{}",
        serde_json::json!({"probe_source_sha256":paramend::semantic::paramend_sha256(include_bytes!("grounded_benchmark_probe.rs")),"source_sha256":env!("PARAMEND_SOURCE_SHA256"),"max_objects":max_objects,"benchmark_sha256":paramend::semantic::paramend_sha256(&fs::read(&a[2])?),"model_sha256":paramend::semantic::paramend_sha256(&fs::read(if a[0]=="-" {&a[1]} else {&a[0]})?),"split_policy":"train/validation only; test not executed","policy":"greedy descending box IoU >=0.5; ambiguity within0.05; unmatched predictions unknown","rows":rows})
    )?;
    Ok(())
}
