//! Score the actual automatic mask path of an archive on a frozen schema2 cohort.
//!
//! The maintained mask implementation and the maintained proposal decoder are
//! used unchanged: this probe adds no second mask implementation. It reports the
//! endpoints this probe reports and keeps missed targets in the all-target
//! denominator with an explicit zero penalty.
//!
//! It requires an explicit flag for the sealed split, records identity and the effective
//! forward, and writes one row per annotated instance so every aggregate is
//! recomputable from the raw evidence.
use anyhow::{Context, Result, ensure};
use paramend::{
    mask,
    perception::{DescribeOptions, Mirage},
};
use std::{fs, path::Path};

/// The scoring semantics, hashed into every output.
///
/// This exists because earlier builds of this file produced evidence and only a
/// whole-file hash was recorded. That hash changes on a comment
/// edit, so it could not answer the question a consumer actually has: were these two
/// numbers produced by the same scoring rule? Every quantity that can move a number
/// is listed here. The test pins this declaration, not the implementation.
/// Consumers must also check the source hash and exercise scoring controls.
const SCORING_CONTRACT: &str = concat!(
    "grounded-instance-mask-scoring-v1",
    "|match=greedy-descending-box-iou>=0.5",
    "|threshold=0.5",
    "|penalty=missed-target-iou-and-dice-zero",
    "|restoration=nearest-original-pixel-centres-from-128-grid",
    "|supplied=shared-forward-with-automatic-arm",
    "|boundary=matched-original-pixel-4-neighbour-ring-iou-known-neighbours-only",
    "|scope=annotation-scoped-instances-only",
);

fn main() -> Result<()> {
    let raw: Vec<_> = std::env::args().skip(1).collect();
    // `--sealed-final` may appear anywhere; it is a flag, not a positional.
    let a: Vec<_> = raw
        .iter()
        .filter(|v| *v != "--sealed-final")
        .cloned()
        .collect();
    ensure!(
        (5..=7).contains(&a.len()),
        "grounded_mask_probe MODEL_OR_DASH ARCHIVE MANIFEST NEW_OUTPUT train|validation [COMPOSITION_RECEIPT] [MAX_RECORDS] [--sealed-final]"
    );
    let split = a[4].as_str();
    // `--sealed-final` is the existing convention for an authorised sealed run.
    let sealed_authorised = raw.iter().any(|v| v == "--sealed-final");
    // A bounded record cap keeps an iterative comparison tractable. It is applied to
    // the lexically first records of the split, before any model runs, so the subset
    // is fixed by identity and not by outcome.
    let max_records: usize = match a.get(6) {
        Some(v) => v.parse().context("invalid record cap")?,
        None => usize::MAX,
    };
    // the manifest is a separate frozen file whose test membership was fixed before
    // training. It is therefore reachable, but only when explicitly authorised on
    // the command line, so an ordinary development run cannot wander into it.
    ensure!(
        ["train", "validation"].contains(&split) || (split == "test" && sealed_authorised),
        "sealed or unknown split refused"
    );
    let manifest_bytes = fs::read(&a[2])?;
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes)?;
    ensure!(manifest["schema_version"] == 2, "schema2 manifest required");
    let model = if a[0] == "-" {
        match a.get(5) {
            // An adapted archive is admitted only through its composition receipt,
            // which binds both the adapted hash and the original base.
            Some(receipt) if receipt != "none" => {
                Mirage::load_compact_receipt(Path::new(&a[1]), Path::new(receipt))?
            }
            _ => Mirage::load_compact(Path::new(&a[1]))?,
        }
    } else {
        Mirage::load(Path::new(&a[0]), Path::new(&a[1]))?
    };
    let mut options = DescribeOptions {
        semantics: false,
        text: false,
        masks: true,
        trace: true,
        max_objects: 20,
        max_text: 0,
        ..Default::default()
    };
    let base = Path::new(&a[2]).parent().unwrap_or_else(|| Path::new("."));
    let mut rows = Vec::new();
    let mut all_target_sum = 0.0f64;
    let mut matched_sum = 0.0f64;
    let mut boundary_sum = 0.0f64;
    let mut supplied_sum = 0.0f64;
    let mut targets_total = 0usize;
    let mut matched_total = 0usize;
    let mut unknown_total = 0usize;
    let mut selected: Vec<&serde_json::Value> = manifest["records"]
        .as_array()
        .context("records missing")?
        .iter()
        .filter(|r| r["split"] == split)
        .collect();
    selected.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    for record in selected.into_iter().take(max_records) {
        let image_path = base.join(record["image"].as_str().context("image missing")?);
        let bytes = fs::read(&image_path)?;
        ensure!(
            paramend::semantic::paramend_sha256(&bytes)
                == record["image_sha256"].as_str().context("hash missing")?,
            "image changed"
        );
        let rgb = image::load_from_memory(&bytes)?.to_rgb8();
        // The supplied boxes must be declared BEFORE the forward so the mask head
        // runs once and both arms share it.
        let annotated_boxes: Vec<[f32; 4]> = record["instances"]
            .as_array()
            .context("instances missing")?
            .iter()
            .filter(|i| i["crowd"] != true && i["ignored"] != true)
            .map(|i| serde_json::from_value(i["bbox"].clone()))
            .collect::<std::result::Result<_, _>>()?;
        options.supplied_mask_boxes = annotated_boxes;
        let result = model.describe(
            rgb.as_raw(),
            [rgb.width() as usize, rgb.height() as usize],
            &options,
        )?;
        // The letterbox extent the mask grid indexes, from the probe's own trace.
        let [lh, lw] = result
            .trace
            .as_ref()
            .context("proposal trace missing")?
            .canvas_extent;
        let targets: Vec<([f32; 4], &serde_json::Value)> = record["instances"]
            .as_array()
            .context("instances missing")?
            .iter()
            .filter(|i| i["crowd"] != true && i["ignored"] != true)
            .map(|i| {
                let bbox: [f32; 4] = serde_json::from_value(i["bbox"].clone())?;
                Ok((bbox, i))
            })
            .collect::<Result<Vec<_>>>()?;
        // The supplied arm shares the encoder, neck and mask head with the automatic
        // arm by construction: `describe` composed both from one forward. Scored on
        // the same targets at the same threshold, the gap combines coverage, extent and coefficient-cell changes.
        let supplied = &result.supplied_masks;
        ensure!(
            supplied.len() == targets.len(),
            "supplied mask count differs from the annotated target count"
        );
        let proposals: Vec<_> = result
            .regions
            .iter()
            .filter(|p| p.kind == "object")
            .collect();
        // Greedy descending box IoU at 0.5 on restored original-pixel coordinates,
        // mirroring the maintained supervision matcher.
        let overlap = |a: [f32; 4], b: [f32; 4]| -> f32 {
            let area = |q: [f32; 4]| (q[2] - q[0]).max(0.) * (q[3] - q[1]).max(0.);
            let i = (a[2].min(b[2]) - a[0].max(b[0])).max(0.)
                * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
            i / (area(a) + area(b) - i).max(1e-20)
        };
        let mut pairs = Vec::new();
        for (ti, (tbox, _)) in targets.iter().enumerate() {
            for (pi, p) in proposals.iter().enumerate() {
                let iou = overlap(*tbox, p.box_pixels);
                if iou >= 0.5 {
                    pairs.push((ti, pi, iou));
                }
            }
        }
        pairs.sort_by(|a, b| {
            b.2.total_cmp(&a.2).then_with(|| {
                targets[a.0].1["id"]
                    .as_str()
                    .cmp(&targets[b.0].1["id"].as_str())
            })
        });
        let mut used_t = vec![false; targets.len()];
        let mut used_p = vec![false; proposals.len()];
        let mut match_of = vec![None; targets.len()];
        for (ti, pi, _) in &pairs {
            if used_t[*ti] || used_p[*pi] {
                continue;
            }
            used_t[*ti] = true;
            used_p[*pi] = true;
            match_of[*ti] = Some(*pi);
        }
        unknown_total += used_p.iter().filter(|u| !**u).count();
        targets_total += targets.len();
        matched_total += match_of.iter().filter(|m| m.is_some()).count();
        let mut instance_rows = Vec::new();
        for (ti, (tbox, instance)) in targets.iter().enumerate() {
            let mask_path = base.join(instance["mask"].as_str().context("mask missing")?);
            let mask_bytes = fs::read(&mask_path)?;
            ensure!(
                paramend::semantic::paramend_sha256(&mask_bytes)
                    == instance["mask_sha256"]
                        .as_str()
                        .context("mask hash missing")?,
                "mask changed"
            );
            let gold = image::load_from_memory(&mask_bytes)?.to_luma8();
            ensure!(
                gold.dimensions() == rgb.dimensions(),
                "gold mask dimensions differ"
            );
            ensure!(
                gold.as_raw().iter().all(|g| [1, 2, 3].contains(g)),
                "gold mask has invalid trimap labels"
            );
            // One scorer, used for both arms, so the automatic and supplied results
            // use the same scorer. The intervention changes extent, centre cell and coverage.
            let predicted_mask: Option<Vec<bool>> = match match_of[ti] {
                Some(pi) => {
                    let bitmap = proposals[pi]
                        .mask
                        .as_ref()
                        .context("predicted mask missing")?
                        .decode()?;
                    ensure!(bitmap.len() == gold.as_raw().len(), "mask extent mismatch");
                    Some(bitmap)
                }
                None => None,
            };
            let (intersection, union, _, _, iou, dice) =
                score_mask(predicted_mask.as_deref(), gold.as_raw());
            // Supplied arm: the same restoration the deployed path applies, over the
            // annotated geometry. This is defined for every target, matched or not.
            let supplied_bitmap: Vec<bool> = {
                let values = &supplied[ti];
                ensure!(values.len() == 128 * 128, "supplied mask grid differs");
                let width = rgb.width() as usize;
                let height = rgb.height() as usize;
                // The restoration index depends only on the axis, so build both
                // tables once. Recomputing the column index inside the row loop is
                // quadratic in the image width and dominated the probe's runtime.
                let columns: Vec<usize> = (0..width)
                    .map(|x| {
                        (((x as f64 + 0.5) * lw as f64 / width as f64 / 4.).floor() as usize)
                            .min(127)
                    })
                    .collect();
                let mut bitmap = Vec::with_capacity(width * height);
                for y in 0..height {
                    let row = (((y as f64 + 0.5) * lh as f64 / height as f64 / 4.).floor()
                        as usize)
                        .min(127);
                    let base = row * 128;
                    for col in &columns {
                        bitmap.push(values[base + col] > 0.5);
                    }
                }
                bitmap
            };
            let (_, _, _, _, supplied_iou, supplied_dice) =
                score_mask(Some(&supplied_bitmap), gold.as_raw());
            // Boundary quality on the required 128-grid is not defined by this probe:
            // the deployed artifact reports original-pixel bitmaps. Report the
            // original-pixel boundary ring agreement instead.
            let mut boundary = serde_json::Value::Null;
            if let Some(bitmap) = &predicted_mask {
                let width = gold.width() as usize;
                let height = gold.height() as usize;
                let truth: Vec<bool> = gold.as_raw().iter().map(|g| *g == 1).collect();
                let valid: Vec<bool> = gold.as_raw().iter().map(|g| *g != 3).collect();
                let pr = boundary_ring(bitmap, &valid, width, height);
                let tr = boundary_ring(&truth, &valid, width, height);
                let mut bi = 0usize;
                let mut bu = 0usize;
                for i in 0..pr.len() {
                    bi += usize::from(pr[i] && tr[i]);
                    bu += usize::from(pr[i] || tr[i]);
                }
                boundary = serde_json::json!({
                    "iou": if bu == 0 { 1.0 } else { bi as f64 / bu as f64 },
                    "intersection": bi,
                    "union": bu,
                    "scope": "original-pixel boundary rings: a foreground pixel with at least one differing 4-neighbour",
                });
            }
            let row = serde_json::json!({
                "instance": instance["id"],
                "target_box": tbox,
                "matched": match_of[ti].is_some(),
                "reference": match_of[ti].map(|pi| proposals[pi].reference),
                "matched_box_pixels": match_of[ti].map(|pi| proposals[pi].box_pixels),
                "box_iou": match_of[ti].map(|pi| overlap(*tbox, proposals[pi].box_pixels)),
                "intersection": intersection,
                "union": union,
                "iou": iou,
                "dice": dice,
                "supplied_iou": supplied_iou,
                "supplied_dice": supplied_dice,
                "boundary": boundary,
                "area_pixels": (tbox[2] - tbox[0]) * (tbox[3] - tbox[1]),
            });
            all_target_sum += iou;
            supplied_sum += supplied_iou;
            if match_of[ti].is_some() {
                matched_sum += iou;
                if let Some(b) = row["boundary"]["iou"].as_f64() {
                    boundary_sum += b;
                }
            }
            instance_rows.push(row);
        }
        rows.push(serde_json::json!({
            "id": record["id"],
            "split": record["split"],
            "canvas_extent": result.trace.as_ref().map(|t| t.canvas_extent),
            "proposals": proposals.len(),
            "object_predictions": proposals,
            "regions": result.regions.len(),
            "instances": instance_rows,
        }));
    }
    ensure!(!rows.is_empty(), "empty cohort");
    let summary = serde_json::json!({
        "targets": targets_total,
        "matched": matched_total,
        "unmatched_targets": targets_total - matched_total,
        "unmatched_unknown_predictions": unknown_total,
        "proposal_coverage": matched_total as f64 / targets_total.max(1) as f64,
        "all_target_iou": all_target_sum / targets_total.max(1) as f64,
        "all_target_supplied_iou": supplied_sum / targets_total.max(1) as f64,
        "matched_iou": if matched_total > 0 { Some(matched_sum / matched_total as f64) } else { None },
        "matched_boundary_iou": if matched_total > 0 { Some(boundary_sum / matched_total as f64) } else { None },
        "missing_penalty": "a missed target contributes zero intersection and its own truth mass to the union",
        "scope": "annotation-scoped instances only; unannotated regions are not background and unmatched predictions are not false positives",
    });
    // The scoring contract, hashed separately from the file. A whole-file hash changes
    // on every comment edit, so it cannot tell a consumer whether two outputs were
    // produced by the same *scoring semantics*. Everything that can move a number is
    // listed here: the matching rule, the threshold, the restoration, the penalty and
    // the metric definition.
    let out = serde_json::json!({
        "scoring_contract_sha256": paramend::semantic::paramend_sha256(SCORING_CONTRACT.as_bytes()),
        "scoring_contract": SCORING_CONTRACT,
        "probe_source_sha256": paramend::semantic::paramend_sha256(include_bytes!("grounded_mask_probe.rs")),
        "source_sha256": env!("PARAMEND_SOURCE_SHA256"),
        "model_sha256": result_model_sha(&model),
        "archive_sha256": result_archive_sha(&model),
        "forward": "the runtime the loader built: compact archive decoding with FP32 activations, or the FP32 checkpoint with the archive vocabulary",
        "manifest_sha256": paramend::semantic::paramend_sha256(&manifest_bytes),
        "split_policy": "train/validation unrestricted; test reachable only with --sealed-final",
        "split_scored": split,
        "summary": summary,
        "rows": rows,
    });
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&a[3])?;
    use std::io::Write;
    writeln!(file, "{out}")?;
    eprintln!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

/// Score one predicted mask bitmap against a trimap `gold` (1 foreground, 2 background, 3 ignored).
///
/// `None` is an unmatched target: it contributes zero intersection and its own truth mass to
/// the union. Returns `(intersection, union, predicted_pixels, truth_pixels, iou, dice)`.
fn score_mask(bitmap: Option<&[bool]>, gold: &[u8]) -> (usize, usize, usize, usize, f64, f64) {
    let mut intersection = 0usize;
    let mut union = 0usize;
    let mut predicted_pixels = 0usize;
    let mut truth_pixels = 0usize;
    match bitmap {
        Some(bits) => {
            for (p, g) in bits.iter().zip(gold) {
                if *g == 3 {
                    continue;
                }
                let t = *g == 1;
                intersection += usize::from(*p && t);
                union += usize::from(*p || t);
                predicted_pixels += usize::from(*p);
                truth_pixels += usize::from(t);
            }
        }
        None => {
            for g in gold {
                if *g == 3 {
                    continue;
                }
                truth_pixels += usize::from(*g == 1);
                union += usize::from(*g == 1);
            }
        }
    }
    let iou = if bitmap.is_none() {
        0.0
    } else if union == 0 {
        1.0
    } else {
        intersection as f64 / union as f64
    };
    let dice = if bitmap.is_none() {
        0.0
    } else if predicted_pixels + truth_pixels == 0 {
        1.0
    } else {
        2.0 * intersection as f64 / (predicted_pixels + truth_pixels) as f64
    };
    (
        intersection,
        union,
        predicted_pixels,
        truth_pixels,
        iou,
        dice,
    )
}

/// Trace foreground edges only against known background or the image border.
/// Ignored pixels supply no positive or negative boundary evidence.
fn boundary_ring(v: &[bool], valid: &[bool], width: usize, height: usize) -> Vec<bool> {
    let mut out = vec![false; v.len()];
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if !valid[idx] || !v[idx] {
                continue;
            }
            out[idx] = [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .any(|(dy, dx)| {
                    let ny = y as i64 + dy;
                    let nx = x as i64 + dx;
                    if ny < 0 || nx < 0 || ny >= height as i64 || nx >= width as i64 {
                        return true;
                    }
                    let neighbour = ny as usize * width + nx as usize;
                    valid[neighbour] && !v[neighbour]
                });
        }
    }
    out
}

fn result_model_sha(model: &Mirage) -> String {
    model.model_sha256().to_owned()
}

fn result_archive_sha(model: &Mirage) -> String {
    model.archive_sha256().to_owned()
}

// Keep the mask import used even when no diagnostic path needs it directly: the
// module is the implementation under test.
#[allow(dead_code)]
fn _mask_surface(_: &mask::MaskParams<burn::backend::NdArray<f32>>) {}

#[cfg(test)]
mod tests {
    use super::{SCORING_CONTRACT, boundary_ring, score_mask};

    #[test]
    fn known_mask_scores_keep_their_denominators_and_missed_penalty() {
        // gold: two foreground pixels, two background pixels.
        let gold = [1u8, 1, 2, 2];
        // Perfect prediction.
        assert_eq!(
            score_mask(Some(&[true, true, false, false]), &gold),
            (2, 2, 2, 2, 1.0, 1.0)
        );
        // One of two foreground pixels predicted: IoU 1/2 and Dice 2/(1+2).
        assert_eq!(
            score_mask(Some(&[true, false, false, false]), &gold),
            (1, 2, 1, 2, 0.5, 2.0 / 3.0)
        );
        // A predicted background pixel enlarges the union and the Dice denominator.
        assert_eq!(
            score_mask(Some(&[true, true, true, false]), &gold),
            (2, 3, 3, 2, 2.0 / 3.0, 0.8)
        );
        // Ignored pixels (3) contribute nothing to any count.
        assert_eq!(
            score_mask(Some(&[true, true, false, false]), &[1, 3, 2, 2]),
            (1, 1, 1, 1, 1.0, 1.0)
        );
        // Unmatched target keeps its truth mass in the union with zero intersection.
        assert_eq!(score_mask(None, &gold), (0, 2, 0, 2, 0.0, 0.0));
        // Empty foreground on both sides is the declared unity edge case.
        assert_eq!(
            score_mask(Some(&[false, false]), &[2, 2]),
            (0, 0, 0, 0, 1.0, 1.0)
        );
    }

    #[test]
    fn ignored_pixels_are_not_boundary_evidence() {
        let foreground = vec![true; 25];
        let mut valid = vec![true; 25];
        valid[12] = false;
        let mut prediction = foreground.clone();
        prediction[12] = false;
        assert_eq!(
            boundary_ring(&foreground, &valid, 5, 5),
            boundary_ring(&prediction, &valid, 5, 5)
        );
        assert!(!boundary_ring(&foreground, &valid, 5, 5)[12]);
    }

    #[test]
    fn the_scoring_contract_is_pinned() {
        // This test detects changes to the declaration. It cannot detect scoring
        // code changes by itself. Consumers also require the exact source build;
        // behavioural controls test the implementation.
        assert_eq!(
            paramend::semantic::paramend_sha256(SCORING_CONTRACT.as_bytes()),
            "e0760ea16edf03034764559ad52f39f31633f98d10553a235395703a4d332d50"
        );
    }
}
