//! Dataset detection metrics in original-image, half-open pixels.
//!
//! Global score ordering; ties use image ID then input prediction index. Greedy maximum-IoU
//! unmatched truth of the same class, inclusive IoU threshold. AP uses the 101 recall samples
//! and precision envelope used by COCO (single IoU, no crowd/area ranges, maxDet unlimited).
//! Empty truth contributes false positives to micro metrics; absent classes have null AP and
//! are excluded from macro AP. Proposal recall ignores class and uses score-ordered top K.
use crate::intersection_over_union as iou;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
/// One box in the metrics input: geometry, class and score.
pub struct Object {
    /// Half-open `[xmin, ymin, xmax, ymax]` in original-image pixels.
    pub bbox: [f32; 4],
    /// Class index, or the class-agnostic marker.
    pub class_id: usize,
    /// Confidence in `[0, 1]`. For class-aware detection this is objectness times the maximum class probability.
    pub score: f32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// The truth and the predictions for one image. Matching is within an image, so an image boundary can never produce a match.
pub struct Image {
    /// Per-class average precision and the curve it came from.
    pub id: String,
    /// Truth boxes for this image.
    pub truth: Vec<Object>,
    /// The truth and the predictions for one image. Metrics are matched within an image, so
    /// an image boundary can never produce a match.
    pub predictions: Vec<Object>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Predicted boxes for this image, in the order the model produced them. Input order is
/// the documented tie-break, so it is part of the result.
pub struct Point {
    /// Confidence threshold for this curve point.
    pub threshold: f32,
    /// Precision at this threshold.
    pub precision: f64,
    /// One operating point on the precision-recall curve.
    pub recall: f64,
    /// F1 at this threshold.
    pub f1: f64,
    /// True positives at this threshold.
    pub true_positives: usize,
    /// False positives at this threshold.
    pub false_positives: usize,
    /// False positives divided by the image count.
    pub false_positives_per_image: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Per-class average precision and the curve it came from.
pub struct ClassMetrics {
    /// Class index, or the class-agnostic marker.
    pub class_id: usize,
    /// Number of truth boxes of this class.
    pub truth: usize,
    /// Average precision at IoU 0.50, or absent when the run had no detection metric.
    pub ap50: Option<f64>,
    /// Average precision at IoU 0.75.
    pub ap75: Option<f64>,
    /// The full precision-recall curve, at the stride that was requested.
    pub curve: Vec<Point>,
    /// Operating points at a fixed grid of confidence thresholds.
    pub operating_points: Vec<Point>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Per-image diagnostics, recorded so a failed case can be inspected rather than merely counted.
pub struct ImageDiagnostic {
    /// Per-class average precision and the curve it came from.
    pub id: String,
    /// Class index into the config class list.
    pub predictions: usize,
    /// Number of truth boxes of this class.
    pub best_iou: Vec<f32>,
    /// Average precision at IoU 0.50, or absent when this class has no truth to score.
    pub duplicate_predictions: usize,
    /// Average precision at IoU 0.75.
    pub recall_at_k: [f64; 4],
    /// The full precision-recall curve, at the stride that was requested.
    pub true_positive_scores: Vec<f32>,
    /// Operating points at a fixed grid of confidence thresholds.
    pub false_positive_scores: Vec<f32>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
/// Per-image diagnostics, recorded so a failed case can be inspected rather than merely
/// counted.
pub struct Metrics {
    /// The metric definition this value was produced under. Two numbers with different protocols are not comparable.
    pub protocol: String,
    /// Average precision at IoU 0.50, or absent when the run had no detection metric.
    pub ap50: Option<f64>,
    /// Average precision at IoU 0.75.
    pub ap75: Option<f64>,
    /// Per-class results, in class index order.
    pub classes: Vec<ClassMetrics>,
    /// Operating points at a fixed grid of confidence thresholds.
    pub operating_points: Vec<Point>,
    /// Proposal recall at 1, 5, 10 and 20 candidates, against any-class truth.
    pub proposal_recall_at_k: [f64; 4],
    /// The candidate counts `proposal_recall_at_k` was computed at.
    pub proposal_k: [usize; 4],
    /// Rows: truth classes + background. Columns: predicted classes + background.
    /// Class-agnostic one-to-one matching at IoU50, at the first operating threshold.
    pub confusion: Vec<Vec<usize>>,
    /// Per-image diagnostics.
    pub images: Vec<ImageDiagnostic>,
}
fn ratio(a: usize, b: usize) -> f64 {
    if b == 0 { 0.0 } else { a as f64 / b as f64 }
}
fn point(threshold: f32, tp: usize, fp: usize, truth: usize, images: usize) -> Point {
    let precision = ratio(tp, tp + fp);
    let recall = ratio(tp, truth);
    Point {
        threshold,
        precision,
        recall,
        f1: if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        },
        true_positives: tp,
        false_positives: fp,
        false_positives_per_image: ratio(fp, images),
    }
}
fn order(images: &[Image], class: Option<usize>) -> Vec<(usize, usize)> {
    let mut order = images
        .iter()
        .enumerate()
        .flat_map(|(i, im)| {
            im.predictions
                .iter()
                .enumerate()
                .filter(move |(_, p)| class.is_none_or(|c| c == p.class_id))
                .map(move |(j, _)| (i, j))
        })
        .collect::<Vec<_>>();
    order.sort_by(|&(i, j), &(k, l)| {
        images[k].predictions[l]
            .score
            .total_cmp(&images[i].predictions[j].score)
            .then_with(|| images[i].id.cmp(&images[k].id))
            .then(j.cmp(&l))
    });
    order
}
fn match_one(
    p: &Object,
    truth: &[Object],
    used: &[bool],
    threshold: f32,
    aware: bool,
) -> Option<usize> {
    // Strict > comparison on the running maximum preserves the lowest truth index on ties.
    let mut best = None;
    let mut overlap = threshold;
    for (i, t) in truth.iter().enumerate() {
        if used[i] || (aware && p.class_id != t.class_id) {
            continue;
        }
        let v = iou(p.bbox, t.bbox);
        if v >= threshold && (best.is_none() || v > overlap) {
            best = Some(i);
            overlap = v;
        }
    }
    best
}
fn curve(images: &[Image], class: Option<usize>, threshold: f32) -> (Vec<Point>, usize) {
    let truth = images
        .iter()
        .flat_map(|im| &im.truth)
        .filter(|t| class.is_none_or(|c| c == t.class_id))
        .count();
    let mut used = images
        .iter()
        .map(|im| vec![false; im.truth.len()])
        .collect::<Vec<_>>();
    let (mut tp, mut fp) = (0, 0);
    let mut out = vec![];
    for (i, j) in order(images, class) {
        let p = &images[i].predictions[j];
        if let Some(k) = match_one(p, &images[i].truth, &used[i], threshold, true) {
            used[i][k] = true;
            tp += 1;
        } else {
            fp += 1;
        }
        out.push(point(p.score, tp, fp, truth, images.len()));
    }
    (out, truth)
}
fn ap(curve: &[Point], truth: usize) -> Option<f64> {
    if truth == 0 {
        return None;
    }
    Some(
        (0..=100)
            .map(|k| {
                curve
                    .iter()
                    // COCO uses np.linspace(0, 1, 101): multiply the f64 step.
                    // Division differs by one ulp at e.g. recall 0.7 and changes AP.
                    .filter(|p| p.recall >= k as f64 * 0.01)
                    .map(|p| p.precision)
                    .fold(0.0, f64::max)
            })
            .sum::<f64>()
            / 101.0,
    )
}
fn at(curve: &[Point], thresholds: &[f32], truth: usize, images: usize) -> Vec<Point> {
    thresholds
        .iter()
        .map(|&t| {
            let (tp, fp) = curve
                .iter()
                .rfind(|p| p.threshold >= t)
                .map_or((0, 0), |p| (p.true_positives, p.false_positives));
            point(t, tp, fp, truth, images)
        })
        .collect()
}
/// Evaluate a whole dataset. All coordinates must use each image's original pixel frame.
pub fn evaluate(images: &[Image], classes: usize, thresholds: &[f32]) -> Result<Metrics> {
    ensure!(
        classes > 0 && !thresholds.is_empty(),
        "classes and operating thresholds required"
    );
    ensure!(
        thresholds
            .iter()
            .all(|t| t.is_finite() && (0.0..=1.0).contains(t)),
        "invalid confidence threshold"
    );
    let mut ids = BTreeSet::new();
    for im in images {
        ensure!(ids.insert(&im.id), "duplicate metric image ID");
        for p in im.truth.iter().chain(&im.predictions) {
            ensure!(
                p.class_id < classes
                    && p.score.is_finite()
                    && (0.0..=1.0).contains(&p.score)
                    && p.bbox.iter().all(|v| v.is_finite())
                    && p.bbox[2] >= p.bbox[0]
                    && p.bbox[3] >= p.bbox[1],
                "invalid metric object"
            );
        }
    }
    let mut per_class = vec![];
    for class_id in 0..classes {
        let (c, truth) = curve(images, Some(class_id), 0.5);
        let (c75, _) = curve(images, Some(class_id), 0.75);
        per_class.push(ClassMetrics {
            class_id,
            truth,
            ap50: ap(&c, truth),
            ap75: ap(&c75, truth),
            operating_points: at(&c, thresholds, truth, images.len()),
            curve: c,
        });
    }
    let mean = |v: Vec<f64>| {
        if v.is_empty() {
            None
        } else {
            Some(v.iter().sum::<f64>() / v.len() as f64)
        }
    };
    let ap50 = mean(per_class.iter().filter_map(|c| c.ap50).collect());
    let ap75 = mean(per_class.iter().filter_map(|c| c.ap75).collect());
    let (micro, truth) = curve(images, None, 0.5);
    let mut confusion = vec![vec![0; classes + 1]; classes + 1];
    let mut diagnostics = vec![];
    let mut total_hits = [0; 4];
    for im in images {
        let mut indices = (0..im.predictions.len()).collect::<Vec<_>>();
        indices.sort_by(|&a, &b| {
            im.predictions[b]
                .score
                .total_cmp(&im.predictions[a].score)
                .then(a.cmp(&b))
        });
        let mut hits = [0; 4];
        for (n, k) in [1, 5, 10, 20].iter().enumerate() {
            let mut used = vec![false; im.truth.len()];
            for &j in indices.iter().take(*k) {
                if let Some(t) = match_one(&im.predictions[j], &im.truth, &used, 0.5, false) {
                    used[t] = true;
                }
            }
            hits[n] = used.iter().filter(|&&u| u).count();
            total_hits[n] += hits[n];
        }
        let best_iou = im
            .truth
            .iter()
            .map(|t| {
                im.predictions
                    .iter()
                    .map(|p| iou(t.bbox, p.bbox))
                    .fold(0.0, f32::max)
            })
            .collect();
        let (mut tp_scores, mut fp_scores) = (vec![], vec![]);
        let mut duplicates = 0;
        let mut used = vec![false; im.truth.len()];
        for &j in &indices {
            let p = &im.predictions[j];
            if let Some(t) = match_one(p, &im.truth, &used, 0.5, true) {
                used[t] = true;
                tp_scores.push(p.score);
            } else {
                if im
                    .truth
                    .iter()
                    .any(|t| p.class_id == t.class_id && iou(p.bbox, t.bbox) >= 0.5)
                {
                    duplicates += 1;
                }
                fp_scores.push(p.score);
            }
        }
        used.fill(false);
        for &j in &indices {
            let p = &im.predictions[j];
            if p.score < thresholds[0] {
                continue;
            }
            if let Some(t) = match_one(p, &im.truth, &used, 0.5, false) {
                used[t] = true;
                confusion[im.truth[t].class_id][p.class_id] += 1;
            } else {
                confusion[classes][p.class_id] += 1;
            }
        }
        for (t, u) in im.truth.iter().zip(used) {
            if !u {
                confusion[t.class_id][classes] += 1;
            }
        }
        diagnostics.push(ImageDiagnostic {
            id: im.id.clone(),
            predictions: im.predictions.len(),
            best_iou,
            duplicate_predictions: duplicates,
            recall_at_k: hits.map(|h| ratio(h, im.truth.len())),
            true_positive_scores: tp_scores,
            false_positive_scores: fp_scores,
        });
    }
    Ok(Metrics{protocol:"coco101-f64-grid-v2; 101-point precision envelope; global stable score order; greedy one-to-one maximum IoU; AP50/75; no crowd/area ranges; unlimited maxDet; absent classes excluded; proposal recall ignores class".into(),ap50,ap75,classes:per_class,operating_points:at(&micro,thresholds,truth,images.len()),proposal_recall_at_k:total_hits.map(|h|ratio(h,truth)),proposal_k:[1,5,10,20],confusion,images:diagnostics})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn obj(score: f32, class_id: usize, bbox: [f32; 4]) -> Object {
        Object {
            bbox,
            class_id,
            score,
        }
    }
    fn image(predictions: Vec<Object>, truth: Vec<Object>) -> Image {
        Image {
            id: "a".into(),
            predictions,
            truth,
        }
    }
    fn unit(score: f32, class: usize) -> Object {
        obj(score, class, [0., 0., 10., 10.])
    }
    #[test]
    fn perfect_missing_and_background() -> Result<()> {
        let perfect = evaluate(&[image(vec![unit(0.9, 0)], vec![unit(1., 0)])], 1, &[0.5])?;
        assert_eq!(perfect.ap50, Some(1.));
        assert_eq!(perfect.proposal_recall_at_k, [1.; 4]);
        let missing = evaluate(&[image(vec![], vec![unit(1., 0)])], 1, &[0.5])?;
        assert_eq!(missing.ap50, Some(0.));
        let empty = evaluate(&[image(vec![unit(0.9, 0)], vec![])], 1, &[0.5])?;
        assert_eq!(empty.ap50, None);
        assert_eq!(empty.operating_points[0].false_positives, 1);
        let none = evaluate(&[], 1, &[0.5])?;
        assert_eq!(none.ap50, None);
        assert_eq!(none.operating_points[0].f1, 0.);
        Ok(())
    }
    #[test]
    fn duplicates_wrong_class_and_confusion() -> Result<()> {
        let d = evaluate(
            &[image(vec![unit(0.9, 0), unit(0.8, 0)], vec![unit(1., 0)])],
            1,
            &[0.5],
        )?;
        assert_eq!(d.ap50, Some(1.));
        assert_eq!(d.operating_points[0].precision, 0.5);
        assert_eq!(d.images[0].duplicate_predictions, 1);
        let w = evaluate(&[image(vec![unit(0.9, 1)], vec![unit(1., 0)])], 2, &[0.5])?;
        assert_eq!(w.ap50, Some(0.));
        assert_eq!(w.proposal_recall_at_k, [1.; 4]);
        assert_eq!(w.confusion[0][1], 1);
        Ok(())
    }
    #[test]
    fn global_order_ties_multi_truth_and_dimensions() -> Result<()> {
        let false_box = obj(0.9, 0, [100., 200., 150., 250.]);
        let a = image(
            vec![false_box, unit(0.9, 0)],
            vec![unit(1., 0), obj(1., 0, [20., 20., 40., 40.])],
        );
        let m = evaluate(&[a], 1, &[0.9, 0.91])?;
        assert_eq!(m.operating_points[0].precision, 0.5);
        assert_eq!(m.operating_points[0].recall, 0.5);
        assert!((m.ap50.unwrap_or_default() - 51.0 / 202.0).abs() < 1e-12);
        assert_eq!(m.operating_points[1].true_positives, 0);
        assert_eq!(m.proposal_recall_at_k, [0., 0.5, 0.5, 0.5]);
        Ok(())
    }
    #[test]
    fn one_prediction_cannot_match_two_truths() -> Result<()> {
        let m = evaluate(
            &[image(vec![unit(0.9, 0)], vec![unit(1., 0), unit(1., 0)])],
            1,
            &[0.5],
        )?;
        assert_eq!(m.operating_points[0].recall, 0.5);
        assert_eq!(m.proposal_recall_at_k, [0.5; 4]);
        Ok(())
    }
}

#[cfg(test)]
mod coco_grid_tests {
    use super::*;
    #[test]
    fn recall_seventy_percent_uses_the_reference_f64_grid() -> Result<()> {
        let unit = Object {
            bbox: [0., 0., 10., 10.],
            class_id: 0,
            score: 0.9,
        };
        let images = (0..80)
            .map(|i| Image {
                id: format!("{i:03}"),
                truth: vec![unit.clone()],
                predictions: if i < 56 { vec![unit.clone()] } else { vec![] },
            })
            .collect::<Vec<_>>();
        let m = evaluate(&images, 1, &[0.5])?;
        assert!((m.ap50.unwrap_or_default() - 70.0 / 101.0).abs() < 1e-12);
        assert_eq!(m.operating_points[0].recall, 0.7);
        Ok(())
    }
}
