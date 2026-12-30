//! Explicit one-to-one assignment of independent targets to original proposal IDs.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
/// An independently annotated original-pixel region. Missing scene labels are
/// outside this contract; unmatched predictions must not become false positives.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Target {
    /// Stable publisher annotation identity.
    pub id: String,
    /// Half-open original-pixel `[x0,y0,x1,y1]`.
    pub bbox: [f32; 4],
}
/// Original Mirage proposal. Reference identity must survive sorting and matching.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Prediction {
    /// Original semantic reference token ID, never a new rank.
    pub reference: usize,
    /// Half-open original-pixel geometry, bounded by the original 16384-pixel input limit.
    pub bbox: [f32; 4],
}
/// A geometry match. Ambiguous matches remain visible, not renamed or discarded.
#[derive(Clone, Debug, Serialize)]
pub struct Match {
    /// Publisher annotation ID.
    pub target: String,
    /// Original proposal reference ID.
    pub prediction: usize,
    /// Box intersection over union.
    pub iou: f32,
    /// Another threshold-qualified proposal/target pair lies within ambiguity margin.
    pub ambiguous: bool,
}
/// Full assignment receipt. Unmatched targets are proposal failures. Unmatched
/// predictions have unknown truth when scene labels are partial.
#[derive(Clone, Debug, Serialize)]
pub struct Assignment {
    /// Matched pairs in deterministic descending-IoU order.
    pub matches: Vec<Match>,
    /// Publisher IDs with no available match.
    pub missing_targets: Vec<String>,
    /// Unmatched original references, not automatic negative targets.
    pub unmatched_predictions: Vec<usize>,
}
fn valid(b: &[f32; 4]) -> bool {
    b.iter()
        .all(|v| v.is_finite() && (0. ..=16384.).contains(v))
        && b[2] > b[0]
        && b[3] > b[1]
}
fn overlap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let intersection =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
    intersection / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
}
/// One fixed-budget coverage endpoint. Unmatched proposals have unknown truth.
#[derive(Clone, Debug, Serialize)]
pub struct BudgetCoverage {
    /// `dense`, `peak` (before NMS), or `deployed` (after original NMS).
    pub stage: String,
    /// Applied objectness confidence, fixed before evaluation.
    pub confidence: f32,
    /// Maximum retained score-ranked candidates, not target-specific candidates.
    pub budget: usize,
    /// Required box intersection over union.
    pub iou: f32,
    /// Number of independent nonignored targets.
    pub targets: usize,
    /// Actual retained prediction count.
    pub predictions: usize,
    /// One-to-one geometry matches.
    pub matched: usize,
    /// Matches with another near-equal assignment.
    pub ambiguous: usize,
    /// Unmatched predictions, never automatic false positives.
    pub unknown: usize,
}
/// Compare dense, peak and deployed ranking at identical budgets and thresholds.
/// Uses original geometry, local maxima and NMS. Matching is the same explicit
/// greedy policy as [`assign`]. This is partial-scope recall, not COCO mAP.
/// The fixed grid is confidence 0/0.5, budgets 5/10/20/64, IoU .25/.5/.75.
///
/// # Errors
/// Rejects invalid raw outputs, frame/target geometry and nonfinite candidates.
pub fn budget_coverage<C: burn::tensor::backend::Backend>(
    raw: burn::tensor::Tensor<C, 4>,
    extent: [f32; 2],
    frame: &crate::pipeline::Frame,
    targets: &[Target],
) -> Result<Vec<BudgetCoverage>> {
    use crate::detection::{self, BoxKind};
    let dense = detection::dense_candidates(raw.clone(), extent, BoxKind::Object)?;
    let mut rows = Vec::new();
    for confidence in [0., 0.5] {
        let deployed =
            detection::decode_grounded(raw.clone(), confidence, 0.5, extent, BoxKind::Object)?;
        for stage in ["dense", "peak", "deployed"] {
            let mut candidates: Vec<_> = if stage == "deployed" {
                deployed
                    .iter()
                    .map(|c| (c.score, c.cell, c.canvas_box))
                    .collect()
            } else {
                dense
                    .iter()
                    .filter(|c| c.valid && (stage == "dense" || c.peak) && c.score >= confidence)
                    .map(|c| (c.score, c.cell, c.canvas_box))
                    .collect()
            };
            candidates.retain(|c| valid(&frame.restore(c.2)));
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for budget in [5, 10, 20, 64] {
                let predictions: Vec<_> = candidates
                    .iter()
                    .take(budget)
                    .enumerate()
                    .map(|(j, c)| Prediction {
                        reference: 8203 + j,
                        bbox: frame.restore(c.2),
                    })
                    .collect();
                for iou in [0.25, 0.5, 0.75] {
                    let a = assign(targets, &predictions, iou, 0.05)?;
                    rows.push(BudgetCoverage {
                        stage: stage.into(),
                        confidence,
                        budget,
                        iou,
                        targets: targets.len(),
                        predictions: predictions.len(),
                        matched: a.matches.len(),
                        ambiguous: a.matches.iter().filter(|m| m.ambiguous).count(),
                        unknown: a.unmatched_predictions.len(),
                    });
                }
            }
        }
    }
    Ok(rows)
}
/// Match greedily by descending box IoU, then publisher ID, then original reference.
/// This is a deterministic geometry policy, not a differentiable or optimal global
/// assignment. `threshold` is in `(0,1]`; `ambiguity_margin` is in `[0,1]`.
/// Geometry (0..=16384 pixels), finite values and unique IDs are checked.
/// Predictions use at most96 original reference IDs in8203..8299. Empty sets are valid.
/// No classes or model names influence assignment. All allocations are request-local.
/// An ambiguity flag is diagnostic; callers must report it before semantic scoring.
pub fn assign(
    targets: &[Target],
    predictions: &[Prediction],
    threshold: f32,
    ambiguity_margin: f32,
) -> Result<Assignment> {
    ensure!(
        threshold.is_finite()
            && threshold > 0.
            && threshold <= 1.
            && ambiguity_margin.is_finite()
            && (0. ..=1.).contains(&ambiguity_margin),
        "invalid matching policy"
    );
    ensure!(
        predictions.len() <= 96
            && predictions
                .iter()
                .all(|p| (8203..8299).contains(&p.reference)),
        "invalid original reference ID or budget"
    );
    ensure!(
        targets.iter().all(|t| !t.id.is_empty() && valid(&t.bbox))
            && predictions.iter().all(|p| valid(&p.bbox)),
        "invalid region geometry or identity"
    );
    ensure!(
        targets.iter().map(|t| &t.id).collect::<BTreeSet<_>>().len() == targets.len()
            && predictions
                .iter()
                .map(|p| p.reference)
                .collect::<BTreeSet<_>>()
                .len()
                == predictions.len(),
        "duplicate region identity"
    );
    let mut pairs = Vec::new();
    for (i, t) in targets.iter().enumerate() {
        for (j, p) in predictions.iter().enumerate() {
            let v = overlap(&t.bbox, &p.bbox);
            if v >= threshold {
                pairs.push((i, j, v));
            }
        }
    }
    pairs.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| targets[a.0].id.cmp(&targets[b.0].id))
            .then_with(|| predictions[a.1].reference.cmp(&predictions[b.1].reference))
    });
    let (mut used_t, mut used_p) = (BTreeSet::new(), BTreeSet::new());
    let mut matches = Vec::new();
    for &(i, j, v) in &pairs {
        if used_t.contains(&i) || used_p.contains(&j) {
            continue;
        }
        let ambiguous = pairs.iter().any(|&(ii, jj, vv)| {
            ((ii == i && jj != j) || (ii != i && jj == j)) && (vv - v).abs() <= ambiguity_margin
        });
        used_t.insert(i);
        used_p.insert(j);
        matches.push(Match {
            target: targets[i].id.clone(),
            prediction: predictions[j].reference,
            iou: v,
            ambiguous,
        });
    }
    Ok(Assignment {
        matches,
        missing_targets: targets
            .iter()
            .enumerate()
            .filter(|(i, _)| !used_t.contains(i))
            .map(|(_, t)| t.id.clone())
            .collect(),
        unmatched_predictions: predictions
            .iter()
            .enumerate()
            .filter(|(j, _)| !used_p.contains(j))
            .map(|(_, p)| p.reference)
            .collect(),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budgets_use_one_to_one_partial_scope() -> Result<()> {
        use burn::{
            backend::NdArray,
            tensor::{Tensor, TensorData},
        };
        let mut v = vec![0.; 4 * 4 * 10];
        for j in 0..16 {
            v[j * 10] = -(j as f32);
            v[j * 10 + 2] = 2.;
            v[j * 10 + 3] = 2.;
            v[j * 10 + 6] = 2. - (j % 4) as f32;
            v[j * 10 + 7] = 2. - (j / 4) as f32;
        }
        let raw = Tensor::<NdArray<f32>, 4>::from_data(
            TensorData::new(v, [1, 4, 4, 10]),
            &Default::default(),
        );
        let targets = vec![
            Target {
                id: "a".into(),
                bbox: [128., 128., 384., 384.],
            },
            Target {
                id: "b".into(),
                bbox: [128., 128., 384., 384.],
            },
        ];
        let rows = budget_coverage(
            raw,
            [1., 1.],
            &crate::Frame::new([512, 512], 512)?,
            &targets,
        )?;
        let dense = rows
            .iter()
            .find(|r| r.stage == "dense" && r.confidence == 0. && r.budget == 5 && r.iou == 0.5)
            .ok_or_else(|| anyhow::anyhow!("fixed budget case absent"))?;
        assert_eq!((dense.matched, dense.unknown), (2, 3));
        let deployed = rows
            .iter()
            .find(|r| r.stage == "deployed" && r.confidence == 0. && r.budget == 5 && r.iou == 0.5)
            .ok_or_else(|| anyhow::anyhow!("fixed budget case absent"))?;
        assert_eq!((deployed.matched, deployed.predictions), (1, 1));
        assert_eq!(deployed.ambiguous, 1);
        Ok(())
    }
    #[test]
    fn assignment_preserves_identity_and_exposes_missing() -> Result<()> {
        let targets = vec![
            Target {
                id: "publisher_1".into(),
                bbox: [0., 0., 10., 10.],
            },
            Target {
                id: "publisher_2".into(),
                bbox: [20., 20., 30., 30.],
            },
        ];
        let mut predictions = vec![
            Prediction {
                reference: 8209,
                bbox: [0., 0., 10., 10.],
            },
            Prediction {
                reference: 8203,
                bbox: [0., 0., 9.9, 10.],
            },
        ];
        let result = assign(&targets, &predictions, 0.5, 0.05)?;
        assert_eq!(result.matches[0].prediction, 8209);
        assert!(result.matches[0].ambiguous);
        assert_eq!(result.missing_targets, vec!["publisher_2"]);
        assert_eq!(result.unmatched_predictions, vec![8203]);
        predictions.swap(0, 1);
        assert_eq!(
            assign(&targets, &predictions, 0.5, 0.05)?.matches[0].prediction,
            8209
        );
        predictions[0].reference = 8209;
        assert!(assign(&targets, &predictions, 0.5, 0.05).is_err());
        Ok(())
    }
    #[test]
    fn geometry_and_threshold_fail_closed() {
        let t = [Target {
            id: "bad".into(),
            bbox: [0., 0., f32::NAN, 1.],
        }];
        assert!(assign(&t, &[], 0.5, 0.05).is_err());
        assert!(assign(&[], &[], 0., 0.05).is_err());
        let huge = [Target {
            id: "overflow".into(),
            bbox: [0., 0., f32::MAX, f32::MAX],
        }];
        assert!(assign(&huge, &[], 0.5, 0.05).is_err());
        assert!(
            assign(
                &[],
                &[Prediction {
                    reference: 1,
                    bbox: [0., 0., 1., 1.]
                }],
                0.5,
                0.05
            )
            .is_err()
        );
    }
}
