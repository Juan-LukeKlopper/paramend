//! Operating-point (threshold) selection from *saved* validation predictions.
//!
//! The frozen contract requires binary threshold selection to use saved
//! validation predictions and a *declared* objective, and forbids using the
//! test split for threshold choice. This module therefore reads only
//! `validation_predictions.json` (plus `predictions.json` for a consistency
//! cross-check) out of an existing run directory. It never retrains, never
//! opens the feature dataset, and never reads a `test` split — the loader in
//! `data.rs` rejects `test` rows (`matches!(s.split, "train" | "validation")`),
//! so no test data can reach this code path even indirectly.
//!
//! Declared conventions (recorded verbatim in every artifact):
//!
//! * Binary only: exactly two classes, positive class is index [`POSITIVE_CLASS`] (1).
//! * Decision rule: a sample is predicted positive when `p(positive) >= threshold`.
//! * Ties: the highest objective value wins; ties resolve to the LOWEST threshold.
//! * Zero denominator: precision is `0.0` when nothing is predicted positive,
//!   recall is `0.0` when the split has no positive sample. This matches
//!   `data::metrics`.
use crate::data::{Predictions, atomic_json, file_hash};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Ordering,
    collections::HashMap,
    fmt, fs,
    path::{Path, PathBuf},
    str::FromStr,
};
/// Version of the persisted operating-point artifact.
pub const SCHEMA_VERSION: u32 = 1;
/// Declared convention: class index of the positive class for the binary case.
pub const POSITIVE_CLASS: usize = 1;
/// Declared convention: class index of the negative class for the binary case.
pub const NEGATIVE_CLASS: usize = 0;
/// Threshold grid resolution: `index / GRID_DIVISIONS` for `index in 0..=GRID_DIVISIONS`.
pub const GRID_DIVISIONS: usize = 1000;
/// Maximum number of curve points persisted before deterministic subsampling.
pub const MAX_CURVE_POINTS: usize = 2048;
/// Declared tie-breaking rule, persisted with the artifact.
pub const TIE_BREAK: &str = "maximise the objective; ties resolve to the LOWEST threshold";
/// Declared zero-denominator rule, persisted with the artifact.
pub const ZERO_DENOMINATOR: &str = "precision=0 when no sample is predicted positive; recall=0 when the split has no positive sample";
/// Declared decision rule, persisted with the artifact.
pub const POSITIVE_PREDICATE: &str = "p(positive) >= threshold";
/// The declared objective of an operating-point selection.
///
/// The set is deliberately closed: an artifact records the chosen objective so
/// it cannot be re-interpreted later without re-running the selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Objective {
    /// Maximise F1 at the positive class.
    #[serde(rename = "max-f1")]
    MaxF1,
    /// Maximise F-beta (`--beta` required, `beta > 0`).
    #[serde(rename = "max-fbeta")]
    MaxFBeta,
    /// Maximise recall subject to `precision >= --min-precision`.
    #[serde(rename = "recall-at-precision")]
    RecallAtPrecision,
    /// Maximise precision subject to `recall >= --min-recall`.
    #[serde(rename = "precision-at-recall")]
    PrecisionAtRecall,
    /// Maximise `tp - cost_fp*fp - cost_fn*fn` (`--cost-fp` and `--cost-fn` required).
    #[serde(rename = "max-utility")]
    MaxUtility,
}
impl Objective {
    /// Every supported objective, in declaration order.
    pub const ALL: [Self; 5] = [
        Self::MaxF1,
        Self::MaxFBeta,
        Self::RecallAtPrecision,
        Self::PrecisionAtRecall,
        Self::MaxUtility,
    ];
    /// The stable kebab-case name used on the CLI and in artifacts.
    pub fn name(self) -> &'static str {
        match self {
            Self::MaxF1 => "max-f1",
            Self::MaxFBeta => "max-fbeta",
            Self::RecallAtPrecision => "recall-at-precision",
            Self::PrecisionAtRecall => "precision-at-recall",
            Self::MaxUtility => "max-utility",
        }
    }
    /// Human-readable description of the required parameters.
    pub fn requirement(self) -> &'static str {
        match self {
            Self::MaxF1 => "none",
            Self::MaxFBeta => "--beta",
            Self::RecallAtPrecision => "--min-precision",
            Self::PrecisionAtRecall => "--min-recall",
            Self::MaxUtility => "--cost-fp and --cost-fn",
        }
    }
    /// All names, comma separated, for error messages.
    pub fn names() -> String {
        Self::ALL
            .iter()
            .map(|o| o.name())
            .collect::<Vec<_>>()
            .join(", ")
    }
}
impl fmt::Display for Objective {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
impl FromStr for Objective {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|o| o.name() == s)
            .with_context(|| {
                format!(
                    "unsupported objective {s:?}; expected one of {}",
                    Self::names()
                )
            })
    }
}
/// Objective parameters. Only the ones the declared objective requires are used;
/// all of them are persisted so the selection can be reproduced exactly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Parameters {
    /// F-beta beta, required by and only used with `max-fbeta`.
    pub beta: Option<f64>,
    /// Precision floor, required by and only used with `recall-at-precision`.
    pub min_precision: Option<f64>,
    /// Recall floor, required by and only used with `precision-at-recall`.
    pub min_recall: Option<f64>,
    /// Cost of one false positive, required by and only used with `max-utility`.
    pub cost_fp: Option<f64>,
    /// Cost of one false negative, required by and only used with `max-utility`.
    pub cost_fn: Option<f64>,
}
impl Parameters {
    /// Names of the parameters this objective actually consumes.
    fn used(self, objective: Objective) -> &'static [&'static str] {
        match objective {
            Objective::MaxF1 => &[],
            Objective::MaxFBeta => &["--beta"],
            Objective::RecallAtPrecision => &["--min-precision"],
            Objective::PrecisionAtRecall => &["--min-recall"],
            Objective::MaxUtility => &["--cost-fp", "--cost-fn"],
        }
    }
    /// Check that every parameter the declared objective requires is present and
    /// valid, and that no parameter it does not consume was supplied.
    ///
    /// Silently ignoring `--min-precision` under `--objective max-f1` would let an
    /// artifact record a constraint the selection never applied, so it is an error.
    pub fn validate(&self, objective: Objective) -> Result<()> {
        for (name, value) in [
            ("--beta", self.beta),
            ("--min-precision", self.min_precision),
            ("--min-recall", self.min_recall),
            ("--cost-fp", self.cost_fp),
            ("--cost-fn", self.cost_fn),
        ] {
            if let Some(value) = value {
                ensure!(
                    value.is_finite(),
                    "objective parameter {name} must be finite"
                );
            }
        }
        for (name, value) in [
            ("--min-precision", self.min_precision),
            ("--min-recall", self.min_recall),
        ] {
            if let Some(value) = value {
                ensure!(
                    (0.0..=1.0).contains(&value),
                    "objective parameter {name} must be in [0,1]"
                );
            }
        }
        for (name, value) in [("--cost-fp", self.cost_fp), ("--cost-fn", self.cost_fn)] {
            if let Some(value) = value {
                ensure!(value >= 0.0, "objective parameter {name} must be >= 0");
            }
        }
        let consumed = self.used(objective);
        let supplied = [
            ("--beta", self.beta.is_some()),
            ("--min-precision", self.min_precision.is_some()),
            ("--min-recall", self.min_recall.is_some()),
            ("--cost-fp", self.cost_fp.is_some()),
            ("--cost-fn", self.cost_fn.is_some()),
        ]
        .into_iter()
        .filter(|(name, present)| *present && !consumed.contains(name))
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
        ensure!(
            supplied.is_empty(),
            "objective {objective} does not use {}; drop it or declare an objective that does",
            supplied.join(", ")
        );
        match objective {
            Objective::MaxF1 => Ok(()),
            Objective::MaxFBeta => {
                let beta = self
                    .beta
                    .with_context(|| "objective max-fbeta requires --beta")?;
                ensure!(
                    beta > 0.0 && beta <= 1e6,
                    "objective parameter --beta must be in (0, 1e6]"
                );
                Ok(())
            }
            Objective::RecallAtPrecision => {
                self.min_precision
                    .with_context(|| "objective recall-at-precision requires --min-precision")?;
                Ok(())
            }
            Objective::PrecisionAtRecall => {
                self.min_recall
                    .with_context(|| "objective precision-at-recall requires --min-recall")?;
                Ok(())
            }
            Objective::MaxUtility => {
                self.cost_fp
                    .with_context(|| "objective max-utility requires --cost-fp")?;
                self.cost_fn
                    .with_context(|| "objective max-utility requires --cost-fn")?;
                Ok(())
            }
        }
    }
}
/// A threshold selection request. Reads only persisted run artifacts.
#[derive(Debug, Clone)]
pub struct Request {
    /// Existing run directory (contains the saved prediction artifacts).
    pub run: PathBuf,
    /// Declared objective, recorded in the artifact.
    pub objective: Objective,
    /// Objective parameters; missing required ones are a typed error.
    pub parameters: Parameters,
    /// Artifact destination. Defaults to `<run>/operating_point.json`.
    pub output: Option<PathBuf>,
    /// Persist at most one curve point per `stride`; the selected point is always kept.
    pub curve_stride: Option<usize>,
}
/// Confusion counts at one threshold, with the metrics derived from them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Point {
    pub threshold: f64,
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    #[serde(rename = "fn")]
    pub fn_: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    /// Present only when `--beta` was declared.
    pub fbeta: Option<f64>,
    /// Present only when both costs were declared.
    pub utility: Option<f64>,
}
/// The threshold grid that was swept.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grid {
    pub divisions: usize,
    pub step: f64,
    pub observed_scores: usize,
    pub thresholds: usize,
    pub min_threshold: f64,
    pub max_threshold: f64,
}
/// The persisted precision/recall curve (full, or a documented subsample).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Curve {
    pub total_points: usize,
    pub stride: usize,
    pub points: Vec<Point>,
}
/// The declared objective as recorded in the artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectiveRecord {
    pub name: Objective,
    pub parameters: Parameters,
    pub required_parameters: String,
    /// Thresholds that satisfied the objective's constraint (all thresholds for
    /// unconstrained objectives).
    pub feasible_thresholds: usize,
}
/// A reference to a consumed artifact, with its content hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub path: String,
    pub sha256: String,
}
/// Result of comparing `predictions.json` rows against `validation_predictions.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossCheck {
    pub matched_samples: usize,
    pub max_absolute_difference: f64,
}
/// The persisted operating-point artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    /// Report schema version.
    pub schema_version: u32,
    /// Identifier of the run this report describes.
    pub run_id: String,
    /// Path to the run directory.
    pub run: String,
    /// The split these numbers were computed on. Never `test` unless the caller sealed it.
    pub source_split: String,
    /// Index of the positive class for a binary operating point.
    pub positive_class: usize,
    /// Index of the negative class.
    pub negative_class: usize,
    /// Class names in index order, when the run was class-aware.
    pub class_names: Option<Vec<String>>,
    /// Number of evaluated samples.
    pub samples: usize,
    /// Number of positive truth examples.
    pub positives: usize,
    /// Number of negative truth examples.
    pub negatives: usize,
    /// The selection objective that produced this operating point.
    pub objective: ObjectiveRecord,
    /// How a positive prediction was defined, recorded so the number can be re-derived.
    pub positive_predicate: String,
    /// How equal-scoring thresholds were resolved. Recorded so the choice is reproducible rather than incidental.
    pub tie_break: String,
    /// What a zero denominator was reported as. Stated rather than left to a silent NaN.
    pub zero_denominator: String,
    /// The threshold grid that was swept.
    pub grid: Grid,
    /// The selected operating point.
    pub selected: Point,
    /// The swept curve, strided as requested.
    pub curve: Curve,
    /// Identity of the saved validation predictions the selection read.
    pub validation_predictions: Artifact,
    /// Identity of the train-split predictions, when the run recorded them.
    pub predictions: Option<Artifact>,
    /// Independent cross-check of the selected point, when one was requested.
    pub cross_check: Option<CrossCheck>,
}
/// Swept curve plus the selected index.
struct Analysis {
    samples: usize,
    positives: usize,
    negatives: usize,
    observed_scores: usize,
    feasible: usize,
    selected: usize,
    points: Vec<Point>,
}
fn read_predictions(path: &Path) -> Result<Predictions> {
    let bytes =
        fs::read(path).with_context(|| format!("read saved predictions {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("parse saved predictions {}", path.display()))
}
/// Validate the saved predictions and return `(labels, positive scores)`.
fn binary(predictions: &Predictions) -> Result<(Vec<usize>, Vec<f64>)> {
    ensure!(
        !predictions.labels.is_empty(),
        "saved predictions are empty"
    );
    ensure!(
        predictions.ids.len() == predictions.labels.len()
            && predictions.probabilities.len() == predictions.labels.len(),
        "saved prediction lengths differ"
    );
    let classes = predictions
        .probabilities
        .first()
        .context("saved predictions are empty")?
        .len();
    ensure!(
        classes == 2,
        "binary threshold selection requires exactly 2 classes; the saved predictions declare \
         {classes}. Multiclass operating-point selection is unsupported, so nothing was selected"
    );
    for (label, row) in predictions.labels.iter().zip(&predictions.probabilities) {
        ensure!(*label < 2, "label {label} out of range for a binary run");
        ensure!(
            row.len() == 2,
            "prediction row width {} differs from the declared 2 classes",
            row.len()
        );
        ensure!(
            row.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)),
            "invalid probability in saved predictions"
        );
        ensure!(
            (row.iter().sum::<f64>() - 1.0).abs() < 1e-5,
            "probabilities do not sum to one in saved predictions"
        );
    }
    Ok((
        predictions.labels.clone(),
        predictions
            .probabilities
            .iter()
            .map(|r| r[POSITIVE_CLASS])
            .collect(),
    ))
}
/// Ascending thresholds: `index / GRID_DIVISIONS` plus every observed positive score.
fn threshold_grid(scores: &[f64], labels: &[usize]) -> Result<Vec<f64>> {
    ensure!(scores.len() == labels.len(), "score/label lengths differ");
    let mut grid = Vec::with_capacity(GRID_DIVISIONS + 1 + scores.len());
    for index in 0..=GRID_DIVISIONS {
        grid.push(index as f64 / GRID_DIVISIONS as f64);
    }
    grid.extend(scores.iter().copied());
    grid.sort_by(|a, b| a.total_cmp(b));
    grid.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    ensure!(
        grid.iter()
            .all(|t| t.is_finite() && (0.0..=1.0).contains(t)),
        "observed scores must be finite probabilities in [0,1]"
    );
    Ok(grid)
}
/// F-beta from precision and recall; zero when the denominator is zero.
fn fbeta(precision: f64, recall: f64, beta: f64) -> f64 {
    let squared = beta * beta;
    let denominator = squared * precision + recall;
    if denominator > 0.0 {
        (1.0 + squared) * precision * recall / denominator
    } else {
        0.0
    }
}
fn point(
    threshold: f64,
    tp: usize,
    fp: usize,
    positives: usize,
    negatives: usize,
    parameters: &Parameters,
) -> Point {
    let total_predicted = tp + fp;
    let precision = if total_predicted > 0 {
        tp as f64 / total_predicted as f64
    } else {
        0.0
    };
    let recall = if positives > 0 {
        tp as f64 / positives as f64
    } else {
        0.0
    };
    let f1 = fbeta(precision, recall, 1.0);
    Point {
        threshold,
        tp,
        fp,
        tn: negatives - fp,
        fn_: positives - tp,
        precision,
        recall,
        f1,
        fbeta: parameters.beta.map(|beta| fbeta(precision, recall, beta)),
        utility: match (parameters.cost_fp, parameters.cost_fn) {
            (Some(cost_fp), Some(cost_fn)) => {
                Some(tp as f64 - cost_fp * fp as f64 - cost_fn * (positives - tp) as f64)
            }
            _ => None,
        },
    }
}
/// Lexicographic "a is strictly better than b" over descending keys.
fn lex_greater(a: &[f64; 3], b: &[f64; 3]) -> bool {
    for (x, y) in a.iter().zip(b.iter()) {
        match x.total_cmp(y) {
            Ordering::Greater => return true,
            Ordering::Less => return false,
            Ordering::Equal => continue,
        }
    }
    false
}
/// Selection key: higher tuple elements win, so `-threshold` encodes the
/// declared "ties resolve to the lowest threshold" rule.
fn rank(objective: Objective, point: &Point) -> [f64; 3] {
    match objective {
        Objective::MaxF1 => [point.f1, -point.threshold, 0.0],
        Objective::MaxFBeta => [
            point.fbeta.unwrap_or(f64::NEG_INFINITY),
            -point.threshold,
            0.0,
        ],
        Objective::MaxUtility => [
            point.utility.unwrap_or(f64::NEG_INFINITY),
            -point.threshold,
            0.0,
        ],
        Objective::RecallAtPrecision => [point.recall, point.precision, -point.threshold],
        Objective::PrecisionAtRecall => [point.precision, point.recall, -point.threshold],
    }
}
fn feasible(objective: Objective, parameters: &Parameters, point: &Point) -> bool {
    match objective {
        Objective::MaxF1 | Objective::MaxFBeta | Objective::MaxUtility => true,
        Objective::RecallAtPrecision => parameters
            .min_precision
            .is_none_or(|min| point.precision >= min),
        Objective::PrecisionAtRecall => parameters.min_recall.is_none_or(|min| point.recall >= min),
    }
}
/// Sweep the full grid and select one threshold by the declared objective.
fn analyse(
    predictions: &Predictions,
    objective: Objective,
    parameters: &Parameters,
) -> Result<Analysis> {
    parameters.validate(objective)?;
    let (labels, scores) = binary(predictions)?;
    let positives = labels.iter().filter(|l| **l == POSITIVE_CLASS).count();
    let negatives = labels.len() - positives;
    let thresholds = threshold_grid(&scores, &labels)?;
    // Ascending scores with suffix counts let each threshold be evaluated in
    // O(log n) without re-scanning the split.
    let mut ordered: Vec<(f64, bool)> = scores
        .iter()
        .copied()
        .zip(labels.iter().map(|l| *l == POSITIVE_CLASS))
        .collect();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut suffix_positive = vec![0usize; ordered.len() + 1];
    let mut suffix_negative = vec![0usize; ordered.len() + 1];
    for index in (0..ordered.len()).rev() {
        let (_, positive) = ordered[index];
        suffix_positive[index] = suffix_positive[index + 1] + usize::from(positive);
        suffix_negative[index] = suffix_negative[index + 1] + usize::from(!positive);
    }
    let mut points = Vec::with_capacity(thresholds.len());
    let mut selected: Option<(usize, [f64; 3])> = None;
    let mut feasible_count = 0;
    for (index, threshold) in thresholds.iter().copied().enumerate() {
        let first = ordered.partition_point(|(score, _)| *score < threshold);
        let point = point(
            threshold,
            suffix_positive[first],
            suffix_negative[first],
            positives,
            negatives,
            parameters,
        );
        if feasible(objective, parameters, &point) {
            feasible_count += 1;
            let key = rank(objective, &point);
            let replace = match &selected {
                None => true,
                Some((_, current)) => lex_greater(&key, current),
            };
            if replace {
                selected = Some((index, key));
            }
        }
        points.push(point);
    }
    let (selected, _) = selected.with_context(|| match objective {
        Objective::MaxF1 | Objective::MaxFBeta | Objective::MaxUtility => {
            format!("no threshold could be evaluated for objective {objective}")
        }
        Objective::RecallAtPrecision => format!(
            "no threshold satisfies --min-precision {}; the sweep produced {} thresholds",
            parameters
                .min_precision
                .map(|v| v.to_string())
                .unwrap_or_else(|| "?".into()),
            thresholds.len()
        ),
        Objective::PrecisionAtRecall => format!(
            "no threshold satisfies --min-recall {}; the sweep produced {} thresholds",
            parameters
                .min_recall
                .map(|v| v.to_string())
                .unwrap_or_else(|| "?".into()),
            thresholds.len()
        ),
    })?;
    Ok(Analysis {
        samples: labels.len(),
        positives,
        negatives,
        observed_scores: scores.len(),
        feasible: feasible_count,
        selected,
        points,
    })
}
/// Deterministic subsample of the curve that always keeps the selected point.
fn subsample(points: &[Point], selected: usize, stride: usize) -> Vec<Point> {
    let stride = stride.max(1);
    if stride == 1 {
        return points.to_vec();
    }
    let mut indices: Vec<usize> = (0..points.len()).step_by(stride).collect();
    if let Some(last) = points.len().checked_sub(1)
        && indices.last() != Some(&last)
    {
        indices.push(last);
    }
    if !indices.contains(&selected) {
        indices.push(selected);
        indices.sort_unstable();
    }
    indices.into_iter().map(|i| points[i].clone()).collect()
}
fn classes(run: &Path) -> Option<Vec<String>> {
    let bytes = fs::read(run.join("environment.json")).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let classes = serde_json::from_value(value.get("classes")?.clone()).ok()?;
    Some(classes)
}
/// Compare `predictions.json` rows against the saved validation rows.
fn cross_check(validation: &Predictions, all: &Predictions) -> Result<CrossCheck> {
    let index: HashMap<&str, usize> = all
        .ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();
    let mut matched = 0;
    let mut maximum = 0.0f64;
    for (i, id) in validation.ids.iter().enumerate() {
        let Some(j) = index.get(id.as_str()).copied() else {
            continue;
        };
        ensure!(
            all.labels[j] == validation.labels[i],
            "predictions.json label differs from validation_predictions.json for sample {id}"
        );
        let expected = validation
            .probabilities
            .get(i)
            .context("validation prediction width")?;
        let actual = all.probabilities.get(j).context("all predictions width")?;
        ensure!(
            expected.len() == actual.len(),
            "prediction width differs between artifacts for sample {id}"
        );
        for (a, b) in expected.iter().zip(actual) {
            maximum = maximum.max((a - b).abs());
        }
        matched += 1;
    }
    ensure!(
        matched > 0,
        "predictions.json shares no sample IDs with validation_predictions.json"
    );
    ensure!(
        maximum <= 1e-6,
        "predictions.json and validation_predictions.json disagree on the validation split \
         (max absolute difference {maximum:.3e})"
    );
    Ok(CrossCheck {
        matched_samples: matched,
        max_absolute_difference: maximum,
    })
}
/// Select an operating point from saved validation predictions and persist it.
pub fn select(request: Request) -> Result<Report> {
    request.parameters.validate(request.objective)?;
    let validation_path = request.run.join("validation_predictions.json");
    let all_path = request.run.join("predictions.json");
    let validation = read_predictions(&validation_path)?;
    let analysis = analyse(&validation, request.objective, &request.parameters)?;
    let (all_artifact, cross_checked) = if all_path.is_file() {
        let all = read_predictions(&all_path)?;
        let checked = cross_check(&validation, &all)?;
        (Some(all), Some(checked))
    } else {
        (None, None)
    };
    let run_id = request
        .run
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| format!("run directory {} has no name", request.run.display()))?
        .to_owned();
    let thresholds = analysis.points.len();
    let stride = request
        .curve_stride
        .unwrap_or_else(|| thresholds.div_ceil(MAX_CURVE_POINTS).max(1));
    let selected_point = analysis
        .points
        .get(analysis.selected)
        .context("selected threshold index is out of range")?
        .clone();
    let report = Report {
        schema_version: SCHEMA_VERSION,
        run_id,
        run: request.run.display().to_string(),
        source_split: "validation".into(),
        positive_class: POSITIVE_CLASS,
        negative_class: NEGATIVE_CLASS,
        class_names: classes(&request.run),
        samples: analysis.samples,
        positives: analysis.positives,
        negatives: analysis.negatives,
        objective: ObjectiveRecord {
            name: request.objective,
            parameters: request.parameters,
            required_parameters: request.objective.requirement().into(),
            feasible_thresholds: analysis.feasible,
        },
        positive_predicate: POSITIVE_PREDICATE.into(),
        tie_break: TIE_BREAK.into(),
        zero_denominator: ZERO_DENOMINATOR.into(),
        grid: Grid {
            divisions: GRID_DIVISIONS,
            step: 1.0 / GRID_DIVISIONS as f64,
            observed_scores: analysis.observed_scores,
            thresholds,
            min_threshold: analysis
                .points
                .first()
                .map(|p| p.threshold)
                .context("empty threshold grid")?,
            max_threshold: analysis
                .points
                .last()
                .map(|p| p.threshold)
                .context("empty threshold grid")?,
        },
        selected: selected_point,
        curve: Curve {
            total_points: thresholds,
            stride,
            points: subsample(&analysis.points, analysis.selected, stride),
        },
        validation_predictions: Artifact {
            path: validation_path.display().to_string(),
            sha256: file_hash(&validation_path)?,
        },
        predictions: match &all_artifact {
            Some(_) => Some(Artifact {
                path: all_path.display().to_string(),
                sha256: file_hash(&all_path)?,
            }),
            None => None,
        },
        cross_check: cross_checked,
    };
    let output = request
        .output
        .unwrap_or_else(|| request.run.join("operating_point.json"));
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
    }
    atomic_json(&output, &report)
        .with_context(|| format!("write operating point {}", output.display()))?;
    Ok(report)
}
/// Reject objectives that do not declare the parameters they require.
pub fn validate_objective(objective: Objective, parameters: &Parameters) -> Result<()> {
    parameters.validate(objective)
}
/// The supported objective names, for CLI help and error messages.
pub fn objective_names() -> String {
    Objective::names()
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    fn scratch(name: &str) -> PathBuf {
        let unique = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        std::env::var_os("COMMANDCODE_SCRATCHPAD")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join(format!(
                "paramend-threshold-{name}-{}-{unique}",
                std::process::id()
            ))
    }
    /// 2 positives and 2 negatives per class pair, with one F1 plateau:
    ///
    /// | p(positive) | label |
    /// |-------------|-------|
    /// | 0.90        | 1     |
    /// | 0.40        | 0     |
    /// | 0.35        | 1     |
    /// | 0.20        | 0     |
    ///
    /// F1 is 0.8 for every threshold in (0.20, 0.35], which is what the
    /// tie-breaking test exploits.
    fn fixture() -> Predictions {
        Predictions {
            ids: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            labels: vec![1, 0, 1, 0],
            probabilities: vec![
                vec![0.1, 0.9],
                vec![0.6, 0.4],
                vec![0.65, 0.35],
                vec![0.8, 0.2],
            ],
        }
    }
    /// One positive ranked below the only negative, so no threshold reaches
    /// precision above 0.5: every feasible cut predicts the false positive too.
    fn ranked_below_fixture() -> Predictions {
        Predictions {
            ids: vec!["a".into(), "b".into()],
            labels: vec![1, 0],
            probabilities: vec![vec![0.7, 0.3], vec![0.2, 0.8]],
        }
    }
    /// 10 positives, 2 negatives interleaved, so F1 and utility disagree.
    fn utility_fixture() -> Predictions {
        let positives = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.2, 0.15];
        let negatives = [0.5, 0.45];
        let mut scores = positives.to_vec();
        scores.extend(negatives);
        let labels = std::iter::repeat_n(1usize, positives.len())
            .chain(std::iter::repeat_n(0usize, negatives.len()))
            .collect();
        Predictions {
            ids: (0..scores.len()).map(|i| format!("sample-{i}")).collect(),
            labels,
            probabilities: scores.iter().map(|s| vec![1.0 - s, *s]).collect(),
        }
    }
    fn point_at(points: &[Point], threshold: f64) -> Result<&Point> {
        points
            .iter()
            .find(|p| (p.threshold - threshold).abs() < 1e-12)
            .with_context(|| format!("no swept threshold {threshold}"))
    }
    #[test]
    fn binary_point_math_is_hand_computed() -> Result<()> {
        // Each parameter is supplied only to the objective that consumes it: the
        // validator rejects an unconsumed parameter so the artifact cannot record a
        // constraint the selection never applied.
        let counts = analyse(&fixture(), Objective::MaxF1, &Parameters::default())?;
        let at = point_at(&counts.points, 0.5)?;
        assert_eq!((at.tp, at.fp, at.tn, at.fn_), (1, 0, 2, 1));
        assert!((at.precision - 1.0).abs() < 1e-12);
        assert!((at.recall - 0.5).abs() < 1e-12);
        assert!((at.f1 - 2.0 / 3.0).abs() < 1e-12);
        assert!(at.fbeta.is_none() && at.utility.is_none());
        // beta = 2: (1+4)*1*0.5 / (4*1 + 0.5) = 0.5555...
        let wide = analyse(
            &fixture(),
            Objective::MaxFBeta,
            &Parameters {
                beta: Some(2.0),
                ..Parameters::default()
            },
        )?;
        let at = point_at(&wide.points, 0.5)?;
        assert!((at.fbeta.context("beta")? - 0.555_555_555_555_555_6).abs() < 1e-12);
        // beta = 0.5: 1.25*1*0.5 / (0.25*1 + 0.5) = 0.8333...
        let strict = analyse(
            &fixture(),
            Objective::MaxFBeta,
            &Parameters {
                beta: Some(0.5),
                ..Parameters::default()
            },
        )?;
        let beta = point_at(&strict.points, 0.5)?.fbeta.context("fbeta")?;
        assert!((beta - 0.833_333_333_333_333_4).abs() < 1e-12);
        // tp - 2*fp - 3*fn = 1 - 0 - 3 = -2
        let utility = analyse(
            &fixture(),
            Objective::MaxUtility,
            &Parameters {
                cost_fp: Some(2.0),
                cost_fn: Some(3.0),
                ..Parameters::default()
            },
        )?;
        let at = point_at(&utility.points, 0.5)?;
        assert!((at.utility.context("utility")? + 2.0).abs() < 1e-12);
        Ok(())
    }
    #[test]
    fn max_f1_resolves_ties_to_lowest_threshold() -> Result<()> {
        // F1 is 0.8 for every threshold in (0.2, 0.35]; the declared tie-break
        // must return the lowest one, 0.201, not 0.35 and not 0.2.
        let analysis = analyse(&fixture(), Objective::MaxF1, &Parameters::default())?;
        let selected = analysis.points.get(analysis.selected).context("selected")?;
        assert!((selected.threshold - 0.201).abs() < 1e-12, "{selected:?}");
        assert!((selected.f1 - 0.8).abs() < 1e-12);
        let tied = analysis
            .points
            .iter()
            .filter(|p| (p.f1 - 0.8).abs() < 1e-12)
            .count();
        assert!(tied > 1, "expected several tied thresholds, got {tied}");
        let lowest = analysis
            .points
            .iter()
            .filter(|p| (p.f1 - selected.f1).abs() < 1e-12)
            .map(|p| p.threshold)
            .fold(f64::INFINITY, f64::min);
        assert!((selected.threshold - lowest).abs() < 1e-12);
        Ok(())
    }
    #[test]
    fn max_utility_differs_from_max_f1() -> Result<()> {
        let parameters = Parameters {
            cost_fp: Some(3.0),
            cost_fn: Some(1.0),
            ..Parameters::default()
        };
        let utility = analyse(&utility_fixture(), Objective::MaxUtility, &parameters)?;
        let selected = utility.points.get(utility.selected).context("selected")?;
        assert!((selected.threshold - 0.501).abs() < 1e-12, "{selected:?}");
        assert_eq!(
            (selected.tp, selected.fp, selected.tn, selected.fn_),
            (8, 0, 2, 2)
        );
        assert!((selected.utility.context("utility")? - 6.0).abs() < 1e-12);
        // Comparing against max-f1 needs a clean parameter set: the objective must
        // not carry costs it does not consume.
        let f1 = analyse(&utility_fixture(), Objective::MaxF1, &Parameters::default())?;
        let best = f1.points.get(f1.selected).context("selected")?;
        assert!((best.threshold - 0.0).abs() < 1e-12, "{best:?}");
        // Predicting every row positive gives precision 10/12 and recall 1,
        // so F1 = 2*(10/12)/(10/12 + 1) = 10/11.
        assert!((best.f1 - 10.0 / 11.0).abs() < 1e-12, "{best:?}");
        Ok(())
    }
    #[test]
    fn constrained_objectives_are_hand_computed() -> Result<()> {
        let recall = analyse(
            &utility_fixture(),
            Objective::RecallAtPrecision,
            &Parameters {
                min_precision: Some(1.0),
                ..Parameters::default()
            },
        )?;
        let selected = recall.points.get(recall.selected).context("selected")?;
        assert!((selected.threshold - 0.501).abs() < 1e-12, "{selected:?}");
        assert!((selected.precision - 1.0).abs() < 1e-12);
        assert!((selected.recall - 0.8).abs() < 1e-12);
        let precision = analyse(
            &utility_fixture(),
            Objective::PrecisionAtRecall,
            &Parameters {
                min_recall: Some(1.0),
                ..Parameters::default()
            },
        )?;
        let selected = precision
            .points
            .get(precision.selected)
            .context("selected")?;
        assert!((selected.threshold - 0.0).abs() < 1e-12, "{selected:?}");
        assert!((selected.precision - 10.0 / 12.0).abs() < 1e-12);
        assert!((selected.recall - 1.0).abs() < 1e-12);
        let unreachable = analyse(
            &ranked_below_fixture(),
            Objective::RecallAtPrecision,
            &Parameters {
                min_precision: Some(0.75),
                ..Parameters::default()
            },
        );
        // The only positive scores below the best negative, so every threshold
        // predicts at least one false positive: precision can never exceed 0.5.
        let error = unreachable
            .err()
            .context("expected an infeasible constraint")?;
        assert!(
            format!("{error:#}").contains("min-precision"),
            "unexpected error: {error:#}"
        );
        let none = analyse(
            &utility_fixture(),
            Objective::PrecisionAtRecall,
            &Parameters {
                min_recall: Some(1.1),
                ..Parameters::default()
            },
        );
        let error = none.err().context("expected an infeasible constraint")?;
        assert!(
            format!("{error:#}").contains("min-recall"),
            "unexpected error: {error:#}"
        );
        Ok(())
    }
    #[test]
    fn missing_parameters_are_typed_errors() {
        let cases = [
            (
                Objective::MaxFBeta,
                Parameters::default(),
                "requires --beta",
            ),
            (
                Objective::RecallAtPrecision,
                Parameters::default(),
                "requires --min-precision",
            ),
            (
                Objective::PrecisionAtRecall,
                Parameters::default(),
                "requires --min-recall",
            ),
            (
                Objective::MaxUtility,
                Parameters {
                    cost_fp: Some(1.0),
                    ..Parameters::default()
                },
                "requires --cost-fn",
            ),
            (
                Objective::MaxUtility,
                Parameters::default(),
                "requires --cost-fp",
            ),
        ];
        for (objective, parameters, expected) in cases {
            match analyse(&fixture(), objective, &parameters) {
                Err(error) => {
                    let rendered = format!("{error:#}");
                    assert!(rendered.contains(expected), "{objective}: {rendered}");
                }
                Ok(_) => panic!("objective {objective} must reject a missing parameter"),
            }
        }
    }
    #[test]
    fn invalid_parameters_are_rejected() {
        let cases = [
            (
                Objective::MaxFBeta,
                Parameters {
                    beta: Some(0.0),
                    ..Parameters::default()
                },
                "--beta",
            ),
            (
                Objective::MaxFBeta,
                Parameters {
                    beta: Some(f64::NAN),
                    ..Parameters::default()
                },
                "finite",
            ),
            (
                Objective::RecallAtPrecision,
                Parameters {
                    min_precision: Some(1.5),
                    ..Parameters::default()
                },
                "[0,1]",
            ),
            (
                Objective::PrecisionAtRecall,
                Parameters {
                    min_recall: Some(-0.5),
                    ..Parameters::default()
                },
                "[0,1]",
            ),
            (
                Objective::MaxUtility,
                Parameters {
                    cost_fp: Some(1.0),
                    cost_fn: Some(-1.0),
                    ..Parameters::default()
                },
                ">= 0",
            ),
        ];
        for (objective, parameters, expected) in cases {
            match validate_objective(objective, &parameters) {
                Err(error) => assert!(
                    format!("{error:#}").contains(expected),
                    "{objective}: {error:#}"
                ),
                Ok(()) => panic!("{objective} must reject {parameters:?}"),
            }
        }
    }
    #[test]
    fn parameters_the_objective_ignores_are_rejected() {
        // Recording a constraint the selection never applied would make the
        // artifact a lie, so an unconsumed parameter is an error.
        let cases = [
            (
                Objective::MaxF1,
                Parameters {
                    min_precision: Some(0.9),
                    ..Parameters::default()
                },
            ),
            (
                Objective::MaxF1,
                Parameters {
                    beta: Some(2.0),
                    ..Parameters::default()
                },
            ),
            (
                Objective::RecallAtPrecision,
                Parameters {
                    min_precision: Some(0.9),
                    cost_fp: Some(1.0),
                    ..Parameters::default()
                },
            ),
        ];
        for (objective, parameters) in cases {
            match validate_objective(objective, &parameters) {
                Err(error) => assert!(
                    format!("{error:#}").contains("does not use"),
                    "{objective}: {error:#}"
                ),
                Ok(()) => panic!("{objective} must reject an unconsumed parameter"),
            }
        }
        assert!(validate_objective(Objective::MaxF1, &Parameters::default()).is_ok());
        assert!(
            validate_objective(
                Objective::RecallAtPrecision,
                &Parameters {
                    min_precision: Some(0.9),
                    min_recall: Some(0.5),
                    ..Parameters::default()
                }
            )
            .is_err(),
            "min-recall is not consumed by recall-at-precision"
        );
    }
    #[test]
    fn multiclass_is_rejected() {
        let predictions = Predictions {
            ids: vec!["a".into(), "b".into()],
            labels: vec![0, 2],
            probabilities: vec![vec![0.6, 0.3, 0.1], vec![0.1, 0.2, 0.7]],
        };
        match analyse(&predictions, Objective::MaxF1, &Parameters::default()) {
            Err(error) => {
                let rendered = format!("{error:#}");
                assert!(rendered.contains("exactly 2 classes"), "{rendered}");
                assert!(rendered.contains("Multiclass"), "{rendered}");
            }
            Ok(_) => panic!("multiclass predictions must be rejected"),
        }
    }
    #[test]
    fn selection_is_deterministic() -> Result<()> {
        let parameters = Parameters {
            beta: Some(1.5),
            ..Parameters::default()
        };
        let first = analyse(&fixture(), Objective::MaxFBeta, &parameters)?;
        let second = analyse(&fixture(), Objective::MaxFBeta, &parameters)?;
        let a = first.points.get(first.selected).context("selected")?;
        let b = second.points.get(second.selected).context("selected")?;
        assert_eq!(a.threshold.to_bits(), b.threshold.to_bits());
        assert_eq!(first.points.len(), second.points.len());
        Ok(())
    }
    #[test]
    fn report_is_persisted_and_round_trips() -> Result<()> {
        let run = scratch("threshold-run");
        fs::create_dir_all(&run)?;
        atomic_json(&run.join("validation_predictions.json"), &fixture())?;
        let all = Predictions {
            ids: vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()],
            labels: vec![1, 0, 1, 0, 1],
            probabilities: vec![
                vec![0.1, 0.9],
                vec![0.6, 0.4],
                vec![0.65, 0.35],
                vec![0.8, 0.2],
                vec![0.3, 0.7],
            ],
        };
        atomic_json(&run.join("predictions.json"), &all)?;
        let output = run.join("nested").join("operating_point.json");
        let report = select(Request {
            run: run.clone(),
            objective: Objective::MaxF1,
            parameters: Parameters::default(),
            output: Some(output.clone()),
            curve_stride: None,
        })?;
        let persisted: Report = serde_json::from_slice(&fs::read(&output)?)?;
        assert_eq!(persisted.schema_version, SCHEMA_VERSION);
        assert_eq!(
            persisted.selected.threshold.to_bits(),
            report.selected.threshold.to_bits()
        );
        assert_eq!(persisted.objective.name, Objective::MaxF1);
        assert_eq!(persisted.source_split, "validation");
        assert_eq!(persisted.positive_class, POSITIVE_CLASS);
        assert_eq!(
            persisted
                .cross_check
                .as_ref()
                .context("cross check")?
                .matched_samples,
            4
        );
        assert!(!persisted.curve.points.is_empty());
        assert!(
            persisted
                .curve
                .points
                .iter()
                .any(|p| (p.threshold - persisted.selected.threshold).abs() < 1e-12)
        );
        assert!(output.is_file());
        fs::remove_dir_all(&run).ok();
        Ok(())
    }
    #[test]
    fn inconsistent_predictions_are_rejected() -> Result<()> {
        let run = scratch("threshold-inconsistent");
        fs::create_dir_all(&run)?;
        atomic_json(&run.join("validation_predictions.json"), &fixture())?;
        let mut all = fixture();
        all.probabilities[0] = vec![0.4, 0.6];
        atomic_json(&run.join("predictions.json"), &all)?;
        let error = select(Request {
            run: run.clone(),
            objective: Objective::MaxF1,
            parameters: Parameters::default(),
            output: Some(run.join("operating_point.json")),
            curve_stride: Some(4),
        })
        .err()
        .context("inconsistent artifacts must be rejected")?;
        assert!(format!("{error:#}").contains("disagree"), "{error:#}");
        fs::remove_dir_all(&run).ok();
        Ok(())
    }
    #[test]
    fn objective_names_round_trip() -> Result<()> {
        for objective in Objective::ALL {
            assert_eq!(objective.name().parse::<Objective>().ok(), Some(objective));
            let rendered = serde_json::to_string(&objective)?;
            assert_eq!(
                serde_json::from_str::<Objective>(&rendered).ok(),
                Some(objective),
                "artifact spelling must round trip: {rendered}"
            );
        }
        assert!("max-accuracy".parse::<Objective>().is_err());
        assert!(objective_names().contains("max-utility"));
        Ok(())
    }
    #[test]
    fn subsample_keeps_the_selected_point() {
        let points: Vec<Point> = (0..100)
            .map(|i| Point {
                threshold: i as f64 / 100.0,
                tp: 0,
                fp: 0,
                tn: 0,
                fn_: 0,
                precision: 0.0,
                recall: 0.0,
                f1: 0.0,
                fbeta: None,
                utility: None,
            })
            .collect();
        let kept = subsample(&points, 37, 10);
        assert!(kept.iter().any(|p| (p.threshold - 0.37).abs() < 1e-12));
        assert!(kept.iter().any(|p| (p.threshold - 0.99).abs() < 1e-12));
        assert_eq!(subsample(&points, 5, 1).len(), 100);
    }
}
