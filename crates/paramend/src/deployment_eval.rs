//! Matched dense and original-format compact box evaluation.
//!
//! Compact inference uses the maintained packed visual source and encoder. Only
//! each operator's weight scratch and the small neck are decoded. This is not a
//! reconstructed dense checkpoint. The policy records canvas and proposal rules;
//! the original complete `describe` interface remains a separate 512-pixel policy.
use crate::{
    compact::VisualWeights,
    detection::{self, BoxKind, DetectedBox},
    detection_metrics,
    encoder::{Encoder, TrainableGroups, spatial_mask},
    neck,
    pipeline::Frame,
    training,
};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
type B = NdArray<f32>;

/// A hash-bound model source. Adapted compact archives require a composition receipt.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSource {
    /// `dense` or `compact`; both execute CPU FP32 activations.
    pub kind: String,
    /// Full dense checkpoint or original-format compact archive.
    pub path: PathBuf,
    /// Required file SHA-256.
    pub sha256: String,
    /// Existing selected-record export receipt for an adapted compact source.
    pub composition: Option<PathBuf>,
}

/// Explicit, common box postprocessing for both model sources.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// Canvas side: 64, 128, 256 or 512.
    pub canvas: usize,
    /// `object` or `text`; no external region classifier is used.
    pub task: String,
    /// `valid` matches training; `grounded` matches complete perception at 512.
    pub decoder: String,
    /// Minimum proposal score. Zero preserves the complete AP ranking.
    pub confidence: f32,
    /// Nonmaximum suppression IoU.
    pub nms_iou: f32,
    /// Optional post-NMS budget. None preserves all proposals.
    pub max_predictions: Option<usize>,
    /// Retain raw head, E, S16 and S8 arrays for independent bridge checks.
    pub retain_arrays: bool,
}
impl Policy {
    /// Reject unsupported geometry, tasks, decoders and nonfinite thresholds.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            [64, 128, 256, 512].contains(&self.canvas),
            "unsupported canvas"
        );
        ensure!(
            ["object", "text"].contains(&self.task.as_str()),
            "unsupported box task"
        );
        ensure!(
            ["valid", "grounded"].contains(&self.decoder.as_str()),
            "unsupported decoder"
        );
        ensure!(
            self.decoder != "grounded" || self.canvas == 512,
            "grounded policy requires canvas512"
        );
        ensure!(
            [self.confidence, self.nms_iou]
                .iter()
                .all(|x| x.is_finite() && (0.0..=1.0).contains(x)),
            "invalid proposal threshold"
        );
        ensure!(
            self.max_predictions.is_none_or(|n| n > 0 && n <= 4096),
            "invalid proposal budget"
        );
        Ok(())
    }
    fn kind(&self) -> BoxKind {
        if self.task == "text" {
            BoxKind::Text
        } else {
            BoxKind::Object
        }
    }
}

/// One source's inference with the same public operator graph and box policy.
pub struct BoxModel {
    encoder: Encoder<B>,
    neck: neck::NeckParams<B>,
}
fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
fn file_hash(path: &Path) -> Result<String> {
    Ok(digest(&fs::read(path)?))
}
fn values<const D: usize>(t: Tensor<B, D>) -> Result<Vec<f32>> {
    let data = t.into_data();
    let out = data.as_slice::<f32>()?.to_vec();
    ensure!(out.iter().all(|x| x.is_finite()), "nonfinite model output");
    Ok(out)
}
fn array_hash(x: &[f32]) -> String {
    let mut h = Sha256::new();
    for v in x {
        h.update(v.to_le_bytes());
    }
    hex::encode(h.finalize())
}
impl BoxModel {
    /// Load and verify the source before constructing any operator.
    ///
    /// # Errors
    /// Rejects wrong hashes, unsupported sources and invalid composition ownership.
    pub fn load(source: &ModelSource) -> Result<Self> {
        ensure!(
            file_hash(&source.path)? == source.sha256,
            "model source hash mismatch"
        );
        let device = Default::default();
        if source.kind == "dense" {
            ensure!(
                source.composition.is_none(),
                "dense source cannot have compact receipt"
            );
            Ok(Self {
                encoder: Encoder::from_checkpoint(
                    &source.path,
                    &device,
                    TrainableGroups::default(),
                )?,
                neck: neck::NeckParams::from_checkpoint(&source.path, &device)?,
            })
        } else {
            ensure!(source.kind == "compact", "unsupported model source");
            let bytes: Arc<[u8]> = fs::read(&source.path)?.into();
            let visual = if let Some(receipt) = &source.composition {
                let proof: serde_json::Value = serde_json::from_slice(&fs::read(receipt)?)?;
                ensure!(
                    proof["schema_version"] == 1
                        && (proof["kind"].is_null() || proof["kind"] == "composition"),
                    "invalid compact composition receipt"
                );
                ensure!(
                    proof["adapted_archive_sha256"] == source.sha256,
                    "composition hash mismatch"
                );
                let original = Path::new(
                    proof["origin_archive"]
                        .as_str()
                        .context("composition base absent")?,
                );
                ensure!(
                    proof["origin_archive_sha256"] == file_hash(original)?,
                    "composition base receipt hash mismatch"
                );
                let changed: Vec<usize> = serde_json::from_value(proof["changed_records"].clone())?;
                VisualWeights::composed(bytes, &fs::read(original)?, &changed)?
            } else {
                VisualWeights::new(bytes)?
            };
            let visual = Arc::new(visual);
            let neck = neck::NeckParams::from_bytes(
                &visual.component(
                    neck::parameter_shapes()
                        .into_iter()
                        .map(|(n, s)| (n.into(), s)),
                )?,
                &device,
            )?;
            Ok(Self {
                encoder: Encoder::from_compact(visual, &device)?,
                neck,
            })
        }
    }

    /// Execute actual selected source values, then restore boxes to original pixels.
    ///
    /// # Errors
    /// Rejects unsupported policies, invalid RGB geometry and nonfinite outputs.
    pub fn infer(&self, rgb: &[u8], size: [usize; 2], policy: &Policy) -> Result<ImageOutput> {
        policy.validate()?;
        let p = crate::pipeline::letterbox_at(policy.canvas, rgb, size)?;
        let frame = p.frame;
        let device = Default::default();
        let (e, s16, s8) = self.encoder.forward_dense(
            Tensor::from_data(TensorData::new(p.data, p.shape), &device),
            frame.extent[1],
            frame.extent[0],
        )?;
        let shapes = json!({"e":e.dims(),"s16":s16.dims(),"s8":s8.dims()});
        let arrays = if policy.retain_arrays {
            Some(
                json!({"e":values(e.clone())?,"s16":values(s16.clone())?,"s8":values(s8.clone())?}),
            )
        } else {
            None
        };
        let d = neck::neck(
            e,
            s16,
            s8,
            spatial_mask(
                policy.canvas,
                policy.canvas,
                frame.extent[1],
                frame.extent[0],
                16,
                &device,
            ),
            spatial_mask(
                policy.canvas,
                policy.canvas,
                frame.extent[1],
                frame.extent[0],
                8,
                &device,
            ),
            &self.neck,
        )?;
        let raw = neck::head(d, &self.neck)?;
        let raw_shape = raw.dims();
        let raw_values = values(raw.clone())?;
        let valid = [frame.extent[1].div_ceil(8), frame.extent[0].div_ceil(8)];
        let pred = if policy.decoder == "grounded" {
            detection::decode_grounded(
                raw,
                policy.confidence,
                policy.nms_iou,
                [
                    frame.extent[1] as f32 / policy.canvas as f32,
                    frame.extent[0] as f32 / policy.canvas as f32,
                ],
                policy.kind(),
            )?
        } else if policy.kind() == BoxKind::Object {
            detection::decode_objects(raw, policy.confidence, policy.nms_iou, valid)?
        } else {
            detection::decode_text(raw, policy.confidence, policy.nms_iou, valid)?
        };
        let mut pred = pred
            .into_iter()
            .filter(|b| !frame.in_padding(b.canvas_box))
            .filter(|b| {
                let x = frame.restore(b.canvas_box);
                x[2] > x[0] && x[3] > x[1]
            })
            .collect::<Vec<_>>();
        if let Some(limit) = policy.max_predictions {
            pred.truncate(limit);
        }
        let boxes = pred
            .iter()
            .map(|b| detection_metrics::Object {
                bbox: frame.restore(b.canvas_box),
                class_id: 0,
                score: b.score,
            })
            .collect();
        Ok(ImageOutput {
            size,
            extent: frame.extent,
            boxes,
            canvas_predictions: pred,
            raw_shape,
            raw_sha256: array_hash(&raw_values),
            raw: policy.retain_arrays.then_some(raw_values),
            feature_shapes: shapes,
            features: arrays,
        })
    }
}

/// Restored proposals plus optional independently rescorable operator arrays.
#[derive(Debug, Serialize, Deserialize)]
pub struct ImageOutput {
    /// Original `[width,height]`.
    pub size: [usize; 2],
    /// Valid letterbox `[width,height]`.
    pub extent: [usize; 2],
    /// Half-open original-pixel proposals.
    pub boxes: Vec<detection_metrics::Object>,
    /// Unclipped canvas fractions for historical mean-image AP.
    pub canvas_predictions: Vec<DetectedBox>,
    /// Raw `[batch,height,width,channels]`.
    pub raw_shape: [usize; 4],
    /// SHA-256 over little-endian raw f32 values.
    pub raw_sha256: String,
    /// Optional raw head values.
    pub raw: Option<Vec<f32>>,
    /// Shapes of frozen feature outputs.
    pub feature_shapes: serde_json::Value,
    /// Optional frozen E, S16 and S8 values.
    pub features: Option<serde_json::Value>,
}

/// A frozen, hash-bound evaluation request. Relative paths resolve at process cwd.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Must be 1.
    pub schema_version: u32,
    /// Source model identity and compact ownership receipt.
    pub source: ModelSource,
    /// Root containing relative manifest image paths.
    pub dataset_root: PathBuf,
    /// Existing maintained training-manifest schema.
    pub manifest: PathBuf,
    /// Required manifest bytes hash.
    pub manifest_sha256: String,
    /// Explicit `train` or `validation` only. Sealed splits are unsupported.
    pub split: String,
    /// Shared inference and decoding settings.
    pub policy: Policy,
    /// New output directory; creation is exclusive.
    pub output: PathBuf,
}

/// Execute and save per-parent results through maintained detection scorers.
///
/// # Errors
/// Fails on malformed config, missing/wrong assets, sealed split or existing output.
/// No sealed image is opened. An error leaves partial evidence in its new directory.
pub fn run(config: &Config) -> Result<()> {
    ensure!(config.schema_version == 1, "unsupported evaluation schema");
    ensure!(
        ["train", "validation"].contains(&config.split.as_str()),
        "sealed or unsupported evaluation split"
    );
    config.policy.validate()?;
    ensure!(
        file_hash(&config.manifest)? == config.manifest_sha256,
        "manifest hash mismatch"
    );
    // Reuse maintained metadata/split/hash validation, while reading only the
    // admitted split's image files. Both active names deliberately equal it.
    let validation = training::Config {
        dataset_root: config.dataset_root.clone(),
        manifest: config.manifest.clone(),
        train_split: config.split.clone(),
        validation_split: config.split.clone(),
        ..Default::default()
    };
    let manifest = training::validate_dataset(&validation)?;
    fs::create_dir(&config.output)?;
    write_new(&config.output.join("config.json"), config)?;
    let start = Instant::now();
    let model = BoxModel::load(&config.source)?;
    let mut images = vec![];
    let mut parents = vec![];
    let mut ap_sum = 0.;
    for (index, r) in manifest
        .records
        .iter()
        .filter(|r| r.split == config.split)
        .enumerate()
    {
        let rgb = image::open(config.dataset_root.join(&r.image))?.to_rgb8();
        let result = model.infer(rgb.as_raw(), [r.width, r.height], &config.policy)?;
        let frame = Frame::new([r.width, r.height], config.policy.canvas)?;
        let truth = r
            .boxes
            .iter()
            .map(|b| DetectedBox {
                kind: config.policy.kind(),
                score: 1.,
                canvas_box: frame.forward(*b),
                cell: [0, 0],
            })
            .collect::<Vec<_>>();
        let historical = result
            .canvas_predictions
            .iter()
            .filter(|p| p.score >= 0.05)
            .copied()
            .collect::<Vec<_>>();
        let ap = crate::evaluate_detection(&historical, &truth, 0.5).mean_average_precision;
        ap_sum += ap;
        let metric_image = detection_metrics::Image {
            id: r.id.clone(),
            truth: r
                .boxes
                .iter()
                .map(|b| detection_metrics::Object {
                    bbox: *b,
                    class_id: 0,
                    score: 1.,
                })
                .collect(),
            predictions: result.boxes.clone(),
        };
        let parent_metrics =
            detection_metrics::evaluate(std::slice::from_ref(&metric_image), 1, &[0.05, 0.3, 0.5])?;
        let filename = format!("parent-{index:06}.json");
        write_new(
            &config.output.join(&filename),
            &json!({"id":r.id,"group":r.group,"image":r.image,"image_sha256":r.sha256,"mean_image_ap50":ap,"proposal_metrics":parent_metrics,"execution":result}),
        )?;
        parents.push(json!({"id":r.id,"group":r.group,"mean_image_ap50":ap,"proposal_ap50":parent_metrics.ap50,"output":filename}));
        images.push(metric_image);
    }
    ensure!(!images.is_empty(), "empty evaluation split");
    let metrics = detection_metrics::evaluate(&images, 1, &[0.05, 0.3, 0.5])?;
    write_new(
        &config.output.join("summary.json"),
        &json!({"schema_version":1,"config":config,"dataset_provenance":{"dataset_id":manifest.dataset_id,"source":manifest.source,"license":manifest.license},"config_sha256":digest(&serde_json::to_vec(config)?),"composition_sha256":config.source.composition.as_deref().map(file_hash).transpose()?,"source_revision":option_env!("PARAMEND_GIT_HEAD"),"source_fingerprint":option_env!("PARAMEND_SOURCE_SHA256"),"images":images.len(),"mean_image_ap50":ap_sum/images.len() as f64,"historical_mean_image_protocol":"mean per-image 11-point AP50 on unclipped canvas fractions at confidence>=.05; matching maintained training","proposal_metrics":metrics,"per_parent":parents,"samples":images,"seconds":start.elapsed().as_secs_f64(),"scope":"actual declared-source CPU visual execution; compact source uses packed encoder with operator scratch and decoded small neck; no official-runtime claim"}),
    )
}
fn write_new(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    f.write_all(&serde_json::to_vec_pretty(value)?)?;
    f.write_all(b"\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy() -> Policy {
        Policy {
            canvas: 64,
            task: "object".into(),
            decoder: "valid".into(),
            confidence: 0.,
            nms_iou: 0.5,
            max_predictions: None,
            retain_arrays: false,
        }
    }
    #[test]
    fn malformed_policy_rejected() {
        let mut p = policy();
        p.canvas = 65;
        assert!(p.validate().is_err());
        p = policy();
        p.confidence = f32::NAN;
        assert!(p.validate().is_err());
        p = policy();
        p.decoder = "grounded".into();
        assert!(p.validate().is_err());
        p = policy();
        p.task = "ocr".into();
        assert!(p.validate().is_err());
        p = policy();
        p.max_predictions = Some(0);
        assert!(p.validate().is_err());
    }
    #[test]
    fn independent_metric_negative_controls() -> Result<()> {
        let object = |bbox, score| detection_metrics::Object {
            bbox,
            class_id: 0,
            score,
        };
        let target = object([10., 20., 30., 40.], 1.);
        let perfect = detection_metrics::Image {
            id: "a".into(),
            truth: vec![target.clone()],
            predictions: vec![target.clone()],
        };
        assert_eq!(
            detection_metrics::evaluate(std::slice::from_ref(&perfect), 1, &[0.5])?.ap50,
            Some(1.)
        );
        let mut shifted = perfect.clone();
        shifted.predictions[0].bbox = [0., 0., 1., 1.];
        assert_eq!(
            detection_metrics::evaluate(&[shifted], 1, &[0.5])?.ap50,
            Some(0.)
        );
        let mut duplicate = perfect.clone();
        duplicate.predictions.push(target.clone());
        let metrics = detection_metrics::evaluate(&[duplicate], 1, &[0.5])?;
        assert_eq!(metrics.operating_points[0].true_positives, 1);
        assert_eq!(metrics.operating_points[0].false_positives, 1);
        let wrong_image = detection_metrics::Image {
            id: "b".into(),
            truth: vec![],
            predictions: vec![target],
        };
        let mut empty = perfect;
        empty.predictions.clear();
        assert_eq!(
            detection_metrics::evaluate(&[empty, wrong_image], 1, &[0.5])?.ap50,
            Some(0.)
        );
        let frame = Frame::new([100, 50], 64)?;
        for (actual, expected) in frame
            .restore(frame.forward([10., 20., 30., 40.]))
            .into_iter()
            .zip([10., 20., 30., 40.])
        {
            assert!(
                (actual - expected).abs() <= 1e-5,
                "f32 coordinate round trip"
            );
        }
        Ok(())
    }
    #[test]
    fn malformed_geometry_rejected() {
        assert!(crate::pipeline::letterbox_at(64, &[0; 3], [0, 1]).is_err());
        assert!(crate::pipeline::letterbox_at(64, &[0; 3], [2, 2]).is_err());
    }
    #[test]
    fn strict_asset_and_exclusive_output_failures() -> Result<()> {
        let directory = std::env::temp_dir().join(format!(
            "paramend-deployment-eval-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&directory)?;
        let path = directory.join("source.bin");
        let mut source = ModelSource {
            kind: "compact".into(),
            path: path.clone(),
            sha256: "0".repeat(64),
            composition: None,
        };
        assert!(BoxModel::load(&source).is_err());
        fs::write(&path, b"invalid archive")?;
        assert!(
            BoxModel::load(&source)
                .err()
                .context("expected wrong hash")?
                .to_string()
                .contains("hash mismatch")
        );
        source.sha256 = file_hash(&path)?;
        assert!(BoxModel::load(&source).is_err());
        let output = directory.join("result.json");
        write_new(&output, &json!({"original":true}))?;
        let before = fs::read(&output)?;
        assert!(write_new(&output, &json!({"overwrite":true})).is_err());
        assert_eq!(fs::read(&output)?, before);
        fs::remove_dir_all(directory)?;
        Ok(())
    }
}
