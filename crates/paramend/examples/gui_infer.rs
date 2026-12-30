//! GUI benchmark: a thin inference driver over the corpus.
//!
//! ```text
//! gui_infer MANIFEST OUTDIR ARM_NAME ENCODER.safetensors [NECK.json]
//! ```
//!
//! For every image in `MANIFEST` it runs the real path this repository already owns:
//!
//! ```text
//! rgb u8 [64,64,3] -> normalize_pixel -> image [1,3,64,64]
//!   -> Encoder::forward_dense(x, 64, 64)          = (E, S16, S8)
//!   -> spatial_mask(64,64,64,64,{16,8})
//!   -> mirage_neck(E, S16, S8, m16, m8, &neck)    = D [1,128,8,8]
//!   -> mirage_detection_head(D, &neck)            = raw [1,8,8,10]
//!   -> decode_with_confidence(raw, conf, iou)     = candidates
//!   -> evaluate_detection(candidates, truth, iou) = library metrics
//! ```
//!
//! and writes one JSON file with the per-image predictions, the per-image library
//! metrics, the pooled 512-wide `E` feature (for the frozen-feature family readout) and
//! a protocol block naming every input hash. No metric is implemented here that the
//! library already has: `evaluate_detection` is called, not re-derived. The Python
//! scorer recomputes the same numbers from the dumped candidates, and
//! independent implementations of the same frozen contract.
//!
//! # What this driver is not
//!
//! It is not part of the library and adds no GUI concept to it: the library sees an
//! image and produces boxes, exactly as it does for any other input. It is not a
//! benchmark harness (no scoring policy, no split logic) and it is not a claim of GUI
//! understanding. The raw head has no text input, so nothing here reads a prompt.
//!
//! # Input format
//!
//! Images are 64x64 PNGs in the corpus, but this crate has no image decoder and none
//! the raw `u8` RGB bytes plus their own sha256; this driver reads those bytes and
//! calls the library's `normalize_pixel`. The PNG sha256 recorded by the corpus
//! validator is carried through the manifest, so the chain
//! PNG -> validator -> manifest -> raw RGB -> tensor -> boxes stays auditable.
use anyhow::{Context, Result, ensure};
use burn::backend::{Autodiff, NdArray};
use burn::tensor::{Tensor, TensorData, backend::Backend};
use paramend::neck::{self, NeckParams};
use paramend::{
    BoxKind, BoxTarget, DetectedBox, Encoder, TrainableGroups, decode_with_confidence,
    evaluate_detection, mirage_detection_head, mirage_neck, preprocess_geometry, spatial_mask,
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = Autodiff<NdArray<f32>>;

/// The model working canvas. The corpus is authored at exactly this size
/// (encoder requires `[1,3,H,H]` with `H` a positive multiple of 32).
const CANVAS: usize = 64;
/// Stride-8 raw-head grid extent at this canvas.
const GRID: usize = 8;
/// Raw output channels (contract §2).
const CHANNELS: usize = 10;
/// Feature width of `E`.
const FEATURE_CHANNELS: usize = 512;

// ---------------------------------------------------------------------------------------------
// manifest
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct ManifestImage {
    image_id: String,
    split: String,
    family: String,
    family_split: String,
    style_id: String,
    style_held_out: bool,
    rgb: String,
    rgb_sha256: String,
    image_sha256: String,
    object_boxes_px: Vec<[f32; 4]>,
    text_boxes_px: Vec<[f32; 4]>,
    decision_target_px: Option<[f32; 4]>,
    decision_prompt: Option<String>,
}

#[derive(Deserialize)]
struct Manifest {
    corpus_tree_sha256: String,
    canvas: [usize; 2],
    splits: BTreeMap<String, usize>,
    images: Vec<ManifestImage>,
}

fn load_manifest(path: &Path) -> Result<Manifest> {
    let manifest: Manifest = serde_json::from_slice(
        &fs::read(path).with_context(|| format!("manifest {}", path.display()))?,
    )
    .context("manifest json")?;
    ensure!(
        manifest.canvas == [CANVAS, CANVAS],
        "manifest canvas {:?} is not the {CANVAS}x{CANVAS} working canvas",
        manifest.canvas
    );
    ensure!(!manifest.images.is_empty(), "manifest holds no images");
    let mut ids = std::collections::BTreeSet::new();
    let mut digests = std::collections::BTreeSet::new();
    for image in &manifest.images {
        ensure!(
            ids.insert(&image.image_id),
            "duplicate image_id {}",
            image.image_id
        );
        ensure!(
            digests.insert(&image.image_sha256),
            "duplicate image sha256 on {}",
            image.image_id
        );
        ensure!(
            !image.object_boxes_px.is_empty() || !image.text_boxes_px.is_empty(),
            "{} has no truth boxes",
            image.image_id
        );
        for kind in ["object", "text"] {
            let boxes = if kind == "object" {
                &image.object_boxes_px
            } else {
                &image.text_boxes_px
            };
            for pixels in boxes {
                ensure!(
                    pixels.iter().all(|value| value.is_finite())
                        && pixels[2] > pixels[0]
                        && pixels[3] > pixels[1]
                        && pixels[0] >= 0.0
                        && pixels[1] >= 0.0
                        && pixels[2] <= CANVAS as f32
                        && pixels[3] <= CANVAS as f32,
                    "{} has an invalid {kind} box {pixels:?}",
                    image.image_id
                );
            }
        }
    }
    Ok(manifest)
}

// ---------------------------------------------------------------------------------------------
// hashes and io
// ---------------------------------------------------------------------------------------------

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn file_hash(path: &Path) -> Result<String> {
    Ok(hash(&fs::read(path)?))
}

fn atomic_json(path: &Path, value: &Value) -> Result<()> {
    ensure!(!path.exists(), "refusing to overwrite {}", path.display());
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
    fs::rename(&temporary, path)?;
    Ok(())
}

fn memory_kib(field: &str) -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix(field)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

// ---------------------------------------------------------------------------------------------
// tensors
// ---------------------------------------------------------------------------------------------

fn values<const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| anyhow::anyhow!("tensor read: {error:?}"))
}

/// Build the model input from raw `u8` RGB, using the library's own normalization.
fn image_tensor(rgb: &[u8], device: &<B as Backend>::Device) -> Result<Tensor<B, 4>> {
    ensure!(
        rgb.len() == 3 * CANVAS * CANVAS,
        "rgb buffer holds {} bytes, {} expected",
        rgb.len(),
        3 * CANVAS * CANVAS
    );
    let plane = CANVAS * CANVAS;
    let mut nchw = vec![0.0f32; 3 * plane];
    for y in 0..CANVAS {
        for x in 0..CANVAS {
            let pixel = (y * CANVAS + x) * 3;
            for channel in 0..3 {
                nchw[channel * plane + y * CANVAS + x] =
                    paramend::normalize_pixel(rgb[pixel + channel]);
            }
        }
    }
    Ok(Tensor::from_data(
        TensorData::new(nchw, [1, 3, CANVAS, CANVAS]),
        device,
    ))
}

/// Pixel boxes -> canvas-fraction [`DetectedBox`] truth at score 1.0.
///
/// The conversion is the library's [`BoxTarget::from_pixels`] under
/// `preprocess_geometry([64,64])`, i.e. the same letterbox geometry the training driver
/// uses. At a square 64 source that geometry is an exact `pixel/64` mapping, and the
/// driver asserts that once rather than assuming it.
fn truth_boxes(
    pixels: &[[f32; 4]],
    kind: BoxKind,
    geometry: &paramend::PreprocessGeometry,
    sample: &str,
) -> Result<Vec<DetectedBox>> {
    pixels
        .iter()
        .enumerate()
        .map(|(index, box_pixels)| {
            let target = BoxTarget::from_pixels(*box_pixels, kind, geometry)
                .with_context(|| format!("{sample} {kind:?} box {index} {box_pixels:?}"))?;
            Ok(DetectedBox {
                canvas_box: target.canvas_box,
                score: 1.0,
                kind,
                cell: [0, 0],
            })
        })
        .collect()
}

fn kind_name(kind: BoxKind) -> &'static str {
    match kind {
        BoxKind::Object => "object",
        BoxKind::Text => "text",
    }
}

fn candidate_json(candidate: &DetectedBox) -> Value {
    // Canvas fractions back to the corpus's pixel unit, so every number in the output is
    // directly comparable with the annotation it is scored against.
    let pixels = |value: f32| f64::from(value) * CANVAS as f64;
    json!({
        "bbox_xyxy_px": [
            pixels(candidate.canvas_box[0]),
            pixels(candidate.canvas_box[1]),
            pixels(candidate.canvas_box[2]),
            pixels(candidate.canvas_box[3]),
        ],
        "canvas_box": candidate.canvas_box,
        "score": candidate.score,
        "kind": kind_name(candidate.kind),
        "cell": candidate.cell,
    })
}

fn kind_json(metrics: &paramend::KindMetrics) -> Value {
    json!({
        "truth": metrics.truth,
        "predicted": metrics.predicted,
        "true_positives": metrics.true_positives,
        "false_positives": metrics.false_positives,
        "false_negatives": metrics.false_negatives,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "average_precision": metrics.average_precision,
    })
}

fn metrics_json(metrics: &paramend::DetectionMetrics) -> Value {
    json!({
        "iou": metrics.iou_threshold,
        "pooled": {
            "true_positives": metrics.true_positives,
            "false_positives": metrics.false_positives,
            "false_negatives": metrics.false_negatives,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1": metrics.f1,
            "mean_average_precision": metrics.mean_average_precision,
        },
        "object": kind_json(&metrics.object),
        "text": kind_json(&metrics.text),
    })
}

/// Rebuild [`NeckParams`] from the eighteen arrays of a trained arm's neck snapshot.
///
/// The same layout `detection_train` writes: `project` (3), `norm` (5),
/// `dw` (4), `pw` (4), `head_out`, `head_bias`, each an exact shape from
/// [`neck::parameter_shapes`].
fn neck_from_values(data: &[Vec<f32>], device: &<B as Backend>::Device) -> Result<NeckParams<B>> {
    let shapes = neck::parameter_shapes();
    ensure!(
        data.len() == shapes.len(),
        "neck snapshot holds {} tensors, {} expected",
        data.len(),
        shapes.len()
    );
    let check = |index: usize, rank: usize| -> Result<Vec<usize>> {
        let shape = shapes[index].1.clone();
        ensure!(
            shape.len() == rank,
            "neck tensor {} has rank {}, {rank} expected",
            shapes[index].0,
            shape.len()
        );
        ensure!(
            data[index].len() == shape.iter().product::<usize>(),
            "neck tensor {} holds {} values, {shape:?} expected",
            shapes[index].0,
            data[index].len()
        );
        ensure!(
            data[index].iter().all(|value| value.is_finite()),
            "neck tensor {} is non-finite",
            shapes[index].0
        );
        Ok(shape)
    };
    let one = |index: usize| -> Result<Tensor<B, 1>> {
        let shape: [usize; 1] = check(index, 1)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("neck snapshot rank"))?;
        Ok(Tensor::from_data(
            TensorData::new(data[index].clone(), shape),
            device,
        ))
    };
    let two = |index: usize| -> Result<Tensor<B, 2>> {
        let shape: [usize; 2] = check(index, 2)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("neck snapshot rank"))?;
        Ok(Tensor::from_data(
            TensorData::new(data[index].clone(), shape),
            device,
        ))
    };
    let four = |index: usize| -> Result<Tensor<B, 4>> {
        let shape: [usize; 4] = check(index, 4)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("neck snapshot rank"))?;
        Ok(Tensor::from_data(
            TensorData::new(data[index].clone(), shape),
            device,
        ))
    };
    Ok(NeckParams {
        project: [two(0)?, two(1)?, two(2)?],
        norm: [one(3)?, one(4)?, one(5)?, one(6)?, one(7)?],
        dw: [four(8)?, four(9)?, four(10)?, four(11)?],
        pw: [two(12)?, two(13)?, two(14)?, two(15)?],
        head_out: two(16)?,
        head_bias: one(17)?,
    })
}

#[derive(Deserialize)]
struct NeckSnapshot {
    values: Vec<Vec<f32>>,
}

// ---------------------------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------------------------

fn main() -> Result<()> {
    let started = Instant::now();
    let arguments: Vec<String> = std::env::args().collect();
    ensure!(
        arguments.len() == 6,
        "usage: gui_infer <manifest.json> <outdir> <arm-name> <encoder.safetensors> \
         <neck.json|->"
    );
    let manifest_path = Path::new(&arguments[1]);
    let outdir = Path::new(&arguments[2]);
    let arm = arguments[3].clone();
    let encoder_path = Path::new(&arguments[4]);
    let neck_path = if arguments[5] == "-" {
        None
    } else {
        Some(Path::new(&arguments[5]))
    };
    ensure!(
        encoder_path.exists(),
        "no encoder at {}",
        encoder_path.display()
    );
    if let Some(path) = neck_path {
        ensure!(path.exists(), "no neck snapshot at {}", path.display());
    }

    let manifest = load_manifest(manifest_path)?;
    let device = <B as Backend>::Device::default();
    let encoder = Encoder::<B>::from_checkpoint(encoder_path, &device, TrainableGroups::default())
        .with_context(|| format!("encoder {}", encoder_path.display()))?;
    let neck_params = match neck_path {
        None => NeckParams::<B>::from_checkpoint(encoder_path, &device)
            .with_context(|| format!("neck from {arm} checkpoint"))?,
        Some(path) => {
            let snapshot: NeckSnapshot =
                serde_json::from_slice(&fs::read(path)?).context("neck snapshot json")?;
            neck_from_values(&snapshot.values, &device)?
        }
    };
    let geometry = preprocess_geometry([CANVAS, CANVAS]).context("letterbox geometry")?;
    ensure!(
        geometry.width == 512 && geometry.height == 512,
        "geometry {}x{} is not the square 512 letterbox extent",
        geometry.width,
        geometry.height
    );

    // Declared operating point. The corpus is evaluation-only for this driver: the
    // threshold is swept in the scorer, and no threshold is selected on any split here.
    let confidence: f32 = 0.3;
    let report_iou: f32 = 0.5;
    // Decode floor for the exported candidate pool. Everything the decoder can produce at
    // this floor is dumped with its score, so the scorer can sweep the threshold instead
    // of re-running the model. 0.02 is low enough to expose the whole ranking tail and
    // still removes the near-zero noise; it is a *diagnostic* floor, never an operating
    // point, and the declared metrics stay at `confidence`.
    //
    // This exists because the first measurement decoded only 3.8 object candidates per
    // image against 9.3 truth boxes: the operator threshold, not the grid, was the
    // binding constraint on recall, and that was invisible without the pool.
    let export_floor: f32 = 0.02;
    let mask16 = spatial_mask::<B>(CANVAS, CANVAS, CANVAS, CANVAS, 16, &device);
    let mask8 = spatial_mask::<B>(CANVAS, CANVAS, CANVAS, CANVAS, 8, &device);

    // The pixel -> canvas-fraction mapping is asserted once, not assumed: at a square
    // 64 source every canvas coordinate must equal pixel/64.
    for probe in [[0.0f32, 0.0, 16.0, 32.0], [7.5, 3.25, 60.0, 63.0]] {
        let target = BoxTarget::from_pixels(probe, BoxKind::Object, &geometry)?;
        for index in 0..4 {
            let expected = probe[index] / CANVAS as f32;
            ensure!(
                (target.canvas_box[index] - expected).abs() < 1e-6,
                "pixel->canvas mapping is not pixel/{CANVAS}: {probe:?} -> {:?}",
                target.canvas_box
            );
        }
    }

    let mut records = Vec::with_capacity(manifest.images.len());
    let mut pooled_predictions: Vec<DetectedBox> = Vec::new();
    let mut pooled_truth: Vec<DetectedBox> = Vec::new();
    let mut images_with_confusion = [0usize; 3];
    for image in &manifest.images {
        let rgb = fs::read(&image.rgb).with_context(|| format!("rgb {}", image.rgb))?;
        ensure!(
            hash(&rgb) == image.rgb_sha256,
            "rgb sha256 mismatch for {}",
            image.image_id
        );
        let input = image_tensor(&rgb, &device)?;
        let (e, s16, s8) = encoder
            .forward_dense(input, CANVAS, CANVAS)
            .with_context(|| format!("forward_dense {}", image.image_id))?;
        let d = mirage_neck::<B>(
            e.clone(),
            s16,
            s8,
            mask16.clone(),
            mask8.clone(),
            &neck_params,
        )
        .with_context(|| format!("neck {}", image.image_id))?;
        let raw = mirage_detection_head::<B>(d, &neck_params)
            .with_context(|| format!("raw head {}", image.image_id))?;
        let dims = raw.dims();
        ensure!(
            dims == [1, GRID, GRID, CHANNELS],
            "raw dims {dims:?} are not [1,{GRID},{GRID},{CHANNELS}] on {}",
            image.image_id
        );
        let raw_values = values(raw.clone())?;
        let raw_tensor = || {
            Tensor::<B, 4>::from_data(
                TensorData::new(raw_values.clone(), [1, GRID, GRID, CHANNELS]),
                &device,
            )
        };
        let candidates = decode_with_confidence::<B>(raw_tensor(), confidence, report_iou)
            .with_context(|| format!("decode {}", image.image_id))?;
        let pool = decode_with_confidence::<B>(raw_tensor(), export_floor, report_iou)
            .with_context(|| format!("decode pool {}", image.image_id))?;
        ensure!(
            pool.len() >= candidates.len(),
            "the diagnostic pool must contain every candidate above the operating threshold"
        );

        let truth_object = truth_boxes(
            &image.object_boxes_px,
            BoxKind::Object,
            &geometry,
            &image.image_id,
        )?;
        let truth_text = truth_boxes(
            &image.text_boxes_px,
            BoxKind::Text,
            &geometry,
            &image.image_id,
        )?;
        let mut truth = truth_object.clone();
        truth.extend(truth_text.iter().copied());
        let metrics = evaluate_detection(&candidates, &truth, report_iou);

        // Top-1 pointing: the highest-scoring object candidate's centre. The raw head has
        // no text input, so this cannot be instruction-conditioned; the scorer compares it
        // with the area-fraction chance rate and says so.
        let mut object_candidates: Vec<&DetectedBox> = candidates
            .iter()
            .filter(|candidate| candidate.kind == BoxKind::Object)
            .collect();
        object_candidates.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.cell.cmp(&right.cell))
        });
        let top = object_candidates.first();
        let (top1_hit, top1_iou, centre_inside) = match (top, image.decision_target_px) {
            (Some(candidate), Some(target)) => {
                let centre = [
                    (candidate.canvas_box[0] + candidate.canvas_box[2]) / 2.0 * CANVAS as f32,
                    (candidate.canvas_box[1] + candidate.canvas_box[3]) / 2.0 * CANVAS as f32,
                ];
                let inside = centre[0] >= target[0]
                    && centre[0] <= target[2]
                    && centre[1] >= target[1]
                    && centre[1] <= target[3];
                let target_box = BoxTarget::from_pixels(target, BoxKind::Object, &geometry)?;
                (
                    Some(inside),
                    Some(paramend::intersection_over_union(
                        candidate.canvas_box,
                        target_box.canvas_box,
                    )),
                    Some(centre),
                )
            }
            _ => (None, None, None),
        };
        // "Best of the top three" separates "the detector has no candidate on the target"
        // from "the target is present but not the most confident one".
        let top3_hit = image.decision_target_px.map(|target| {
            object_candidates.iter().take(3).any(|candidate| {
                let centre = [
                    (candidate.canvas_box[0] + candidate.canvas_box[2]) / 2.0 * CANVAS as f32,
                    (candidate.canvas_box[1] + candidate.canvas_box[3]) / 2.0 * CANVAS as f32,
                ];
                centre[0] >= target[0]
                    && centre[0] <= target[2]
                    && centre[1] >= target[1]
                    && centre[1] <= target[3]
            })
        });

        let feature = values(e.mean_dim(1).reshape([1, FEATURE_CHANNELS]))?;
        ensure!(
            feature.iter().all(|value| value.is_finite()),
            "non-finite pooled feature on {}",
            image.image_id
        );
        if metrics.false_positives + metrics.false_negatives == 0 && metrics.true_positives > 0 {
            images_with_confusion[0] += 1;
        } else if metrics.true_positives > 0 {
            images_with_confusion[1] += 1;
        } else {
            images_with_confusion[2] += 1;
        }

        records.push(json!({
            "image_id": image.image_id,
            "split": image.split,
            "family": image.family,
            "family_split": image.family_split,
            "style_id": image.style_id,
            "style_held_out": image.style_held_out,
            "image_sha256": image.image_sha256,
            "candidates": candidates.iter().map(candidate_json).collect::<Vec<_>>(),
            "candidate_pool": pool.iter().map(candidate_json).collect::<Vec<_>>(),
            "truth": {
                "object": truth_object.iter().map(candidate_json).collect::<Vec<_>>(),
                "text": truth_text.iter().map(candidate_json).collect::<Vec<_>>(),
            },
            "decision": {
                "prompt": image.decision_prompt,
                "target_bbox_xyxy_px": image.decision_target_px,
                "chance_area_fraction": image.decision_target_px.map(|target| {
                    f64::from((target[2] - target[0]) * (target[3] - target[1]))
                        / (CANVAS * CANVAS) as f64
                }),
                "top1_centre": centre_inside,
                "top1_hit": top1_hit,
                "top1_iou": top1_iou,
                "top3_hit": top3_hit,
                "top1_score": top.map(|candidate| candidate.score),
            },
            "library_metrics": metrics_json(&metrics),
            "feature": feature,
        }));
        pooled_predictions.extend(candidates.iter().copied());
        pooled_truth.extend(truth.iter().copied());
    }

    let pooled = evaluate_detection(&pooled_predictions, &pooled_truth, report_iou);
    ensure!(
        pooled.true_positives + pooled.false_positives == pooled_predictions.len(),
        "pooled metric accounting is inconsistent"
    );
    let output = json!({
        "arm": arm,
        "protocol": {
            "driver": "crates/paramend/examples/gui_infer.rs",
            "driver_sha256": file_hash(&std::env::current_exe()?)?,
            "manifest": manifest_path.display().to_string(),
            "manifest_sha256": file_hash(manifest_path)?,
            "corpus_tree_sha256": manifest.corpus_tree_sha256,
            "encoder": encoder_path.display().to_string(),
            "encoder_sha256": file_hash(encoder_path)?,
            "neck": neck_path.map(|path| json!({
                "path": path.display().to_string(),
                "sha256": file_hash(path).unwrap_or_default(),
            })),
            "canvas": CANVAS,
            "grid": GRID,
            "channels": CHANNELS,
            "confidence": confidence,
            "export_floor": export_floor,
            "nms_iou": report_iou,
            "feature_pool": "mean over the stride-32 token axis of E",
            "image_input": "u8 RGB input normalized by paramend::normalize_pixel",
            "image_count": manifest.images.len(),
            "splits": manifest.splits,
            "note": "confidence 0.3 and IoU 0.5 are declared, not selected: no split was used to tune them.",
        },
        "pooled_library_metrics": metrics_json(&pooled),
        "image_confusion": {
            "all_truth_matched_no_false_positive": images_with_confusion[0],
            "some_true_positive_with_errors": images_with_confusion[1],
            "no_true_positive": images_with_confusion[2],
        },
        "images": records,
        "seconds": started.elapsed().as_secs_f64(),
        "peak_rss_kib": memory_kib("VmHWM:"),
        "peak_rss_anon_kib": memory_kib("RssAnon:"),
    });
    let destination = PathBuf::from(outdir).join(format!("{arm}.json"));
    atomic_json(&destination, &output)?;
    let pooled = &output["pooled_library_metrics"]["pooled"];
    println!(
        "arm={arm} images={} P={:.4} R={:.4} F1={:.4} mAP={:.4} ({:.1}s, peak {:.0} MiB) -> {}",
        manifest.images.len(),
        pooled["precision"].as_f64().unwrap_or_default(),
        pooled["recall"].as_f64().unwrap_or_default(),
        pooled["f1"].as_f64().unwrap_or_default(),
        pooled["mean_average_precision"]
            .as_f64()
            .unwrap_or_default(),
        output["seconds"].as_f64().unwrap_or_default(),
        output["peak_rss_kib"].as_u64().unwrap_or_default() as f64 / 1024.0,
        destination.display()
    );
    Ok(())
}
