//! Inspect a screenshot with public Paramend OCR and conservative visible-label assertions.
//! Run with `--help`. Output is a portable directory: JSON, HTML and a lossless source image.
use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use paramend::{
    inference_profile::InferenceProfile,
    ocr_pipeline::{AutomaticOcr, OcrDocument},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    image: PathBuf,
    #[arg(long, conflicts_with = "package", required_unless_present = "package")]
    model: Option<PathBuf>,
    #[arg(long)]
    package: Option<PathBuf>,
    /// JSON array of expected visible strings. No labels means extraction only.
    #[arg(long)]
    expected: Option<PathBuf>,
    /// New output directory. Existing directories are rejected.
    /// Opt into the measured CPU reader transformation; source checkpoint stays unchanged.
    #[arg(long)]
    flush_reader_subnormals: bool,
    /// Fraction added at each crop edge. Select on validation; 0 preserves original crops.
    #[arg(long, default_value_t = 0.0)]
    crop_padding: f32,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, value_enum, default_value_t = MatchMode::Exact)]
    mode: MatchMode,
    /// Uncalibrated recognition score floor. Low-score matches require review.
    #[arg(long, default_value_t = 0.8)]
    minimum_confidence: f32,
    #[arg(long, default_value_t = 0.2)]
    detection_confidence: f32,
}
#[derive(Clone, Copy, Debug, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum MatchMode {
    Exact,
    Normalized,
    Fuzzy,
}
#[derive(Debug, Serialize)]
struct Assessment {
    expected: String,
    status: &'static str,
    passed: bool,
    region_indices: Vec<usize>,
}
fn normalize(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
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
fn assess(doc: &OcrDocument, label: &str, mode: MatchMode, minimum: f32) -> Assessment {
    let mut matches = Vec::new();
    let mut status = "not_found";
    for (i, region) in doc.regions.iter().enumerate() {
        let candidate = if region.text == label {
            Some("exact")
        } else if !matches!(mode, MatchMode::Exact) && normalize(&region.text) == normalize(label) {
            Some("normalized")
        } else if matches!(mode, MatchMode::Fuzzy)
            && label.chars().count() >= 5
            && distance(&normalize(&region.text), &normalize(label)) <= 1
        {
            Some("fuzzy")
        } else {
            None
        };
        if let Some(found) = candidate {
            matches.push(i);
            status = if region.recognition_confidence.is_finite()
                && region.recognition_confidence >= minimum
            {
                found
            } else {
                "uncertain"
            };
        }
    }
    if matches.len() > 1 {
        status = "ambiguous";
    }
    if doc.regions.is_empty() || doc.regions.iter().all(|r| r.text.is_empty()) {
        status = "unable_to_determine";
    }
    Assessment {
        expected: label.into(),
        status,
        passed: matches!(status, "exact" | "normalized"),
        region_indices: matches,
    }
}
fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}
fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(
        (0.0..=1.0).contains(&a.minimum_confidence),
        "minimum confidence must be 0..1"
    );
    let labels: Vec<String> = a
        .expected
        .as_ref()
        .map(|p| -> Result<_> { Ok(serde_json::from_slice(&fs::read(p)?)?) })
        .transpose()?
        .unwrap_or_default();
    ensure!(
        labels.len() <= 1024
            && labels
                .iter()
                .all(|s| !s.trim().is_empty() && s.chars().count() <= 4096),
        "invalid expected labels"
    );
    ensure!(!a.output.exists(), "output directory already exists");
    let started = Instant::now();
    let model = if let Some(p) = &a.package {
        AutomaticOcr::from_native_package(p)?
    } else {
        AutomaticOcr::from_checkpoint(a.model.as_deref().context("model")?, 512)?
    };
    let model = if a.flush_reader_subnormals {
        model.with_reader_subnormals_flushed()?
    } else {
        model
    };
    let model = model.with_crop_padding(a.crop_padding)?;
    let load_seconds = started.elapsed().as_secs_f64();
    let input = fs::read(&a.image)?;
    let started = Instant::now();
    // File decoding ignores EXIF rotation. Boxes refer to the stored raster orientation.
    let image = image::load_from_memory(&input)?.to_rgb8();
    let decode_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut profile = InferenceProfile::default();
    let document = model.infer_profiled(
        image.as_raw(),
        [image.width() as usize, image.height() as usize],
        a.detection_confidence,
        128,
        &mut profile,
    )?;
    let inference_seconds = started.elapsed().as_secs_f64();
    let assertions: Vec<_> = labels
        .iter()
        .map(|l| assess(&document, l, a.mode, a.minimum_confidence))
        .collect();
    let passed = !assertions.is_empty() && assertions.iter().all(|x| x.passed);
    let model_file = a
        .package
        .as_ref()
        .map(|p| p.join("model.safetensors"))
        .or(a.model)
        .context("model identity")?;
    let result = json!({"schema_version":1,"image_sha256":hex::encode(Sha256::digest(&input)),"model_sha256":hex::encode(Sha256::digest(fs::read(model_file)?)),"document":document,"assertions":assertions,"all_passed":passed,"assessment":if labels.is_empty(){"not_requested"}else if passed{"pass"}else{"review_required"},"match_mode":a.mode,"minimum_recognition_confidence":a.minimum_confidence,"detection_confidence_threshold":a.detection_confidence,"load_seconds":load_seconds,"decode_seconds":decode_seconds,"inference_seconds":inference_seconds,"profile":profile});
    let mut overlay = String::new();
    for (i, r) in document.regions.iter().enumerate() {
        let [x, y, x1, y1] = r.box_px;
        overlay += &format!(
            "<rect x='{x}' y='{y}' width='{}' height='{}'><title>{}: {}</title></rect>",
            x1 - x,
            y1 - y,
            i,
            escape(&r.text)
        );
    }
    let html = format!(
        "<!doctype html><meta charset='utf-8'><title>Screenshot inspection</title><style>body{{font:16px sans-serif;max-width:1100px;margin:2em auto}}svg{{width:100%;height:auto}}rect{{fill:none;stroke:#e33;stroke-width:1}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style><h1>Screenshot inspection</h1><p>Assessment: {}. Scores are uncalibrated. Fuzzy and uncertain matches require review.</p><svg viewBox='0 0 {} {}'><image href='screenshot.png' width='{}' height='{}'/>{}</svg><h2>Observed results</h2><pre>{}</pre>",
        result["assessment"],
        image.width(),
        image.height(),
        image.width(),
        image.height(),
        overlay,
        escape(&serde_json::to_string_pretty(&result)?)
    );
    fs::create_dir_all(&a.output)?;
    image.save(a.output.join("screenshot.png"))?;
    fs::write(
        a.output.join("result.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    fs::write(a.output.join("report.html"), html)?;
    println!("{}", a.output.join("report.html").display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use paramend::ocr_pipeline::TextRegion;
    fn doc(texts: &[(&str, f32)]) -> OcrDocument {
        OcrDocument {
            image_width: 1,
            image_height: 1,
            base_sha256: String::new(),
            detector_state_sha256: None,
            reader_state_sha256: None,
            preprocessing: String::new(),
            regions: texts
                .iter()
                .map(|(s, c)| TextRegion {
                    box_px: [0., 0., 1., 1.],
                    text: (*s).into(),
                    detection_confidence: 1.,
                    recognition_confidence: *c,
                })
                .collect(),
        }
    }
    #[test]
    fn uncertain_and_duplicate_labels_never_pass() {
        assert_eq!(
            assess(&doc(&[("Save", 0.1)]), "Save", MatchMode::Exact, 0.8).status,
            "uncertain"
        );
        let a = assess(
            &doc(&[("Save", 0.9), ("Save", 0.99)]),
            "Save",
            MatchMode::Exact,
            0.8,
        );
        assert_eq!(a.status, "ambiguous");
        assert!(!a.passed);
        assert!(!assess(&doc(&[("Save", f32::NAN)]), "Save", MatchMode::Exact, 0.8).passed);
    }
    #[test]
    fn normalization_is_opt_in_and_fuzzy_needs_review() {
        let d = doc(&[("SAVE FILE", 0.99)]);
        assert!(!assess(&d, "Save file", MatchMode::Exact, 0.8).passed);
        assert_eq!(
            assess(&d, " Save  file ", MatchMode::Normalized, 0.8).status,
            "normalized"
        );
        let a = assess(&d, "SAVE F1LE", MatchMode::Fuzzy, 0.8);
        assert_eq!(a.status, "fuzzy");
        assert!(!a.passed);
        assert!(!assess(&doc(&[("No", 0.99)]), "Go", MatchMode::Fuzzy, 0.8).passed);
    }
    #[test]
    fn empty_results_cannot_establish_absence_or_pass() {
        let a = assess(&doc(&[]), "Save", MatchMode::Exact, 0.8);
        assert_eq!(a.status, "unable_to_determine");
        assert!(!a.passed);
        assert_eq!(
            assess(&doc(&[("Open", 0.99)]), "Save", MatchMode::Exact, 0.8).status,
            "not_found"
        );
    }
    #[test]
    fn report_escapes_untrusted_text() {
        assert_eq!(escape("<&\"'"), "&lt;&amp;&quot;&#39;");
    }
}
