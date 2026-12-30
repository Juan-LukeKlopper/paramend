//! Actual class-aware checkpoint integration. Supply `PARAMEND_CLASS_CONFIG`, `PARAMEND_CLASS_STATE` and
//! `PARAMEND_CLASS_IMAGE` through the shared verified loader (external asset: class_triplet).
//!
//! It is not a quality claim either way: the assertions are that predictions are non-empty, that
//! class labels align with the config, that `confidence == objectness * class_probability`, that a
//! reload is byte-identical, and that RSS is bounded across 128 calls. None of those says the model
//! is accurate. A missing or mismatched input fails inside the test; there is no skip/early return.
#[path = "../src/test_support.rs"]
mod test_support;

use anyhow::{Context, Result, ensure};
use paramend::training::DetectionModel;
use std::fs;

fn rss() -> Result<u64> {
    Ok(fs::read_to_string("/proc/self/status")?
        .lines()
        .find(|l| l.starts_with("VmRSS:"))
        .context("RSS")?
        .split_whitespace()
        .nth(1)
        .context("RSS value")?
        .parse()?)
}

#[test]
#[ignore = "external asset: class_triplet"]
fn real_named_predictions_reload_and_bounded_memory() -> Result<()> {
    let config_file = test_support::load_verified_file("class_config")?;
    let state_file = test_support::load_verified_file("class_state")?;
    let image_file = test_support::load_verified_file("class_image")?;
    let c = config_file.path.clone();
    let state = state_file.path.clone();
    let im = image::open(&image_file.path)?.to_rgb8();
    let model = DetectionModel::load(&c, &state)?;
    let config = paramend::training::Config::load(&c)?;
    let size = [im.width() as usize, im.height() as usize];
    let first = model.infer(im.as_raw(), size, 0.05)?;
    ensure!(!first.is_empty(), "must verify nonempty predictions");
    for p in &first {
        ensure!(
            p.class_name == config.classes[p.class_id],
            "label misalignment"
        );
        ensure!(
            (p.confidence - p.objectness * p.class_probability).abs() < 1e-7,
            "score semantics"
        );
    }
    let second = DetectionModel::load(&c, &state)?.infer(im.as_raw(), size, 0.05)?;
    ensure!(
        serde_json::to_vec(&first)? == serde_json::to_vec(&second)?,
        "reload predictions differ"
    );
    for _ in 0..8 {
        model.infer(im.as_raw(), size, 0.05)?;
    }
    let warm = rss()?;
    for _ in 0..128 {
        model.infer(im.as_raw(), size, 0.05)?;
    }
    let after = rss()?;
    println!("warm_rss_kib={warm} final_rss_kib={after} iterations=128 limit_kib=16384");
    ensure!(
        after.saturating_sub(warm) < 16384,
        "class inference memory growth"
    );
    let cases = test_support::case_ids(&[
        "real_named_predictions",
        "reload_identical",
        "bounded_memory",
    ]);
    test_support::finish_check(&test_support::CheckReceipt {
        check_id: "class.real_named_predictions_reload_and_bounded_memory".to_owned(),
        fixture_ids: vec![
            "class_config".to_owned(),
            "class_state".to_owned(),
            "class_image".to_owned(),
        ],
        fixture_sha256: test_support::BTreeMap::from([
            ("class_config".to_owned(), config_file.sha256),
            ("class_state".to_owned(), state_file.sha256),
            ("class_image".to_owned(), image_file.sha256),
        ]),
        comparator: "class_checkpoint_invariants".to_owned(),
        precision: "f32".to_owned(),
        tolerances: serde_json::json!({
            "score_semantics_absolute": 1e-7,
            "memory_growth_kib_max": 16384,
            "iterations": 128
        }),
        expected_case_ids: cases.clone(),
        observed_case_ids: cases,
        assertion_count: 10,
        comparison_count: 8,
    })?;
    Ok(())
}
