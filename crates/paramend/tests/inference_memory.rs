//! Run with the explicit verified checkpoint. External asset: `fp32_checkpoint`
//! (`PARAMEND_CHECKPOINT` canonical; `MIRAGE_CHECKPOINT` accepted alone, conflicting pair fails).
//! The weights are third-party and not redistributable; a missing or mismatched input fails inside
//! the test, never a silent skip.
#[path = "../src/test_support.rs"]
mod test_support;

use anyhow::{Context, Result, ensure};
use burn::backend::{Autodiff, NdArray};
use paramend::{Detector, InferConfig};
use std::fs;

fn rss() -> Result<u64> {
    fs::read_to_string("/proc/self/status")?
        .lines()
        .find(|l| l.starts_with("VmRSS:"))
        .context("Linux RSS counter missing")?
        .split_whitespace()
        .nth(1)
        .context("RSS value missing")?
        .parse()
        .map_err(Into::into)
}

#[test]
#[ignore = "external asset: fp32_checkpoint"]
fn repeated_inference_has_bounded_memory_and_rejects_autodiff() -> Result<()> {
    let checkpoint = test_support::load_verified_checkpoint()?;
    let path = checkpoint.path.clone();
    let config = InferConfig {
        canvas: 64,
        ..InferConfig::default()
    };
    let rgb = vec![128u8; 64 * 64 * 3];
    let detector = Detector::<NdArray<f32>>::from_checkpoint(&path, Default::default())?;
    for _ in 0..16 {
        let _ = detector.infer(&rgb, [64, 64], &config)?;
    }
    let warm = rss()?;
    for _ in 0..128 {
        let _ = detector.infer(&rgb, [64, 64], &config)?;
    }
    let final_rss = rss()?;
    println!("warm_rss_kib={warm} final_rss_kib={final_rss} iterations=128 growth_limit_kib=16384");
    ensure!(
        final_rss.saturating_sub(warm) < 16384,
        "inference RSS grew beyond 16 MiB"
    );
    let wrong = Detector::<Autodiff<NdArray<f32>>>::from_checkpoint(&path, Default::default())?;
    ensure!(
        wrong.infer(&rgb, [64, 64], &config).is_err(),
        "autodiff inference must fail before forward"
    );
    let cases = test_support::case_ids(&["bounded_memory", "autodiff_rejected"]);
    test_support::finish_check(&test_support::CheckReceipt {
        check_id: "rss.repeated_inference_has_bounded_memory_and_rejects_autodiff".to_owned(),
        fixture_ids: vec!["fp32_checkpoint".to_owned()],
        fixture_sha256: test_support::BTreeMap::from([(
            "fp32_checkpoint".to_owned(),
            checkpoint.sha256,
        )]),
        comparator: "rss_bound_and_autodiff_rejection".to_owned(),
        precision: "f32".to_owned(),
        tolerances: serde_json::json!({
            "rss_growth_kib_max": 16384,
            "iterations": 128
        }),
        expected_case_ids: cases.clone(),
        observed_case_ids: cases,
        assertion_count: 4,
        comparison_count: 2,
    })?;
    Ok(())
}
