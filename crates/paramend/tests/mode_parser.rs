//! Canonical mode-parser validation without any assets.
//!
//! The parser is shared in shape with `scripts/verify/verify_common.py`; these cases exercise
//! unsupported, incomplete, mixed and conflicting inputs directly.

#[path = "../src/test_support.rs"]
mod test_support;

use test_support::{Mode, parse_mode_values};

fn error_of(
    mode: Option<&str>,
    require: Option<&str>,
    cli: Option<&str>,
    assets: &[String],
) -> String {
    parse_mode_values(mode, require, cli, assets)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default()
}

#[test]
fn canonical_mode_validation_rejects_unsupported_incomplete_and_conflicting_inputs() {
    assert_eq!(
        parse_mode_values(Some("strict"), None, None, &[]).ok(),
        Some(Mode::Strict)
    );
    assert_eq!(
        parse_mode_values(None, Some("0"), Some("asset-free"), &[]).ok(),
        Some(Mode::AssetFree)
    );
    // Unsupported values.
    assert!(error_of(Some("bogus"), None, None, &[]).starts_with("INVALID_MODE"));
    assert!(error_of(None, None, Some("bogus"), &[]).starts_with("INVALID_MODE"));
    // Incomplete values.
    assert!(error_of(Some(""), None, None, &[]).starts_with("INVALID_MODE"));
    assert!(error_of(None, Some(""), None, &[]).starts_with("INVALID_REQUIRE_PRETRAINED"));
    // Mixed and conflicting canonical inputs.
    assert!(error_of(Some("strict"), None, Some("asset-free"), &[]).starts_with("MODE_CONFLICT"));
    assert!(error_of(Some("asset-free"), Some("1"), None, &[]).starts_with("MODE_CONFLICT"));
    assert!(error_of(Some("asset-dependent"), Some("1"), None, &[]).starts_with("MODE_CONFLICT"));
    assert!(
        error_of(
            Some("asset-free"),
            None,
            None,
            &["PARAMEND_CHECKPOINT".to_owned()]
        )
        .starts_with("MODE_CONFLICT")
    );
}
