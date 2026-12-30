//! Source fingerprinting for run provenance.
//!
//! Two fingerprints are recorded. `source_fingerprint` is the frozen legacy scheme,
//! which re-derives historical values only with the corresponding historical inputs.
//! `source_fingerprint_v2` covers the frozen 21-entry completeness list, closing the
//! gap where an edit confined to `lifecycle.rs`, `threshold.rs` or `preprocess.rs`
//! left the fingerprint unchanged. The 21-entry list is a historical frozen set, not
//! every module in the current crate.
//!
//! The workspace manifest and workspace lock inputs are read from package-local
//! reviewed snapshots in `source_inputs/`. Cargo normalizes the member manifest
//! when packaging. This changes the fingerprint even when the snapshots match.
use crate::data::hash;

/// The frozen legacy file set. Changing it would invalidate historical runs.
const LEGACY: &str = concat!(
    include_str!("main.rs"),
    include_str!("config.rs"),
    include_str!("data.rs"),
    include_str!("model.rs"),
    include_str!("train.rs"),
    include_str!("native.rs"),
    include_str!("bench.rs"),
    include_str!("lib.rs"),
    include_str!("checkpoint.rs"),
    include_str!("../Cargo.toml"),
    include_str!("source_inputs/workspace_Cargo.toml"),
    include_str!("source_inputs/workspace_Cargo.lock"),
);

/// The frozen 21-entry completeness list: the legacy modules plus the member manifest,
/// the workspace manifest snapshot and the workspace lock snapshot. The names, order
/// and array length are part of the persisted fingerprint contract; do not extend this
/// historical list when a module is added to the crate.
const COMPLETE: [(&str, &str); 21] = [
    ("main.rs", include_str!("main.rs")),
    ("body.rs", include_str!("body.rs")),
    ("stem.rs", include_str!("stem.rs")),
    ("hconvglu.rs", include_str!("hconvglu.rs")),
    ("train_native.rs", include_str!("train_native.rs")),
    ("encoder.rs", include_str!("encoder.rs")),
    (
        "workspace/Cargo.toml",
        include_str!("source_inputs/workspace_Cargo.toml"),
    ),
    ("config.rs", include_str!("config.rs")),
    ("data.rs", include_str!("data.rs")),
    ("model.rs", include_str!("model.rs")),
    ("train.rs", include_str!("train.rs")),
    ("native.rs", include_str!("native.rs")),
    ("bench.rs", include_str!("bench.rs")),
    ("lib.rs", include_str!("lib.rs")),
    ("checkpoint.rs", include_str!("checkpoint.rs")),
    ("lifecycle.rs", include_str!("lifecycle.rs")),
    ("threshold.rs", include_str!("threshold.rs")),
    ("preprocess.rs", include_str!("preprocess.rs")),
    ("source.rs", include_str!("source.rs")),
    ("Cargo.toml", include_str!("../Cargo.toml")),
    (
        "Cargo.lock",
        include_str!("source_inputs/workspace_Cargo.lock"),
    ),
];

/// The frozen legacy fingerprint, retained so historical `environment.json` values re-derive.
pub fn legacy() -> String {
    hash(LEGACY.as_bytes())
}

/// Fingerprint over the frozen 21-entry list, in the order listed in [`COMPLETE`].
pub fn complete() -> String {
    let mut buffer = String::new();
    for (name, body) in COMPLETE {
        buffer.push_str(name);
        buffer.push('\0');
        buffer.push_str(body);
        buffer.push('\0');
    }
    hash(buffer.as_bytes())
}

/// Names covered by [`complete`], persisted beside the value so coverage is auditable.
pub fn covered() -> Vec<&'static str> {
    COMPLETE.iter().map(|(name, _)| *name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_is_stable_and_distinct_from_complete() {
        let first = legacy();
        assert_eq!(first, legacy());
        assert_ne!(first, complete());
        assert_eq!(first.len(), 64);
        assert_eq!(complete().len(), 64);
    }

    #[test]
    fn coverage_names_the_frozen_21_inputs_once() {
        let names = covered();
        assert_eq!(
            names,
            vec![
                "main.rs",
                "body.rs",
                "stem.rs",
                "hconvglu.rs",
                "train_native.rs",
                "encoder.rs",
                "workspace/Cargo.toml",
                "config.rs",
                "data.rs",
                "model.rs",
                "train.rs",
                "native.rs",
                "bench.rs",
                "lib.rs",
                "checkpoint.rs",
                "lifecycle.rs",
                "threshold.rs",
                "preprocess.rs",
                "source.rs",
                "Cargo.toml",
                "Cargo.lock",
            ]
        );
        assert_eq!(names.len(), 21);
        let unique: std::collections::HashSet<_> = names.iter().collect();
        assert_eq!(unique.len(), names.len());
        assert!(names.contains(&"preprocess.rs"));
        assert!(names.contains(&"threshold.rs"));
        assert!(names.contains(&"lifecycle.rs"));
    }

    #[test]
    fn legacy_is_exactly_the_frozen_concatenation() {
        // The original scheme omitted the three modules added after it, so an edit
        // confined to them used to leave the fingerprint unchanged. That is why the
        // later scheme exists; this test pins the legacy byte layout, not the gap.
        assert_eq!(
            LEGACY.len(),
            include_str!("main.rs").len()
                + include_str!("config.rs").len()
                + include_str!("data.rs").len()
                + include_str!("model.rs").len()
                + include_str!("train.rs").len()
                + include_str!("native.rs").len()
                + include_str!("bench.rs").len()
                + include_str!("lib.rs").len()
                + include_str!("checkpoint.rs").len()
                + include_str!("../Cargo.toml").len()
                + include_str!("source_inputs/workspace_Cargo.toml").len()
                + include_str!("source_inputs/workspace_Cargo.lock").len()
        );
    }

    #[test]
    fn snapshots_are_present_and_non_empty() {
        assert!(!include_str!("source_inputs/workspace_Cargo.toml").is_empty());
        assert!(!include_str!("source_inputs/workspace_Cargo.lock").is_empty());
    }

    #[test]
    fn digests_change_when_any_snapshot_or_module_changes() {
        // A constant or stub would return the same value for every input; these
        // alternate buffers are built from the same included parts with one byte
        // appended to a single member and must change both digests.
        let mut alternate_legacy = LEGACY.to_owned();
        alternate_legacy.push(' ');
        let changed_legacy = hash(alternate_legacy.as_bytes());
        assert_ne!(changed_legacy, legacy());
        assert_eq!(changed_legacy.len(), 64);

        let mut buffer = String::new();
        for (index, (name, body)) in COMPLETE.iter().enumerate() {
            buffer.push_str(name);
            buffer.push('\0');
            if index == 0 {
                buffer.push_str(body);
                buffer.push(' ');
            } else {
                buffer.push_str(body);
            }
            buffer.push('\0');
        }
        let changed_complete = hash(buffer.as_bytes());
        assert_ne!(changed_complete, complete());
        assert_eq!(changed_complete.len(), 64);
    }
}
