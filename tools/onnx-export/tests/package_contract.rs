//!
//! Everything here is offline and checkpoint-free: the pieces that need a checkpoint are covered
//! by the emitter binary and by `verify.py`, which run against the real 216 MB model. What is
//! testable without it is the part that can silently go wrong — the mask rule, the hash and digest
//! scheme the independent verifier recomputes, and the fact that the two documented layout
//! transforms are permutations rather than approximations.

use paramend_onnx_export::{CANVAS, CONFIDENCE, NMS_IOU, SIDE, sha256, tensor_set_digest};

/// Fail the test with a message. `unwrap`/`expect` are denied by this crate's lint set (they are a
/// library policy), so the test asserts through this instead of reaching for them.
fn must<T>(value: Option<T>, what: &str) -> T {
    match value {
        Some(value) => value,
        None => panic!("{what} was absent"),
    }
}

fn must_ok<T, E: std::fmt::Debug>(value: Result<T, E>, what: &str) -> T {
    match value {
        Ok(value) => value,
        Err(error) => panic!("{what} failed: {error:?}"),
    }
}

#[test]
fn grid_constants_match_the_crate() {
    assert_eq!(CANVAS, 512);
    assert_eq!(SIDE, 16);
    assert_eq!(SIDE * SIDE, 256, "stride-32 token count at canvas 512");
    // The package declares a 64x64 stride-8 grid and 10 raw channels; both must agree with the
    // crate's constants or the postprocessing contract in `postprocessing.json` would be wrong.
    assert_eq!(4 * SIDE, 64);
    assert_eq!(paramend::detection::RAW_CHANNELS, 10);
    assert_eq!(paramend::neck::HEAD_CHANNELS, 10);
    // The declared selection parameters must be the crate's own, not re-typed values.
    assert_eq!(CONFIDENCE, paramend::detection::DEFAULT_CONFIDENCE);
    assert_eq!(NMS_IOU, paramend::DetectionConfig::default().iou_threshold);
}

#[test]
fn masks_follow_the_spatial_mask_rule() {
    // A 512x98 image occupies 512x98 of the canvas (ratio 1:1 on the long side), so the valid
    // extent is the top-left block and every other mask entry must be exactly 0.0.
    let masks = must_ok(paramend_onnx_export::scale_masks(98, 512), "masks");
    for (name, (values, shape)) in &masks {
        let stride: usize = must(
            name.strip_prefix("mask_")
                .and_then(|value| value.parse().ok()),
            "mask name",
        );
        let extent = CANVAS / stride;
        assert_eq!(shape, &vec![1, 1, extent, extent], "{name} shape");
        assert_eq!(values.len(), extent * extent, "{name} length");
        let valid_rows = 98usize.div_ceil(stride);
        for row in 0..extent {
            for column in 0..extent {
                let expected = if row < valid_rows { 1.0 } else { 0.0 };
                let actual = values[row * extent + column];
                assert_eq!(actual, expected, "{name} at ({row},{column})");
            }
        }
    }
    // All five scales are present and nothing else.
    assert_eq!(masks.len(), 5);
    for stride in [2usize, 4, 8, 16, 32] {
        assert!(masks.contains_key(&format!("mask_{stride}")));
    }
}

#[test]
fn square_image_masks_are_all_ones() {
    // A square image fills the canvas, so every mask is 1.0 everywhere. This is the degenerate case
    // a consumer is most likely to see, and it must not be confused with "masks are optional".
    let masks = must_ok(paramend_onnx_export::scale_masks(CANVAS, CANVAS), "masks");
    for (name, (values, _)) in &masks {
        assert!(
            values.iter().all(|value| *value == 1.0),
            "{name} is not all ones for a square image"
        );
    }
}

#[test]
fn neck_masks_are_the_encoder_masks_renamed() {
    // The entire glue between the two graphs. If this ever became a computation, the two-graph
    // package would stop being numerically equal to the single-graph model.
    let masks = must_ok(paramend_onnx_export::scale_masks(98, 512), "masks");
    let (mask16, mask8) = must_ok(paramend_onnx_export::neck_masks(&masks), "neck masks");
    assert_eq!(mask16, masks["mask_16"].0);
    assert_eq!(mask8, masks["mask_8"].0);
    assert_eq!(mask16.len(), 32 * 32);
    assert_eq!(mask8.len(), 64 * 64);
}

#[test]
fn mask_set_rejects_an_out_of_range_extent() {
    assert!(paramend_onnx_export::scale_masks(0, 512).is_err());
    assert!(paramend_onnx_export::scale_masks(513, 512).is_err());
    assert!(paramend_onnx_export::scale_masks(512, 1024).is_err());
}

#[test]
fn tensor_digest_is_order_independent_and_content_sensitive() {
    // `verify.py` recomputes this digest from the ONNX side, so its two properties matter:
    // the same tensors in any iteration order give the same digest, and a one-ulp change does not.
    let left_bytes = 1.0f32.to_le_bytes();
    let right_bytes = 2.0f32.to_le_bytes();
    let forward = tensor_set_digest([
        ("a", [1usize].as_slice(), left_bytes.as_slice()),
        ("b", [1usize].as_slice(), right_bytes.as_slice()),
    ]);
    let backward = tensor_set_digest([
        ("b", [1usize].as_slice(), right_bytes.as_slice()),
        ("a", [1usize].as_slice(), left_bytes.as_slice()),
    ]);
    assert_eq!(forward, backward, "order must not matter");

    let tiny = (1.0f32 + f32::EPSILON).to_le_bytes();
    let changed = tensor_set_digest([
        ("a", [1usize].as_slice(), tiny.as_slice()),
        ("b", [1usize].as_slice(), right_bytes.as_slice()),
    ]);
    assert_ne!(forward, changed, "a one-ulp change must change the digest");

    // The name and the shape are both part of the digest, not just the bytes.
    assert_ne!(
        forward,
        tensor_set_digest([
            ("a", [1usize].as_slice(), right_bytes.as_slice()),
            ("b", [1usize].as_slice(), left_bytes.as_slice()),
        ]),
        "swapping two tensors' contents must change the digest"
    );
    assert_ne!(
        forward,
        tensor_set_digest([
            ("a", [1usize, 1].as_slice(), left_bytes.as_slice()),
            ("b", [1usize].as_slice(), right_bytes.as_slice()),
        ]),
        "changing a shape must change the digest"
    );
}

#[test]
fn sha256_matches_a_known_vector() {
    // The empty-string vector, so a change to the hash helper is caught here rather than in a
    // package whose `hashes.json` silently stopped matching anything.
    assert_eq!(
        sha256(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn the_package_documents_state_the_real_channel_order() {
    // A consumer that read the 10 channels as [all object, all text] would decode garbage. The
    // labels document must carry the interleaved order, and the two centre channels must be 0/1.
    let labels = paramend_onnx_export::labels_document();
    let classes = must(labels["classes"].as_array(), "classes");
    assert_eq!(classes.len(), 2);
    assert_eq!(classes[0]["name"], "object");
    assert_eq!(classes[0]["centre_channel"], 0);
    assert_eq!(classes[1]["name"], "text");
    assert_eq!(classes[1]["centre_channel"], 1);
    assert_eq!(
        must(classes[0]["candidate_cap"].as_u64(), "object cap"),
        paramend::detection::OBJECT_CANDIDATE_LIMIT as u64
    );
    assert_eq!(
        must(classes[1]["candidate_cap"].as_u64(), "text cap"),
        paramend::detection::TEXT_CANDIDATE_LIMIT as u64
    );
    let channels = must(labels["raw_channel_semantics"].as_array(), "channels");
    assert_eq!(channels.len(), 10, "every raw channel must be described");
}

#[test]
fn postprocessing_document_carries_the_decode_contract() {
    let document = paramend_onnx_export::postprocessing_document();
    let steps = must(document["steps"].as_array(), "steps");
    assert_eq!(steps.len(), 7, "sigmoid..cap");
    assert_eq!(document["input"]["grid"], 64);
    let confidence = must(document["steps"][2]["confidence"].as_f64(), "confidence");
    let nms_iou = must(document["steps"][5]["nms_iou"].as_f64(), "nms_iou");
    assert!((confidence - 0.3).abs() < 1e-6);
    assert!((nms_iou - 0.5).abs() < 1e-6);
    // The coordinate convention is the thing most easily got wrong by a consumer.
    assert_eq!(document["coordinate_conventions"]["box_format"], "x0y0x1y1");
    assert_eq!(
        document["coordinate_conventions"]["origin"],
        "top-left of the canvas"
    );
    assert_eq!(document["steps"][6]["object_cap"], 64);
    assert_eq!(document["steps"][6]["text_cap"], 32);
}

#[test]
fn declared_tolerances_are_the_crates_frozen_values() {
    // Declared before measurement, and taken from the crate rather than retyped, so a crate change
    // shows up as a failing test rather than as a silently different contract.
    let tolerances = paramend_onnx_export::Tolerances::declared();
    assert_eq!(tolerances.logits_absolute, paramend::neck::FORWARD_ABSOLUTE);
    assert_eq!(tolerances.logits_relative, paramend::neck::RELATIVE);
    assert_eq!(tolerances.decoded.box_iou_min, 0.999);
    assert_eq!(tolerances.decoded.corner_canvas_fraction_max, 1e-3);
    assert_eq!(tolerances.decoded.score_absolute_max, 1e-4);
    assert!(tolerances.decoded.require_identical_set);
}

#[test]
fn emitted_document_kinds_are_paramend_owned() {
    assert_eq!(paramend::export::MANIFEST_KIND, "paramend.onnx-manifest");
    assert_eq!(paramend::export::FIXTURE_KIND, "paramend.onnx-fixture");
    assert_eq!(
        paramend_onnx_export::labels_document()["kind"],
        "paramend.detection-labels"
    );
    assert_eq!(
        paramend_onnx_export::postprocessing_document()["kind"],
        "paramend.postprocessing"
    );
}

#[test]
fn emitted_verifier_copies_carry_the_pillow_notice() {
    let dir = std::env::temp_dir().join(format!(
        "paramend-onnx-export-notice-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    must_ok(std::fs::create_dir_all(&dir), "create notice scratch");
    let path = must_ok(
        paramend_onnx_export::write_verify_py(&dir),
        "write verifier",
    );
    assert_eq!(
        must_ok(std::fs::read(&path), "read verifier"),
        paramend_onnx_export::VERIFY_PY.as_bytes()
    );
    let license_path = dir.join(paramend_onnx_export::VERIFIER_LICENSE_PATH);
    let license = must_ok(std::fs::read_to_string(&license_path), "read notice");
    assert_eq!(license, paramend_onnx_export::VERIFIER_LICENSE_TEXT);
    assert!(license.contains("MIT-CMU License"));
    assert!(license.contains("Secret Labs AB"));
    // Every emitted package carries the complete product notice set so `verify.py`'s
    // `THIRD_PARTY_NOTICES.md`/`LICENSES/...` references resolve inside the package.
    for &(relative, expected_text) in paramend_onnx_export::PACKAGE_NOTICE_FILES {
        let notice_path = dir.join(relative);
        let notice = must_ok(
            std::fs::read_to_string(&notice_path),
            "read emitted package notice",
        );
        assert_eq!(&notice, expected_text, "notice content: {relative}");
    }
    let hashes = must_ok(
        paramend_onnx_export::hashes_document(&dir, &["hashes.json"]),
        "package hashes",
    );
    let names: Vec<String> = must(hashes["files"].as_array(), "files")
        .iter()
        .filter_map(|entry| entry["file"].as_str().map(str::to_owned))
        .collect();
    assert!(names.contains(&"verify.py".to_owned()));
    assert!(names.contains(&paramend_onnx_export::VERIFIER_LICENSE_PATH.to_owned()));
    for &(relative, _) in paramend_onnx_export::PACKAGE_NOTICE_FILES {
        assert!(
            names.contains(&relative.to_string()),
            "notice file missing from hashes.json: {relative}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_embedded_verifier_is_the_repository_verifier() {
    // `verify.py` in the package is written from `include_str!`, so this asserts the property that
    // makes the hashed script the one a third party runs.
    let embedded = paramend_onnx_export::VERIFY_PY;
    assert!(embedded.starts_with("#!/usr/bin/env python3"));
    assert!(embedded.contains("onnxruntime"));
    assert!(embedded.contains("EXIT_FINAL"));
    // It must not import anything outside the declared dependency set.
    for forbidden in [
        "import torch",
        "import onnxruntime as ort  # noqa",
        "import PIL",
    ] {
        assert!(
            !embedded.contains(forbidden),
            "verifier must not depend on {forbidden}"
        );
    }
}

#[test]
fn the_original_checkpoint_hash_is_recorded() {
    // The hash used to label every baseline run. It is a constant so a run
    // against the pristine release is labelled automatically rather than by whoever writes the
    // report remembering to.
    assert_eq!(
        paramend_onnx_export::ORIGINAL_CHECKPOINT_SHA256,
        "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd"
    );
    assert_eq!(paramend_onnx_export::ORIGINAL_CHECKPOINT_SHA256.len(), 64);
}
