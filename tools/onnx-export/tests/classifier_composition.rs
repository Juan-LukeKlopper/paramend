//! Composition identity for the region_v2 classifier tensors and the metadata it emits.
//!
//! These tests write tiny synthetic safetensors files into a scratch directory. They do not
//! need a model, a checkpoint or a real archive.

use safetensors::tensor::{TensorView, serialize};
use safetensors::{Dtype, SafeTensors};
use std::fs;
use std::path::{Path, PathBuf};

const WEIGHT: &str = "paramend/region_v2/kernel";
const BIAS: &str = "paramend/region_v2/bias";

type Tensor<'a> = (String, Vec<usize>, Vec<u8>, Dtype);

fn f32_tensor(name: &str, shape: Vec<usize>, values: &[f32]) -> Tensor<'static> {
    (
        name.to_owned(),
        shape,
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        Dtype::F32,
    )
}

fn f64_zeros(name: &str, shape: Vec<usize>, elements: usize) -> Tensor<'static> {
    (name.to_owned(), shape, vec![0u8; elements * 8], Dtype::F64)
}

fn write_checkpoint(path: &Path, tensors: &[Tensor<'_>]) {
    let views: Vec<(String, TensorView)> = tensors
        .iter()
        .map(|(name, shape, data, dtype)| {
            let view = TensorView::new(*dtype, shape.clone(), data)
                .unwrap_or_else(|error| panic!("tensor view {name}: {error}"));
            (name.clone(), view)
        })
        .collect();
    let bytes = serialize(views, &None).unwrap_or_else(|error| panic!("serialize: {error}"));
    fs::write(path, bytes).unwrap_or_else(|error| panic!("write {}: {error}", path.display()));
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "paramend-classifier-composition-{name}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    if let Err(error) = fs::create_dir_all(&dir) {
        panic!("create scratch {}: {error}", dir.display());
    }
    dir
}

fn base() -> Vec<Tensor<'static>> {
    vec![f32_tensor("stem/sample", vec![1], &[3.0])]
}

fn compose(
    dir: &Path,
    trained: &[Tensor<'_>],
) -> Result<paramend_onnx_export::CompositionReport, String> {
    let base_path = dir.join("base.safetensors");
    let trained_path = dir.join("trained.safetensors");
    let out_path = dir.join("composed.safetensors");
    write_checkpoint(&base_path, &base());
    write_checkpoint(&trained_path, trained);
    paramend_onnx_export::compose_checkpoint(&base_path, &trained_path, &out_path, None)
        .map_err(|error| error.to_string())
}

#[test]
fn compose_accepts_the_region_v2_pair_and_writes_paramend_metadata() {
    let dir = scratch("ok");
    let weight_values = vec![0.25f32; 512 * 2];
    let bias_values = [0.5f32, -0.5f32];
    let trained = vec![
        f32_tensor(WEIGHT, vec![512, 2], &weight_values),
        f32_tensor(BIAS, vec![2], &bias_values),
    ];
    let report = compose(&dir, &trained).unwrap_or_else(|error| panic!("compose: {error}"));
    assert_eq!(report.substituted_count, 2);
    assert_eq!(report.inherited_count, 1);
    assert_eq!(report.substituted, vec![BIAS.to_owned(), WEIGHT.to_owned()]);

    let bytes =
        fs::read(dir.join("composed.safetensors")).unwrap_or_else(|error| panic!("read: {error}"));
    let archived =
        SafeTensors::deserialize(&bytes).unwrap_or_else(|error| panic!("parse: {error}"));
    let (_, header) =
        SafeTensors::read_metadata(&bytes).unwrap_or_else(|error| panic!("header: {error}"));
    let metadata = header.metadata();
    let metadata = metadata
        .as_ref()
        .unwrap_or_else(|| panic!("metadata missing"));
    let mut keys: Vec<&str> = metadata.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "paramend.composed_from_base_sha256",
            "paramend.composed_from_trained_sha256",
            "paramend.composed_substituted",
        ]
    );
    assert_eq!(
        metadata
            .get("paramend.composed_substituted")
            .map(String::as_str),
        Some("2")
    );

    let mut names: Vec<String> = archived
        .tensors()
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    names.sort();
    assert_eq!(
        names,
        vec![BIAS.to_owned(), WEIGHT.to_owned(), "stem/sample".to_owned()]
    );
    let stored_weight = archived
        .tensor(WEIGHT)
        .unwrap_or_else(|error| panic!("weight: {error}"));
    assert_eq!(stored_weight.shape(), &[512, 2]);
    assert_eq!(
        stored_weight.data(),
        weight_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
            .as_slice()
    );
    let stored_bias = archived
        .tensor(BIAS)
        .unwrap_or_else(|error| panic!("bias: {error}"));
    assert_eq!(stored_bias.shape(), &[2]);
    assert_eq!(
        stored_bias.data(),
        bias_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
            .as_slice()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn compose_rejects_missing_members_mixed_keys_unexpected_tensors_and_wrong_shapes() {
    let dir = scratch("reject");
    let weight = f32_tensor(WEIGHT, vec![512, 2], &vec![0.0f32; 1024]);
    let bias = f32_tensor(BIAS, vec![2], &[0.0f32, 0.0]);
    // Missing member of the declared pair.
    assert!(compose(&dir, std::slice::from_ref(&weight)).is_err());
    assert!(compose(&dir, std::slice::from_ref(&bias)).is_err());
    // New pair plus an unexpected tensor.
    assert!(
        compose(
            &dir,
            &[
                weight.clone(),
                bias.clone(),
                f32_tensor("extra/tensor", vec![1], &[1.0])
            ]
        )
        .is_err()
    );
    // Both naming styles at once (a mixed kernel set) must be refused.
    assert!(
        compose(
            &dir,
            &[
                weight.clone(),
                bias.clone(),
                f32_tensor(
                    "legacy/region_classifier/kernel",
                    vec![512, 2],
                    &vec![0.0f32; 1024]
                ),
            ],
        )
        .is_err()
    );
    // Wrong shapes and an inadmissible class count.
    assert!(
        compose(
            &dir,
            &[
                f32_tensor(WEIGHT, vec![511, 2], &vec![0.0f32; 1022]),
                bias.clone()
            ]
        )
        .is_err()
    );
    assert!(
        compose(
            &dir,
            &[weight.clone(), f32_tensor(BIAS, vec![3], &[0.0f32; 3])]
        )
        .is_err()
    );
    assert!(
        compose(
            &dir,
            &[
                f32_tensor(WEIGHT, vec![512, 1], &vec![0.0f32; 512]),
                f32_tensor(BIAS, vec![1], &[0.0f32])
            ]
        )
        .is_err()
    );
    // Wrong dtype is refused before it can reach the emitted file.
    assert!(
        compose(
            &dir,
            &[
                f64_zeros(WEIGHT, vec![512, 2], 1024),
                f64_zeros(BIAS, vec![2], 2),
            ],
        )
        .is_err()
    );
    // The accepting baseline still works in this scratch directory.
    assert!(compose(&dir, &[weight, bias]).is_ok());
    let _ = fs::remove_dir_all(&dir);
}
