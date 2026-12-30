//! The public API contract, exercised from outside the crate.
//!
//! An integration test in `tests/` is a **separate crate** that can only see `paramend`'s
//! public surface plus the package's own dependencies. It therefore fails to compile if a
//! re-export disappears, and it cannot reach a private module even by accident. That is exactly
//! the guarantee an external consumer needs.
//!
//! Every test here builds its own checkpoint from the crate's two public shape maps
//! (`paramend::encoder::parameter_shapes` and `paramend::neck::parameter_shapes`), so no
//! pretrained artifact, no dataset file, no `runs/` directory and no SQLite database are needed.
#[path = "../src/test_support.rs"]
mod test_support;

use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData, backend::Backend},
};
use paramend::{Encoder, NeckParams, TrainableGroups};
use safetensors::{
    SafeTensors,
    tensor::{Dtype, TensorView},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = Autodiff<NdArray<f32>>;

/// Canvas 32 with one valid stride-32 token: the cheapest full-encoder execution.
const CANVAS: usize = 32;
/// Encoder output width.
const FEATURES: usize = 512;

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

/// Deterministic `[-0.05, 0.05)` weights: no RNG crate, no OS entropy, no checked-in artifact.
fn stream(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.1
    }
}

/// Every encoder tensor with its exact public shape, plus every neck/head tensor.
fn full_shape_map() -> BTreeMap<String, Vec<usize>> {
    let mut map: BTreeMap<String, Vec<usize>> = paramend::encoder::parameter_shapes();
    for (name, shape) in paramend::neck::parameter_shapes() {
        let previous = map.insert(name.to_owned(), shape);
        assert!(previous.is_none(), "duplicate tensor name {name}");
    }
    map
}

/// Write `map` as a safetensors file with deterministic values.
fn write_checkpoint(path: &Path, map: &BTreeMap<String, Vec<usize>>, seed: u64) -> Result<()> {
    let mut next = stream(seed);
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(map.len());
    for (name, shape) in map {
        let count = shape.iter().product::<usize>();
        let bytes: Vec<u8> = (0..count).flat_map(|_| next().to_le_bytes()).collect();
        owned.push((name.clone(), shape.clone(), bytes));
    }
    let views: Result<Vec<(&str, TensorView<'_>)>> = owned
        .iter()
        .map(|(name, shape, bytes)| {
            Ok((
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), bytes)
                    .map_err(|error| anyhow::anyhow!("view {name}: {error}"))?,
            ))
        })
        .collect();
    safetensors::tensor::serialize_to_file(views?, &None, path)
        .map_err(|error| anyhow::anyhow!("write {}: {error}", path.display()))?;
    Ok(())
}

/// A scratch directory under the shared runner scratch root, unique per test, removed on drop.
struct Scratch(test_support::ScratchDir);

impl Scratch {
    fn new(name: &str) -> Result<Self> {
        Ok(Self(test_support::scratch_root(name)?))
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

fn image(seed: u64) -> Result<Tensor<B, 4>> {
    let device = <B as Backend>::Device::default();
    let mut next = stream(seed);
    let data: Vec<f32> = (0..3 * CANVAS * CANVAS).map(|_| next() * 10.0).collect();
    Ok(Tensor::from_data(
        TensorData::new(data, [1, 3, CANVAS, CANVAS]),
        &device,
    ))
}

fn values<Bk: Backend, const D: usize>(tensor: Tensor<Bk, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|error| anyhow::anyhow!("tensor data {error:?}"))?
        .to_vec())
}

fn maximum_error(left: &[f32], right: &[f32]) -> Result<f64> {
    ensure!(
        left.len() == right.len() && !left.is_empty(),
        "length mismatch {} vs {}",
        left.len(),
        right.len()
    );
    Ok(left
        .iter()
        .zip(right)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max))
}

// ---------------------------------------------------------------------------------------------
// 1. The public surface exists and has the documented signatures
// ---------------------------------------------------------------------------------------------

/// Fails to compile — not merely to run — if any name below stops being reachable from the crate
/// root, or if any of the signatures this consumer depends on changes.
///
/// The bindings are deliberately *uses* of each item rather than `fn`-pointer type assertions:
/// clippy's `type_complexity` rejects long pointer types, and a use site is a stronger check
/// anyway, because a wrong argument type is an error at the call rather than at the annotation.
#[test]
fn documented_public_surface_is_reachable_from_the_crate_root() -> Result<()> {
    let scratch = Scratch::new("surface")?;
    let checkpoint = scratch.join("checkpoint.safetensors");
    write_checkpoint(&checkpoint, &full_shape_map(), 0x5151_5151_5151_5151)?;
    let device = <B as Backend>::Device::default();
    let sample = image(3)?;

    // Both public shape maps, reached through their modules rather than the crate root.
    let encoder_shapes: BTreeMap<String, Vec<usize>> = paramend::encoder::parameter_shapes();
    let neck_shapes: Vec<(&'static str, Vec<usize>)> = paramend::neck::parameter_shapes();
    assert_eq!(encoder_shapes.len(), 417);
    assert_eq!(neck_shapes.len(), 18);

    // Encoder surface.
    let groups = TrainableGroups {
        prefixes: vec!["stem/".to_owned()],
    };
    let all = TrainableGroups::all();
    assert!(all.matches("stem/w0") && !TrainableGroups::default().matches("stem/w0"));
    assert_eq!(groups.prefixes, vec!["stem/".to_owned()]);
    assert!(groups.matches("stem/norm_0/scale") && !groups.matches("body_0/grn/beta"));

    let mut encoder = Encoder::<B>::from_checkpoint(&checkpoint, &device, groups)?;
    let trainable: usize = encoder.trainable_parameters();
    let trainable_tensors = encoder
        .weights
        .keys()
        .filter(|name| encoder.groups.matches(name))
        .count();
    assert!(trainable > 0 && trainable_tensors > 0);
    let _: Tensor<B, 3> = encoder.forward(sample.clone(), CANVAS, CANVAS)?;
    let (e, s16, s8): (Tensor<B, 3>, Tensor<B, 4>, Tensor<B, 4>) =
        encoder.forward_dense(sample.clone(), CANVAS, CANVAS)?;
    assert_eq!(
        (e.dims(), s16.dims(), s8.dims()),
        ([1, 1, FEATURES], [1, 256, 2, 2], [1, 128, 4, 4])
    );
    let mask: Tensor<B, 4> = paramend::spatial_mask(CANVAS, CANVAS, CANVAS, CANVAS, 16, &device);
    assert_eq!(mask.dims(), [1, 1, 2, 2]);

    let loss = e.powf_scalar(2.0).mean();
    let grads = loss.backward();
    // `step_sgd` reports one gradient norm per *tensor*, not per parameter.
    let norms: BTreeMap<String, f64> = encoder.step_sgd(&grads, 1e-6)?;
    assert_eq!(norms.len(), trainable_tensors);
    let saved = scratch.join("surface-saved.safetensors");
    encoder.save_checkpoint(&checkpoint, &saved)?;

    // Component surface: the dense neck, the raw head, and the typed neck error.
    let mut neck: NeckParams<B> = NeckParams::from_checkpoint(&checkpoint, &device)?;
    assert_eq!(neck.channels(), 128);
    assert!(neck.elements() > 0);
    let (e, s16, s8) = encoder.forward_dense(sample, CANVAS, CANVAS)?;
    let dense: Tensor<B, 4> = paramend::mirage_neck(
        e,
        s16,
        s8,
        paramend::spatial_mask(CANVAS, CANVAS, CANVAS, CANVAS, 16, &device),
        paramend::spatial_mask(CANVAS, CANVAS, CANVAS, CANVAS, 8, &device),
        &neck,
    )
    .map_err(|error| anyhow::anyhow!("mirage_neck: {error}"))?;
    assert_eq!(dense.dims(), [1, 128, 4, 4]);
    let raw: Tensor<B, 4> =
        paramend::raw_head(dense, neck.head_out.clone(), neck.head_bias.clone())
            .map_err(|error| anyhow::anyhow!("raw_head: {error}"))?;
    assert_eq!(raw.dims(), [1, 4, 4, paramend::DETECTION_CHANNELS]);
    let raw_loss = raw.powf_scalar(2.0).mean();
    let raw_grads = raw_loss.backward();
    let neck_norms: BTreeMap<String, f64> = neck
        .step_sgd(&raw_grads, 1e-6)
        .map_err(|error| anyhow::anyhow!("NeckParams::step_sgd: {error}"))?;
    assert_eq!(neck_norms.len(), neck_shapes.len());
    // The typed error is matchable, which is the point of it existing.
    let typed: Result<NeckParams<B>, paramend::neck::NeckError> =
        NeckParams::from_checkpoint(Path::new("/paramend-nonexistent.safetensors"), &device);
    assert!(matches!(typed, Err(paramend::neck::NeckError::Io { .. })));

    // Detection is a *separate, optional* module: reachable, but not required by the
    // encoder/neck path above. A consumer that never detects anything still compiles.
    let config = paramend::DetectionConfig::default();
    assert!(config.validate().is_ok());
    assert_eq!(
        paramend::intersection_over_union([0., 0., 1., 1.], [0., 0., 1., 1.]),
        1.0
    );

    // `mask` and `reader` are `pub mod` with no root re-export, so a consumer must name the
    // module path. They are reachable; only the crate root is silent about them.
    let mask_shapes: Vec<(String, Vec<usize>)> = paramend::mask::parameter_shapes();
    assert!(!mask_shapes.is_empty());
    let mask_error = paramend::mask::MaskError::Shape {
        context: "mask probe".to_owned(),
        expected: vec![1],
        found: vec![2],
    };
    assert!(format!("{mask_error}").contains("mask probe"));
    let _ = std::any::type_name::<paramend::reader::ReaderError>();

    // `semantic` is a declared but empty module: importing it must still compile.
    #[allow(unused_imports)]
    use paramend::semantic as _declared_but_empty;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 2. Frozen by default; explicit selection is exact
// ---------------------------------------------------------------------------------------------

/// `TrainableGroups::default()` is the frozen configuration: no prefix, so no trainable
/// parameter anywhere in the encoder, and `step_sgd` has nothing to touch.
#[test]
fn default_trainable_groups_is_frozen() -> Result<()> {
    let scratch = Scratch::new("frozen")?;
    let checkpoint = scratch.join("checkpoint.safetensors");
    write_checkpoint(&checkpoint, &full_shape_map(), 0x1234_5678_9abc_def0)?;

    let device = <B as Backend>::Device::default();
    let frozen = Encoder::<B>::from_checkpoint(&checkpoint, &device, TrainableGroups::default())?;

    assert_eq!(frozen.trainable_parameters(), 0);
    let total: usize = paramend::encoder::parameter_shapes()
        .values()
        .map(|shape| shape.iter().product::<usize>())
        .sum();
    assert_eq!(
        Encoder::<B>::from_checkpoint(&checkpoint, &device, TrainableGroups::all())?
            .trainable_parameters(),
        total,
        "TrainableGroups::all() must select every encoder parameter"
    );
    for name in frozen.weights.keys() {
        assert!(
            !frozen.groups.matches(name),
            "{name} is trainable under TrainableGroups::default()"
        );
    }

    // Nothing is trainable, so an explicit step over a real gradient map returns an empty report.
    let loss = frozen
        .forward_dense(image(7)?, CANVAS, CANVAS)?
        .0
        .powf_scalar(2.0)
        .mean();
    let grads = loss.backward();
    let mut frozen = frozen;
    let norms = frozen.step_sgd(&grads, 0.1)?;
    assert!(
        norms.is_empty(),
        "a frozen encoder stepped {} tensors",
        norms.len()
    );
    Ok(())
}

/// Prefix selection is a filter over the exact public shape map, and a prefix that selects
/// nothing is refused rather than silently ignored.
#[test]
fn prefix_selection_is_exact_and_refuses_an_empty_match() -> Result<()> {
    let scratch = Scratch::new("select")?;
    let checkpoint = scratch.join("checkpoint.safetensors");
    write_checkpoint(&checkpoint, &full_shape_map(), 0x0f0f_0f0f_0f0f_0f0f)?;
    let device = <B as Backend>::Device::default();
    let shapes = paramend::encoder::parameter_shapes();

    let groups = TrainableGroups {
        prefixes: vec!["stem/".to_owned(), "body_15/".to_owned()],
    };
    let encoder = Encoder::<B>::from_checkpoint(&checkpoint, &device, groups.clone())?;
    let expected: BTreeSet<&String> = shapes.keys().filter(|name| groups.matches(name)).collect();
    let selected: BTreeSet<&String> = encoder
        .weights
        .keys()
        .filter(|name| groups.matches(name))
        .collect();
    assert_eq!(selected, expected, "selection differs from the shape map");
    let expected_parameters: usize = expected
        .iter()
        .map(|name| shapes[*name].iter().product::<usize>())
        .sum();
    assert_eq!(encoder.trainable_parameters(), expected_parameters);
    assert!(
        selected.len() < shapes.len(),
        "the fixture selection covers the whole encoder"
    );

    let refusal = Encoder::<B>::from_checkpoint(
        &checkpoint,
        &device,
        TrainableGroups {
            prefixes: vec!["does_not_exist/".to_owned()],
        },
    );
    let error = refusal
        .err()
        .context("an unmatched prefix was accepted")?
        .to_string();
    assert!(
        error.contains("trainable prefix matches no encoder parameter"),
        "unexpected message: {error}"
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 3. Wrong shapes are rejected
// ---------------------------------------------------------------------------------------------

/// The encoder loader validates every tensor's dtype, shape and finiteness before it builds the
/// graph. **The encoder's errors are `anyhow::Error`, not a typed enum**, and its shape message
/// names the tensor and the expected shape but *not* the found shape — both are recorded as gaps
/// in `docs/reference/DEVELOPER_API.md`. This test pins the message a consumer can actually rely on.
#[test]
fn wrong_shape_encoder_tensor_is_rejected_with_named_context() -> Result<()> {
    let scratch = Scratch::new("wrong-shape")?;
    let device = <B as Backend>::Device::default();
    let valid = scratch.join("valid.safetensors");
    write_checkpoint(&valid, &full_shape_map(), 0xdead_beef_cafe_0001)?;
    // The control: the same generation path with the right shapes loads.
    Encoder::<B>::from_checkpoint(&valid, &device, TrainableGroups::default())
        .context("the intact checkpoint did not load")?;

    // 1. A tensor with the right name and the wrong shape.
    let mut wrong = full_shape_map();
    let name = "stem/norm_0/scale".to_owned();
    assert_eq!(wrong[&name], vec![32], "fixture shape changed");
    wrong.insert(name.clone(), vec![64]);
    let path = scratch.join("wrong-shape.safetensors");
    write_checkpoint(&path, &wrong, 0xdead_beef_cafe_0002)?;
    let error = Encoder::<B>::from_checkpoint(&path, &device, TrainableGroups::default())
        .err()
        .context("a wrong-shaped tensor was accepted")?
        .to_string();
    assert!(
        error.contains(&name) && error.contains("[32]"),
        "the shape error must name the tensor and the expected shape, got: {error}"
    );

    // 2. A tensor that is missing entirely.
    let mut missing = full_shape_map();
    missing.remove("top_0/attn_gate");
    let path = scratch.join("missing.safetensors");
    write_checkpoint(&path, &missing, 0xdead_beef_cafe_0003)?;
    let error = Encoder::<B>::from_checkpoint(&path, &device, TrainableGroups::default())
        .err()
        .context("a missing tensor was accepted")?
        .to_string();
    assert!(
        error.contains("top_0/attn_gate") && error.contains("missing"),
        "the missing-tensor error must name the tensor, got: {error}"
    );

    // 3. Non-finite weights.
    // A NaN spliced into the first element of one tensor; every other tensor stays finite.
    let nan = full_shape_map();
    let mut next = stream(0xdead_beef_cafe_0004);
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(nan.len());
    for (tensor, shape) in &nan {
        let count = shape.iter().product::<usize>();
        if tensor == &name {
            let mut data: Vec<u8> = (0..count).flat_map(|_| next().to_le_bytes()).collect();
            data[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
            owned.push((tensor.clone(), shape.clone(), data));
        } else {
            owned.push((
                tensor.clone(),
                shape.clone(),
                (0..count).flat_map(|_| next().to_le_bytes()).collect(),
            ));
        }
    }
    let views: Result<Vec<(&str, TensorView<'_>)>> = owned
        .iter()
        .map(|(tensor, shape, data)| {
            Ok((
                tensor.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), data)
                    .map_err(|error| anyhow::anyhow!("view {tensor}: {error}"))?,
            ))
        })
        .collect();
    let path = scratch.join("nonfinite.safetensors");
    safetensors::tensor::serialize_to_file(views?, &None, &path)
        .map_err(|error| anyhow::anyhow!("serialize: {error}"))?;
    let error = Encoder::<B>::from_checkpoint(&path, &device, TrainableGroups::default())
        .err()
        .context("a non-finite tensor was accepted")?
        .to_string();
    assert!(
        error.contains(&name) && error.contains("nonfinite"),
        "the finiteness error must name the tensor, got: {error}"
    );
    Ok(())
}

/// The neck is the component with a **typed** error, so a consumer can match on it.
#[test]
fn wrong_shape_neck_tensor_is_a_typed_error() -> Result<()> {
    let scratch = Scratch::new("neck-shape")?;
    let device = <B as Backend>::Device::default();
    let mut wrong = full_shape_map();
    let name = "dense/coarse/kernel".to_owned();
    assert_eq!(wrong[&name], vec![512, 128]);
    wrong.insert(name.clone(), vec![512, 64]);
    let path = scratch.join("wrong-neck.safetensors");
    write_checkpoint(&path, &wrong, 0xfeed_face_0000_0001)?;

    match NeckParams::<B>::from_checkpoint(&path, &device) {
        Err(paramend::neck::NeckError::Shape {
            context,
            expected,
            found,
        }) => {
            assert_eq!(context, name);
            assert_eq!(expected, vec![512, 128]);
            assert_eq!(found, vec![512, 64]);
        }
        Err(other) => anyhow::bail!("expected NeckError::Shape, got {other:?}"),
        Ok(_) => anyhow::bail!("a wrong-shaped neck tensor was accepted"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 4. Save then reload reproduces outputs exactly
// ---------------------------------------------------------------------------------------------

/// Train, save, reload with `TrainableGroups::default()`, then require **bit equality** on all
/// 417 weights and on the encoder output. Also asserts that the reloaded encoder is frozen and
/// that the reload test is not vacuous: the weights really did change before saving.
#[test]
fn save_then_reload_reproduces_weights_and_outputs_exactly() -> Result<()> {
    let started = Instant::now();
    let scratch = Scratch::new("reload")?;
    let checkpoint = scratch.join("checkpoint.safetensors");
    write_checkpoint(&checkpoint, &full_shape_map(), 0x00c0_ffee_0000_0001)?;
    let device = <B as Backend>::Device::default();

    let groups = TrainableGroups {
        prefixes: vec!["stem/".to_owned()],
    };
    let mut encoder = Encoder::<B>::from_checkpoint(&checkpoint, &device, groups.clone())?;
    let pristine = snapshot(&encoder)?;
    let sample = image(11)?;

    // Two real SGD steps so the saved state differs from the input file.
    for step in 0..2 {
        let (e, _, _) = encoder.forward_dense(sample.clone(), CANVAS, CANVAS)?;
        let loss = e.powf_scalar(2.0).mean();
        let grads = loss.backward();
        let norms = encoder.step_sgd(&grads, 1e-6)?;
        assert!(!norms.is_empty(), "step {step} updated no tensor");
        assert!(
            norms.values().all(|norm| norm.is_finite()),
            "step {step} produced a non-finite gradient norm"
        );
    }
    let trained = snapshot(&encoder)?;
    let delta = maximum_error(&flatten(&pristine), &flatten(&trained))?;
    assert!(
        delta > 0.0,
        "the trained weights equal the input checkpoint"
    );
    let frozen_delta = maximum_error(
        &flatten(&pristine_only(&pristine, &groups, false)),
        &flatten(&pristine_only(&trained, &groups, false)),
    )?;
    assert_eq!(frozen_delta, 0.0, "a frozen tensor moved during training");

    let (output, s16, s8) = encoder.forward_dense(sample.clone(), CANVAS, CANVAS)?;
    let output = values(output)?;
    let s16 = values(s16)?;
    let s8 = values(s8)?;

    let saved = scratch.join("saved.safetensors");
    encoder.save_checkpoint(&checkpoint, &saved)?;
    // The saved file is a complete checkpoint: it keeps every original tensor, not just the
    // trainable ones. Assert that independently of the loader.
    let bytes = fs::read(&saved)?;
    let archive = SafeTensors::deserialize(&bytes)?;
    assert_eq!(
        archive.tensors().len(),
        full_shape_map().len(),
        "the saved checkpoint lost tensors"
    );

    let reloaded = Encoder::<B>::from_checkpoint(&saved, &device, TrainableGroups::default())?;
    assert_eq!(
        reloaded.trainable_parameters(),
        0,
        "a reload with TrainableGroups::default() must be frozen"
    );
    let restored = snapshot(&reloaded)?;
    assert_eq!(restored.len(), trained.len(), "reload lost tensors");
    let weight_error = maximum_error(&flatten(&trained), &flatten(&restored))?;
    assert_eq!(
        weight_error, 0.0,
        "reloaded weights differ by {weight_error:e}"
    );

    let (again, again_s16, again_s8) = reloaded.forward_dense(sample, CANVAS, CANVAS)?;
    let output_error = maximum_error(&output, &values(again)?)?;
    let s16_error = maximum_error(&s16, &values(again_s16)?)?;
    let s8_error = maximum_error(&s8, &values(again_s8)?)?;
    assert_eq!(output_error, 0.0, "reloaded E differs by {output_error:e}");
    assert_eq!(s16_error, 0.0, "reloaded S16 differs by {s16_error:e}");
    assert_eq!(s8_error, 0.0, "reloaded S8 differs by {s8_error:e}");
    assert!(
        output.iter().any(|value| *value != 0.0),
        "the compared E is all zeros, so the comparison proves nothing"
    );
    assert_eq!((output.len(), s16.len()), (FEATURES, 256 * 4));
    println!(
        "reload test: {} weights, {} E values; trained max |dtheta| {delta:e}; \
         weight error {weight_error:e}; E/S16/S8 errors {output_error:e}/{s16_error:e}/{s8_error:e} \
         in {:.1}s",
        flatten(&trained).len(),
        output.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Every encoder tensor with its values.
fn snapshot(encoder: &Encoder<B>) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut map = BTreeMap::new();
    for (name, tensor) in &encoder.weights {
        map.insert(name.clone(), values(tensor.clone())?);
    }
    Ok(map)
}

fn flatten(map: &BTreeMap<String, Vec<f32>>) -> Vec<f32> {
    let mut out = Vec::new();
    for values in map.values() {
        out.extend_from_slice(values);
    }
    out
}

/// The subset of a snapshot that is (or is not) selected by `groups`, in the same key order.
fn pristine_only(
    map: &BTreeMap<String, Vec<f32>>,
    groups: &TrainableGroups,
    selected: bool,
) -> BTreeMap<String, Vec<f32>> {
    map.iter()
        .filter(|(name, _)| groups.matches(name) == selected)
        .map(|(name, values)| (name.clone(), values.clone()))
        .collect()
}
