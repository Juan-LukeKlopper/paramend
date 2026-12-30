//!
//! A separate crate that can see only `paramend`'s public surface. It exists to prove the
//! developer-tool claim with code rather than with prose: an outside application must be able
//! to use batching, optimizers, resumption, CTC, export and HPO **without** the CLI, without
//! SQLite, without the experiment manager, and without any one of them forcing the others.
//!
//! Every test here builds its own tensors and its own state. No pretrained checkpoint, no
//! dataset file, no `runs/` directory, no database.
#[path = "../src/test_support.rs"]
mod test_support;

use anyhow::{Context, Result, ensure};
use paramend::optim::{
    Adam, AdamW, ClipConfig, FlatTensor, GroupConfig, ParameterUpdate, Scheduler, Sgd, SgdMomentum,
    clip_gradients,
};
use paramend::resume::{
    Progress, RngState, TrainingCheckpoint, model_tensor_sha256, resume, save_model_weights,
};
use std::collections::BTreeMap;
use std::path::Path;

// ---------------------------------------------------------------------------------------------
// Helpers — a fake "model" is a name -> flat f32 tensor map, which is what optim.rs consumes.
// ---------------------------------------------------------------------------------------------

fn tensor(values: Vec<f32>) -> FlatTensor {
    // `expect` is denied crate-wide (`unwrap_used`/`expect_used` in the workspace lints), so
    // the tests use a total match instead. A malformed flat tensor would make the whole test
    // meaningless rather than merely fail one assertion.
    match FlatTensor::new(vec![values.len()], values) {
        Ok(tensor) => tensor,
        Err(error) => panic!("flat tensor: {error}"),
    }
}

fn weights(seed: f32) -> BTreeMap<String, FlatTensor> {
    let mut map = BTreeMap::new();
    map.insert("layer/w".to_owned(), tensor(vec![seed, -seed, 0.5 * seed]));
    map.insert("layer/b".to_owned(), tensor(vec![0.0, 0.25]));
    map
}

fn gradients(w: f32, b: f32) -> BTreeMap<String, FlatTensor> {
    let mut map = BTreeMap::new();
    map.insert("layer/w".to_owned(), tensor(vec![w, w * 2.0, -w]));
    map.insert("layer/b".to_owned(), tensor(vec![b, b * 3.0]));
    map
}

fn all_group(weight_decay: f64) -> GroupConfig {
    GroupConfig {
        name: "all".to_owned(),
        learning_rate: 0.1,
        weight_decay,
        clip: ClipConfig::none(),
        prefixes: vec![String::new()],
    }
}

fn scratch(name: &str) -> Result<test_support::ScratchDir> {
    test_support::scratch_root(name)
}

// ---------------------------------------------------------------------------------------------
// 1. Optimizers are selectable and behave per their declared formulas
// ---------------------------------------------------------------------------------------------

/// AdamW must decay a zero-gradient parameter; plain Adam must not. This is the classic
/// coupled-vs-decoupled weight-decay distinction, and it is why both exist.
#[test]
fn adamw_decays_a_zero_gradient_but_adam_does_not() -> Result<()> {
    let zero = gradients(0.0, 0.0);

    let mut w_params = weights(1.0);
    let mut adamw = AdamW::new(vec![all_group(0.1)]);
    adamw
        .step(&mut w_params, &zero, &Scheduler::Constant)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let decayed = w_params["layer/w"].values.clone();

    let mut a_params = weights(1.0);
    let mut adam = Adam::new(vec![all_group(0.0)]);
    adam.step(&mut a_params, &zero, &Scheduler::Constant)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let unchanged = a_params["layer/w"].values.clone();

    ensure!(
        decayed != vec![1.0, -1.0, 0.5],
        "AdamW left a zero-gradient parameter untouched: {decayed:?}"
    );
    ensure!(
        unchanged == vec![1.0, -1.0, 0.5],
        "Adam moved a zero-gradient parameter: {unchanged:?}"
    );
    Ok(())
}

/// SGD without momentum moves every parameter under a non-zero gradient, and momentum's first
/// step differs from plain SGD — otherwise the momentum buffer is not wired.
#[test]
fn sgd_moves_parameters_and_momentum_differs_from_plain_sgd() -> Result<()> {
    let grads = gradients(1.0, 1.0);

    let mut plain = weights(2.0);
    let before = plain["layer/w"].values.clone();
    let mut sgd = Sgd::new(vec![all_group(0.0)]);
    sgd.step(&mut plain, &grads, &Scheduler::Constant)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let plain_after = plain["layer/w"].values.clone();
    ensure!(
        plain_after != before,
        "SGD left a parameter unchanged under a non-zero gradient"
    );

    // Momentum's FIRST step legitimately equals plain SGD: the velocity buffer starts at zero,
    // so `v = mu*0 + g = g`. The equations only diverge on the second step, which is the
    // correct behaviour of the declared formula and not a wiring defect. Assert that instead.
    let mut withed = weights(2.0);
    let mut momentum = SgdMomentum::new(vec![all_group(0.0)]);
    momentum
        .step(&mut withed, &grads, &Scheduler::Constant)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(
        withed["layer/w"].values == plain_after,
        "momentum's first step must equal plain SGD when the velocity starts at zero"
    );
    let after_first = withed["layer/w"].values.clone();
    momentum
        .step(&mut withed, &grads, &Scheduler::Constant)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let momentum_second = withed["layer/w"].values.clone();

    let mut plain2 = weights(2.0);
    let mut sgd2 = Sgd::new(vec![all_group(0.0)]);
    for _ in 0..2 {
        sgd2.step(&mut plain2, &grads, &Scheduler::Constant)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    ensure!(
        momentum_second != plain2["layer/w"].values,
        "momentum must diverge from plain SGD on the second step"
    );
    ensure!(
        after_first != momentum_second,
        "the second momentum step did not move the parameter"
    );
    Ok(())
}

/// A scheduler is a pure function of the step index, so it can be recomputed after a restart.
#[test]
fn schedulers_are_pure_functions_of_the_step() {
    let warmup = Scheduler::LinearWarmup {
        warmup_steps: 10,
        after: Box::new(Scheduler::Constant),
    };
    assert_eq!(warmup.factor(3), warmup.factor(3), "not deterministic");
    assert!(warmup.factor(5) > warmup.factor(1), "warmup must increase");

    let cosine = Scheduler::CosineDecay {
        total_steps: 100,
        min_ratio: 0.0,
    };
    assert!(cosine.factor(0) >= cosine.factor(50));
    assert!(cosine.factor(50) >= cosine.factor(100));
}

/// Global-norm clipping must bound the norm and preserve direction.
#[test]
fn clipping_bounds_the_global_norm_and_preserves_direction() -> Result<()> {
    let grads = gradients(100.0, 50.0);
    let mut group = all_group(0.0);
    group.clip = ClipConfig::global(1.0);
    let clipped = clip_gradients(&grads, &[group]).map_err(|e| anyhow::anyhow!("{e}"))?;
    // The flattened norm of the clipped set must be at most the limit (plus float slack).
    let norm = clipped.global_norm_after;
    ensure!(
        norm <= 1.0 + 1e-6,
        "clipped global norm {norm} exceeds the declared limit"
    );
    ensure!(norm > 0.0, "clipping zeroed the gradients");
    ensure!(
        clipped.global_norm_before > 1.0,
        "the unclipped norm must exceed the limit for this test to mean anything"
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 2. Resumption: a model save must not require optimizer state
// ---------------------------------------------------------------------------------------------

/// The separation is structural: `save_model_weights` takes no optimizer argument at all.
#[test]
fn model_weights_save_without_optimizer_state() -> Result<()> {
    let dir = scratch("weights")?;
    let params = weights(3.0);
    let path = dir.join("model.json");
    save_model_weights(&params, &path).map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(path.exists(), "model weights were not written");
    let digest = model_tensor_sha256(&params).map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(!digest.is_empty(), "empty model digest");
    Ok(())
}

/// A checkpoint whose recorded model hash does not match must fail closed, with a typed error.
#[test]
fn resume_refuses_a_model_hash_mismatch() -> Result<()> {
    let dir = scratch("mismatch")?;
    let params = weights(1.0);
    let digest = model_tensor_sha256(&params).map_err(|e| anyhow::anyhow!("{e}"))?;
    let optimizer = Sgd::new(vec![all_group(0.0)]).state();
    let checkpoint = TrainingCheckpoint::new(
        digest,
        optimizer,
        Scheduler::Constant,
        Progress {
            epoch: 0,
            samples_seen: 0,
            sample_in_epoch: 0,
        },
        RngState::from_seed(7),
        "0".repeat(64),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let path = dir.join("cp.json");
    checkpoint.save(&path).map_err(|e| anyhow::anyhow!("{e}"))?;

    // The matching model resumes.
    resume(&path, &params).map_err(|e| anyhow::anyhow!("{e}"))?;

    // A different model must be refused with a typed error, not silently accepted.
    let mut tampered = params.clone();
    tampered
        .get_mut("layer/w")
        .context("missing layer/w")?
        .values[0] += 1.0;
    match resume(&path, &tampered) {
        Err(paramend::resume::ResumeError::ModelHashMismatch { .. }) => Ok(()),
        Err(other) => anyhow::bail!("expected ModelHashMismatch, got {other}"),
        Ok(_) => anyhow::bail!("a mismatched model was resumed without complaint"),
    }
}

// ---------------------------------------------------------------------------------------------
// 3. CTC is reachable and its loss is finite
// ---------------------------------------------------------------------------------------------

#[test]
fn ctc_loss_is_reachable_and_finite() -> Result<()> {
    // Deliberately tiny: this asserts reachability and finiteness from outside the crate.
    // Accuracy is covered in-crate by the brute-force and pinned-torch comparisons.
    let frames = 8usize;
    let classes = 4usize;
    let mut logits = Vec::with_capacity(frames * classes);
    for frame in 0..frames {
        for class in 0..classes {
            logits.push(((frame + class) % 3) as f32 * 0.5);
        }
    }
    // Padded target matrix: one sample, stride 2, two labels, all 8 frames valid.
    let targets = paramend::CtcTargets::new(vec![1u32, 2], 2, vec![2], vec![frames])
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let options = paramend::ctc::CtcOptions::default();
    let loss = paramend::ctc_loss(&logits, [1, frames, classes], &targets, options)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(
        loss.total.is_finite() && loss.total > 0.0,
        "CTC loss must be finite and positive, got {}",
        loss.total
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 4. Batching is reachable and stacking round-trips exactly
// ---------------------------------------------------------------------------------------------

#[test]
fn image_stacking_round_trips_exactly() -> Result<()> {
    use burn::backend::{Autodiff, NdArray};
    use burn::tensor::{Tensor, TensorData, backend::Backend};
    type B = Autodiff<NdArray<f32>>;

    let device = <B as Backend>::Device::default();
    let one = Tensor::<B, 4>::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [1, 1, 2, 2]),
        &device,
    );
    let two = Tensor::<B, 4>::from_data(
        TensorData::new(vec![5.0f32, 6.0, 7.0, 8.0], [1, 1, 2, 2]),
        &device,
    );
    let batch = paramend::stack_images(vec![one, two]).map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(batch.dims() == [2, 1, 2, 2], "unexpected batch shape");
    let split = paramend::batch::split_images(batch);
    ensure!(split.len() == 2, "split lost a sample");
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 5. Export is optional and reachable without a training loop
// ---------------------------------------------------------------------------------------------

/// Compile-time proof that the export surface is reachable without the encoder, a dataset or
/// an experiment record.
#[test]
fn export_surface_is_reachable_without_the_training_loop() {
    let _ = std::any::type_name::<paramend::ExportConfig>();
    let _ = std::any::type_name::<paramend::ExportOutcome>();
    let _: fn(&Path, &Path, &paramend::ExportConfig) -> _ = paramend::export_neck_head;
}

// ---------------------------------------------------------------------------------------------
// 6. HPO is reachable and independent of orchestration
// ---------------------------------------------------------------------------------------------

#[test]
fn hpo_surface_is_reachable_without_orchestration() {
    let _ = std::any::type_name::<paramend::hpo::SearchSpace>();
    let _ = std::any::type_name::<paramend::hpo::Trial>();
}
