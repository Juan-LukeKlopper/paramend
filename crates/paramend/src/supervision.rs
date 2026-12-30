//! Original Mirage supervised tasks with explicit annotation and freezing boundaries.
//!
//! CPU FP32 is authoritative. Frozen visual features are cached once per image.
//! No gradient through hard proposal selection is claimed. Missing annotations
//! are excluded from each task, never converted into negative targets.
use crate::optim::{FlatTensor, ParamMap};
use anyhow::{Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData, backend::Backend},
};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
type B = NdArray<f32>;
type A = Autodiff<B>;
mod data;
pub use data::{AnnotationState, InstanceAnnotation, Manifest, Record, prepare};
fn hash(bytes: &[u8]) -> String {
    crate::semantic::paramend_sha256(bytes)
}
fn values<C: Backend, const D: usize>(x: Tensor<C, D>) -> Result<Vec<f32>> {
    Ok(x.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .to_vec())
}

mod engine;
mod tasks;
pub use engine::{
    AuxSupervision, Config, CqLearning, Objective, Selection, SemanticObjective, Task,
    TaskSampling, TrainingBackend, aux_gradients, compose, compose_zero_update, controls, describe,
    evaluate, evaluate_weights, gradients, gradients_at, gradients_with_limit,
    proposal_retention_gradients, semantic_contract, train,
};
use tasks::score;

/// Executable experiment comparison contracts.
pub mod comparison;

/// Checked publisher-instance to original-proposal assignment.
pub mod grounding;
