//! Proof-of-feasibility Python bindings for `paramend`.
//!
//! Deliberately narrow: it binds only the pure, stable, shape-query surface, so that a Python
//! consumer can inspect the model contract and build compatible checkpoints. It exists to
//! establish that the PyO3 path is *buildable and loadable* on this host — it is not a Python
//! reimplementation of training, and it binds nothing whose Rust signature is still moving.
//!
//! What it deliberately does NOT bind: the training loop, the encoder forward pass (its result
//! type is a Burn tensor with no stable Python representation), the experiment manager, or
//! anything requiring SQLite.
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;

/// The crate revision this binding was built against.
#[pyfunction]
fn api_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Every encoder tensor name mapped to its exact shape, as `{name: [dim, ...]}`.
///
/// This is the function an external Python consumer needs in order to assemble a checkpoint
/// that `Encoder::from_checkpoint` will accept.
#[pyfunction]
fn encoder_parameter_shapes(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    for (name, shape) in paramend::encoder::parameter_shapes() {
        dict.set_item(name, shape)?;
    }
    Ok(dict.unbind())
}

/// Every neck + raw-head tensor name mapped to its exact shape (18 tensors).
#[pyfunction]
fn neck_parameter_shapes(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    for (name, shape) in paramend::neck::parameter_shapes() {
        dict.set_item(name, shape)?;
    }
    Ok(dict.unbind())
}

/// Total encoder parameter count, computed from the public shape map.
#[pyfunction]
fn encoder_parameter_count() -> u64 {
    let total: usize = paramend::encoder::parameter_shapes()
        .values()
        .map(|shape| shape.iter().product::<usize>())
        .sum();
    total as u64
}

/// Intersection over union of two `[x0, y0, x1, y1]` boxes.
///
/// Exposed because it is the reference implementation the Rust detection path uses; a Python
/// evaluation harness calling this cannot drift from the trained model's own metric.
#[pyfunction]
fn intersection_over_union(left: [f32; 4], right: [f32; 4]) -> f32 {
    paramend::intersection_over_union(left, right)
}

/// The number of detection output channels (the raw head's output width).
#[pyfunction]
fn detection_channels() -> usize {
    paramend::DETECTION_CHANNELS
}

/// A consumed shape map for callers that prefer a Python `dict` of tuples.
#[pyfunction]
fn shape_summary() -> BTreeMap<String, usize> {
    paramend::encoder::parameter_shapes()
        .into_iter()
        .map(|(name, shape)| (name, shape.iter().product::<usize>()))
        .collect()
}

#[pymodule]
fn paramend_py(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(api_version, module)?)?;
    module.add_function(wrap_pyfunction!(encoder_parameter_shapes, module)?)?;
    module.add_function(wrap_pyfunction!(neck_parameter_shapes, module)?)?;
    module.add_function(wrap_pyfunction!(encoder_parameter_count, module)?)?;
    module.add_function(wrap_pyfunction!(intersection_over_union, module)?)?;
    module.add_function(wrap_pyfunction!(detection_channels, module)?)?;
    module.add_function(wrap_pyfunction!(shape_summary, module)?)?;
    Ok(())
}
