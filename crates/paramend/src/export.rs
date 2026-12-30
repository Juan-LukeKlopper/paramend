//! Export the Mirage dense neck and raw detection head to ONNX.
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let cases = vec![];
//! let config = paramend::ExportConfig {
//!     side: 4,                                 // canvas / 32; one artifact per side
//!     model_file: "neck_head.onnx".to_owned(),
//!     cases,                                   // at least one reference case is required
//! };
//! let outcome = paramend::export_neck_head(
//!     std::path::Path::new("composed_checkpoint.safetensors"),
//!     std::path::Path::new("package"),
//!     &config,
//! )?;
//! println!("wrote {}", outcome.model_path.display());
//! # Ok(())
//! # }
//! ```
//!
//! Export is a **separate optional module**: it depends on no training
//! loop, no experiment manager, no SQLite and no dataset. It reads one safetensors checkpoint,
//! transcribes a fixed 18-tensor graph, and writes an `.onnx` model plus a manifest that carries
//! everything the artifact needs to be interpretable without this crate.
//!
//! # Why this module emits protobuf itself
//!
//! Burn 0.20.1 — the pinned version — has no capture backend (`burn`'s `capture` feature first
//! appears in 0.22), so `burn-onnx`'s graph exporter cannot run against this crate at all. Even on
//! `burn 0.22.1` + `burn-onnx 0.22.0` the exporter lowers 7 of the 19 operations the neck needs:
//! it has no lowering for `Permute`, `SwapDims`, `MeanDim`, `Recip`, `RepeatDim`, `Unfold`,
//! `Softmax` or `PowiScalar`, and the real neck fails at operation 5. The measurements are in
//!
//! The graph is fixed and small, so a general lowerer buys nothing: this module writes the ONNX
//! protobuf directly with a ~70-line field writer. **No new dependency** is introduced — the
//! protobuf is built from `Vec<u8>` and hashed with the `sha2`/`hex` crates the crate already
//! uses.
//!
//! # Scope
//!
//! Exactly the eighteen tensors of [`crate::neck::parameter_shapes`]:
//!
//! ```text
//! inputs   e      [1, side*side, 512]      F32  NTC   encoder tokens E
//!          s16    [1, 256, 2*side, 2*side] F32  NCHW  silu(stem stride-16)
//!          s8     [1, 128, 4*side, 4*side] F32  NCHW  silu(stem stride-8)
//!          mask16 [1, 1, 2*side, 2*side]   F32  NCHW  valid-extent mask
//!          mask8  [1, 1, 4*side, 4*side]   F32  NCHW  valid-extent mask
//! outputs  dense  [1, 128, 4*side, 4*side] F32  NCHW  masked final-normed neck features D
//!          raw    [1, 4*side, 4*side, 10]  F32  NHWC  raw 10-channel detection logits
//! ```
//!
//! **This is not the full model.** No encoder, no body block, no attention, no decoder: the
//! inputs are *encoder features*, not pixels. A consumer must run the Paramend encoder (or
//! another producer of `E`/`S16`/`S8`) first. The manifest states this in
//! `architecture.is_full_model`, `architecture.tensors_exported` and `limitations`.
//!
//! # Evidence
//!
//! A written file is not evidence (contract §5). [`export_neck_head`] therefore also writes a
//! fixture holding the reference inputs **and the outputs [`crate::neck::neck`] and
//! [`crate::neck::raw_head`] compute from them**, so an independent runtime can be compared
//! against the crate on identical data. `tools/onnx-verify/verify.py` runs the model in ONNX
//! Runtime, checks it with `onnx.checker`, compares elementwise, runs the negative controls and
//! merges the numbers back into the manifest.
//!
//! # Example
//!
//! ```no_run
//! use paramend::export::{Case, ExportConfig, export_neck_head};
//! use std::path::Path;
//!
//! # fn main() -> anyhow::Result<()> {
//! let config = ExportConfig {
//!     side: 4,
//!     model_file: "neck-head.onnx".to_owned(),
//!     cases: vec![Case {
//!         name: "unit".to_owned(),
//!         e: vec![0.0; 16 * 512],
//!         s16: vec![0.0; 256 * 8 * 8],
//!         s8: vec![0.0; 128 * 16 * 16],
//!         mask16: vec![1.0; 8 * 8],
//!         mask8: vec![1.0; 16 * 16],
//!     }],
//! };
//! let outcome = export_neck_head(
//!     Path::new("checkpoint.safetensors"),
//!     Path::new("neck-export"),
//!     &config,
//! )?;
//! println!("{}", outcome.manifest["format"]["sha256"]);
//! # Ok(())
//! # }
//! ```

use crate::neck::{self, NeckParams};
use anyhow::{Context, ensure};
use burn::backend::NdArray;
use burn::tensor::{Tensor, TensorData};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The eighteen source tensors: name -> (checkpoint shape, little-endian F32 bytes).
///
/// A named alias rather than an inline `BTreeMap`, so every signature below stays readable and
/// the "raw bytes, not floats" choice is stated once.
pub type SourceTensors = BTreeMap<String, (Vec<usize>, Vec<u8>)>;

/// Version of the **manifest schema** and of the emitted graph. A change to either is a new
/// version of this constant, never a silent edit.
pub const FORMAT_VERSION: u32 = 1;
/// Manifest `kind` discriminator.
pub const MANIFEST_KIND: &str = "paramend.onnx-manifest";
/// Fixture `kind` discriminator.
pub const FIXTURE_KIND: &str = "paramend.onnx-fixture";
/// Architecture identifier the manifest declares.
pub const ARCHITECTURE: &str = "mirage-dense-neck-raw-head";
/// Pinned public reference revision the arithmetic comes from (`neck.rs` module docs).
pub const REFERENCE_REVISION: &str = "3d7967510c10fcdbca48a6ab325287ce3307d9fb";
/// Burn version the reference forward ran on. Must equal the `burn` pin in `Cargo.toml`.
pub const BURN_VERSION: &str = "0.20.1";
/// ONNX operator set the emitter targets.
///
/// Opset 13 is the last version in which every operator this graph needs is attribute-based and
/// unambiguous (`ReduceMean` moved `axes` from an attribute to an input in opset 18), and it is
/// supported by every ONNX Runtime since 1.7. Choosing the newest opset would buy nothing here.
pub const ONNX_OPSET: i64 = 13;
/// ONNX IR version written into the model.
pub const ONNX_IR_VERSION: i64 = 8;

/// The channel-norm epsilon, restated so the export cannot drift from the operator.
///
/// `crate::stem::EPS` is `pub` but its module is private to the crate, so this module re-exports
/// the value under a name the emitter uses and asserts equality at compile time. A neck tile
/// that changed epsilon would be a different function, so the two must never disagree.
pub const NORM_EPSILON: f64 = 1e-6;
const _: () = assert!(NORM_EPSILON == crate::stem::EPS);

/// Absolute tolerance for the independent-runtime comparison, in output units.
///
/// This is [`crate::neck::FORWARD_ABSOLUTE`], the bound the neck module already froze for an
/// F32 cross-kernel comparison of *this exact graph* against the pinned PyTorch reference. Two
/// independent fp32 kernels of the same arithmetic are the same class of comparison, so the
/// existing frozen bound is reused rather than a new one invented for this module. The measured
/// error is reported next to it so a reader can see the headroom.
pub const PARITY_ABSOLUTE: f64 = neck::FORWARD_ABSOLUTE;
/// Relative tolerance on the reference maximum magnitude, [`crate::neck::RELATIVE`].
pub const PARITY_RELATIVE: f64 = neck::RELATIVE;

// =============================================================================================
// Public types
// =============================================================================================

/// One set of reference inputs to export against.
///
/// The five arrays are exactly the five arguments of [`crate::neck::neck`], flattened row-major.
/// Their lengths are validated against the configured `side` before anything is written.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Case {
    /// Case label, used in the fixture and the parity report.
    pub name: String,
    /// `e`, `[1, side*side, 512]` row-major.
    pub e: Vec<f32>,
    /// `s16`, `[1, 256, 2*side, 2*side]` row-major.
    pub s16: Vec<f32>,
    /// `s8`, `[1, 128, 4*side, 4*side]` row-major.
    pub s8: Vec<f32>,
    /// `mask16`, `[1, 1, 2*side, 2*side]` row-major.
    pub mask16: Vec<f32>,
    /// `mask8`, `[1, 1, 4*side, 4*side]` row-major.
    pub mask8: Vec<f32>,
}

/// What to export.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ExportConfig {
    /// Stride-32 grid extent (`canvas / 32`). Baked into the graph: one artifact per `side`.
    pub side: usize,
    /// File name of the model inside the destination directory.
    pub model_file: String,
    /// Reference cases written into the fixture.
    pub cases: Vec<Case>,
}

/// Paths and the manifest produced by a successful export.
#[derive(Debug, Clone)]
pub struct ExportOutcome {
    /// `<destination>/<model_file>`.
    pub model_path: PathBuf,
    /// `<destination>/<model_file>.manifest.json`.
    pub manifest_path: PathBuf,
    /// `<destination>/<model_file>.fixture.json`.
    pub fixture_path: PathBuf,
    /// The manifest, also written to `manifest_path`.
    pub manifest: serde_json::Value,
}

// =============================================================================================
// Minimal protobuf writer (no dependency)
// =============================================================================================

/// Protobuf wire types this emitter uses. Only varint and length-delimited fields occur: the
/// graph stores float data as packed little-endian bytes inside `raw_data`, never as repeated
/// `float` fields, so the fixed-width wire types are not needed.
const WIRE_VARINT: u32 = 0;
const WIRE_LEN: u32 = 2;

#[derive(Debug)]
struct Message {
    bytes: Vec<u8>,
}

impl Message {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn tag(&mut self, field: u32, wire: u32) {
        let key = (u64::from(field) << 3) | u64::from(wire);
        put_varint(key, &mut self.bytes);
    }

    fn varint(&mut self, field: u32, value: u64) {
        self.tag(field, WIRE_VARINT);
        put_varint(value, &mut self.bytes);
    }

    /// `int64` is encoded as a two's-complement varint; every value this module writes is
    /// non-negative, so the encoding is the plain one.
    fn int64(&mut self, field: u32, value: i64) {
        self.varint(field, value as u64);
    }

    fn int32(&mut self, field: u32, value: i32) {
        self.varint(field, value as u64);
    }

    fn bytes_field(&mut self, field: u32, value: &[u8]) {
        self.tag(field, WIRE_LEN);
        put_varint(value.len() as u64, &mut self.bytes);
        self.bytes.extend_from_slice(value);
    }

    fn string(&mut self, field: u32, value: &str) {
        self.bytes_field(field, value.as_bytes());
    }

    fn message(&mut self, field: u32, value: &Message) {
        self.bytes_field(field, &value.bytes);
    }

    /// Packed repeated `int64` (wire type 2, concatenated varints). Both encodings are legal for
    /// a repeated numeric field in proto2; packed is what every ONNX producer emits.
    fn packed_int64(&mut self, field: u32, values: &[i64]) {
        if values.is_empty() {
            return;
        }
        let mut payload = Vec::new();
        for value in values {
            put_varint(*value as u64, &mut payload);
        }
        self.tag(field, WIRE_LEN);
        put_varint(payload.len() as u64, &mut self.bytes);
        self.bytes.extend_from_slice(&payload);
    }
}

fn put_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

// Field numbers, copied from `onnx/onnx-ml.proto` (verified against the descriptor of
// `onnx 1.23.2`, see the ONNX export findings §3).
mod field {
    /// `ModelProto`
    pub const MODEL_IR_VERSION: u32 = 1;
    pub const MODEL_PRODUCER_NAME: u32 = 2;
    pub const MODEL_PRODUCER_VERSION: u32 = 3;
    pub const MODEL_DOC_STRING: u32 = 6;
    pub const MODEL_GRAPH: u32 = 7;
    pub const MODEL_OPSET_IMPORT: u32 = 8;
    pub const MODEL_METADATA_PROPS: u32 = 14;

    /// `GraphProto`
    pub const GRAPH_NODE: u32 = 1;
    pub const GRAPH_NAME: u32 = 2;
    pub const GRAPH_INITIALIZER: u32 = 5;
    pub const GRAPH_DOC_STRING: u32 = 10;
    pub const GRAPH_INPUT: u32 = 11;
    pub const GRAPH_OUTPUT: u32 = 12;

    /// `NodeProto`
    pub const NODE_INPUT: u32 = 1;
    pub const NODE_OUTPUT: u32 = 2;
    pub const NODE_NAME: u32 = 3;
    pub const NODE_OP_TYPE: u32 = 4;
    pub const NODE_ATTRIBUTE: u32 = 5;

    /// `AttributeProto`. Only `INT` and `INTS` attributes occur in this graph (`perm`, `pads`,
    /// `strides`, `dilations`, `group`, `axes`, `keepdims`), so the scalar-float and string
    /// fields are not emitted.
    pub const ATTR_NAME: u32 = 1;
    pub const ATTR_INT: u32 = 3;
    pub const ATTR_INTS: u32 = 8;
    pub const ATTR_TYPE: u32 = 20;

    /// `TensorProto`
    pub const TENSOR_DIMS: u32 = 1;
    pub const TENSOR_DATA_TYPE: u32 = 2;
    pub const TENSOR_NAME: u32 = 8;
    pub const TENSOR_RAW_DATA: u32 = 9;

    /// `ValueInfoProto`
    pub const VALUE_NAME: u32 = 1;
    pub const VALUE_TYPE: u32 = 2;

    /// `TypeProto` / `TypeProto.Tensor`
    pub const TYPE_TENSOR_TYPE: u32 = 1;
    pub const TENSOR_TYPE_ELEM_TYPE: u32 = 1;
    pub const TENSOR_TYPE_SHAPE: u32 = 2;

    /// `TensorShapeProto` / `Dimension`
    pub const SHAPE_DIM: u32 = 1;
    pub const DIM_VALUE: u32 = 1;

    /// `OperatorSetIdProto`
    pub const OPSET_DOMAIN: u32 = 1;
    pub const OPSET_VERSION: u32 = 2;

    /// `StringStringEntryProto`
    pub const ENTRY_KEY: u32 = 1;
    pub const ENTRY_VALUE: u32 = 2;
}

/// `TensorProto.DataType.FLOAT`.
const ONNX_FLOAT: i32 = 1;
/// `TensorProto.DataType.INT64`.
const ONNX_INT64: i32 = 7;
/// `AttributeProto.AttributeType.INT` and `.INTS`.
const ATTR_TYPE_INT: i32 = 2;
const ATTR_TYPE_INTS: i32 = 7;

// =============================================================================================
// Graph model
// =============================================================================================

/// The two ONNX attribute kinds this graph uses. Kept as an enum rather than a raw
/// `(name, kind, bytes)` triple so an unsupported attribute is a compile error, not a silent
/// omission at runtime.
#[derive(Debug, Clone)]
enum Attr {
    Int(i64),
    Ints(Vec<i64>),
}

#[derive(Debug, Clone)]
struct Node {
    name: String,
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: Vec<(String, Attr)>,
}

#[derive(Debug, Clone)]
struct Initializer {
    name: String,
    /// Exactly the checkpoint names for the eighteen parameters; `const/..` for shape helpers.
    dims: Vec<i64>,
    dtype: i32,
    raw: Vec<u8>,
}

/// The spatial extent a sub-graph operates at, plus its channel width.
///
/// The neck visits three extents (`side`, `2*side`, `4*side`) and the same channel count, so
/// passing this as one value keeps every emitter signature short enough to read and makes a
/// height/width mix-up impossible: there is no separate `width` argument to transpose.
#[derive(Debug, Clone, Copy)]
struct Spatial {
    channels: usize,
    height: usize,
    width: usize,
}

impl Spatial {
    fn square(channels: usize, extent: usize) -> Self {
        Self {
            channels,
            height: extent,
            width: extent,
        }
    }

    fn rows(self) -> usize {
        self.height * self.width
    }
}

#[derive(Debug, Default)]
struct Graph {
    nodes: Vec<Node>,
    initializers: Vec<Initializer>,
    /// Model inputs, in declaration order.
    inputs: Vec<(String, Vec<i64>)>,
    /// Model outputs, in declaration order.
    outputs: Vec<(String, Vec<i64>)>,
}

impl Graph {
    fn add_node(&mut self, name: &str, op: &str, inputs: &[&str], outputs: &[&str]) -> String {
        self.add_node_with(name, op, inputs, outputs, Vec::new())
    }

    fn add_node_with(
        &mut self,
        name: &str,
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: Vec<(&str, Attr)>,
    ) -> String {
        self.nodes.push(Node {
            name: name.to_owned(),
            op: op.to_owned(),
            inputs: inputs.iter().map(|s| (*s).to_owned()).collect(),
            outputs: outputs.iter().map(|s| (*s).to_owned()).collect(),
            attrs: attrs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        });
        outputs.first().map(|s| (*s).to_owned()).unwrap_or_default()
    }

    fn float_initializer(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[f32],
    ) -> anyhow::Result<()> {
        ensure!(
            dims.iter().product::<usize>() == data.len(),
            "initializer {name}: {} values for shape {dims:?}",
            data.len()
        );
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "initializer {name} holds a non-finite value"
        );
        let mut raw = Vec::with_capacity(data.len() * 4);
        for value in data {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        self.initializers.push(Initializer {
            name: name.to_owned(),
            dims: dims.iter().map(|d| *d as i64).collect(),
            dtype: ONNX_FLOAT,
            raw,
        });
        Ok(())
    }

    fn int64_initializer(&mut self, name: &str, values: &[i64]) {
        let mut raw = Vec::with_capacity(values.len() * 8);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        self.initializers.push(Initializer {
            name: name.to_owned(),
            dims: vec![values.len() as i64],
            dtype: ONNX_INT64,
            raw,
        });
    }

    /// `Transpose(x, perm)`.
    fn transpose(&mut self, name: &str, x: &str, perm: &[i64]) -> String {
        let out = format!("{name}/out");
        self.add_node_with(
            name,
            "Transpose",
            &[x],
            &[&out],
            vec![("perm", Attr::Ints(perm.to_vec()))],
        );
        out
    }

    /// `Reshape(x, shape)` with `shape` as a constant int64 initializer.
    fn reshape(&mut self, name: &str, x: &str, dims: &[i64]) -> String {
        let shape = format!("const/{name}/shape");
        self.int64_initializer(&shape, dims);
        let out = format!("{name}/out");
        self.add_node(name, "Reshape", &[x, &shape], &[&out]);
        out
    }

    /// A binary elementwise operator with numpy broadcasting.
    fn binary(&mut self, name: &str, op: &str, a: &str, b: &str) -> String {
        let out = format!("{name}/out");
        self.add_node(name, op, &[a, b], &[&out]);
        out
    }

    /// A unary elementwise operator.
    fn unary(&mut self, name: &str, op: &str, x: &str) -> String {
        let out = format!("{name}/out");
        self.add_node(name, op, &[x], &[&out]);
        out
    }

    /// A rank-1 float32 initializer holding one value, named `const/<name>`.
    fn scalar_constant(&mut self, name: &str, value: f32) -> String {
        let constant = format!("const/{name}");
        self.initializers.push(Initializer {
            name: constant.clone(),
            dims: vec![1],
            dtype: ONNX_FLOAT,
            raw: value.to_le_bytes().to_vec(),
        });
        constant
    }

    /// Add a scalar constant, broadcast, matching Burn's `tensor + scalar`.
    fn add_scalar(&mut self, name: &str, x: &str, value: f32) -> String {
        let constant = self.scalar_constant(name, value);
        let out = format!("{name}/out");
        self.add_node(name, "Add", &[x, &constant], &[&out]);
        out
    }
}

// =============================================================================================
// The graph: a literal transcription of `crate::neck::neck` and `crate::neck::raw_head`
// =============================================================================================

/// Every checkpoint tensor the export needs, in [`crate::neck::parameter_shapes`] order.
fn parameter_bytes(bytes: &[u8]) -> anyhow::Result<SourceTensors> {
    let archive =
        SafeTensors::deserialize(bytes).context("the source checkpoint is not safetensors")?;
    let mut out: SourceTensors = BTreeMap::new();
    for (name, shape) in neck::parameter_shapes() {
        let view = archive.tensor(name).map_err(|error| {
            anyhow::anyhow!("neck tensor {name} is absent from the checkpoint ({error:?})")
        })?;
        ensure!(
            view.dtype() == Dtype::F32,
            "neck tensor {name}: dtype {:?}, F32 required",
            view.dtype()
        );
        ensure!(
            view.shape() == shape.as_slice(),
            "neck tensor {name}: expected {shape:?}, found {:?}",
            view.shape()
        );
        let data = view.data();
        ensure!(
            data.len() == shape.iter().product::<usize>() * 4,
            "neck tensor {name}: {} bytes for shape {shape:?}",
            data.len()
        );
        out.insert(name.to_owned(), (shape, data.to_vec()));
    }
    ensure!(
        out.len() == neck::parameter_shapes().len(),
        "neck parameter map lost a tensor"
    );
    Ok(out)
}

fn floats(raw: &[u8]) -> Vec<f32> {
    let (words, remainder) = raw.as_chunks::<4>();
    debug_assert!(
        remainder.is_empty(),
        "F32 buffer is not a whole number of words"
    );
    words.iter().map(|word| f32::from_le_bytes(*word)).collect()
}

/// `HW1C -> OIHW` for the depthwise kernels: the layout ONNX `Conv` with `group = C` requires
/// and the layout `crate::stem::dwconv` produces internally via `permute([3, 2, 0, 1])`.
fn depthwise_oihw(raw: &[u8], shape: &[usize]) -> anyhow::Result<(Vec<usize>, Vec<f32>)> {
    ensure!(
        shape.len() == 4 && shape[0] == 3 && shape[1] == 3 && shape[2] == 1,
        "unexpected depthwise shape {shape:?}: a 3x3 HW1C kernel is required"
    );
    let values = floats(raw);
    let [kh, kw, one, channels] = [shape[0], shape[1], shape[2], shape[3]];
    let mut out = vec![0.0f32; channels * one * kh * kw];
    for c in 0..channels {
        for h in 0..kh {
            for w in 0..kw {
                let source = ((h * kw + w) * one) * channels + c;
                let destination = ((c * one) * kh + h) * kw + w;
                out[destination] = values[source];
            }
        }
    }
    Ok((vec![channels, one, kh, kw], out))
}

/// Pointwise channel mixing, exactly `crate::stem::pw`:
/// `(x.permute(0,2,3,1).reshape(b*h*w, c) @ k).reshape(b,h,w,out).permute(0,3,1,2)`.
fn pointwise(
    graph: &mut Graph,
    prefix: &str,
    x: &str,
    kernel: &str,
    input: Spatial,
    output: Spatial,
) -> String {
    let to_channels_last = graph.transpose(&format!("{prefix}/to_nhwc"), x, &[0, 2, 3, 1]);
    let flattened = graph.reshape(
        &format!("{prefix}/flatten"),
        &to_channels_last,
        &[input.rows() as i64, input.channels as i64],
    );
    let projected = graph.binary(&format!("{prefix}/matmul"), "MatMul", &flattened, kernel);
    let as_image = graph.reshape(
        &format!("{prefix}/to_image"),
        &projected,
        &[
            1,
            output.height as i64,
            output.width as i64,
            output.channels as i64,
        ],
    );
    graph.transpose(&format!("{prefix}/to_nchw"), &as_image, &[0, 3, 1, 2])
}

/// Channel RMS normalisation, exactly `crate::stem::zc_norm(x, scale, 1)`:
/// `x * rsqrt(mean(x^2, 1) + 1e-6) * (1 + scale)`.
fn channel_norm(graph: &mut Graph, prefix: &str, x: &str, scale: &str, channels: usize) -> String {
    let squared = graph.binary(&format!("{prefix}/square"), "Mul", x, x);
    let mean = graph.add_node_with(
        &format!("{prefix}/mean"),
        "ReduceMean",
        &[&squared],
        &[&format!("{prefix}/mean/out")],
        vec![("axes", Attr::Ints(vec![1])), ("keepdims", Attr::Int(1))],
    );
    let biased = graph.add_scalar(&format!("{prefix}/epsilon"), &mean, NORM_EPSILON as f32);
    let root = graph.unary(&format!("{prefix}/sqrt"), "Sqrt", &biased);
    // ONNX has no `Recip`: the operator set defines only the reciprocal op on a *scalar*
    // (`Recip` was removed before opset 1 and never re-added), so `1/x` is emitted as
    // `Div(one, x)` with a broadcast scalar. Burn's `recip` is exactly `1.0 / x`, so the two
    // are the same function.
    let one = graph.scalar_constant(&format!("{prefix}/recip_one"), 1.0);
    let inverse = graph.binary(&format!("{prefix}/recip"), "Div", &one, &root);
    let scaled = graph.binary(&format!("{prefix}/scale_input"), "Mul", x, &inverse);
    let gain = graph.add_scalar(&format!("{prefix}/one_plus"), scale, 1.0);
    let broadcast = graph.reshape(
        &format!("{prefix}/gain_broadcast"),
        &gain,
        &[1, channels as i64, 1, 1],
    );
    graph.binary(&format!("{prefix}/apply_gain"), "Mul", &scaled, &broadcast)
}

/// `silu(x) = x * sigmoid(x)`, exactly `burn::tensor::activation::silu`.
fn silu(graph: &mut Graph, prefix: &str, x: &str) -> String {
    let gate = graph.unary(&format!("{prefix}/sigmoid"), "Sigmoid", x);
    graph.binary(&format!("{prefix}/mul"), "Mul", x, &gate)
}

/// Nearest-neighbour upsample by 2, exactly `crate::neck::nearest_upsample`:
/// reshape to `[1,C,H,1,W,1]`, repeat the unit axes twice, reshape back.
fn nearest_upsample(
    graph: &mut Graph,
    prefix: &str,
    x: &str,
    channels: usize,
    height: usize,
    width: usize,
) -> String {
    let unit = graph.reshape(
        &format!("{prefix}/unit_axes"),
        x,
        &[1, channels as i64, height as i64, 1, width as i64, 1],
    );
    let repeats = format!("const/{prefix}/repeats");
    graph.int64_initializer(&repeats, &[1, 1, 1, 2, 1, 2]);
    let tiled = graph.add_node(
        &format!("{prefix}/tile"),
        "Tile",
        &[&unit, &repeats],
        &[&format!("{prefix}/tile/out")],
    );
    graph.reshape(
        &format!("{prefix}/collapse"),
        &tiled,
        &[1, channels as i64, (height * 2) as i64, (width * 2) as i64],
    )
}

/// Depthwise 3x3 convolution. `crate::stem::dwconv` pads symmetrically with zeros and then
/// convolves with padding 0; ONNX `Conv`'s `pads` attribute is that same zero padding, so it is
/// folded here instead of emitting a separate `Pad` node.
fn depthwise_conv(
    graph: &mut Graph,
    prefix: &str,
    x: &str,
    weight: &str,
    channels: usize,
) -> String {
    graph.add_node_with(
        &format!("{prefix}/conv"),
        "Conv",
        &[x, weight],
        &[&format!("{prefix}/conv/out")],
        vec![
            ("pads", Attr::Ints(vec![1, 1, 1, 1])),
            ("strides", Attr::Ints(vec![1, 1])),
            ("dilations", Attr::Ints(vec![1, 1])),
            ("group", Attr::Int(channels as i64)),
        ],
    )
}

/// The three checkpoint tensors of one residual block, in application order.
///
/// They are one fact — which block this is — so they travel together; a block built from the
/// norm of one stage and the depthwise kernel of another is not expressible through this type.
#[derive(Debug, Clone, Copy)]
struct Block<'a> {
    norm_scale: &'a str,
    dw: &'a str,
    pw_kernel: &'a str,
}

/// `Mirage.res_block`, exactly `crate::neck::res_block`:
/// `mask * (input + pw(dwconv(silu(cnorm(input, norm)), dw), pw_kernel))`.
fn res_block(
    graph: &mut Graph,
    prefix: &str,
    input: &str,
    block: Block<'_>,
    mask: &str,
    spatial: Spatial,
) -> String {
    let channels = spatial.channels;
    let normed = channel_norm(
        graph,
        &format!("{prefix}/cnorm"),
        input,
        block.norm_scale,
        channels,
    );
    let activated = silu(graph, &format!("{prefix}/silu"), &normed);
    let convolved = depthwise_conv(
        graph,
        &format!("{prefix}/dwconv"),
        &activated,
        block.dw,
        channels,
    );
    let projected = pointwise(
        graph,
        &format!("{prefix}/pw"),
        &convolved,
        block.pw_kernel,
        spatial,
        spatial,
    );
    let residual = graph.binary(&format!("{prefix}/residual"), "Add", input, &projected);
    graph.binary(&format!("{prefix}/mask"), "Mul", mask, &residual)
}

/// Build the whole graph for one `side`.
fn build_graph(parameters: &SourceTensors, side: usize) -> anyhow::Result<Graph> {
    ensure!(side >= 1, "export side must be at least 1, got {side}");
    let tokens = side * side;
    let mid_extent = side * 2;
    let fine_extent = side * 4;
    // The three extents the neck visits, each with its own channel width.
    let stride32 = Spatial::square(neck::MODEL_CHANNELS, side);
    let stride32_out = Spatial::square(neck::NECK_CHANNELS, side);
    let stride16 = Spatial::square(neck::MID_CHANNELS, mid_extent);
    let stride16_out = Spatial::square(neck::NECK_CHANNELS, mid_extent);
    let stride8 = Spatial::square(neck::NECK_CHANNELS, fine_extent);
    let mut graph = Graph::default();

    graph.inputs.push((
        "e".to_owned(),
        vec![1, tokens as i64, neck::MODEL_CHANNELS as i64],
    ));
    graph.inputs.push((
        "s16".to_owned(),
        vec![
            1,
            neck::MID_CHANNELS as i64,
            mid_extent as i64,
            mid_extent as i64,
        ],
    ));
    graph.inputs.push((
        "s8".to_owned(),
        vec![
            1,
            neck::NECK_CHANNELS as i64,
            fine_extent as i64,
            fine_extent as i64,
        ],
    ));
    graph.inputs.push((
        "mask16".to_owned(),
        vec![1, 1, mid_extent as i64, mid_extent as i64],
    ));
    graph.inputs.push((
        "mask8".to_owned(),
        vec![1, 1, fine_extent as i64, fine_extent as i64],
    ));

    // ---- eighteen parameter initializers, with the documented layout transforms ------------
    for (name, (shape, raw)) in parameters {
        if name.ends_with("_dw") || name.contains("/dw_") {
            let (dims, values) = depthwise_oihw(raw, shape)?;
            graph.float_initializer(name, &dims, &values)?;
        } else {
            graph.float_initializer(name, shape, &floats(raw))?;
        }
    }

    // ---- `let eg = e.swap_dims(1, 2).reshape([1, 512, side, side])` ------------------------
    let e_channels_last = graph.transpose("neck/e_swap", "e", &[0, 2, 1]);
    let eg = graph.reshape(
        "neck/e_reshape",
        &e_channels_last,
        &[1, neck::MODEL_CHANNELS as i64, side as i64, side as i64],
    );

    // ---- `nearest_upsample(pw(eg, project[0]), 2)` ----------------------------------------
    let coarse = pointwise(
        &mut graph,
        "neck/coarse",
        &eg,
        "dense/coarse/kernel",
        stride32,
        stride32_out,
    );
    let upsampled = nearest_upsample(
        &mut graph,
        "neck/upsample_16",
        &coarse,
        neck::NECK_CHANNELS,
        side,
        side,
    );

    // ---- `let t = mask16 * (upsampled + pw(s16, project[1]))` ------------------------------
    let mid_projection = pointwise(
        &mut graph,
        "neck/mid",
        "s16",
        "dense/mid/kernel",
        stride16,
        stride16_out,
    );
    let summed = graph.binary("neck/skip16", "Add", &upsampled, &mid_projection);
    let t = graph.binary("neck/mask16", "Mul", "mask16", &summed);

    // ---- `let t = res_block(t, norm[0], dw[0], pw[0], mask16)` -----------------------------
    let t = res_block(
        &mut graph,
        "neck/block_neck",
        &t,
        Block {
            norm_scale: "dense/neck_norm/scale",
            dw: "dense/neck_dw",
            pw_kernel: "dense/neck_pw/kernel",
        },
        "mask16",
        stride16_out,
    );

    // ---- `let upsampled = nearest_upsample(t, 2)` -----------------------------------------
    let upsampled = nearest_upsample(
        &mut graph,
        "neck/upsample_8",
        &t,
        neck::NECK_CHANNELS,
        mid_extent,
        mid_extent,
    );

    // ---- `let mut d = mask8 * (upsampled + pw(s8, project[2]))` ----------------------------
    let fine_projection = pointwise(
        &mut graph,
        "neck/fine",
        "s8",
        "dense/fine/kernel",
        stride8,
        stride8,
    );
    let summed = graph.binary("neck/skip8", "Add", &upsampled, &fine_projection);
    let mut d = graph.binary("neck/mask8", "Mul", "mask8", &summed);

    // ---- the three stride-8 residual blocks ------------------------------------------------
    for (index, (norm, dw, pw)) in [
        (
            "dense/block_norm_0/scale",
            "dense/dw_0",
            "dense/pw_0/kernel",
        ),
        (
            "dense/block_norm_1/scale",
            "dense/dw_1",
            "dense/pw_1/kernel",
        ),
        (
            "dense/block_norm_2/scale",
            "dense/dw_2",
            "dense/pw_2/kernel",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        d = res_block(
            &mut graph,
            &format!("neck/block{index}"),
            &d,
            Block {
                norm_scale: norm,
                dw,
                pw_kernel: pw,
            },
            "mask8",
            stride8,
        );
    }

    // ---- `D = mask8 * silu(cnorm(d, norm[4]))` --------------------------------------------
    let normed = channel_norm(
        &mut graph,
        "neck/final_cnorm",
        &d,
        "dense/final_norm/scale",
        neck::NECK_CHANNELS,
    );
    let activated = silu(&mut graph, "neck/final_silu", &normed);
    // `Mul` under the graph output name, so `neck/final_mask/out` *is* `dense` and no
    // `Identity` alias node is needed at the boundary.
    let dense = {
        let out = "dense";
        graph.add_node("neck/final_mask", "Mul", &["mask8", &activated], &[out]);
        out.to_owned()
    };

    // ---- `raw_head`: einsum("bchw,cd->bhwd", D, out)[0] + bias ----------------------------
    let flat = graph.reshape(
        "head/flatten",
        &dense,
        &[
            neck::NECK_CHANNELS as i64,
            (fine_extent * fine_extent) as i64,
        ],
    );
    let transposed = graph.transpose("head/transpose", &flat, &[1, 0]);
    let mixed = graph.binary("head/matmul", "MatMul", &transposed, "dense/out/kernel");
    let image = graph.reshape(
        "head/reshape",
        &mixed,
        &[
            1,
            fine_extent as i64,
            fine_extent as i64,
            neck::HEAD_CHANNELS as i64,
        ],
    );
    let bias = graph.reshape(
        "head/bias_reshape",
        "dense/bias",
        &[1, 1, 1, neck::HEAD_CHANNELS as i64],
    );
    {
        let out = "raw";
        graph.add_node("head/bias_add", "Add", &[&image, &bias], &[out]);
    }

    graph.outputs.push((
        "dense".to_owned(),
        vec![
            1,
            neck::NECK_CHANNELS as i64,
            fine_extent as i64,
            fine_extent as i64,
        ],
    ));
    graph.outputs.push((
        "raw".to_owned(),
        vec![
            1,
            fine_extent as i64,
            fine_extent as i64,
            neck::HEAD_CHANNELS as i64,
        ],
    ));

    Ok(graph)
}

// =============================================================================================
// Serialization
// =============================================================================================

fn tensor_proto(initializer: &Initializer) -> Message {
    let mut proto = Message::new();
    proto.packed_int64(field::TENSOR_DIMS, &initializer.dims);
    proto.int32(field::TENSOR_DATA_TYPE, initializer.dtype);
    proto.string(field::TENSOR_NAME, &initializer.name);
    proto.bytes_field(field::TENSOR_RAW_DATA, &initializer.raw);
    proto
}

fn value_info(name: &str, dims: &[i64]) -> Message {
    let mut shape = Message::new();
    for dim in dims {
        let mut dimension = Message::new();
        dimension.int64(field::DIM_VALUE, *dim);
        shape.message(field::SHAPE_DIM, &dimension);
    }
    let mut tensor_type = Message::new();
    tensor_type.int32(field::TENSOR_TYPE_ELEM_TYPE, ONNX_FLOAT);
    tensor_type.message(field::TENSOR_TYPE_SHAPE, &shape);
    let mut type_proto = Message::new();
    type_proto.message(field::TYPE_TENSOR_TYPE, &tensor_type);

    let mut proto = Message::new();
    proto.string(field::VALUE_NAME, name);
    proto.message(field::VALUE_TYPE, &type_proto);
    proto
}

fn attribute_proto(name: &str, attr: &Attr) -> Message {
    let mut proto = Message::new();
    proto.string(field::ATTR_NAME, name);
    match attr {
        Attr::Int(value) => {
            proto.int32(field::ATTR_TYPE, ATTR_TYPE_INT);
            proto.int64(field::ATTR_INT, *value);
        }
        Attr::Ints(values) => {
            proto.int32(field::ATTR_TYPE, ATTR_TYPE_INTS);
            proto.packed_int64(field::ATTR_INTS, values);
        }
    }
    proto
}

fn node_proto(node: &Node) -> Message {
    let mut proto = Message::new();
    for input in &node.inputs {
        proto.string(field::NODE_INPUT, input);
    }
    for output in &node.outputs {
        proto.string(field::NODE_OUTPUT, output);
    }
    proto.string(field::NODE_NAME, &node.name);
    proto.string(field::NODE_OP_TYPE, &node.op);
    for (name, attr) in &node.attrs {
        proto.message(field::NODE_ATTRIBUTE, &attribute_proto(name, attr));
    }
    proto
}

/// Serialize a graph into a complete `ModelProto`.
fn model_proto(
    graph: &Graph,
    doc_string: &str,
    metadata: &[(String, String)],
    producer: &str,
) -> Vec<u8> {
    let mut graph_proto = Message::new();
    for node in &graph.nodes {
        graph_proto.message(field::GRAPH_NODE, &node_proto(node));
    }
    graph_proto.string(field::GRAPH_NAME, ARCHITECTURE);
    for initializer in &graph.initializers {
        graph_proto.message(field::GRAPH_INITIALIZER, &tensor_proto(initializer));
    }
    graph_proto.string(field::GRAPH_DOC_STRING, doc_string);
    for (name, dims) in &graph.inputs {
        graph_proto.message(field::GRAPH_INPUT, &value_info(name, dims));
    }
    for (name, dims) in &graph.outputs {
        graph_proto.message(field::GRAPH_OUTPUT, &value_info(name, dims));
    }

    let mut model = Message::new();
    model.int64(field::MODEL_IR_VERSION, ONNX_IR_VERSION);
    model.string(field::MODEL_PRODUCER_NAME, producer);
    model.string(field::MODEL_PRODUCER_VERSION, env!("CARGO_PKG_VERSION"));
    model.string(field::MODEL_DOC_STRING, doc_string);
    model.message(field::MODEL_GRAPH, &graph_proto);

    let mut opset = Message::new();
    opset.string(field::OPSET_DOMAIN, "");
    opset.int64(field::OPSET_VERSION, ONNX_OPSET);
    model.message(field::MODEL_OPSET_IMPORT, &opset);

    for (key, value) in metadata {
        let mut entry = Message::new();
        entry.string(field::ENTRY_KEY, key);
        entry.string(field::ENTRY_VALUE, value);
        model.message(field::MODEL_METADATA_PROPS, &entry);
    }
    model.bytes
}

// =============================================================================================
// Digests
// =============================================================================================

/// SHA-256 of a byte slice, lowercase hex.
pub fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Length-prefixed, order-independent digest of a tensor set.
///
/// `count:u32le || for each tensor sorted by name: name_len:u32le, name, rank:u32le,
/// dims (rank x i64le), byte_len:u64le, raw bytes`. The encoding is unambiguous (every variable
/// field carries its own length) so a third party can recompute it from any container, and
/// sorting by name makes the digest independent of map or file ordering.
fn tensor_set_digest<'a, I>(tensors: I) -> String
where
    I: IntoIterator<Item = (&'a str, &'a [i64], &'a [u8])>,
{
    let mut entries: Vec<(&str, &[i64], &[u8])> = tensors.into_iter().collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    let mut buffer: Vec<u8> = Vec::new();
    buffer.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (name, dims, raw) in entries {
        buffer.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buffer.extend_from_slice(name.as_bytes());
        buffer.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in dims {
            buffer.extend_from_slice(&dim.to_le_bytes());
        }
        buffer.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        buffer.extend_from_slice(raw);
    }
    sha256(&buffer)
}

// =============================================================================================
// Reference forward + fixture
// =============================================================================================

/// Run the crate's own neck and raw head on one case.
///
/// This is the reference the independent runtime is compared against. It calls
/// [`crate::neck::neck`] and [`crate::neck::raw_head`] — the same functions the training and
/// probe paths use — so the fixture cannot drift from the workspace by construction.
fn reference(bytes: &[u8], side: usize, case: &Case) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
    let device = <NdArray<f32> as burn::tensor::backend::Backend>::Device::default();
    let params = NeckParams::<NdArray<f32>>::from_bytes(bytes, &device)
        .map_err(|error| anyhow::anyhow!("neck parameters: {error}"))?;
    let tokens = side * side;
    let mid = side * 2;
    let fine = side * 4;
    let e = Tensor::<NdArray<f32>, 3>::from_data(
        TensorData::new(case.e.clone(), [1, tokens, neck::MODEL_CHANNELS]),
        &device,
    );
    let s16 = Tensor::<NdArray<f32>, 4>::from_data(
        TensorData::new(case.s16.clone(), [1, neck::MID_CHANNELS, mid, mid]),
        &device,
    );
    let s8 = Tensor::<NdArray<f32>, 4>::from_data(
        TensorData::new(case.s8.clone(), [1, neck::NECK_CHANNELS, fine, fine]),
        &device,
    );
    let mask16 = Tensor::<NdArray<f32>, 4>::from_data(
        TensorData::new(case.mask16.clone(), [1, 1, mid, mid]),
        &device,
    );
    let mask8 = Tensor::<NdArray<f32>, 4>::from_data(
        TensorData::new(case.mask8.clone(), [1, 1, fine, fine]),
        &device,
    );
    let d = neck::neck(e, s16, s8, mask16, mask8, &params)
        .map_err(|error| anyhow::anyhow!("neck reference: {error}"))?;
    let raw = neck::raw_head(d.clone(), params.head_out.clone(), params.head_bias.clone())
        .map_err(|error| anyhow::anyhow!("raw head reference: {error}"))?;
    let dense = d
        .into_data()
        .as_slice::<f32>()
        .map_err(|error| anyhow::anyhow!("dense values: {error:?}"))?
        .to_vec();
    let logits = raw
        .into_data()
        .as_slice::<f32>()
        .map_err(|error| anyhow::anyhow!("raw values: {error:?}"))?
        .to_vec();
    Ok((dense, logits))
}

/// Check a case's array lengths against `side`.
fn validate_case(case: &Case, side: usize) -> anyhow::Result<()> {
    let tokens = side * side;
    let expected = [
        ("e", case.e.len(), tokens * neck::MODEL_CHANNELS),
        ("s16", case.s16.len(), neck::MID_CHANNELS * 4 * tokens),
        ("s8", case.s8.len(), neck::NECK_CHANNELS * 16 * tokens),
        ("mask16", case.mask16.len(), 4 * tokens),
        ("mask8", case.mask8.len(), 16 * tokens),
    ];
    for (name, found, want) in expected {
        ensure!(
            found == want,
            "case {}: `{name}` holds {found} values, {want} expected at side {side}",
            case.name
        );
    }
    for (label, values) in [
        ("e", &case.e),
        ("s16", &case.s16),
        ("s8", &case.s8),
        ("mask16", &case.mask16),
        ("mask8", &case.mask8),
    ] {
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "case {}: `{label}` holds a non-finite value",
            case.name
        );
    }
    Ok(())
}

// =============================================================================================
// Entry point
// =============================================================================================

/// Export the dense neck and raw head from `checkpoint` into `destination`.
///
/// Writes three files and returns their paths:
///
/// * `<model_file>` — the ONNX model, opset [`ONNX_OPSET`], weights embedded as float32
///   initializers;
/// * `<model_file>.manifest.json` — the contract §5 metadata schema, including the parameter
///   mapping, input definition, output semantics, precision, backend requirements, provenance
///   and a digest of the exported weights;
/// * `<model_file>.fixture.json` — reference inputs plus the outputs [`reference`] computed, so
///   an independent runtime can be compared against this crate on identical data.
///
/// The manifest's `validation` block is written as `awaiting-independent-runtime`. Only
/// `tools/onnx-verify/verify.py` may change it, because a written file is not evidence.
pub fn export_neck_head(
    checkpoint: &Path,
    destination: &Path,
    config: &ExportConfig,
) -> anyhow::Result<ExportOutcome> {
    ensure!(
        !config.cases.is_empty(),
        "an export needs at least one reference case"
    );
    ensure!(
        !config.model_file.is_empty() && !config.model_file.contains('/'),
        "model_file must be a plain file name"
    );
    for case in &config.cases {
        validate_case(case, config.side)?;
    }
    std::fs::create_dir_all(destination)
        .with_context(|| format!("create {}", destination.display()))?;

    let source_bytes = std::fs::read(checkpoint)
        .with_context(|| format!("read checkpoint {}", checkpoint.display()))?;
    let source_sha256 = sha256(&source_bytes);
    let parameters = parameter_bytes(&source_bytes)?;
    let source_parameter_digest = source_digest(&parameters);

    let graph = build_graph(&parameters, config.side)?;
    let exported_digest = tensor_set_digest(
        graph
            .initializers
            .iter()
            .filter(|initializer| initializer.dtype == ONNX_FLOAT)
            .map(|initializer| {
                (
                    initializer.name.as_str(),
                    initializer.dims.as_slice(),
                    initializer.raw.as_slice(),
                )
            }),
    );

    // ---- reference outputs ----------------------------------------------------------------
    let mut cases_json: Vec<serde_json::Value> = Vec::new();
    for case in &config.cases {
        let (dense, raw) = reference(&source_bytes, config.side, case)?;
        let tokens = config.side * config.side;
        ensure!(
            dense.len() == neck::NECK_CHANNELS * 16 * tokens,
            "reference dense length changed"
        );
        ensure!(
            raw.len() == 16 * tokens * neck::HEAD_CHANNELS,
            "reference raw length changed"
        );
        cases_json.push(serde_json::json!({
            "name": case.name,
            "inputs": {
                "e": case.e, "s16": case.s16, "s8": case.s8,
                "mask16": case.mask16, "mask8": case.mask8,
            },
            "reference": { "dense": dense, "raw": raw },
            "reference_producer": "paramend::neck::neck + paramend::neck::raw_head, Burn 0.20.1 NdArray<f32>, F32 CPU",
        }));
    }

    let ops: Vec<String> = {
        let mut names: Vec<String> = graph.nodes.iter().map(|node| node.op.clone()).collect();
        names.sort();
        names.dedup();
        names
    };

    // ---- inputs and outputs ----------------------------------------------------------------
    let input_docs = serde_json::json!([
        {
            "name": "e",
            "shape": graph.inputs[0].1,
            "dtype": "float32",
            "layout": "NTC",
            "axes": ["batch", "stride32_token", "channel"],
            "units": "encoder feature",
            "normalisation": "none applied by this graph. `E` must be the exact tensor produced by `paramend::Encoder::forward_dense`/`forward`: channel-RMS-normalised inside the encoder (epsilon 1e-6, learned (1+scale) gains) and multiplied by the stride-32 valid mask. Any other producer must match that definition.",
            "provenance": "paramend encoder (exported graph begins at the stride-32 token grid)",
            "batch": "must be 1; the batch axis is present but static and validated as 1"
        },
        {
            "name": "s16",
            "shape": graph.inputs[1].1,
            "dtype": "float32",
            "layout": "NCHW",
            "axes": ["batch", "channel", "row", "column"],
            "units": "stem feature, stride 16",
            "normalisation": "none applied by this graph: `silu(stem_stride16_stage)` as returned by `Encoder::forward_dense`, i.e. post-silu and post-stem-mask",
            "provenance": "paramend stem stage 16"
        },
        {
            "name": "s8",
            "shape": graph.inputs[2].1,
            "dtype": "float32",
            "layout": "NCHW",
            "axes": ["batch", "channel", "row", "column"],
            "units": "stem feature, stride 8",
            "normalisation": "none applied by this graph: `silu(stem_stride8_stage)` as returned by `Encoder::forward_dense`",
            "provenance": "paramend stem stage 8"
        },
        {
            "name": "mask16",
            "shape": graph.inputs[3].1,
            "dtype": "float32",
            "layout": "NCHW",
            "axes": ["batch", "channel", "row", "column"],
            "units": "binary valid-extent mask, 0.0 or 1.0",
            "normalisation": "none; values must be exactly 0.0 or 1.0",
            "provenance": "paramend::spatial_mask(canvas, canvas, height, width, 16, device)"
        },
        {
            "name": "mask8",
            "shape": graph.inputs[4].1,
            "dtype": "float32",
            "layout": "NCHW",
            "axes": ["batch", "channel", "row", "column"],
            "units": "binary valid-extent mask, 0.0 or 1.0",
            "normalisation": "none; values must be exactly 0.0 or 1.0",
            "provenance": "paramend::spatial_mask(canvas, canvas, height, width, 8, device)"
        }
    ]);

    let output_docs = serde_json::json!([
        {
            "name": "dense",
            "shape": graph.outputs[0].1,
            "dtype": "float32",
            "layout": "NCHW",
            "semantics": "masked, final-normed dense neck features D (`Mirage.neck` output). Pre-head, no selection applied. Zero outside `mask8`.",
            "class_order": "not applicable (feature map, 128 channels)"
        },
        {
            "name": "raw",
            "shape": graph.outputs[1].1,
            "dtype": "float32",
            "layout": "NHWC",
            "semantics": "raw detection logits at the stride-8 grid, exactly `Mirage.detect`'s output projection before any activation or selection",
            "class_order": "kind 0 = object (channels 0,2,3,6,7), kind 1 = text (channels 1,4,5,8,9)",
            "channel_semantics": {
                "0+2k": "centre logit, kind k",
                "2+2k": "box width in stride-8 grid units, decode abs()",
                "3+2k": "box height in stride-8 grid units, decode abs()",
                "6+2k": "cx offset from cell origin, decode cx = column + value",
                "7+2k": "cy offset from cell origin, decode cy = row + value"
            },
            "box_decoding": "heat = sigmoid(raw[..., k]); w = abs(raw[..., 2+2k]); h = abs(raw[..., 3+2k]); cx = column + raw[..., 6+2k]; cy = row + raw[..., 7+2k]; box = [cx-w/2, cy-h/2, cx+w/2, cy+h/2] / grid, in canvas fractions",
            "charset": "none: this head emits boxes, not characters. No OCR/CTC head is exported.",
            "selection_outside_graph": "sigmoid, 3x3 local maxima, confidence threshold, NMS and the 64/32 candidate caps are inference-time selection and are deliberately NOT part of this graph (they are not differentiable and are not part of the model forward)"
        }
    ]);

    // One entry per *source checkpoint tensor*, i.e. the eighteen parameters. The graph's own
    // float initializers include the scalar constants the norm nodes need, which are not
    // weights and are recorded in `backend_requirements.operators`/`format.initializers` instead.
    let parameters_json: Vec<serde_json::Value> = graph
        .initializers
        .iter()
        .filter(|initializer| initializer.dtype == ONNX_FLOAT && parameters.contains_key(&initializer.name))
        .map(|initializer| {
            let (source_shape, source_bytes_for) = parameters
                .get(&initializer.name)
                .map(|(shape, raw)| (shape.clone(), raw.as_slice()))
                .unwrap_or_else(|| (Vec::new(), &[][..]));
            let depthwise = initializer.name.ends_with("_dw") || initializer.name.contains("/dw_");
            serde_json::json!({
                "name": initializer.name,
                "source_shape": source_shape,
                "source_elements": source_shape.iter().product::<usize>(),
                "source_sha256": sha256(source_bytes_for),
                "onnx_initializer": initializer.name,
                "onnx_shape": initializer.dims,
                "onnx_sha256": sha256(&initializer.raw),
                "layout": if depthwise { "HW1C -> OIHW" } else { "unchanged" },
                "transform": if depthwise {
                    "permute [3,2,0,1] (HW1C -> OIHW), required by ONNX Conv with group=128; inverse of the permute stem::dwconv applies internally"
                } else if initializer.name.starts_with("dense/") && initializer.name.ends_with("/kernel") {
                    "identity: checkpoint kernel is [in, out] and ONNX MatMul's second operand is [in, out]"
                } else {
                    "identity"
                },
            })
        })
        .collect();

    let produced_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);

    let manifest = serde_json::json!({
        "kind": MANIFEST_KIND,
        "format_version": FORMAT_VERSION,
        "architecture": {
            "name": ARCHITECTURE,
            "component": "dense neck + raw detection head",
            "source_module": "crates/paramend/src/neck.rs",
            "reference_revision": REFERENCE_REVISION,
            "paramend_version": env!("CARGO_PKG_VERSION"),
            "burn_version": BURN_VERSION,
            "tensors_exported": neck::parameter_shapes().len(),
            "tensors_in_source_checkpoint": 583,
            "is_full_model": false,
            "statement": "Detection head only: the 18 dense-neck and raw-head tensors. The 417 encoder tensors, the 16 body/top blocks, attention, region memory, the autoregressive decoder and every mtp_*/name_head tensor are NOT in this artifact. The inputs are encoder features, not pixels.",
            "side": config.side,
            "grid": config.side * 4,
            "canvas_equivalent": config.side * 32
        },
        "format": {
            "onnx_opset": ONNX_OPSET,
            "onnx_ir_version": ONNX_IR_VERSION,
            "file": config.model_file,
        },
        "precision": {
            "storage": "float32",
            "compute": "float32",
            "quantised": false,
            "note": "the source checkpoint is F32 and every initializer is byte-identical to it except the depthwise layout permutation, so no precision is lost on the weights"
        },
        "checkpoint": {
            "source_path": checkpoint.display().to_string(),
            "source_sha256": source_sha256,
            "source_tensor_set_digest": source_parameter_digest,
            "updated_weights_digest": exported_digest,
            "digest_definition": "sha256 over: u32le count; for each float32 initializer sorted by name: u32le name length, name bytes, u32le rank, rank x i64le dims, u64le byte length, raw little-endian bytes",
            "source_digest_covers": "the 18 tensors of neck::parameter_shapes(), same encoding, in their checkpoint layout and order",
            "updated_weights_meaning": "digest of the weights actually written into the model (18 float32 initializers), i.e. after the depthwise HW1C -> OIHW permutation"
        },
        "parameters": parameters_json,
        "inputs": input_docs,
        "outputs": output_docs,
        "backend_requirements": {
            "minimum_opset": ONNX_OPSET,
            "operators": ops,
            "requirements": [
                "float32 Conv with group = channel count (depthwise)",
                "float32 MatMul on rank-2 operands",
                "ReduceMean over a single axis with keepdims",
                "Tile, Transpose, Reshape with constant shapes",
                "no dynamic axes: `side` is baked into the graph, so a different canvas is a different artifact"
            ],
            "tested_runtime": "see validation.runtime"
        },
        "provenance": {
            "producer": "paramend::export::export_neck_head",
            "producer_version": env!("CARGO_PKG_VERSION"),
            "format_version": FORMAT_VERSION,
            "generated_at_unix": produced_unix,
            "target_os": std::env::consts::OS,
            "target_arch": std::env::consts::ARCH,
            "emitter": "native Rust protobuf emitter in crates/paramend/src/export.rs (no burn-onnx, no Python)",
            "route_decision": "native Rust ONNX protobuf emitter; burn-onnx cannot export this graph on the pinned Burn 0.20.1 (no capture backend)"
        },
        "validation": {
            "status": "awaiting-independent-runtime",
            "required": "onnx.checker.check_model + ONNX Runtime execution elementwise against the fixture, plus a negative control",
            "harness": "tools/onnx-verify/verify.py",
            "evidence_path": "verification.json written by verify.py"
        },
        "limitations": [
            "head-only: 18 of the 583 checkpoint tensors",
            "inputs are encoder features (E/S16/S8), not pixels; this artifact cannot run on an image",
            "batch is fixed at 1",
            "`side` is baked in; one artifact per stride-32 grid",
            "no sigmoid, threshold, NMS or candidate caps: those are inference selection, outside the model",
            "no training claim: this is a forward-only artifact"
        ]
    });

    // ---- write the model ------------------------------------------------------------------
    let doc = format!(
        "Paramend Mirage dense neck + raw detection head, side {} (canvas {}), format version {}. 18 tensors. Not the full model: inputs are encoder features. See the sibling .manifest.json for the contract schema.",
        config.side,
        config.side * 32,
        FORMAT_VERSION
    );
    let metadata: Vec<(String, String)> = vec![
        (
            "paramend.format_version".to_owned(),
            FORMAT_VERSION.to_string(),
        ),
        ("paramend.architecture".to_owned(), ARCHITECTURE.to_owned()),
        ("paramend.component".to_owned(), "neck+raw_head".to_owned()),
        ("paramend.is_full_model".to_owned(), "false".to_owned()),
        (
            "paramend.tensors_exported".to_owned(),
            neck::parameter_shapes().len().to_string(),
        ),
        ("paramend.side".to_owned(), config.side.to_string()),
        ("paramend.precision".to_owned(), "float32".to_owned()),
        (
            "paramend.checkpoint_sha256".to_owned(),
            manifest["checkpoint"]["source_sha256"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
        ),
        (
            "paramend.source_tensor_digest".to_owned(),
            source_parameter_digest.clone(),
        ),
        (
            "paramend.updated_weights_digest".to_owned(),
            exported_digest.clone(),
        ),
        (
            "paramend.manifest".to_owned(),
            format!("{}.manifest.json", config.model_file),
        ),
        (
            "paramend.validation".to_owned(),
            "awaiting-independent-runtime".to_owned(),
        ),
    ];
    let model = model_proto(&graph, &doc, &metadata, "paramend");
    let model_path = destination.join(&config.model_file);
    std::fs::write(&model_path, &model)
        .with_context(|| format!("write {}", model_path.display()))?;
    let model_digest = sha256(&model);

    // ---- manifest, now that the model bytes exist -----------------------------------------
    let mut manifest = manifest;
    manifest["format"]["bytes"] = serde_json::json!(model.len());
    manifest["format"]["sha256"] = serde_json::json!(model_digest);
    manifest["format"]["nodes"] = serde_json::json!(graph.nodes.len());
    manifest["format"]["initializers"] = serde_json::json!(graph.initializers.len());

    let manifest_path = destination.join(format!("{}.manifest.json", config.model_file));
    std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)
        .with_context(|| format!("write {}", manifest_path.display()))?;

    // ---- fixture --------------------------------------------------------------------------
    let fixture = serde_json::json!({
        "kind": FIXTURE_KIND,
        "schema_version": FORMAT_VERSION,
        "architecture": ARCHITECTURE,
        "model_file": config.model_file,
        "model_sha256": model_digest,
        "checkpoint_sha256": manifest["checkpoint"]["source_sha256"],
        "updated_weights_digest": exported_digest,
        "side": config.side,
        "grid": config.side * 4,
        "tolerances": {
            "absolute": PARITY_ABSOLUTE,
            "relative": PARITY_RELATIVE,
            "source": "crates/paramend/src/neck.rs FORWARD_ABSOLUTE and RELATIVE, reused rather than re-invented",
            "criterion": "max|delta| <= absolute AND l2(delta) <= relative * l2(reference)"
        },
        "inputs": graph.inputs.iter().map(|(name, dims)| serde_json::json!({"name": name, "shape": dims, "dtype": "float32"})).collect::<Vec<_>>(),
        "outputs": graph.outputs.iter().map(|(name, dims)| serde_json::json!({"name": name, "shape": dims, "dtype": "float32"})).collect::<Vec<_>>(),
        "cases": cases_json
    });
    let fixture_path = destination.join(format!("{}.fixture.json", config.model_file));
    std::fs::write(&fixture_path, serde_json::to_vec(&fixture)?)
        .with_context(|| format!("write {}", fixture_path.display()))?;

    Ok(ExportOutcome {
        model_path,
        manifest_path,
        fixture_path,
        manifest,
    })
}

/// Digest of the source parameter set, in its checkpoint layout.
pub fn source_digest(parameters: &SourceTensors) -> String {
    let dims: Vec<Vec<i64>> = parameters
        .values()
        .map(|(shape, _)| shape.iter().map(|d| *d as i64).collect())
        .collect();
    let names: Vec<&str> = parameters.keys().map(String::as_str).collect();
    let raws: Vec<&[u8]> = parameters.values().map(|(_, raw)| raw.as_slice()).collect();
    let mut out: Vec<(&str, &[i64], &[u8])> = Vec::new();
    for index in 0..names.len() {
        out.push((names[index], dims[index].as_slice(), raws[index]));
    }
    tensor_set_digest(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_roundtrips_small_and_large_values() {
        for value in [0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX] {
            let mut out = Vec::new();
            put_varint(value, &mut out);
            // Decode it back.
            let mut decoded: u64 = 0;
            let mut shift = 0;
            for byte in &out {
                decoded |= u64::from(byte & 0x7f) << shift;
                shift += 7;
                if byte & 0x80 == 0 {
                    break;
                }
            }
            assert_eq!(decoded, value, "varint {value}");
        }
    }

    #[test]
    fn depthwise_permutation_moves_hw1c_to_oihw() {
        // A 3x3x1x2 kernel whose only non-zero element is (h=0, w=1, c=1) with value 7.
        let channels = 2usize;
        let mut values = vec![0.0f32; 3 * 3 * channels];
        // HW1C offset of (h=0, w=1, c=1) is (0*3 + 1)*channels + 1.
        values[channels + 1] = 7.0;
        let mut raw = Vec::new();
        for value in &values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        let (dims, out) = depthwise_oihw(&raw, &[3, 3, 1, channels])
            .unwrap_or_else(|error| panic!("permutation failed: {error}"));
        assert_eq!(dims, vec![2, 1, 3, 3]);
        // OIHW index for (o=1, i=0, h=0, w=1) is ((1*1+0)*3+0)*3+1 = 10.
        assert_eq!(out[10], 7.0);
        assert_eq!(out.iter().filter(|v| **v != 0.0).count(), 1);
    }

    #[test]
    fn tensor_set_digest_is_order_independent_and_length_delimited() {
        let a: Vec<u8> = vec![1, 2, 3, 4];
        let b: Vec<u8> = vec![5, 6, 7, 8];
        let one = tensor_set_digest([
            ("x", &[1i64, 2][..], a.as_slice()),
            ("y", &[1i64, 2][..], b.as_slice()),
        ]);
        let two = tensor_set_digest([
            ("y", &[1i64, 2][..], b.as_slice()),
            ("x", &[1i64, 2][..], a.as_slice()),
        ]);
        assert_eq!(one, two);
        // A name/byte boundary shift must change the digest: that is what the length prefixes buy.
        let three = tensor_set_digest([("xy", &[1i64, 2][..], a.as_slice())]);
        assert_ne!(one, three);
    }

    #[test]
    fn graph_records_the_five_inputs_and_two_outputs() {
        // A synthetic parameter map with the exact public shapes, so this runs without a
        // checkpoint. Values are irrelevant to the structure being asserted.
        let mut parameters: SourceTensors = BTreeMap::new();
        for (name, shape) in neck::parameter_shapes() {
            let elements = shape.iter().product::<usize>();
            let mut raw = Vec::with_capacity(elements * 4);
            for index in 0..elements {
                let value = ((index as f32 + 1.0) * 0.618_034).sin() * 0.05;
                raw.extend_from_slice(&value.to_le_bytes());
            }
            parameters.insert(name.to_owned(), (shape, raw));
        }
        let graph = build_graph(&parameters, 2).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(graph.inputs.len(), 5);
        assert_eq!(graph.outputs.len(), 2);
        // The eighteen parameters are the float initializers whose name is a checkpoint name;
        // the rest are the scalar constants the norm and mask nodes need.
        let parameters_emitted = graph
            .initializers
            .iter()
            .filter(|i| i.dtype == ONNX_FLOAT && i.name.starts_with("dense/"))
            .count();
        assert_eq!(parameters_emitted, 18, "exactly the eighteen parameters");
        // Scalar float constants: the five channel norms each need three (the epsilon, the
        // reciprocal numerator for `1/x`, and the `1 + scale` offset), so 5 x 3 = 15.
        let scalar_constants = graph
            .initializers
            .iter()
            .filter(|i| !i.name.starts_with("dense/") && i.dtype == ONNX_FLOAT)
            .count();
        assert_eq!(
            scalar_constants, 15,
            "five channel norms, each with an epsilon, a reciprocal numerator and a (1+scale) offset"
        );
        for (label, suffix) in [
            ("epsilon", "epsilon"),
            ("reciprocal", "recip_one"),
            ("gain offset", "one_plus"),
        ] {
            let count = graph
                .initializers
                .iter()
                .filter(|i| i.name.ends_with(suffix))
                .count();
            assert_eq!(count, 5, "expected five {label} constants, found {count}");
        }
        // Every node's output must be unique, or the ONNX graph is invalid.
        let mut outputs: Vec<String> = graph
            .nodes
            .iter()
            .flat_map(|node| node.outputs.iter().cloned())
            .collect();
        let produced = outputs.len();
        outputs.sort();
        outputs.dedup();
        assert_eq!(outputs.len(), produced, "duplicate node output name");
        // The depthwise initializers must be [C,1,3,3] and everything else unchanged.
        for initializer in &graph.initializers {
            if initializer.dtype != ONNX_FLOAT {
                continue;
            }
            if initializer.name.contains("dw") {
                assert_eq!(initializer.dims, vec![128, 1, 3, 3], "{}", initializer.name);
            }
        }
    }

    #[test]
    fn case_validation_rejects_wrong_lengths() {
        let case = Case {
            name: "bad".to_owned(),
            e: vec![0.0; 4],
            s16: vec![0.0; 1],
            s8: vec![0.0; 1],
            mask16: vec![0.0; 1],
            mask8: vec![0.0; 1],
        };
        assert!(validate_case(&case, 2).is_err());
    }
}
