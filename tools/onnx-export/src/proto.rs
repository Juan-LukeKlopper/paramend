//! A minimal ONNX protobuf writer.
//!
//! Deliberately dependency-free, for the same reason `crates/paramend/src/export.rs` is: the
//! export path must not acquire a protobuf/serde codegen toolchain. Only three wire types occur
//! (varint, length-delimited, and fixed32 inside `raw_data`), so this is ~130 lines instead of a
//! generated bindings tree.
//!
//! This module is part of the **tool harness**, not the main crate. Nothing here is imported by
//! `paramend`; it exists so the encoder graph can be emitted and measured without modifying
//! `crates/paramend/src/export.rs`.

const WIRE_VARINT: u32 = 0;
const WIRE_LEN: u32 = 2;

/// Field numbers of the `onnx.ModelProto` / `GraphProto` / `NodeProto` messages this emitter
/// writes. Taken from `onnx/onnx.proto3` (opset-independent; the protobuf schema is stable).
pub mod field {
    // ModelProto
    pub const MODEL_IR_VERSION: u32 = 1;
    pub const MODEL_PRODUCER_NAME: u32 = 2;
    pub const MODEL_PRODUCER_VERSION: u32 = 3;
    pub const MODEL_DOMAIN: u32 = 4;
    pub const MODEL_DOC_STRING: u32 = 6;
    pub const MODEL_GRAPH: u32 = 7;
    pub const MODEL_OPSET_IMPORT: u32 = 8;
    pub const MODEL_METADATA_PROPS: u32 = 14;
    // OperatorSetIdProto
    pub const OPSET_DOMAIN: u32 = 1;
    pub const OPSET_VERSION: u32 = 2;
    // GraphProto
    pub const GRAPH_NODE: u32 = 1;
    pub const GRAPH_NAME: u32 = 2;
    pub const GRAPH_INITIALIZER: u32 = 5;
    pub const GRAPH_DOC_STRING: u32 = 10;
    pub const GRAPH_INPUT: u32 = 11;
    pub const GRAPH_OUTPUT: u32 = 12;
    // NodeProto
    pub const NODE_INPUT: u32 = 1;
    pub const NODE_OUTPUT: u32 = 2;
    pub const NODE_NAME: u32 = 3;
    pub const NODE_OP_TYPE: u32 = 4;
    pub const NODE_ATTRIBUTE: u32 = 5;
    // AttributeProto
    pub const ATTR_NAME: u32 = 1;
    pub const ATTR_F: u32 = 2;
    pub const ATTR_I: u32 = 3;
    pub const ATTR_TYPE: u32 = 20;
    pub const ATTR_INTS: u32 = 8;
    /// `AttributeProto.s` (bytes). Field 4 — `i` is 3, `s` is 4. Confusing these is a real bug
    /// class: the checker passes and the runtime fails at session creation.
    pub const ATTR_S: u32 = 4;
    // TensorProto
    pub const TENSOR_DIMS: u32 = 1;
    pub const TENSOR_DATA_TYPE: u32 = 2;
    pub const TENSOR_RAW_DATA: u32 = 9;
    pub const TENSOR_NAME: u32 = 8;
    // ValueInfoProto
    pub const VALUE_NAME: u32 = 1;
    pub const VALUE_TYPE: u32 = 2;
    // TypeProto
    pub const TYPE_TENSOR_TYPE: u32 = 1;
    pub const TENSOR_TYPE_ELEM_TYPE: u32 = 1;
    pub const TENSOR_TYPE_SHAPE: u32 = 2;
    // TensorShapeProto
    pub const SHAPE_DIM: u32 = 1;
    pub const DIM_VALUE: u32 = 1;
    // StringStringEntryProto
    pub const ENTRY_KEY: u32 = 1;
    pub const ENTRY_VALUE: u32 = 2;
}

pub const ONNX_FLOAT: i32 = 1;
pub const ONNX_INT64: i32 = 7;
/// `TensorProto.DataType.DOUBLE`. Used only by the **precision truth** variant of a graph: the
/// identical node list over float64 tensors, which gives the exact value of the same function so
/// an fp32 deviation can be attributed to rounding rather than to a semantic mismatch.
pub const ONNX_DOUBLE: i32 = 11;
const ATTR_TYPE_FLOAT: i32 = 1;
const ATTR_TYPE_INT: i32 = 2;
const ATTR_TYPE_STRING: i32 = 3;
const ATTR_TYPE_INTS: i32 = 7;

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

#[derive(Debug)]
pub struct Message {
    pub bytes: Vec<u8>,
}

impl Message {
    pub fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn tag(&mut self, field: u32, wire: u32) {
        put_varint((u64::from(field) << 3) | u64::from(wire), &mut self.bytes);
    }

    pub fn varint(&mut self, field: u32, value: u64) {
        self.tag(field, WIRE_VARINT);
        put_varint(value, &mut self.bytes);
    }

    pub fn int64(&mut self, field: u32, value: i64) {
        self.varint(field, value as u64);
    }

    pub fn int32(&mut self, field: u32, value: i32) {
        self.varint(field, value as u64);
    }

    pub fn string(&mut self, field: u32, value: &str) {
        self.tag(field, WIRE_LEN);
        put_varint(value.len() as u64, &mut self.bytes);
        self.bytes.extend_from_slice(value.as_bytes());
    }

    pub fn bytes_field(&mut self, field: u32, value: &[u8]) {
        self.tag(field, WIRE_LEN);
        put_varint(value.len() as u64, &mut self.bytes);
        self.bytes.extend_from_slice(value);
    }

    pub fn message(&mut self, field: u32, value: &Message) {
        self.bytes_field(field, &value.bytes);
    }

    /// A packed `repeated int64`.
    pub fn packed_int64(&mut self, field: u32, values: &[i64]) {
        let mut packed = Vec::new();
        for value in values {
            put_varint(*value as u64, &mut packed);
        }
        self.bytes_field(field, &packed);
    }

    pub fn float(&mut self, field: u32, value: f32) {
        self.tag(field, 5); // WIRE_FIXED32
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }
}

impl Default for Message {
    fn default() -> Self {
        Self::new()
    }
}

/// One node attribute. Only the kinds this graph needs; an unsupported attribute is a compile
/// error rather than a silently dropped field.
#[derive(Debug, Clone)]
pub enum Attr {
    Int(i64),
    Ints(Vec<i64>),
    Float(f32),
    String(String),
}

impl Attr {
    fn proto(&self, name: &str) -> Message {
        let mut proto = Message::new();
        proto.string(field::ATTR_NAME, name);
        match self {
            Attr::Int(value) => {
                proto.int32(field::ATTR_TYPE, ATTR_TYPE_INT);
                proto.int64(field::ATTR_I, *value);
            }
            Attr::Ints(values) => {
                proto.int32(field::ATTR_TYPE, ATTR_TYPE_INTS);
                proto.packed_int64(field::ATTR_INTS, values);
            }
            Attr::Float(value) => {
                proto.int32(field::ATTR_TYPE, ATTR_TYPE_FLOAT);
                proto.float(field::ATTR_F, *value);
            }
            Attr::String(value) => {
                proto.int32(field::ATTR_TYPE, ATTR_TYPE_STRING);
                // `AttributeProto.s` is field **4**. It is not field 3 — `i` is 3 — and writing
                // the string into the wrong field produces a model that the checker accepts and
                // ONNX Runtime rejects at session creation with "Invalid 'mode' attribute
                // value", because `mode` then reads back as the empty string.
                proto.bytes_field(field::ATTR_S, value.as_bytes());
            }
        }
        proto
    }
}

#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<(String, Attr)>,
}

#[derive(Debug, Clone)]
pub struct Init {
    pub name: String,
    pub dims: Vec<i64>,
    pub dtype: i32,
    pub raw: Vec<u8>,
}

impl Init {
    fn proto(&self) -> Message {
        let mut proto = Message::new();
        proto.packed_int64(field::TENSOR_DIMS, &self.dims);
        proto.int32(field::TENSOR_DATA_TYPE, self.dtype);
        proto.string(field::TENSOR_NAME, &self.name);
        proto.bytes_field(field::TENSOR_RAW_DATA, &self.raw);
        proto
    }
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
        proto.message(field::NODE_ATTRIBUTE, &attr.proto(name));
    }
    proto
}

/// Serialize a complete `ModelProto`.
pub fn model_proto(
    nodes: &[Node],
    inits: &[Init],
    inputs: &[(String, Vec<i64>)],
    outputs: &[(String, Vec<i64>)],
    graph_name: &str,
    doc: &str,
    producer: &str,
    opset: i64,
    ir_version: i64,
    metadata: &[(String, String)],
) -> Vec<u8> {
    let mut graph = Message::new();
    for node in nodes {
        graph.message(field::GRAPH_NODE, &node_proto(node));
    }
    graph.string(field::GRAPH_NAME, graph_name);
    for init in inits {
        graph.message(field::GRAPH_INITIALIZER, &init.proto());
    }
    graph.string(field::GRAPH_DOC_STRING, doc);
    for (name, dims) in inputs {
        graph.message(field::GRAPH_INPUT, &value_info(name, dims));
    }
    for (name, dims) in outputs {
        graph.message(field::GRAPH_OUTPUT, &value_info(name, dims));
    }

    let mut model = Message::new();
    model.int64(field::MODEL_IR_VERSION, ir_version);
    model.string(field::MODEL_PRODUCER_NAME, producer);
    model.string(field::MODEL_PRODUCER_VERSION, env!("CARGO_PKG_VERSION"));
    model.string(field::MODEL_DOC_STRING, doc);
    model.message(field::MODEL_GRAPH, &graph);

    let mut opset_msg = Message::new();
    opset_msg.string(field::OPSET_DOMAIN, "");
    opset_msg.int64(field::OPSET_VERSION, opset);
    model.message(field::MODEL_OPSET_IMPORT, &opset_msg);

    for (key, value) in metadata {
        let mut entry = Message::new();
        entry.string(field::ENTRY_KEY, key);
        entry.string(field::ENTRY_VALUE, value);
        model.message(field::MODEL_METADATA_PROPS, &entry);
    }
    model.bytes
}
