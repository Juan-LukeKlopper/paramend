//! Graph builder for the encoder emitter.
//!
//! Deliberately mirrors `crates/paramend/src/export.rs::Graph` in spirit (dedupe by content,
//! auto-named outputs per call site) without importing it: `export.rs` is a private-in-crate

use crate::proto::{Attr, Init, Node, ONNX_FLOAT, ONNX_INT64};
use std::collections::HashMap;

pub struct Graph {
    pub nodes: Vec<Node>,
    pub inits: Vec<Init>,
    consts: HashMap<String, String>,
    pub inputs: Vec<(String, Vec<i64>)>,
    pub outputs: Vec<(String, Vec<i64>)>,
}

impl Graph {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            inits: Vec::new(),
            consts: HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    pub fn node(
        &mut self,
        name: &str,
        op: &str,
        inputs: &[&str],
        outputs: &[String],
        attrs: Vec<(&str, Attr)>,
    ) {
        self.nodes.push(Node {
            name: name.to_owned(),
            op: op.to_owned(),
            inputs: inputs.iter().map(|s| (*s).to_owned()).collect(),
            outputs: outputs.to_vec(),
            attrs: attrs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        });
    }

    pub fn unary_op(&mut self, name: &str, op: &str, x: &str, attrs: Vec<(&str, Attr)>) -> String {
        let out = format!("{name}/out");
        self.node(name, op, &[x], &[out.clone()], attrs);
        out
    }

    pub fn binary_op(&mut self, name: &str, op: &str, a: &str, b: &str) -> String {
        let out = format!("{name}/out");
        self.node(name, op, &[a, b], &[out.clone()], Vec::new());
        out
    }

    pub fn add(&mut self, n: &str, a: &str, b: &str) -> String {
        self.binary_op(n, "Add", a, b)
    }
    pub fn sub(&mut self, n: &str, a: &str, b: &str) -> String {
        self.binary_op(n, "Sub", a, b)
    }
    pub fn mul(&mut self, n: &str, a: &str, b: &str) -> String {
        self.binary_op(n, "Mul", a, b)
    }
    pub fn div(&mut self, n: &str, a: &str, b: &str) -> String {
        self.binary_op(n, "Div", a, b)
    }
    pub fn matmul(&mut self, n: &str, a: &str, b: &str) -> String {
        self.binary_op(n, "MatMul", a, b)
    }

    fn push_f32(&mut self, key: &str, name: &str, dims: &[usize], data: &[f32]) -> String {
        if let Some(existing) = self.consts.get(key) {
            return existing.clone();
        }
        assert_eq!(
            dims.iter().product::<usize>(),
            data.len(),
            "initializer {name}: {} values for {dims:?}",
            data.len()
        );
        let mut raw = Vec::with_capacity(data.len() * 4);
        for v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.inits.push(Init {
            name: name.to_owned(),
            dims: dims.iter().map(|d| *d as i64).collect(),
            dtype: ONNX_FLOAT,
            raw,
        });
        self.consts.insert(key.to_owned(), name.to_owned());
        name.to_owned()
    }

    fn push_i64(&mut self, key: &str, name: &str, dims: &[usize], values: &[i64]) -> String {
        if let Some(existing) = self.consts.get(key) {
            return existing.clone();
        }
        assert_eq!(
            dims.iter().product::<usize>(),
            values.len(),
            "initializer {name}: {} values for {dims:?}",
            values.len()
        );
        let mut raw = Vec::with_capacity(values.len() * 8);
        for v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.inits.push(Init {
            name: name.to_owned(),
            dims: dims.iter().map(|d| *d as i64).collect(),
            dtype: ONNX_INT64,
            raw,
        });
        self.consts.insert(key.to_owned(), name.to_owned());
        name.to_owned()
    }

    /// A named float32 weight initializer, keyed by its checkpoint name.
    pub fn weight(&mut self, name: &str, dims: &[usize], data: &[f32]) -> String {
        self.push_f32(&format!("weight:{name}"), name, dims, data)
    }

    /// A rank-1 float32 initializer holding one value.
    pub fn scalar(&mut self, key: &str, value: f32) -> String {
        let name = format!("const/scalar/{key}");
        self.push_f32(&format!("scalar:{key}:{value:?}"), &name, &[1], &[value])
    }

    pub fn i64_values(&mut self, key: &str, values: &[i64]) -> String {
        let name = format!("const/i64/{}", key.replace('/', "_"));
        self.push_i64(&format!("i64:{key}:{values:?}"), &name, &[values.len()], values)
    }

    /// A rank-`r` int64 matrix initializer, for index patterns like the band gather.
    pub fn i64_matrix(&mut self, key: &str, name: &str, dims: &[usize], values: &[i64]) -> String {
        self.push_i64(&format!("i64matrix:{key}:{dims:?}"), name, dims, values)
    }

    fn shape_of(&mut self, dims: &[i64]) -> String {
        let key = dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("_");
        self.i64_values(&format!("shape/{key}"), dims)
    }

    /// Drop every initializer no node reads.
    ///
    /// The emitter registers all 417 encoder tensors up front so any block can name any weight;
    /// a ladder step that stops early (stem, stages, body1) would otherwise ship 31 MB of
    /// weights the graph does not use. ONNX Runtime strips them with a warning; doing it here
    /// makes the artifact size and the `initializers` count the honest ones.
    pub fn prune_unused(&mut self) {
        let used: std::collections::HashSet<&str> = self
            .nodes
            .iter()
            .flat_map(|node| node.inputs.iter().map(|s| s.as_str()))
            .collect();
        self.inits.retain(|init| used.contains(init.name.as_str()));
    }

    pub fn reshape(&mut self, name: &str, x: &str, dims: &[i64]) -> String {
        let shape = self.shape_of(dims);
        let out = format!("{name}/out");
        self.node(name, "Reshape", &[x, &shape], &[out.clone()], Vec::new());
        out
    }

    pub fn transpose(&mut self, name: &str, x: &str, perm: &[i64]) -> String {
        self.unary_op(name, "Transpose", x, vec![("perm", Attr::Ints(perm.to_vec()))])
    }

    pub fn concat(&mut self, name: &str, inputs: &[&str], axis: i64) -> String {
        let out = format!("{name}/out");
        self.node(name, "Concat", inputs, &[out.clone()], vec![("axis", Attr::Int(axis))]);
        out
    }

    /// `Slice` with per-axis begin/end constants (opset 13 signature: data, starts, ends, axes).
    pub fn slice(&mut self, name: &str, x: &str, starts: &[i64], ends: &[i64], axes: &[i64]) -> String {
        let s = self.i64_values(&format!("{name}/starts"), starts);
        let e = self.i64_values(&format!("{name}/ends"), ends);
        let a = self.i64_values(&format!("{name}/axes"), axes);
        let out = format!("{name}/out");
        self.node(name, "Slice", &[x, &s, &e, &a], &[out.clone()], Vec::new());
        out
    }

    pub fn gather(&mut self, name: &str, x: &str, indices: &str, axis: i64) -> String {
        let out = format!("{name}/out");
        self.node(
            name,
            "Gather",
            &[x, indices],
            &[out.clone()],
            vec![("axis", Attr::Int(axis))],
        );
        out
    }

    pub fn reduce_mean(&mut self, name: &str, x: &str, axes: &[i64], keepdims: bool) -> String {
        self.unary_op(
            name,
            "ReduceMean",
            x,
            vec![
                ("axes", Attr::Ints(axes.to_vec())),
                ("keepdims", Attr::Int(i64::from(keepdims))),
            ],
        )
    }

    /// `ReduceSum` — opset 13 moved `axes` from an attribute to the second **input**.
    pub fn reduce_sum(&mut self, name: &str, x: &str, axes: &[i64], keepdims: bool) -> String {
        let axes_name = self.axes_constant("reduce_sum", axes);
        let out = format!("{name}/out");
        self.node(
            name,
            "ReduceSum",
            &[x, &axes_name],
            &[out.clone()],
            vec![("keepdims", Attr::Int(i64::from(keepdims)))],
        );
        out
    }

    /// An `axes` constant, keyed by *content* so the 1000+ `Unsqueeze`/`ReduceSum` nodes of a
    /// full encoder share one `[1]` int64 tensor instead of each shipping its own.
    fn axes_constant(&mut self, kind: &str, axes: &[i64]) -> String {
        let key = axes
            .iter()
            .map(|a| a.to_string())
            .collect::<Vec<_>>()
            .join("_");
        self.i64_values(&format!("axes/{kind}/{key}"), axes)
    }

    /// `Pad` with a constant 0 value. `pads` is `[begin_0..begin_n, end_0..end_n]`.
    pub fn pad(&mut self, name: &str, x: &str, pads: &[i64]) -> String {
        let p = self.i64_values(&format!("{name}/pads"), pads);
        let out = format!("{name}/out");
        self.node(
            name,
            "Pad",
            &[x, &p],
            &[out.clone()],
            vec![("mode", Attr::String("constant".to_owned()))],
        );
        out
    }

    /// `Split` into `count` equal parts along `axis` (opset 13/17: equal split, no `split` input).
    pub fn split(&mut self, name: &str, x: &str, axis: i64, count: usize) -> Vec<String> {
        let outs: Vec<String> = (0..count).map(|i| format!("{name}/out{i}")).collect();
        self.node(name, "Split", &[x], &outs, vec![("axis", Attr::Int(axis))]);
        outs
    }

    /// `Unsqueeze` — opset 13 moved `axes` to an input.
    pub fn unsqueeze(&mut self, name: &str, x: &str, axes: &[i64]) -> String {
        let a = self.axes_constant("unsqueeze", axes);
        let out = format!("{name}/out");
        self.node(name, "Unsqueeze", &[x, &a], &[out.clone()], Vec::new());
        out
    }

    pub fn softmax(&mut self, name: &str, x: &str, axis: i64) -> String {
        self.unary_op(name, "Softmax", x, vec![("axis", Attr::Int(axis))])
    }

    pub fn cast(&mut self, name: &str, x: &str, to: i32) -> String {
        self.unary_op(name, "Cast", x, vec![("to", Attr::Int(i64::from(to)))])
    }

    pub fn less(&mut self, name: &str, a: &str, b: &str) -> String {
        self.binary_op(name, "Less", a, b)
    }

    pub fn and(&mut self, name: &str, a: &str, b: &str) -> String {
        self.binary_op(name, "And", a, b)
    }

    pub fn where_op(&mut self, name: &str, cond: &str, x: &str, y: &str) -> String {
        let out = format!("{name}/out");
        self.node(name, "Where", &[cond, x, y], &[out.clone()], Vec::new());
        out
    }

    pub fn tile(&mut self, name: &str, x: &str, repeats: &[i64]) -> String {
        let r = self.i64_values(&format!("{name}/repeats"), repeats);
        let out = format!("{name}/out");
        self.node(name, "Tile", &[x, &r], &[out.clone()], Vec::new());
        out
    }
}
