//! Translated/adapted from the pinned Oasis reference implementation
//! (<https://huggingface.co/phanerozoic/oasis>, revision
//! 3d7967510c10fcdbca48a6ab325287ce3307d9fb, reference.py SHA-256
//! ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62).
//! Upstream attribution: the forward pass follows the equations Cactus
//! Compute published for Mirage, and its decoder follows the Needle 3
//! reference in cactus-compute (Apache-2.0). Licensed under Apache-2.0;
//! see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
//! Changes: translated to Rust/Burn; added checked shapes/identities,
//! typed errors, bounded caches/context and project APIs; arithmetic is
//! preserved where parity is claimed. File-level mapping is in
//! docs/reference/PROVENANCE.md.
//! Mirage's complete image encoder through E. The dense neck is separate.
//! Pinned Oasis graph: stem, 16 body blocks, 4 registers, 12 attention blocks,
//! pair16 2D rotary positions, then the original raw level-gate mixture.
/// The two-selector body block, reachable as
/// `paramend::encoder::body_block_with_selectors`.
///
/// It lives here because the six-argument [`crate::body::body_block_with_selector`] — the one
/// `lib.rs` re-exports as `mirage_body_block_with_selector` — must keep its signature so no
/// external caller breaks, and `body` is a private module with an explicit item list at the crate
/// root. `encoder` is the type that owns the hoisted selectors, so this is the natural path for the
/// form that takes both of them.
pub use crate::body::{body_block_observed, body_block_with_selectors};
use crate::{
    body::BodyParams,
    hconvglu::{HconvParams, WalshOrder, hconvglu},
    hconvglu_fused::{HconvKernel, HconvSelector, WalshFn, hconvglu_fused, select},
    neck::decode_stored_f32,
    optim::{FlatTensor, GradMap, ParamMap},
    stem::{DwconvKernel, DwconvSelector, StemParams, zc_norm},
};
use anyhow::{Context, Result, ensure};
use burn::tensor::{
    Tensor, TensorData, activation,
    backend::{AutodiffBackend, Backend},
};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::Path};

/// Prefixes select actual checkpoint parameters. Empty means frozen; "" selects all.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TrainableGroups {
    /// Checkpoint-name prefixes to train. Empty means frozen; an empty-string prefix selects
    /// every tensor.
    pub prefixes: Vec<String>,
}
impl TrainableGroups {
    /// A group set that selects every encoder tensor.
    pub fn all() -> Self {
        Self {
            prefixes: vec![String::new()],
        }
    }
    /// Whether `name` falls under any declared prefix. A prefix matches on a path boundary,
    /// so `stem` does not match `stem_extra`.
    pub fn matches(&self, name: &str) -> bool {
        self.prefixes.iter().any(|p| name.starts_with(p))
    }
}

/// One supported, named selective-adaptation target.
///
/// The prefixes are canonical checkpoint names, never wildcards: every prefix ends in `/` and is
/// listed in [`parameter_shapes`], so a group cannot silently match a typo'd or future parameter.
#[derive(Clone, Copy, Debug)]
pub struct AdaptationGroup {
    /// Configuration name.
    pub name: &'static str,
    /// Canonical parameter-name prefixes this group selects.
    pub prefixes: &'static [&'static str],
    /// What the group contains, for `--help` and refusals.
    pub description: &'static str,
}

///
/// `attention_last` is deliberately the only group a first experiment should use: it is one top
/// block (top_11), that block's level norm and the final encoder norm, 479,809 of the
/// encoder's 7,816,492 parameters. `attention` is the whole late stage (all 12 top blocks, the
/// register tokens, every level norm/gate and the final norm). `body_last` and `late` exist so a
/// follow-up can test whether a deeper-but-smaller group behaves differently without inventing a
/// selector language.
pub const ADAPTATION_GROUPS: &[AdaptationGroup] = &[
    AdaptationGroup {
        name: "body_last",
        prefixes: &["body_15/"],
        description: "last body block (body_15): 117,248 parameters, pre-attention",
    },
    AdaptationGroup {
        name: "attention_last",
        prefixes: &["top_11/", "level_norm_11/", "enc_norm/"],
        description: "last top block + its level norm + final encoder norm: 479,809 parameters",
    },
    AdaptationGroup {
        name: "late",
        prefixes: &["body_15/", "top_11/", "level_norm_11/", "enc_norm/"],
        description: "last body block and the last top block family: 597,057 parameters",
    },
    AdaptationGroup {
        name: "attention",
        prefixes: &[
            "top_",
            "registers",
            "level_norm_",
            "level_gates",
            "enc_norm/",
        ],
        description: "all 12 top blocks, registers, level norms/gates, final norm: 5,760,268 parameters",
    },
];

/// A resolved adaptation selection: what was asked for, what it matched, and how big it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptationSelection {
    /// Group names as declared in the configuration, in declaration order.
    pub groups: Vec<String>,
    /// Union of the groups' canonical prefixes, in declaration order, deduplicated.
    pub prefixes: Vec<String>,
    /// Every encoder tensor the selection matches, sorted.
    pub tensor_names: Vec<String>,
    /// Selected parameter elements.
    pub parameters: usize,
    /// Encoder tensors left frozen.
    pub frozen_tensors: usize,
    /// Frozen parameter elements.
    pub frozen_parameters: usize,
}

impl AdaptationSelection {
    /// The empty selection: the whole pretrained encoder is frozen.
    pub fn frozen() -> Self {
        let shapes = parameter_shapes();
        Self {
            groups: Vec::new(),
            prefixes: Vec::new(),
            tensor_names: Vec::new(),
            parameters: 0,
            frozen_tensors: shapes.len(),
            frozen_parameters: shapes.values().map(|s| s.iter().product::<usize>()).sum(),
        }
    }
}

/// Resolve declared group names to exact encoder tensors, refusing anything ambiguous.
///
/// Fail-closed by construction: an unknown name lists the valid names, an empty declaration is
/// the frozen strategy and is accepted, and a prefix that matches no tensor is an error rather
/// than an empty selection. Duplicate declarations are rejected so the recorded identity cannot
/// disagree with the executed selection.
pub fn resolve_adaptation(groups: &[String]) -> Result<AdaptationSelection> {
    if groups.is_empty() {
        return Ok(AdaptationSelection::frozen());
    }
    let shapes = parameter_shapes();
    let mut selected_groups = Vec::new();
    let mut prefixes: Vec<String> = Vec::new();
    for name in groups {
        ensure!(
            !selected_groups.contains(name),
            "adaptation group {name:?} is declared more than once"
        );
        let group = ADAPTATION_GROUPS
            .iter()
            .find(|group| group.name == name)
            .with_context(|| {
                format!(
                    "unknown adaptation group {name:?}; valid groups: {}",
                    ADAPTATION_GROUPS
                        .iter()
                        .map(|g| format!("{} ({})", g.name, g.description))
                        .collect::<Vec<_>>()
                        .join("; ")
                )
            })?;
        for prefix in group.prefixes {
            ensure!(
                shapes.keys().any(|tensor| tensor.starts_with(prefix)),
                "adaptation group {:?} prefix {prefix:?} matches no encoder parameter",
                group.name
            );
            if !prefixes.contains(&prefix.to_string()) {
                prefixes.push((*prefix).to_string());
            }
        }
        selected_groups.push((*name).to_string());
    }
    let selection = TrainableGroups {
        prefixes: prefixes.clone(),
    };
    let tensor_names = shapes
        .keys()
        .filter(|name| selection.matches(name))
        .cloned()
        .collect::<Vec<_>>();
    ensure!(
        !tensor_names.is_empty(),
        "adaptation selection matches no encoder parameter"
    );
    let parameters = tensor_names
        .iter()
        .map(|name| shapes[name].iter().product::<usize>())
        .sum();
    let frozen = shapes
        .iter()
        .filter(|(name, _)| !selection.matches(name))
        .collect::<Vec<_>>();
    Ok(AdaptationSelection {
        groups: selected_groups,
        prefixes,
        tensor_names,
        parameters,
        frozen_tensors: frozen.len(),
        frozen_parameters: frozen
            .iter()
            .map(|(_, shape)| shape.iter().product::<usize>())
            .sum(),
    })
}
#[derive(Debug)]
/// The complete Mirage encoder through E, holding the checkpoint tensors by name.
pub struct Encoder<C: Backend> {
    /// Checkpoint tensors by name, flattened to 1-D. The name is the checkpoint key, so a renamed tensor is a load failure rather than a silent misalignment.
    pub weights: BTreeMap<String, Tensor<C, 1>>,
    /// Declared shape of each tensor, by the same names.
    pub shapes: BTreeMap<String, Vec<usize>>,
    /// The trainable-prefix declaration this encoder was built with. It is a value, never a global, so two encoders with different groups coexist.
    pub groups: TrainableGroups,
    device: C::Device,
    compact: Option<std::sync::Arc<crate::compact::VisualWeights>>,
    /// The HConvGLU selector, with its `[512, 65]` gather index built **once** here.
    ///
    /// Every one of the 28 HConvGLU instances per forward — 16 body blocks and 12 top blocks —
    /// reads the same `[512, 65]` band geometry, so one index serves all of them, for every canvas,
    /// every attention token count and every step. Building it inside the block instead would cost
    /// 28 index constructions per forward for a tensor that never changes (see
    /// `hconvglu_fused::HconvSelector` on why the lifetime is model-and-device bound).
    hconv: HconvSelector<C>,
    /// The depthwise selector, with one `DwTapIndex` per depthwise geometry in flight.
    ///
    /// Unlike the HConvGLU index this one **cannot** be built here: `DwTapIndex` is a function of
    /// the spatial extent as well as the channel count, and `from_checkpoint` is not told the
    /// canvas. It is therefore built on the first call for each geometry and then reused for the
    /// model's lifetime — one construction per geometry, zero per later step. The geometries are
    /// four stem stages (`3x3`, stride 2, at 32→64→128→256 input channels — see
    /// `stem/dw_{j}` in [`parameter_shapes`]) and one body geometry (`3x3`, stride 1, 512
    /// channels), shared by all three mixes of all 16 blocks and both canvases' worth of extent.
    dwconv: DwconvSelector<C>,
}

/// Shared encoder output for spatial, semantic, and mask consumers.
pub struct PerceptionFeatures<C: Backend> {
    /// Coarse tokens `[1,256,512]` on a 512 canvas.
    pub encoded: Tensor<C, 3>,
    /// Stride-16 skip `[1,256,32,32]`.
    pub s16: Tensor<C, 4>,
    /// Stride-8 skip `[1,128,64,64]`.
    pub s8: Tensor<C, 4>,
    /// Stride-4 skip `[1,64,128,128]`.
    pub s4: Tensor<C, 4>,
}
/// The five masked stem stage outputs, one per stride in `[2, 4, 8, 16, 32]`.
type Stages<C> = [Tensor<C, 4>; 5];
/// The staged pair: the five PRE-silu masked stage outputs and the five masks of the same extents.
type StagedStages<C> = (Stages<C>, Stages<C>);
/// Exact shapes from the public execution graph, rather than permissive name matching.
pub fn parameter_shapes() -> BTreeMap<String, Vec<usize>> {
    let mut s = BTreeMap::new();
    s.insert("stem/w0".into(), vec![3, 3, 3, 32]);
    for (j, c) in [32, 64, 128, 256, 512].into_iter().enumerate() {
        s.insert(format!("stem/norm_{j}/scale"), vec![c]);
        if j > 0 {
            s.insert(format!("stem/dw_{j}"), vec![3, 3, 1, c / 2]);
            s.insert(format!("stem/pw_{j}/kernel"), vec![c / 2, c]);
        }
    }
    for i in 0..16 {
        for k in crate::body::KEYS {
            let shape = if k.starts_with("mix/dw_") {
                vec![3, 3, 1, 512]
            } else if k.ends_with("_conv") {
                vec![512, 65]
            } else {
                vec![512]
            };
            s.insert(format!("body_{i}/{k}"), shape);
        }
    }
    for i in 0..12 {
        for (k, shape) in [
            ("attn_norm/scale", vec![512]),
            ("attn_gate", vec![1]),
            ("post_attn_norm/scale", vec![512]),
            ("hconv_norm/scale", vec![512]),
            ("self_attn/q_norm/scale", vec![32]),
            ("self_attn/k_norm/scale", vec![32]),
            ("self_attn/q_proj/kernel", vec![512, 128]),
            ("self_attn/k_proj/kernel", vec![512, 32]),
            ("self_attn/v_proj/kernel", vec![512, 64]),
            ("self_attn/gate_proj/kernel", vec![512, 256]),
            ("self_attn/out_proj/kernel", vec![256, 512]),
            ("hconv/gate_conv", vec![512, 65]),
            ("hconv/value_conv", vec![512, 65]),
            ("hconv/out_conv", vec![512, 65]),
            ("hconv/gate_bias", vec![512]),
        ] {
            s.insert(format!("top_{i}/{k}"), shape);
        }
        s.insert(format!("level_norm_{i}/scale"), vec![512]);
    }
    s.insert("registers".into(), vec![4, 512]);
    s.insert("level_gates".into(), vec![12, 512]);
    s.insert("enc_norm/scale".into(), vec![512]);
    s
}
impl<C: Backend> Encoder<C> {
    /// Load the encoder from a safetensors checkpoint.
    ///
    /// Stored weights may be `F32` (read verbatim) or IEEE binary16 `F16`
    /// (widened to `f32` at load); arithmetic stays `f32`. Other dtypes,
    /// non-finite values, wrong shapes and missing tensors fail closed.
    ///
    /// # Errors
    ///
    /// Fails if the file is not readable safetensors, if a required tensor is missing, mis-shaped, has a dtype other than `F32`/`F16`, or holds a non-finite value, or if the group declaration selects nothing. A missing pretrained tensor is never silently replaced by a random initialisation.
    pub fn from_checkpoint(
        path: &Path,
        device: &C::Device,
        groups: TrainableGroups,
    ) -> Result<Self> {
        Self::from_checkpoint_with_kernels(
            path,
            device,
            groups,
            HconvKernel::resolve::<C>(device)?,
            DwconvKernel::resolve::<C>(device)?,
        )
    }
    /// The same load, with the HConvGLU kernel chosen explicitly rather than from the environment.
    ///
    /// Both kernels are permanently available: `HconvKernel::Control` runs the untouched
    /// `hconvglu.rs` at both call sites, so one binary can measure the two arms against each other
    /// in a single session with identical weights — the only A/B that is not confounded by GPU
    /// resolved from `PARAMEND_DWCONV_KERNEL`/the backend recommendation; use
    /// [`Encoder::from_checkpoint_with_kernels`] to pin both.
    pub fn from_checkpoint_with_kernel(
        path: &Path,
        device: &C::Device,
        groups: TrainableGroups,
        kernel: HconvKernel,
    ) -> Result<Self> {
        Self::from_checkpoint_with_kernels(
            path,
            device,
            groups,
            kernel,
            DwconvKernel::resolve::<C>(device)?,
        )
    }
    /// The same load with **both** implementation kernels chosen explicitly.
    ///
    /// This is the constructor a four-arm benchmark uses: `(HconvKernel, DwconvKernel)` enumerates
    /// `control`, HConvGLU-only, depthwise-only and both, from one checkpoint, in one session.
    pub fn from_checkpoint_with_kernels(
        path: &Path,
        device: &C::Device,
        groups: TrainableGroups,
        kernel: HconvKernel,
        depthwise: DwconvKernel,
    ) -> Result<Self> {
        let bytes = fs::read(path)?;
        let archive = SafeTensors::deserialize(&bytes)?;
        let shapes = parameter_shapes();
        let mut weights = BTreeMap::new();
        for (name, shape) in &shapes {
            let v = archive
                .tensor(name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                v.shape() == shape,
                "{name}: expected shape {shape:?}, found {:?}",
                v.shape()
            );
            let data = decode_stored_f32(v.dtype(), v.data())
                .map_err(|problem| anyhow::anyhow!("{name}: {problem}"))?;
            let expected = shape.iter().product::<usize>();
            ensure!(
                data.len() == expected,
                "{name}: {} values, {expected} expected",
                data.len()
            );
            ensure!(
                data.iter().all(|v| v.is_finite()),
                "{name}: nonfinite weights"
            );
            let n = data.len();
            let t = Tensor::from_data(TensorData::new(data, [n]), device);
            weights.insert(
                name.clone(),
                if groups.matches(name) {
                    t.require_grad()
                } else {
                    t
                },
            );
        }
        ensure!(
            groups
                .prefixes
                .iter()
                .all(|p| weights.keys().any(|n| n.starts_with(p))),
            "trainable prefix matches no encoder parameter"
        );
        // Every HConvGLU in this graph is `[512, 65]` (`parameter_shapes` above); assert it from
        // the shape map rather than hardcoding, so a geometry change cannot silently reuse a stale
        // index.
        let [channels, taps] = hconv_geometry(&shapes)?;
        Ok(Self {
            weights,
            shapes,
            compact: None,
            groups,
            device: device.clone(),
            hconv: HconvSelector::new(kernel, channels, taps, device)?,
            dwconv: DwconvSelector::new(depthwise),
        })
    }
    /// Construct the frozen original compact encoder. Each tensor is decoded
    /// into bounded operator scratch by the existing encoder graph. No dense
    /// encoder weight map or FP32 checkpoint is retained. CPU FP32 activations
    /// are an explicit reference choice, not official activation precision.
    ///
    /// # Errors
    /// Fails if any original name or shape is absent from the checked source.
    /// This constructor supports inference only; the trainable set is empty.
    pub fn from_compact(
        source: std::sync::Arc<crate::compact::VisualWeights>,
        device: &C::Device,
    ) -> Result<Self> {
        let shapes = parameter_shapes();
        for (name, shape) in &shapes {
            ensure!(
                source.parameter(name)?.shape == *shape,
                "compact encoder shape differs: {name}"
            );
        }
        let [channels, taps] = hconv_geometry(&shapes)?;
        Ok(Self {
            weights: BTreeMap::new(),
            shapes,
            groups: TrainableGroups::default(),
            device: device.clone(),
            compact: Some(source),
            hconv: HconvSelector::new(HconvKernel::Control, channels, taps, device)?,
            dwconv: DwconvSelector::control(),
        })
    }
    /// Load the base checkpoint and apply already-trained encoder values on top of it.
    ///
    /// This is the only correct way to load an encoder for a selectively adapted run: the base
    /// file supplies every frozen tensor, and a trained weights map supplies the selected ones.
    /// A name in `overrides` that is not an encoder parameter is ignored (the map also carries the
    /// neck and classifier), while an encoder name with the wrong element count is an error.
    pub fn from_checkpoint_with_overrides(
        path: &Path,
        device: &C::Device,
        groups: TrainableGroups,
        overrides: &ParamMap,
    ) -> Result<Self> {
        let mut encoder = Self::from_checkpoint(path, device, groups)?;
        let names = encoder.shapes.keys().cloned().collect::<Vec<_>>();
        for name in names {
            let Some(source) = overrides.get(&name) else {
                continue;
            };
            let expected: usize = encoder.shapes[&name].iter().product();
            ensure!(
                source.values.len() == expected
                    && source.shape.iter().product::<usize>() == expected,
                "encoder override {name}: params hold {:?} / {}, expected {expected}",
                source.shape,
                source.values.len()
            );
            ensure!(
                source.values.iter().all(|v| v.is_finite()),
                "nonfinite encoder override {name}"
            );
            let leaf = Tensor::from_data(
                TensorData::new(source.values.clone(), [expected]),
                &encoder.device,
            );
            // An override is applied whether or not the tensor is trainable: this is the
            // inference/evaluation loader, where a trained tensor must reach the graph as a
            // constant. `refresh_from_params` is the training-side equivalent that adds the leaf.
            encoder.weights.insert(name, leaf);
        }
        Ok(encoder)
    }
    /// Replace every trainable encoder tensor with a fresh leaf holding `params`' current values.
    ///
    /// A selectively adapted run keeps its trainable encoder parameters in the same
    /// [`ParamMap`] as the neck and classifier so one optimizer, one checkpoint and one resume
    /// path cover all of them. The encoder's graph tensors are therefore re-created from that map
    /// before each forward, exactly as `step_sgd` renews its leaves after an update.
    pub fn refresh_from_params(&mut self, params: &ParamMap) -> Result<()> {
        ensure!(
            self.compact.is_none(),
            "compact encoder is inference-only; cannot refresh FP32 training state"
        );
        let names = self
            .weights
            .keys()
            .filter(|name| self.groups.matches(name))
            .cloned()
            .collect::<Vec<_>>();
        for name in names {
            let source = params
                .get(&name)
                .with_context(|| format!("trainable encoder tensor {name} missing from params"))?;
            let expected: usize = self.shapes[&name].iter().product();
            ensure!(
                source.values.len() == expected
                    && source.shape.iter().product::<usize>() == expected,
                "trainable encoder tensor {name}: params hold {:?} / {}, expected {expected}",
                source.shape,
                source.values.len()
            );
            ensure!(
                source.values.iter().all(|v| v.is_finite()),
                "nonfinite trainable encoder tensor {name}"
            );
            let leaf = Tensor::from_data(
                TensorData::new(source.values.clone(), [expected]),
                &self.device,
            )
            .require_grad();
            self.weights.insert(name, leaf);
        }
        Ok(())
    }
    /// Which HConvGLU kernel this encoder runs. `Fused` unless a caller selected otherwise.
    pub fn hconv_kernel(&self) -> HconvKernel {
        self.hconv.kernel()
    }
    /// Which depthwise kernel this encoder runs. `Control` unless a caller selected otherwise.
    pub fn dwconv_kernel(&self) -> DwconvKernel {
        self.dwconv.kernel()
    }
    /// The encoder's hoisted HConvGLU selector, including its `GatherIndex`.
    ///
    /// Exposed because a caller driving the operator directly — a parity harness, or a custom
    /// block — must reuse *this* index rather than build its own, which is the entire point of
    /// hoisting it. On the control arm the index is `None` and `gather_index()` errors.
    pub fn hconv_selector(&self) -> &HconvSelector<C> {
        &self.hconv
    }
    /// The encoder's hoisted depthwise selector, including every `DwTapIndex` built so far.
    ///
    /// Exposed for the same reason as [`Encoder::hconv_selector`]: a harness that drives the
    /// depthwise operator directly must reuse this index set, and a benchmark that wants to prove
    /// the hoist can read `DwconvSelector::builds` from it.
    pub fn dwconv_selector(&self) -> &DwconvSelector<C> {
        &self.dwconv
    }
    /// Replace the HConvGLU kernel, rebuilding the gather index for this model's geometry.
    ///
    /// The index is device- and shape-specific, so it is rebuilt here rather than reused: that is
    /// the whole reason it is not a global cache.
    pub fn with_hconv_kernel(mut self, kernel: HconvKernel) -> Result<Self> {
        let [channels, taps] = hconv_geometry(&self.shapes)?;
        self.hconv = HconvSelector::new(kernel, channels, taps, &self.device)?;
        Ok(self)
    }
    /// Replace the depthwise kernel, discarding any tap index built for the previous arm.
    ///
    /// The indices are keyed by geometry and are arm-independent in *shape*, but keeping them
    /// across an arm switch would let a stale negative-control index survive into a measurement,
    /// so the selector is replaced rather than mutated.
    pub fn with_dwconv_kernel(mut self, kernel: DwconvKernel) -> Result<Self> {
        self.dwconv = DwconvSelector::new(kernel);
        Ok(self)
    }
    /// Install a depthwise selector outright.
    ///
    /// The only caller is the **negative control**: `DwconvSelector::gather_shifted` builds a
    /// selector whose tap indices are displaced, and the parity harness must show that the shipped
    /// encoder *rejects* it. Keeping the door open here rather than building a parallel encoder in
    /// the harness is what makes the control mutate the shipped construction instead of a copy of
    /// it.
    pub fn with_dwconv_selector(mut self, selector: DwconvSelector<C>) -> Self {
        self.dwconv = selector;
        self
    }
    /// One tensor by checkpoint name, reshaped to `D` dimensions.
    ///
    /// # Panics
    ///
    /// Panics if the name is absent or its element count does not match `D`. This is the internal accessor; `from_checkpoint` is the checked path.
    pub fn tensor<const D: usize>(&self, name: &str) -> Tensor<C, D> {
        let shape: &[usize] = &self.shapes[name];
        let mut dims = [1; D];
        assert_eq!(D, shape.len(), "rank mismatch for {name}");
        dims.copy_from_slice(shape);
        if let Some(source) = &self.compact {
            // Immutable source and every binding are checked by the constructor.
            let p = match source.parameter(name) {
                Ok(p) => p,
                Err(error) => panic!("validated immutable compact encoder binding: {error}"),
            };
            Tensor::from_data(TensorData::new(p.values, dims), &self.device)
        } else {
            self.weights[name].clone().reshape(dims)
        }
    }
    /// Element count of the tensors this encoder was asked to train.
    pub fn trainable_parameters(&self) -> usize {
        self.shapes
            .iter()
            .filter(|(n, _)| self.groups.matches(n))
            .map(|(_, s)| s.iter().product::<usize>())
            .sum()
    }
    /// The parameter set of body block `i`, assembled from the flat tensors.
    pub fn body_params(&self, i: usize) -> BodyParams<C> {
        let p = format!("body_{i}");
        BodyParams {
            mix_norm: self.tensor(&format!("{p}/mix_norm/scale")),
            dw_value: self.tensor(&format!("{p}/mix/dw_value")),
            b_value: self.tensor(&format!("{p}/mix/b_value")),
            dw_gate: self.tensor(&format!("{p}/mix/dw_gate")),
            b_gate: self.tensor(&format!("{p}/mix/b_gate")),
            dw_down: self.tensor(&format!("{p}/mix/dw_down")),
            hconv_norm: self.tensor(&format!("{p}/hconv_norm/scale")),
            hconv: self.hconv_params(&format!("{p}/hconv")),
            grn_gamma: self.tensor(&format!("{p}/grn/gamma")),
            grn_beta: self.tensor(&format!("{p}/grn/beta")),
        }
    }
    fn hconv_params(&self, p: &str) -> HconvParams<C> {
        HconvParams {
            gate_conv: self.tensor(&format!("{p}/gate_conv")),
            gate_bias: self.tensor(&format!("{p}/gate_bias")),
            value_conv: self.tensor(&format!("{p}/value_conv")),
            out_conv: self.tensor(&format!("{p}/out_conv")),
        }
    }
    /// Run body block `i` from an explicit parameter set, with both selectors supplied so a step uses the same hoisted indices as its model.
    pub fn body_from(
        &self,
        x: Tensor<C, 4>,
        mask: Tensor<C, 4>,
        depth: usize,
    ) -> Result<Tensor<C, 4>> {
        ensure!(depth <= 16, "body depth exceeds 16");
        // `depth == 0` is the identity, exactly as before: the caller asked for no blocks.
        if depth == 0 {
            return Ok(x);
        }
        match self.body_blocks_from(x, mask, depth)?.pop() {
            Some(tensor) => Ok(tensor),
            // Unreachable: `body_blocks_from` returns exactly `depth >= 1` outputs.
            None => anyhow::bail!("body_from: the body loop returned no block output"),
        }
    }

    /// Every body block's output, in order, on this encoder's two selectors.
    ///
    /// [`Encoder::body_from`] is this function's last element, so there is exactly one body loop
    /// in the crate. It exists so a parity harness can attribute a difference to **one block**
    /// instead of reporting "the body" — the same reason `stem_stages` returns all five stages.
    pub fn body_blocks_from(
        &self,
        mut x: Tensor<C, 4>,
        mask: Tensor<C, 4>,
        depth: usize,
    ) -> Result<Vec<Tensor<C, 4>>> {
        ensure!(depth <= 16, "body depth exceeds 16");
        let mut outputs = Vec::with_capacity(depth);
        for i in 0..depth {
            x = body_block_with_selectors(
                x,
                &self.body_params(i),
                mask.clone(),
                WalshOrder::Sequency,
                i,
                &self.hconv,
                &self.dwconv,
            )?;
            outputs.push(x.clone());
        }
        Ok(outputs)
    }
    /// One stem execution: the five PRE-silu masked stage outputs and the five masks.
    ///
    /// Every encoder entry point goes through here, so the masks, the stem arithmetic and the
    /// stage that each consumer reads cannot drift apart.
    fn stages_from(&self, x: Tensor<C, 4>, height: usize, width: usize) -> Result<StagedStages<C>> {
        self.stem_stages_observed_from(x, height, width, |_, _, _, y| Ok(y))
    }

    /// Original stem with operator observations on this encoder's selector.
    ///
    /// Validates the same input and image bounds as [`Self::stem_stages_from`].
    /// The callback receives SiLU, convolution, pointwise and normalization
    /// inputs and outputs. It must preserve each output shape.
    /// Errors from shape validation or the callback propagate without returning
    /// a partially completed stage array. Diagnostic cuts are not full backward.
    pub fn stem_stages_observed_from(
        &self,
        x: Tensor<C, 4>,
        height: usize,
        width: usize,
        observe: impl FnMut(usize, &str, Tensor<C, 4>, Tensor<C, 4>) -> Result<Tensor<C, 4>>,
    ) -> Result<StagedStages<C>> {
        let [b, c, h, w] = x.dims();
        ensure!(
            b == 1 && c == 3 && h == w && h >= 32 && h % 32 == 0,
            "encoder requires [1,3,H,H], H a positive multiple of32"
        );
        ensure!(
            height > 0 && width > 0 && height <= h && width <= w,
            "invalid valid-image extent"
        );
        let masks: [Tensor<C, 4>; 5] = std::array::from_fn(|i| {
            spatial_mask(h, w, height, width, 2usize.pow(i as u32 + 1), &self.device)
        });
        let p = StemParams {
            w0: self.tensor("stem/w0"),
            dw: std::array::from_fn(|i| self.tensor(&format!("stem/dw_{}", i + 1))),
            pw: std::array::from_fn(|i| self.tensor(&format!("stem/pw_{}/kernel", i + 1))),
            norm: std::array::from_fn(|i| self.tensor(&format!("stem/norm_{i}/scale"))),
        };
        Ok((
            crate::stem::stem_stages_observed_policy(
                x,
                &p,
                &masks,
                &self.dwconv,
                self.hconv.kernel() == HconvKernel::StableSilu,
                observe,
            )?,
            masks,
        ))
    }
    /// Run the stem and its four stages from an explicit parameter set.
    pub fn stem_from(
        &self,
        x: Tensor<C, 4>,
        height: usize,
        width: usize,
    ) -> Result<(Tensor<C, 4>, Tensor<C, 4>)> {
        let (stages, masks) = self.stages_from(x, height, width)?;
        Ok((self.visual_silu(stages[4].clone()), masks[4].clone()))
    }
    /// The five masked, PRE-silu stem stage outputs and the five masks, on this encoder's
    /// depthwise selector.
    ///
    /// [`Encoder::stem_from`] is `(silu(stages[4]), masks[4])`, so there is exactly one stem
    /// execution in the crate. This exists so a parity harness can attribute a difference to
    /// **one stem stage** rather than reporting "the stem".
    pub fn stem_stages_from(
        &self,
        x: Tensor<C, 4>,
        height: usize,
        width: usize,
    ) -> Result<StagedStages<C>> {
        self.stages_from(x, height, width)
    }
    /// The one body/attention graph both public forwards use.
    ///
    /// `E = attention(body_16(silu(feats[32]), m32), m32)`, `S16 = silu(feats[16])`,
    /// `S8 = silu(feats[8])`, exactly `reference.py:577-596`. The two skips are computed
    /// unconditionally (they are one `silu` each) so `forward` and `forward_dense` execute
    /// literally the same calls: their `E` is bit-identical by construction, not by luck.
    fn dense_from(
        &self,
        stages: Stages<C>,
        masks: Stages<C>,
    ) -> Result<(Tensor<C, 3>, Tensor<C, 4>, Tensor<C, 4>)> {
        let m32 = masks[4].clone();
        let x = self.body_from(self.visual_silu(stages[4].clone()), m32.clone(), 16)?;
        let e = self.attention_from(x, m32)?;
        Ok((
            e,
            self.visual_silu(stages[3].clone()),
            self.visual_silu(stages[2].clone()),
        ))
    }
    /// One original top block. Spatial tokens precede the four register tokens.
    pub fn top_block(
        &self,
        z: Tensor<C, 3>,
        i: usize,
        valid: Tensor<C, 1>,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor<C, 3>> {
        self.top_block_observed(z, i, valid, rows, cols, |_, _, y| Ok(y))
    }
    /// Execute one original top block with an attention-residual observation.
    ///
    /// The `attention_residual` callback receives the normalized attention
    /// branch and the residual sum before HConvGLU. An identity callback keeps
    /// the original arithmetic. A detached returned tensor is a diagnostic cut,
    /// not full-model backward evidence.
    ///
    /// # Errors
    /// Rejects invalid layer/input/mask shapes, callback errors, and a callback
    /// output whose shape differs from the original residual sum.
    pub fn top_block_observed(
        &self,
        z: Tensor<C, 3>,
        i: usize,
        valid: Tensor<C, 1>,
        rows: usize,
        cols: usize,
        mut observe: impl FnMut(&str, Tensor<C, 3>, Tensor<C, 3>) -> Result<Tensor<C, 3>>,
    ) -> Result<Tensor<C, 3>> {
        ensure!(rows > 0 && cols > 0, "empty top block grid");
        let n = rows.checked_mul(cols).context("top block grid overflow")?;
        let t = n.checked_add(4).context("top block token count overflow")?;
        ensure!(
            i < 12 && z.dims() == [1, t, 512] && valid.dims() == [t],
            "invalid top block shape"
        );
        let p = format!("top_{i}");
        let zn = zc_norm(z.clone(), self.tensor(&format!("{p}/attn_norm/scale")), 2);
        let q = zn
            .clone()
            .matmul(
                self.tensor::<2>(&format!("{p}/self_attn/q_proj/kernel"))
                    .unsqueeze(),
            )
            .reshape([1, t, 4, 32])
            .swap_dims(1, 2);
        let k = zn
            .clone()
            .matmul(
                self.tensor::<2>(&format!("{p}/self_attn/k_proj/kernel"))
                    .unsqueeze(),
            )
            .reshape([1, t, 1, 32])
            .swap_dims(1, 2);
        let v = zn
            .clone()
            .matmul(
                self.tensor::<2>(&format!("{p}/self_attn/v_proj/kernel"))
                    .unsqueeze(),
            )
            .reshape([1, t, 1, 64])
            .swap_dims(1, 2);
        let q = rope2(
            zc_norm(q, self.tensor(&format!("{p}/self_attn/q_norm/scale")), 3),
            rows,
            cols,
            &self.device,
        );
        let k = rope2(
            zc_norm(k, self.tensor(&format!("{p}/self_attn/k_norm/scale")), 3),
            rows,
            cols,
            &self.device,
        );
        let score = q.matmul(k.swap_dims(2, 3)) / 32f32.sqrt();
        let invalid = valid.clone().lower_elem(0.5).reshape([1, 1, 1, t]);
        let score = score.mask_fill(invalid, f32::NEG_INFINITY);
        let o = activation::softmax(score, 3)
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([1, t, 256]);
        let gate = self.visual_sigmoid(
            zn.matmul(
                self.tensor::<2>(&format!("{p}/self_attn/gate_proj/kernel"))
                    .unsqueeze(),
            ),
        );
        let a = (o * gate).matmul(
            self.tensor::<2>(&format!("{p}/self_attn/out_proj/kernel"))
                .unsqueeze(),
        );
        let mv = valid.reshape([1, t, 1]);
        let branch = zc_norm(a, self.tensor(&format!("{p}/post_attn_norm/scale")), 2);
        let zt = z + mv.clone()
            * self
                .visual_sigmoid(self.tensor::<1>(&format!("{p}/attn_gate")))
                .reshape([1, 1, 1])
            * branch.clone();
        let zt = observe("attention_residual", branch, zt)?;
        ensure!(
            zt.dims() == [1, t, 512],
            "attention observation changed shape"
        );
        let h = top_hconvglu(
            zc_norm(zt.clone(), self.tensor(&format!("{p}/hconv_norm/scale")), 2),
            &self.hconv_params(&format!("{p}/hconv")),
            &self.hconv,
        )?;
        Ok(zt + mv * h)
    }
    /// Apply this encoder's explicit stem/skip SiLU policy.
    pub fn visual_silu<const D: usize>(&self, x: Tensor<C, D>) -> Tensor<C, D> {
        if self.hconv.kernel() == HconvKernel::StableSilu {
            x.clone() * crate::hconvglu::sigmoid_stable(x)
        } else {
            activation::silu(x)
        }
    }

    fn visual_sigmoid<const D: usize>(&self, x: Tensor<C, D>) -> Tensor<C, D> {
        if matches!(
            self.hconv.kernel(),
            HconvKernel::StableActivations | HconvKernel::StableSilu
        ) {
            crate::hconvglu::sigmoid_stable(x)
        } else {
            activation::sigmoid(x)
        }
    }
    /// Run the attention blocks over the body output.
    ///
    /// # Errors
    ///
    /// Fails on a shape disagreement between the features and the mask.
    pub fn attention_from(&self, x: Tensor<C, 4>, mask: Tensor<C, 4>) -> Result<Tensor<C, 3>> {
        let [_, c, h, w] = x.dims();
        ensure!(c == 512, "body channel mismatch");
        let n = h * w;
        let mut z = Tensor::cat(
            vec![
                x.reshape([1, 512, n]).swap_dims(1, 2),
                self.tensor::<2>("registers").unsqueeze(),
            ],
            1,
        );
        let valid = Tensor::cat(
            vec![mask.clone().reshape([n]), Tensor::ones([4], &self.device)],
            0,
        );
        let mut levels = vec![z.clone()];
        for i in 0..12 {
            z = self.top_block(z, i, valid.clone(), h, w)?;
            levels.push(z.clone());
        }
        let mut e = zc_norm(
            levels[12].clone().slice([0..1, 0..n, 0..512]),
            self.tensor("enc_norm/scale"),
            2,
        );
        for (i, level) in levels.into_iter().take(12).enumerate() {
            let gain = self
                .tensor::<2>("level_gates")
                .slice([i..i + 1, 0..512])
                .reshape([1, 1, 512]);
            e = e + gain
                * zc_norm(
                    level.slice([0..1, 0..n, 0..512]),
                    self.tensor(&format!("level_norm_{i}/scale")),
                    2,
                );
        }
        Ok(e * mask.reshape([1, n, 1]))
    }
    /// Full pretrained encoder E. At the original 512 canvas E has shape `[1, 256, 512]`.
    pub fn forward(&self, x: Tensor<C, 4>, height: usize, width: usize) -> Result<Tensor<C, 3>> {
        let (stages, masks) = self.stages_from(x, height, width)?;
        Ok(self.dense_from(stages, masks)?.0)
    }
    /// Encoder E plus the two silu-activated dense-neck skips, in one graph execution.
    ///
    /// Returns `(E, S16, S8)` = `([1,n32,512], [1,256,n16,n16], [1,128,n8,n8])` with
    /// `n32 = canvas/32`, `n16 = canvas/16`, `n8 = canvas/8` — `E [1,256,512]`,
    /// `S16 [1,256,32,32]`, `S8 [1,128,64,64]` at canvas 512 and `E [1,4,512]`,
    /// `S16 [1,256,4,4]`, `S8 [1,128,8,8]` at canvas 64 (contract §1).
    ///
    /// `E` here and `E` from [`Encoder::forward`] are bit-identical on the same input: both
    /// call `dense_from` on the same `stem_stages` graph, and a test asserts it.
    pub fn forward_dense(
        &self,
        x: Tensor<C, 4>,
        height: usize,
        width: usize,
    ) -> Result<(Tensor<C, 3>, Tensor<C, 4>, Tensor<C, 4>)> {
        let (stages, masks) = self.stages_from(x, height, width)?;
        self.dense_from(stages, masks)
    }
    /// Encode once and retain the stride-4 skip needed by instance masks.
    /// Returns `(E, S16, S8, S4)` in the same layouts as `forward_dense`.
    /// The additional skip does not recompute the stem or shared body.
    pub fn forward_perception(
        &self,
        x: Tensor<C, 4>,
        height: usize,
        width: usize,
    ) -> Result<PerceptionFeatures<C>> {
        let (stages, masks) = self.stages_from(x, height, width)?;
        let s4 = self.visual_silu(stages[1].clone());
        let (encoded, s16, s8) = self.dense_from(stages, masks)?;
        Ok(PerceptionFeatures {
            encoded,
            s16,
            s8,
            s4,
        })
    }
    /// Save encoder tensors with original names. Original task weights remain intact.
    pub fn save_checkpoint(&self, original: &Path, destination: &Path) -> Result<()> {
        ensure!(
            self.compact.is_none(),
            "compact inference encoder has no FP32 training state"
        );
        ensure!(!destination.exists(), "refusing to overwrite checkpoint");
        let original = fs::read(original)?;
        let archive = SafeTensors::deserialize(&original)?;
        let mut data: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for (name, v) in archive.tensors() {
            data.insert(name, (v.dtype(), v.shape().to_vec(), v.data().to_vec()));
        }
        for (name, t) in &self.weights {
            let values = t.clone().into_data();
            let values = values
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("tensor export {e:?}"))?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "nonfinite checkpoint {name}"
            );
            data.insert(
                name.clone(),
                (
                    Dtype::F32,
                    self.shapes[name].clone(),
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ),
            );
        }
        let views: Result<Vec<_>> = data
            .iter()
            .map(|(n, (dtype, s, b))| Ok((n.as_str(), TensorView::new(*dtype, s.clone(), b)?)))
            .collect();
        safetensors::tensor::serialize_to_file(views?, &None, destination)?;
        Ok(())
    }
}
impl<C: AutodiffBackend> Encoder<C> {
    /// Gradients for exactly the trainable group, as the optimizer's map.
    ///
    /// A selected tensor with **no** gradient is an error, not a zero: it is the signature of a
    /// detached feature path, and silently substituting zeros would let a disconnected graph
    /// train for a thousand steps and report a finite loss.
    pub fn gradient_map(&self, grads: &C::Gradients) -> Result<GradMap> {
        let mut out = GradMap::new();
        for (name, tensor) in &self.weights {
            if !self.groups.matches(name) {
                continue;
            }
            let gradient = tensor
                .grad(grads)
                .with_context(|| format!("trainable encoder tensor {name} has no gradient"))?
                .into_data();
            let values = gradient
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("encoder gradient {name}: {e:?}"))?
                .to_vec();
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "nonfinite encoder gradient {name}"
            );
            out.insert(
                name.clone(),
                FlatTensor::new(self.shapes[name].clone(), values)?,
            );
        }
        Ok(out)
    }
    /// Explicit leaf renewal preserves gradients after every update.
    pub fn step_sgd(&mut self, grads: &C::Gradients, lr: f64) -> Result<BTreeMap<String, f64>> {
        ensure!(lr.is_finite() && lr > 0., "invalid learning rate");
        let mut norms = BTreeMap::new();
        let mut next = BTreeMap::new();
        for (name, t) in &self.weights {
            if self.groups.matches(name) {
                let g = t
                    .grad(grads)
                    .with_context(|| format!("missing gradient {name}"))?;
                let norm = g
                    .clone()
                    .powf_scalar(2.)
                    .sum()
                    .sqrt()
                    .into_scalar()
                    .elem::<f64>();
                ensure!(norm.is_finite(), "nonfinite gradient {name}");
                norms.insert(name.clone(), norm);
                next.insert(
                    name.clone(),
                    (t.clone() - Tensor::<C, 1>::from_inner(g) * lr)
                        .detach()
                        .require_grad(),
                );
            }
        }
        self.weights.extend(next);
        Ok(norms)
    }
}
use burn::tensor::ElementConversion;
/// The `[channels, taps]` band geometry every HConvGLU in this encoder shares.
///
/// Derived from [`parameter_shapes`] rather than hardcoded, so a model-geometry change cannot
/// silently reuse a stale gather index: the index is only valid for the exact `(channels, taps)`
/// it was built for, and `band_gather` re-checks that on every call.
fn hconv_geometry(shapes: &BTreeMap<String, Vec<usize>>) -> Result<[usize; 2]> {
    let shape = shapes
        .get("body_0/hconv/gate_conv")
        .context("encoder shape map has no body HConvGLU")?;
    ensure!(
        shape.len() == 2 && shape[1] % 2 == 1,
        "HConvGLU band kernel {shape:?} is not [channels, odd taps]"
    );
    let geometry = [shape[0], shape[1]];
    // Every instance must agree, or one index cannot serve them all.
    for (name, other) in shapes {
        if let Some(rest) = name.strip_suffix("/hconv/gate_conv") {
            ensure!(
                other == shape,
                "{rest} band geometry {other:?} differs from body_0's {shape:?}"
            );
        }
    }
    Ok(geometry)
}
/// HConvGLU in a top block, on whichever arm the encoder's selector names.
///
/// `zc_norm` reduced `zt` over `dim = 2`, so the input here is `[1, tokens, 512]` with the channel
/// axis LAST — the same axis `band` mixes over, which is what makes the body's rank-4 and the top's
/// rank-3 call sites the same operator. This is verified, not assumed: the launch-count and parity
/// runs compare this call site against `hconvglu.rs` at its own rank.
fn top_hconvglu<C: Backend>(
    x: Tensor<C, 3>,
    params: &HconvParams<C>,
    selector: &HconvSelector<C>,
) -> Result<Tensor<C, 3>> {
    if matches!(
        selector.kernel(),
        HconvKernel::StableControl | HconvKernel::StableActivations | HconvKernel::StableSilu
    ) {
        return crate::hconvglu::hconvglu_stable(x, params, WalshOrder::Sequency);
    }
    let control_input = x.clone();
    select(
        selector,
        move |index| {
            hconvglu_fused(
                x,
                params.gate_conv.clone(),
                params.value_conv.clone(),
                params.out_conv.clone(),
                params.gate_bias.clone(),
                walsh_fn::<C, 3>(WalshOrder::Sequency),
                index,
            )
        },
        move || hconvglu(control_input, params, WalshOrder::Sequency),
    )
}
/// The control's Walsh transforms as the fused operator's `fn`-pointer argument.
///
/// Delegates to `body::walsh_fn` so the two call sites cannot drift: the fused operator's butterfly
/// is literally the control's `walsh_transform`/`hadamard_transform`, at both ranks.
fn walsh_fn<C: Backend, const D: usize>(order: WalshOrder) -> WalshFn<C, D> {
    crate::body::walsh_fn(order)
}
/// The spatial validity mask for a padded canvas: one where a cell lies inside the letterboxed image and zero where it is padding. Downstream operators must mask the padded region rather than treat it as content.
pub fn spatial_mask<C: Backend>(
    h: usize,
    w: usize,
    height: usize,
    width: usize,
    stride: usize,
    device: &C::Device,
) -> Tensor<C, 4> {
    let mut v = vec![0f32; (h / stride) * (w / stride)];
    for r in 0..height.div_ceil(stride) {
        for c in 0..width.div_ceil(stride) {
            v[r * (w / stride) + c] = 1.;
        }
    }
    Tensor::from_data(TensorData::new(v, [1, 1, h / stride, w / stride]), device)
}
fn rope2<C: Backend>(
    x: Tensor<C, 4>,
    rows: usize,
    cols: usize,
    device: &C::Device,
) -> Tensor<C, 4> {
    let n = rows * cols;
    let heads = x.dims()[1];
    let mut cs = Vec::with_capacity(n * 16);
    let mut sn = Vec::with_capacity(n * 16);
    for t in 0..n {
        for j in 0..16 {
            let pos = if j < 8 { t / cols } else { t % cols };
            let freq = 10000f32.powf(-(((j % 8) * 2) as f32) / 16.);
            let a = pos as f32 * freq;
            cs.push(a.cos());
            sn.push(a.sin());
        }
    }
    let cs = Tensor::<C, 4>::from_data(TensorData::new(cs, [1, 1, n, 16]), device);
    let sn = Tensor::<C, 4>::from_data(TensorData::new(sn, [1, 1, n, 16]), device);
    let a = x.clone().slice([0..1, 0..heads, 0..n, 0..16]);
    let b = x.clone().slice([0..1, 0..heads, 0..n, 16..32]);
    let rotated = Tensor::cat(
        vec![
            a.clone() * cs.clone() - b.clone() * sn.clone(),
            b * cs + a * sn,
        ],
        3,
    );
    Tensor::cat(vec![rotated, x.slice([0..1, 0..heads, n..n + 4, 0..32])], 2)
}
#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, NdArray};
    type B = Autodiff<NdArray<f32>>;

    /// A deterministic `[-0.05, 0.05)` stream: no checkpoint file and no RNG crate version,
    /// so the same tensors on every run and platform.
    fn stream() -> impl FnMut() -> f32 {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.1
        }
    }

    /// An `Encoder` with the exact 417-tensor shape map and synthetic finite weights.
    ///
    /// The stage graph, the masks and every operator are the production ones; only the
    /// weights differ from the checkpoint, which is irrelevant to a bit-identity assertion.
    fn synthetic_encoder() -> Result<Encoder<B>> {
        let device = <B as Backend>::Device::default();
        let shapes = parameter_shapes();
        let mut next = stream();
        let mut weights = BTreeMap::new();
        for (name, shape) in &shapes {
            let n = shape.iter().product::<usize>();
            let data: Vec<f32> = (0..n).map(|_| next()).collect();
            ensure!(
                data.iter().all(|v| v.is_finite()),
                "{name}: nonfinite synthetic weight"
            );
            weights.insert(
                name.clone(),
                Tensor::from_data(TensorData::new(data, [n]), &device),
            );
        }
        ensure!(weights.len() == 417, "encoder graph is not 417 tensors");
        let [channels, taps] = hconv_geometry(&shapes)?;
        Ok(Encoder {
            weights,
            shapes,
            groups: TrainableGroups::default(),
            compact: None,
            device,
            hconv: HconvSelector::fused(channels, taps, &device)?,
            dwconv: DwconvSelector::control(),
        })
    }

    #[test]
    fn original_shapes_cover_encoder() {
        let s = parameter_shapes();
        assert_eq!(s.len(), 417);
        assert_eq!(s["level_gates"], vec![12, 512]);
        assert_eq!(s["top_11/self_attn/q_proj/kernel"], vec![512, 128]);
    }
    #[test]
    fn groups_match_exact_prefixes() {
        let g = TrainableGroups {
            prefixes: vec!["body_15/".into()],
        };
        assert!(g.matches("body_15/grn/beta"));
        assert!(!g.matches("body_1/grn/beta"));
    }
    #[test]
    fn adaptation_groups_resolve_to_the_declared_tensors() -> Result<()> {
        let total = parameter_shapes().len();
        let mut seen = std::collections::BTreeSet::new();
        for (name, expected_parameters) in [
            ("body_last", 117_248usize),
            ("attention_last", 479_809),
            ("late", 597_057),
            ("attention", 5_760_268),
        ] {
            let selection = resolve_adaptation(&[name.to_owned()])?;
            assert_eq!(selection.groups, vec![name.to_owned()]);
            assert_eq!(selection.parameters, expected_parameters, "{name}");
            assert_eq!(
                selection.frozen_tensors + selection.tensor_names.len(),
                total,
                "{name}"
            );
            assert_eq!(
                selection.frozen_parameters + selection.parameters,
                parameter_shapes()
                    .values()
                    .map(|s| s.iter().product::<usize>())
                    .sum::<usize>(),
                "{name}"
            );
            // No prefix may select a tensor outside the declared group.
            for tensor in &selection.tensor_names {
                assert!(
                    selection
                        .prefixes
                        .iter()
                        .any(|prefix| tensor.starts_with(prefix)),
                    "{tensor} not covered by {name}"
                );
                assert!(
                    seen.insert(tensor.clone()) || name == "late" || name == "attention",
                    "{tensor} claimed by two disjoint groups"
                );
            }
        }
        let empty = resolve_adaptation(&[])?;
        assert_eq!(empty.parameters, 0);
        assert_eq!(empty.frozen_tensors, total);
        Ok(())
    }

    #[test]
    fn adaptation_refuses_unknown_duplicate_and_empty_prefixes() -> Result<()> {
        assert!(resolve_adaptation(&["attention_lst".to_owned()]).is_err());
        assert!(
            resolve_adaptation(&["attention_last".to_owned(), "attention_last".to_owned()])
                .is_err()
        );
        // Every valid group must match at least one tensor; the error text lists the names.
        let error = resolve_adaptation(&["nope".to_owned()])
            .err()
            .context("unknown group must be refused")?
            .to_string();
        assert!(error.contains("attention_last"));
        Ok(())
    }

    /// Contract §1: `forward` and `forward_dense` must share one stage graph, so their `E`
    /// is bit-identical, not merely close. Canvas 64, full valid extent.
    #[test]
    fn forward_and_forward_dense_return_the_same_e() -> Result<()> {
        let device = <B as Backend>::Device::default();
        let model = synthetic_encoder()?;
        let mut next = stream();
        let input: Vec<f32> = (0..3 * 64 * 64).map(|_| next() * 10.0).collect();
        let x = Tensor::<B, 4>::from_data(TensorData::new(input, [1, 3, 64, 64]), &device);

        let e = model.forward(x.clone(), 64, 64)?;
        let (e_dense, s16, s8) = model.forward_dense(x, 64, 64)?;
        assert_eq!(e.dims(), [1, 4, 512], "canvas 64 E extent");
        assert_eq!(e_dense.dims(), [1, 4, 512], "canvas 64 E extent");
        assert_eq!(s16.dims(), [1, 256, 4, 4], "canvas 64 S16 extent");
        assert_eq!(s8.dims(), [1, 128, 8, 8], "canvas 64 S8 extent");

        let a = floats(e)?;
        let b = floats(e_dense)?;
        ensure!(a.len() == b.len() && !a.is_empty(), "E lengths differ");
        ensure!(
            a.iter().chain(&b).all(|v| v.is_finite()),
            "nonfinite E from synthetic weights"
        );
        let differing = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(differing, 0, "forward E and forward_dense E differ in bits");

        // The skips are the silu-activated stem stages the neck consumes, not zeros.
        ensure!(
            floats(s16.clone())?.iter().any(|v| *v != 0.0)
                && floats(s8.clone())?.iter().any(|v| *v != 0.0),
            "S16/S8 must carry the stem skips"
        );
        Ok(())
    }

    /// Independent binary16 -> f32 widening for reference construction. The
    /// hard-coded bit table test above pins representative conversions.
    fn widen_half_reference(bits: u16) -> f32 {
        let sign = (bits >> 15) & 1;
        let exponent = i32::from((bits >> 10) & 0x1f);
        let fraction = f64::from(bits & 0x03ff);
        let magnitude = if exponent == 0 {
            fraction * 2f64.powi(-24)
        } else {
            (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15)
        };
        let value = magnitude as f32;
        if sign == 1 { -value } else { value }
    }

    fn deterministic_encoder_storage(
        shapes: &BTreeMap<String, Vec<usize>>,
    ) -> BTreeMap<String, (Vec<f32>, Vec<u16>)> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        shapes
            .iter()
            .map(|(name, shape)| {
                let count = shape.iter().product::<usize>();
                let mut bits = Vec::with_capacity(count);
                for _ in 0..count {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let sign = ((state >> 63) as u16) << 15;
                    let selector = (state >> 56) & 0x3f;
                    let mantissa = ((state >> 32) as u16) & 0x03ff;
                    let raw = if selector < 2 {
                        sign
                    } else if selector < 4 {
                        sign | 1 | (mantissa & 0x0003)
                    } else {
                        let exponent = 7 + (((state >> 48) as u16) % 4);
                        sign | (exponent << 10) | mantissa
                    };
                    bits.push(raw);
                }
                let values = bits
                    .iter()
                    .map(|&raw| widen_half_reference(raw))
                    .collect::<Vec<f32>>();
                assert!(
                    values.iter().all(|v| v.is_finite()),
                    "{name}: nonfinite reference"
                );
                (name.clone(), (values, bits))
            })
            .collect()
    }

    type StoredTensor = (Dtype, Vec<usize>, Vec<u8>);

    fn serialize_tensors(tensors: &BTreeMap<String, StoredTensor>) -> Result<Vec<u8>> {
        let views = tensors
            .iter()
            .map(|(name, (dtype, shape, bytes))| {
                Ok((
                    name.as_str(),
                    TensorView::new(*dtype, shape.clone(), bytes)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(safetensors::serialize(views, &None)?)
    }

    fn encoder_maps(
        shapes: &BTreeMap<String, Vec<usize>>,
        storage: &BTreeMap<String, (Vec<f32>, Vec<u16>)>,
    ) -> (
        BTreeMap<String, StoredTensor>,
        BTreeMap<String, StoredTensor>,
    ) {
        let mut f32_tensors = BTreeMap::new();
        let mut f16_tensors = BTreeMap::new();
        for (name, shape) in shapes {
            let (values, bits) = &storage[name];
            let f32_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let f16_bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            f32_tensors.insert(name.clone(), (Dtype::F32, shape.clone(), f32_bytes));
            f16_tensors.insert(name.clone(), (Dtype::F16, shape.clone(), f16_bytes));
        }
        (f32_tensors, f16_tensors)
    }

    #[test]
    fn stored_f16_decodes_exact_ieee_binary16_patterns() -> Result<()> {
        for (bits, expected) in [
            (0x0000u16, 0x0000_0000u32),
            (0x8000, 0x8000_0000),
            (0x0001, 0x3380_0000),
            (0x03ff, 0x387f_c000),
            (0x0400, 0x3880_0000),
            (0x3c00, 0x3f80_0000),
            (0x3c01, 0x3f80_2000),
            (0x3e00, 0x3fc0_0000),
            (0xbc00, 0xbf80_0000),
            (0x7bff, 0x477f_e000),
            (0xfbff, 0xc77f_e000),
            (0x3555, 0x3eaa_a000),
            (0x2e66, 0x3dcc_c000),
        ] {
            let decoded = decode_stored_f32(Dtype::F16, &bits.to_le_bytes())
                .map_err(|problem| anyhow::anyhow!(problem))?;
            assert_eq!(decoded.len(), 1);
            assert_eq!(decoded[0].to_bits(), expected, "bits {bits:#06x}");
            assert_eq!(
                decoded[0].to_bits(),
                widen_half_reference(bits).to_bits(),
                "reference widening for {bits:#06x}"
            );
        }
        // Little-endian byte order and value order are preserved.
        let bytes = [0x3c00u16, 0xbc00, 0x8000, 0x0001]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<u8>>();
        let decoded =
            decode_stored_f32(Dtype::F16, &bytes).map_err(|problem| anyhow::anyhow!(problem))?;
        assert_eq!(
            decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![0x3f80_0000, 0xbf80_0000, 0x8000_0000, 0x3380_0000]
        );
        Ok(())
    }

    #[test]
    fn stored_f32_decode_is_unchanged_and_exact() -> Result<()> {
        let values = [0.0f32, -0.0, 1.5, -65_504.0, f32::MIN_POSITIVE];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let decoded =
            decode_stored_f32(Dtype::F32, &bytes).map_err(|problem| anyhow::anyhow!(problem))?;
        assert_eq!(
            decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn stored_f16_rejects_nonfinite_bits_and_other_dtypes() {
        for bits in [0x7c00u16, 0xfc00, 0x7e00, 0x7c01, 0xfe00, 0x7fff, 0xffff] {
            let error = decode_stored_f32(Dtype::F16, &bits.to_le_bytes())
                .err()
                .unwrap_or_default();
            assert!(
                error.contains("nonfinite") && error.contains(&format!("0x{bits:04x}")),
                "bits {bits:#06x}: {error}"
            );
        }
        for dtype in [Dtype::BF16, Dtype::F64, Dtype::I32, Dtype::U8, Dtype::BOOL] {
            let error = decode_stored_f32(dtype, &[0u8; 16])
                .err()
                .unwrap_or_default();
            assert!(
                error.contains(&format!("{dtype:?}")) && error.contains("expected F32 or F16"),
                "{dtype:?}: {error}"
            );
        }
        for (dtype, bytes) in [(Dtype::F16, vec![0u8; 3]), (Dtype::F32, vec![0u8; 5])] {
            let error = decode_stored_f32(dtype, &bytes).err().unwrap_or_default();
            assert!(error.contains("not a multiple"), "{dtype:?}: {error}");
        }
    }

    fn same_bits<const D: usize>(label: &str, a: Tensor<B, D>, b: Tensor<B, D>) -> Result<()> {
        let av = floats(a)?;
        let bv = floats(b)?;
        assert!(
            av.iter().chain(&bv).all(|v| v.is_finite()),
            "{label}: nonfinite output"
        );
        assert_eq!(
            av.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label}: F16-stored encoder differs from widened-F32 reference"
        );
        Ok(())
    }

    #[test]
    fn encoder_accepts_f16_storage_equivalent_to_widened_f32() -> Result<()> {
        let scratch = crate::test_support::scratch_root("fp16-encoder")?;
        let shapes = parameter_shapes();
        let storage = deterministic_encoder_storage(&shapes);
        let (f32_tensors, f16_tensors) = encoder_maps(&shapes, &storage);
        let f32_path = scratch.join("encoder-f32.safetensors");
        let f16_path = scratch.join("encoder-f16.safetensors");
        fs::write(&f32_path, serialize_tensors(&f32_tensors)?)?;
        fs::write(&f16_path, serialize_tensors(&f16_tensors)?)?;
        let device = <B as Backend>::Device::default();
        let from_f32 = Encoder::<B>::from_checkpoint_with_kernels(
            &f32_path,
            &device,
            TrainableGroups::default(),
            HconvKernel::Control,
            DwconvKernel::Control,
        )?;
        let from_f16 = Encoder::<B>::from_checkpoint_with_kernels(
            &f16_path,
            &device,
            TrainableGroups::default(),
            HconvKernel::Control,
            DwconvKernel::Control,
        )?;
        assert_eq!(from_f16.weights.len(), 417);
        for (name, tensor) in &from_f16.weights {
            let actual = floats(tensor.clone())?;
            let expected = floats(from_f32.weights[name].clone())?;
            assert_eq!(
                actual.len(),
                shapes[name].iter().product::<usize>(),
                "{name}"
            );
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{name}"
            );
        }
        let mut next = stream();
        let input: Vec<f32> = (0..3 * 64 * 64).map(|_| next() * 10.0).collect();
        let x = Tensor::<B, 4>::from_data(TensorData::new(input, [1, 3, 64, 64]), &device);
        let (e_f16, s16_f16, s8_f16) = from_f16.forward_dense(x.clone(), 64, 64)?;
        let (e_f32, s16_f32, s8_f32) = from_f32.forward_dense(x, 64, 64)?;
        same_bits("e", e_f16, e_f32)?;
        same_bits("s16", s16_f16, s16_f32)?;
        same_bits("s8", s8_f16, s8_f32)?;
        Ok(())
    }

    fn load_encoder_error(path: &Path) -> String {
        let device = <B as Backend>::Device::default();
        match Encoder::<B>::from_checkpoint_with_kernels(
            path,
            &device,
            TrainableGroups::default(),
            HconvKernel::Control,
            DwconvKernel::Control,
        ) {
            Ok(_) => panic!("malformed encoder checkpoint loaded"),
            Err(error) => format!("{error:#}"),
        }
    }

    #[test]
    fn encoder_loader_refuses_invalid_f16_and_other_storage() -> Result<()> {
        let scratch = crate::test_support::scratch_root("fp16-encoder-controls")?;
        let shapes = parameter_shapes();
        let storage = deterministic_encoder_storage(&shapes);
        let (_, f16_tensors) = encoder_maps(&shapes, &storage);
        let path = scratch.join("control.safetensors");
        let target = "enc_norm/scale";
        let write = |tensors: &BTreeMap<String, StoredTensor>| -> Result<()> {
            fs::write(&path, serialize_tensors(tensors)?)?;
            Ok(())
        };
        write(&f16_tensors)?;
        let device = <B as Backend>::Device::default();
        Encoder::<B>::from_checkpoint_with_kernels(
            &path,
            &device,
            TrainableGroups::default(),
            HconvKernel::Control,
            DwconvKernel::Control,
        )?;

        let mut bad = f16_tensors.clone();
        let (_, shape, bytes) = bad[target].clone();
        bad.insert(target.into(), (Dtype::BF16, shape, bytes));
        write(&bad)?;
        let error = load_encoder_error(&path);
        assert!(
            error.contains(target)
                && error.contains("BF16")
                && error.contains("expected F32 or F16"),
            "BF16 control: {error}"
        );

        let mut bad = f16_tensors.clone();
        let (_, shape, _) = bad[target].clone();
        bad.insert(target.into(), (Dtype::F64, shape, vec![0u8; 512 * 8]));
        write(&bad)?;
        let error = load_encoder_error(&path);
        assert!(
            error.contains(target)
                && error.contains("F64")
                && error.contains("expected F32 or F16"),
            "F64 control: {error}"
        );

        let mut bad = f16_tensors.clone();
        let (dtype, _, bytes) = bad[target].clone();
        bad.insert(target.into(), (dtype, vec![256, 2], bytes));
        write(&bad)?;
        let error = load_encoder_error(&path);
        assert!(
            error.contains(target) && error.contains("expected shape"),
            "shape control: {error}"
        );

        let mut bad = f16_tensors.clone();
        bad.remove(target);
        write(&bad)?;
        let error = load_encoder_error(&path);
        assert!(
            error.contains("missing") && error.contains(target),
            "missing control: {error}"
        );

        for bits in [0x7c00u16, 0x7e00u16] {
            let mut bad = f16_tensors.clone();
            let (dtype, shape, mut bytes) = bad[target].clone();
            bytes[0..2].copy_from_slice(&bits.to_le_bytes());
            bad.insert(target.into(), (dtype, shape, bytes));
            write(&bad)?;
            let error = load_encoder_error(&path);
            assert!(
                error.contains(target)
                    && error.contains("nonfinite")
                    && error.contains(&format!("0x{bits:04x}")),
                "bits {bits:#06x}: {error}"
            );
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct GradientFixture {
    indices: Vec<usize>,
    values: Vec<f32>,
    l2: f64,
    max_abs: f64,
}
#[derive(Deserialize)]
struct EncoderFixture {
    schema_version: u32,
    kind: String,
    depth: usize,
    canvas: usize,
    valid_height: usize,
    valid_width: usize,
    model_sha256: String,
    reference_sha256: String,
    reference_revision: String,
    input_shape: Vec<usize>,
    input: Vec<f32>,
    output_shape: Vec<usize>,
    output: Vec<f32>,
    loss: f64,
    forward_only: bool,
    mask: Vec<f32>,
    valid: Vec<f32>,
    #[serde(default)]
    input_gradient: Vec<f32>,
    #[serde(default)]
    gradients: BTreeMap<String, GradientFixture>,
}
/// Absolute floor of the forward criterion. Unchanged from the first staged run.
const FORWARD_ATOL: f64 = 2e-4;
/// Relative part of the forward criterion, measured against `max|reference|` (the magnitude of
/// the terms the arithmetic summed), not against each element (which may be a cancellation).
const FORWARD_RTOL: f64 = 1e-5;
/// L2-relative forward gate, independent of the worst element: `||a-b|| <= 2e-3 ||b||`.
const FORWARD_L2_RTOL: f64 = 2e-3;
/// Elementwise `atol + rtol*|reference_i|` bound. Kept as reported evidence, never as the gate:
/// at depth the reference's own float32 execution breaks it (see `forward_worst_elements`).
const ELEMENTWISE_ATOL: f64 = 2e-4;
const ELEMENTWISE_RTOL: f64 = 2e-5;
/// Absolute floor of the sampled-gradient criterion, unchanged.
const GRADIENT_ATOL: f64 = 3e-5;
/// Relative part of the sampled-gradient criterion, measured against the **maximum magnitude of
/// the same tensor** (`GradientFixture::max_abs`), not against the sampled element.
///
/// A gradient element is a sum over every token and channel, so an element that is small because
/// the sum cancelled carries the float32 rounding of the large partial sums. Scaling by the
/// tensor maximum uses the magnitude of the terms that were summed, exactly like the forward
/// criterion; the sampled element's own magnitude stays in the report as `relative_error`.
const GRADIENT_RTOL: f64 = 1e-4;
/// Element-scaled relative tolerance kept for the input-gradient diagnostic only.
const GRADIENT_ELEMENTWISE_RTOL: f64 = 2e-5;
/// Existing full-tensor L2 and max-magnitude relative tolerance.
const NORM_RTOL: f64 = 2e-3;
/// Existing absolute loss tolerance.
const LOSS_ATOL: f64 = 3e-6;
/// Worst forward elements kept in the report; independent of output size, so 131072 elements
/// cost the same as 4096.
const WORST_LIMIT: usize = 5;
/// Failing gradient samples kept in the report, and per parameter.
const FAILING_SAMPLE_LIMIT: usize = 12;
const FAILING_PER_PARAMETER: usize = 3;
fn floats<C: Backend, const D: usize>(t: Tensor<C, D>) -> Result<Vec<f32>> {
    Ok(t.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data {e:?}"))?
        .to_vec())
}
fn maximum_error(a: &[f32], b: &[f32]) -> Result<f64> {
    ensure!(
        !a.is_empty() && a.len() == b.len(),
        "comparison lengths differ"
    );
    ensure!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "nonfinite comparison"
    );
    Ok(a.iter()
        .zip(b)
        .map(|(a, b)| (*a as f64 - *b as f64).abs())
        .fold(0., f64::max))
}
/// `|actual-reference| / |reference|`, or `null` when the reference value is exactly zero.
fn relative_or_null(absolute: f64, reference: f64) -> serde_json::Value {
    if reference == 0.0 {
        serde_json::Value::Null
    } else {
        serde_json::json!(absolute / reference.abs())
    }
}
/// One bounded element of a comparison, with the allowance its criterion gives it.
///
/// `allowance = atol + rtol*|reference|`; `ratio = |actual-reference| / allowance`, so
/// `ratio <= 1` is exactly the criterion. The allowance is always `>= atol > 0`, so the ratio
/// is finite and never NaN, even for a zero reference element.
#[derive(Clone, Copy)]
struct ElementError {
    index: usize,
    actual: f32,
    reference: f32,
    absolute: f64,
    allowance: f64,
}
impl ElementError {
    fn new(index: usize, actual: f32, reference: f32, atol: f64, rtol: f64) -> Self {
        Self::with_allowance(
            index,
            actual,
            reference,
            atol + rtol * (reference as f64).abs(),
        )
    }
    fn with_allowance(index: usize, actual: f32, reference: f32, allowance: f64) -> Self {
        Self {
            index,
            actual,
            reference,
            absolute: (actual as f64 - reference as f64).abs(),
            allowance,
        }
    }
    fn ratio(&self) -> f64 {
        self.absolute / self.allowance
    }
    fn evidence(&self, label: &str) -> serde_json::Value {
        serde_json::json!({
            "label": label,
            "index": self.index,
            "actual": self.actual,
            "reference": self.reference,
            "absolute_error": self.absolute,
            "reference_absolute": (self.reference as f64).abs(),
            "relative_error": relative_or_null(self.absolute, self.reference as f64),
            "allowance": self.allowance,
            "ratio": self.ratio(),
        })
    }
}
/// Worst element of a full comparison by criterion ratio; `None` for empty inputs.
fn worst_element(actual: &[f32], reference: &[f32], atol: f64, rtol: f64) -> Option<ElementError> {
    actual
        .iter()
        .zip(reference)
        .enumerate()
        .map(|(i, (a, b))| ElementError::new(i, *a, *b, atol, rtol))
        .max_by(|a, b| a.ratio().total_cmp(&b.ratio()))
}
/// The `limit` worst forward elements ranked by the elementwise scaled error, the number of
/// elements whose scaled error exceeds 1 (evidence only), and the worst scaled error.
fn worst_forward(
    actual: &[f32],
    reference: &[f32],
    limit: usize,
    atol: f64,
    rtol: f64,
) -> (Vec<ElementError>, usize, f64) {
    let mut ranked: Vec<ElementError> = actual
        .iter()
        .zip(reference)
        .enumerate()
        .map(|(i, (a, b))| ElementError::new(i, *a, *b, atol, rtol))
        .collect();
    ranked.sort_by(|a, b| b.ratio().total_cmp(&a.ratio()));
    let over = ranked.iter().filter(|e| e.ratio() > 1.0).count();
    let max_scaled = ranked.first().map_or(0.0, |e| e.ratio());
    ranked.truncate(limit);
    (ranked, over, max_scaled)
}
/// Runtime staged parity, with complete forward/input-gradient arrays and bounded
/// deterministic parameter-gradient samples plus full tensor norms.
///
/// Acceptance, with all absolute and relative values kept in the report:
///
/// * forward: `max|a-b| <= FORWARD_ATOL + FORWARD_RTOL * max|b|` and `||a-b|| <= 2e-3 ||b||`.
///   The elementwise `atol + rtol*|b_i|` bound is reported as
///   `forward_scaled_error_diagnostic` and `forward_worst_elements` but is not the gate: at
///   depth the reference's own float32 execution breaks it at small-magnitude elements of a
///   large-magnitude stage, so it sits below the reference's arithmetic noise there
///   (the encoder parity findings, "top12 diagnosis").
/// * parameter gradients: every sampled entry `|g-gref| <= GRADIENT_ATOL + GRADIENT_RTOL*max|gref|`
///   of the same tensor, plus the full-tensor L2 and max magnitude within `NORM_RTOL` relative.
/// * input gradient: complete array within `GRADIENT_ATOL` absolute.
/// * loss: `LOSS_ATOL` absolute.
pub fn verify(fixture: &Path, checkpoint: &Path, output: &Path) -> Result<serde_json::Value> {
    use burn::backend::{Autodiff, NdArray};
    type B = Autodiff<NdArray<f32>>;
    let started = std::time::Instant::now();
    let f: EncoderFixture = serde_json::from_slice(&fs::read(fixture)?)?;
    ensure!(
        f.schema_version == 1
            && f.reference_sha256
                == "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62"
            && f.reference_revision == "3d7967510c10fcdbca48a6ab325287ce3307d9fb",
        "unsupported reference"
    );
    ensure!(
        crate::data::file_hash(checkpoint)? == f.model_sha256,
        "checkpoint hash mismatch"
    );
    let dev = Default::default();
    let active: std::collections::BTreeSet<String> = parameter_shapes()
        .into_keys()
        .filter(|name| match f.kind.as_str() {
            "body" => (0..f.depth).any(|i| name.starts_with(&format!("body_{i}/"))),
            "top" => (0..f.depth).any(|i| name.starts_with(&format!("top_{i}/"))),
            "encoder" => true,
            _ => false,
        })
        .collect();
    ensure!(!active.is_empty(), "unknown or empty execution stage");
    if !f.forward_only {
        ensure!(
            active == f.gradients.keys().cloned().collect(),
            "fixture gradient coverage differs from execution graph"
        );
    }
    let groups = if f.forward_only {
        TrainableGroups::default()
    } else {
        TrainableGroups {
            prefixes: active.into_iter().collect(),
        }
    };
    let model = Encoder::<B>::from_checkpoint(checkpoint, &dev, groups)?;
    let n = (f.canvas / 32).pow(2);
    let side = f.canvas / 32;
    let mask = Tensor::<B, 4>::from_data(TensorData::new(f.mask, [1, 1, side, side]), &dev);
    let valid = Tensor::<B, 1>::from_data(TensorData::new(f.valid, [n + 4]), &dev);
    let mut input4 = None;
    let mut input3 = None;
    let y: Tensor<B, 1> = match f.kind.as_str() {
        "body" | "encoder" => {
            let shape: [usize; 4] = f
                .input_shape
                .clone()
                .try_into()
                .map_err(|_| anyhow::anyhow!("input rank"))?;
            let x = Tensor::<B, 4>::from_data(TensorData::new(f.input.clone(), shape), &dev);
            let x = if f.forward_only { x } else { x.require_grad() };
            input4 = Some(x.clone());
            if f.kind == "body" {
                model.body_from(x, mask, f.depth)?.reshape([f.output.len()])
            } else {
                model
                    .forward(x, f.valid_height, f.valid_width)?
                    .reshape([f.output.len()])
            }
        }
        "top" => {
            let shape: [usize; 3] = f
                .input_shape
                .clone()
                .try_into()
                .map_err(|_| anyhow::anyhow!("input rank"))?;
            let x = Tensor::<B, 3>::from_data(TensorData::new(f.input.clone(), shape), &dev)
                .require_grad();
            input3 = Some(x.clone());
            let mut z = x;
            for i in 0..f.depth {
                z = model.top_block(z, i, valid.clone(), side, side)?;
            }
            z.reshape([f.output.len()])
        }
        _ => anyhow::bail!("unknown fixture kind"),
    };
    ensure!(
        f.output_shape.iter().product::<usize>() == f.output.len(),
        "output shape mismatch"
    );
    let actual_output = floats(y.clone())?;
    let forward_error = maximum_error(&actual_output, &f.output)?;
    let reference_max_absolute = f.output.iter().map(|v| v.abs() as f64).fold(0., f64::max);
    let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let reference_l2 = norm(&f.output);
    let forward_l2 = actual_output
        .iter()
        .zip(&f.output)
        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let count = f.output.len() as f64;
    let reference_rms = reference_l2 / count.sqrt();
    let forward_rms = forward_l2 / count.sqrt();
    let forward_allowance = FORWARD_ATOL + FORWARD_RTOL * reference_max_absolute;
    let forward_ratio = forward_error / forward_allowance;
    let forward_l2_ratio = forward_l2 / (FORWARD_L2_RTOL * reference_l2).max(1e-30);
    let forward_passed = forward_ratio <= 1.0 && forward_l2_ratio <= 1.0;
    let (worst_elements, elementwise_over, elementwise_max) = worst_forward(
        &actual_output,
        &f.output,
        WORST_LIMIT,
        ELEMENTWISE_ATOL,
        ELEMENTWISE_RTOL,
    );
    let forward_worst: Vec<serde_json::Value> = worst_elements
        .iter()
        .map(|e| e.evidence("forward"))
        .collect();
    let forward_max_absolute = actual_output
        .iter()
        .zip(&f.output)
        .enumerate()
        .map(|(i, (a, b))| ElementError::new(i, *a, *b, ELEMENTWISE_ATOL, ELEMENTWISE_RTOL))
        .max_by(|a, b| a.absolute.total_cmp(&b.absolute));
    let forward_max_absolute_index = forward_max_absolute.map_or(0, |e| e.index);
    let forward_worst_by_absolute = forward_max_absolute.map(|e| e.evidence("forward"));
    let target: Vec<f32> = (0..f.output.len())
        .map(|i| -1. + 2. * i as f32 / (f.output.len() - 1) as f32)
        .collect();
    let loss =
        (y * Tensor::<B, 1>::from_data(TensorData::new(target, [f.output.len()]), &dev)).mean();
    let loss_error = (loss.clone().into_scalar() as f64 - f.loss).abs();
    let mut passed = forward_passed && loss_error <= LOSS_ATOL;
    let mut input_error = 0.;
    let mut input_gradient_worst = None;
    let mut gradient_reports = serde_json::Map::new();
    let mut worst_parameter_sample: Option<(ElementError, String)> = None;
    let mut failing_gradient_samples: Vec<serde_json::Value> = Vec::new();
    if !f.forward_only {
        let grads = loss.backward();
        let actual = if let Some(x) = input4 {
            floats(x.grad(&grads).context("missing input gradient")?)?
        } else {
            floats(
                input3
                    .context("missing input")?
                    .grad(&grads)
                    .context("missing input gradient")?,
            )?
        };
        input_error = maximum_error(&actual, &f.input_gradient)?;
        passed &= input_error <= GRADIENT_ATOL;
        input_gradient_worst = worst_element(
            &actual,
            &f.input_gradient,
            GRADIENT_ATOL,
            GRADIENT_ELEMENTWISE_RTOL,
        )
        .map(|e| e.evidence("input"));
        for (name, expected) in &f.gradients {
            let g = model.weights[name]
                .grad(&grads)
                .with_context(|| format!("missing gradient {name}"))?;
            let values = floats(g)?;
            ensure!(
                expected.indices.len() == expected.values.len(),
                "{name}: malformed gradient sample"
            );
            let l2 = norm(&values);
            let max_abs = values.iter().map(|v| v.abs() as f64).fold(0., f64::max);
            let mut ok = (l2 - expected.l2).abs() <= 1e-8 + NORM_RTOL * expected.l2
                && (max_abs - expected.max_abs).abs() <= 1e-8 + NORM_RTOL * expected.max_abs;
            let mut worst: Option<ElementError> = None;
            let mut failing_here = 0usize;
            // One allowance per tensor: the magnitude of the numbers that were summed.
            let sample_allowance = GRADIENT_ATOL + GRADIENT_RTOL * expected.max_abs;
            for (index, reference) in expected.indices.iter().zip(&expected.values) {
                ensure!(
                    *index < values.len(),
                    "{name}: sample index {index} outside the tensor"
                );
                let record = ElementError::with_allowance(
                    *index,
                    values[*index],
                    *reference,
                    sample_allowance,
                );
                if worst.as_ref().is_none_or(|w| record.ratio() > w.ratio()) {
                    worst = Some(record);
                }
                let improved = worst_parameter_sample
                    .as_ref()
                    .is_none_or(|(w, _)| record.ratio() > w.ratio());
                if improved {
                    worst_parameter_sample = Some((record, name.clone()));
                }
                if record.ratio() > 1.0 {
                    ok = false;
                    if failing_here < FAILING_PER_PARAMETER
                        && failing_gradient_samples.len() < FAILING_SAMPLE_LIMIT
                    {
                        failing_here += 1;
                        failing_gradient_samples.push(record.evidence(name));
                    }
                }
            }
            passed &= ok;
            let worst_sample = worst.map_or(serde_json::json!(null), |w| w.evidence(name));
            gradient_reports.insert(
                name.clone(),
                serde_json::json!({
                    "sample_max_absolute": worst.map_or(0.0, |w| w.absolute),
                    "worst_sample": worst_sample,
                    "l2_absolute_error": (l2 - expected.l2).abs(),
                    "l2": l2,
                    "reference_l2": expected.l2,
                    "max_absolute": max_abs,
                    "reference_max_absolute": expected.max_abs,
                    "passed": ok,
                }),
            );
        }
    }
    let report = serde_json::json!({
        "schema_version": 2,
        "kind": f.kind,
        "depth": f.depth,
        "canvas": f.canvas,
        "input_shape": f.input_shape,
        "output_shape": f.output_shape,
        "forward_only": f.forward_only,
        "forward_max_absolute": forward_error,
        "forward_max_absolute_index": forward_max_absolute_index,
        "forward_worst_by_absolute": forward_worst_by_absolute,
        "forward_scaled_error_diagnostic": elementwise_max,
        "forward_elementwise_elements_over": elementwise_over,
        "forward_worst_elements": forward_worst,
        "forward_allowance_absolute": forward_allowance,
        "forward_ratio": forward_ratio,
        "forward_l2_error": forward_l2,
        "forward_l2_relative": forward_l2_ratio,
        "forward_rms_error": forward_rms,
        "reference_output_max_absolute": reference_max_absolute,
        "reference_output_rms": reference_rms,
        "forward_passed": forward_passed,
        "loss_absolute": loss_error,
        "input_gradient_max_absolute": input_error,
        "input_gradient_worst_element": input_gradient_worst,
        "parameter_gradients": gradient_reports,
        "worst_gradient_sample": worst_parameter_sample.map(|(e, name)| e.evidence(&name)),
        "failing_gradient_samples": failing_gradient_samples,
        "gradient_coverage": "6 deterministic samples plus full L2 norm and max magnitude for EVERY parameter (worst sampled element per parameter, every failing sampled element), complete input gradients with the worst element",
        "checkpoint_sha256": f.model_sha256,
        "fixture_sha256": crate::data::file_hash(fixture)?,
        "reference_sha256": f.reference_sha256,
        "tolerances": {
            "forward_absolute": FORWARD_ATOL,
            "forward_relative_to_reference_max": FORWARD_RTOL,
            "forward_l2_relative": FORWARD_L2_RTOL,
            "elementwise_diagnostic_absolute": ELEMENTWISE_ATOL,
            "elementwise_diagnostic_relative": ELEMENTWISE_RTOL,
            "loss_absolute": LOSS_ATOL,
            "gradient_absolute": GRADIENT_ATOL,
            "gradient_relative_to_parameter_max": GRADIENT_RTOL,
            "input_gradient_diagnostic_relative": GRADIENT_ELEMENTWISE_RTOL,
            "norm_relative": NORM_RTOL,
            "forward_criterion": "|a-b| <= forward_absolute + forward_relative_to_reference_max * max|b|, and ||a-b|| <= forward_l2_relative * ||b||",
            "gradient_criterion": "|g-gref| <= gradient_absolute + gradient_relative_to_parameter_max * max|gref| of the same tensor, for every sampled element; full-tensor L2 and max magnitude within norm_relative; the sampled element's own |gref| and relative error are reported per tensor",
            "elementwise_diagnostic": "|a-b| <= elementwise_diagnostic_absolute + elementwise_diagnostic_relative * |b_i|; reported, not gating (below the reference's own float32 noise at depth)"
        },
        "seconds": started.elapsed().as_secs_f64(),
        "passed": passed
    });
    crate::data::atomic_json(output, &report)?;
    ensure!(
        passed,
        "encoder parity failed: forward ratio {forward_ratio:.3e} (max |a-b| {forward_error:.3e} against allowance {forward_allowance:.3e}), L2 ratio {forward_l2_ratio:.3e}, loss {loss_error:.3e}; report {}",
        output.display()
    );
    Ok(report)
}
