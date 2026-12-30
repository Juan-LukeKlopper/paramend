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
//!
//! Semantics come from the pinned public Oasis reference (`reference.py` revision
//! `3d7967510c10fcdbca48a6ab325287ce3307d9fb`), `Mirage.head:698` and `Mirage.masks:705`:
//!
//! ```text
//! U = ms[4] * (nearest2(D) + pw(S4, dense/edge/kernel))          # [1,128,128,128]
//! P = head(U, "proto", ms[4])                                    # [1,32,128,128]
//! C = head(D, "coef",  ms[8])                                    # [1,32,64,64]
//!
//! head(F, pre, m) = pw(silu(cnorm(block(block(F, pre, m), pre, m), <pre>_final_norm)),
//!                      dense/<pre kernel>)
//! block(F, pre, m) = m * (F + pw(dwconv(silu(cnorm(F, <pre>_norm_i)), <pre>_dw_i),
//!                                <pre>_pw_i/kernel))
//!
//! logit(box) = einsum("r,rhw->hw", C[:, i, j], P)                # [128,128]
//! mask(box)  = sigmoid(logit) * inside(box)
//! ```
//!
//! `(i, j)` is the box's centre cell on the **stride-8 grid** (`D`'s 64x64 grid) and comes from
//! target assignment; `inside` is the box extent sampled on the **mask grid**
//! (`ys = (arange(128) + 0.5) / 128`). The reference's own `proto`/`coef` head spellings, the
//! inclusive extent test and the forced centre pixel are reproduced exactly and documented at
//! the symbols that carry them ([`PROTO_KERNEL`], [`inside_box`], [`centre_pixel`]).
//!
//! Fixed resolution: the reference hardcodes a 128x128 mask grid and a 64x64 coefficient grid
//! regardless of canvas, so [`masks`] asserts `D [1,128,64,64]`, `S4 [1,64,128,128]`,
//! `ms[4] [1,1,128,128]`, `ms[8] [1,1,64,64]` and refuses anything else. It does not silently
//! rescale to another canvas: a canvas-64 neck output is rejected, not reinterpreted.
//!
//! **Scope: gold boxes only.** Box extents and their centre cells are inputs. Nothing here
//! decodes a raw detection head, picks a confidence threshold, runs NMS or claims end-to-end
//! segmentation quality; predicted-box masks are a later step and are deliberately absent.
//!
//! The verified operators are reused (`neck::res_block`, `neck::nearest_upsample`, `neck::pw`,
//! `stem::cnorm`), so the workspace keeps one implementation of each.
//!
//! Parity evidence lives in [`verify_parity`], driven by

use crate::neck::{
    NeckError, Summary, nearest_upsample, paramend_sha256, pw as neck_pw, res_block,
};
use crate::stem::cnorm as stem_cnorm;
use burn::tensor::{Tensor, TensorData, activation, backend::Backend};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// Prototypes per pixel of `P`, i.e. the mask head's output width.
pub const PROTOTYPES: usize = 32;
/// Mask-head channel width (the dense-neck width).
pub const MASK_CHANNELS: usize = 128;
/// Pixels per side of the mask grid: `P` and every composed mask.
pub const MASK_RESOLUTION: usize = 128;
/// Cells per side of the coefficient grid: `C` and `D`.
pub const COEFFICIENT_RESOLUTION: usize = 64;
/// Channels of the stride-4 skip `S4`.
pub const S4_CHANNELS: usize = 64;
/// Depthwise kernel extent of the mask residual blocks.
pub const DEPTHWISE_KERNEL: usize = 3;

/// Prototype projection. `Mirage.head:702` builds `dense/{pre}s/kernel` for `proto`, so the
/// checkpoint entry is plural; verified against the checkpoint inventory.
pub const PROTO_KERNEL: &str = "dense/protos/kernel";
/// Coefficient projection, `dense/{pre}/kernel` with `pre = "coef"`: singular.
pub const COEF_KERNEL: &str = "dense/coef/kernel";
/// The stride-4 skip projection, `[64,128]`.
pub const EDGE_KERNEL: &str = "dense/edge/kernel";

/// Forward tolerance for the full `P` and `C` arrays, frozen before measurement.
///
/// A mask head is two residual blocks, one channel norm, one SiLU and one `[128,32]` projection
/// over a 128x128 (prototype) or 64x64 (coefficient) grid: shallower than the dense neck, which
/// passed at a measured `4.7e-6` against this same declared bound
/// invented, and it is three orders of magnitude below [`CONTROL_MINIMUM`], so a wrong operator
/// cannot hide inside it.
pub const FORWARD_ABSOLUTE: f64 = 3e-5;

/// Tolerance on the composed logit grid, `sum_r C_r(i,j) * P_r(h,w)`.
///
/// Declared as `32 * FORWARD_ABSOLUTE / 4`: thirty-two prototype terms, each a product of a
/// bounded coefficient and a prototype whose error is bounded by [`FORWARD_ABSOLUTE`], with a
/// quarter of headroom. The fixture records the measured coefficient column L1 norm so an excess
/// can be attributed instead of absorbed.
pub const LOGIT_ABSOLUTE: f64 = 32.0 * FORWARD_ABSOLUTE / 4.0;

/// Tolerance on the composed mask in probability units: the logit bound times the maximum
/// sigmoid slope, `1/4`. Declared, not measured; [`CONTROL_MINIMUM`] is the floor that keeps it
/// discriminating.
pub const MASK_ABSOLUTE: f64 = LOGIT_ABSOLUTE / 4.0;

/// Tolerance on the scalar BCE-with-logits loss.
///
/// BCE-with-logits is 1-Lipschitz in the logit for a binary target (`d/dx = sigmoid(x) - z`), so
/// a pointwise error cannot exceed the logit bound; a mean over 16384 pixels is smaller in
/// expectation but not in the worst case, so the bound is not shrunk for it.
pub const LOSS_ABSOLUTE: f64 = LOGIT_ABSOLUTE;

/// Tolerance on a parameter-gradient sample entry: the neck's declared `2e-5` times 5.
///
/// The mask loss reduces 16384 bounded pixel terms against a 32-term prototype coupling, so a
/// parameter gradient sums three orders of magnitude more contributions than a neck gradient
/// does, i.e. cancellation is *more* likely here, not less — which is why the bound is loosened
/// rather than tightened. [`RELATIVE`] is the second, scale-aware requirement and both must hold
/// for a pass, so a uniform scale error cannot be traded against a large absolute one.
pub const PARAMETER_GRADIENT_ABSOLUTE: f64 = 1e-4;

/// Aggregate relative bound on the full-tensor L2 norm, as used by the neck and encoder slices.
pub const RELATIVE: f64 = 2e-3;

/// A deliberately wrong operator must miss the reference mask by at least this much, otherwise
/// the tolerances above have no discriminating power.
pub const CONTROL_MINIMUM: f64 = 1e-2;

/// The fixture's own differentiable harness must reproduce the reference methods to this bound.
///
/// Both sides are `float32` `torch` executing the same operators on the same tensors, so this is
/// an identity check, not a tolerance anything leans on.
pub const IDENTITY_ABSOLUTE: f64 = 1e-6;

/// Floor for relative comparisons against a near-zero reference magnitude.
const NORM_FLOOR: f64 = 1e-7;
/// Floor for the per-element relative diagnostic.
const RELATIVE_FLOOR: f64 = 1e-8;

/// Semantic errors of the mask operator itself.
#[derive(Debug, thiserror::Error)]
pub enum MaskError {
    #[error("mask parameter `{name}`: {problem}")]
    /// A required mask or head tensor is missing or mis-shaped.
    /// A required mask or head tensor is missing or mis-shaped.
    /// A required mask or head tensor is missing or mis-shaped.
    Parameter {
        /// The checkpoint or parameter name involved.
        name: String,
        /// A human-readable statement of what is wrong.
        problem: String,
    },
    #[error("mask tensor {context}: expected {expected:?}, found {found:?}")]
    /// The checkpoint or parameter name involved.
    Shape {
        /// A human-readable statement of what is wrong.
        context: String,
        /// The shape or extent the contract requires.
        expected: Vec<usize>,
        /// The shape or extent that was supplied.
        found: Vec<usize>,
    },
    #[error("mask box {coordinates:?}: {problem}")]
    /// The supplied box is outside the image, inverted, or has zero area.
    Box {
        /// The box that was rejected, as `[xmin, ymin, xmax, ymax]` in original-image pixels.
        coordinates: [f32; 4],
        /// A human-readable statement of what is wrong.
        problem: String,
    },
    #[error("mask stage: {0}")]
    /// A pipeline stage number is outside the four the head defines.
    Stage(#[from] NeckError),
    #[error("mask checkpoint: {0}")]
    /// The box that was rejected, as `[xmin, ymin, xmax, ymax]` in original-image pixels.
    Checkpoint(String),
    #[error("mask checkpoint {path}: {source}")]
    /// A file could not be read or written.
    Io {
        /// The filesystem path involved.
        path: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: std::io::Error,
    },
    #[error("mask fixture: {0}")]
    /// A reference fixture is missing a field or has an unexpected shape.
    Fixture(String),
}

/// Result of a mask operation.
pub type MaskResult<T> = std::result::Result<T, MaskError>;

/// The eight tensors of one mask head (`proto` or `coef`), in application order.
#[derive(Debug)]
pub struct HeadParams<C: Backend> {
    /// `dense/<pre>_norm_{0,1}/scale`, `[128]`.
    pub norm: [Tensor<C, 1>; 2],
    /// `dense/<pre>_dw_{0,1}`, HW1C `[3,3,1,128]`.
    pub dw: [Tensor<C, 4>; 2],
    /// `dense/<pre>_pw_{0,1}/kernel`, `[128,128]`.
    pub pw: [Tensor<C, 2>; 2],
    /// `dense/<pre>_final_norm/scale`, `[128]`.
    pub final_norm: Tensor<C, 1>,
    /// `PROTO_KERNEL` or `COEF_KERNEL`, `[128,32]`.
    pub kernel: Tensor<C, 2>,
}

/// The eight checkpoint names of one head (`"proto"` or `"coef"`), in field order.
///
/// The last entry is the reference's own spelling: `dense/protos/kernel` for the prototype head
/// and `dense/coef/kernel` for the coefficient head (`Mirage.head:702`).
pub fn head_names(prefix: &str) -> Vec<String> {
    vec![
        format!("dense/{prefix}_norm_0/scale"),
        format!("dense/{prefix}_norm_1/scale"),
        format!("dense/{prefix}_dw_0"),
        format!("dense/{prefix}_dw_1"),
        format!("dense/{prefix}_pw_0/kernel"),
        format!("dense/{prefix}_pw_1/kernel"),
        format!("dense/{prefix}_final_norm/scale"),
        if prefix == "proto" {
            PROTO_KERNEL.to_owned()
        } else {
            COEF_KERNEL.to_owned()
        },
    ]
}

/// Every mask-pathway tensor: the two heads plus the stride-4 edge projection.
#[derive(Debug)]
pub struct MaskParams<C: Backend> {
    /// Prototype head tensors.
    pub proto: HeadParams<C>,
    /// Coefficient head tensors.
    pub coef: HeadParams<C>,
    /// `EDGE_KERNEL`, `[64,128]`: the `S4` skip (64 channels) projected to the neck width.
    pub edge: Tensor<C, 2>,
}

/// Every mask tensor with its exact checkpoint shape, in load order.
pub fn parameter_shapes() -> Vec<(String, Vec<usize>)> {
    let mut out: Vec<(String, Vec<usize>)> = Vec::new();
    for prefix in ["proto", "coef"] {
        for name in head_names(prefix) {
            let shape: Vec<usize> = if name.ends_with("_dw_0") || name.ends_with("_dw_1") {
                vec![DEPTHWISE_KERNEL, DEPTHWISE_KERNEL, 1, MASK_CHANNELS]
            } else if name.ends_with("_pw_0/kernel") || name.ends_with("_pw_1/kernel") {
                vec![MASK_CHANNELS, MASK_CHANNELS]
            } else if name == PROTO_KERNEL || name == COEF_KERNEL {
                vec![MASK_CHANNELS, PROTOTYPES]
            } else {
                vec![MASK_CHANNELS]
            };
            out.push((name, shape));
        }
    }
    out.push((EDGE_KERNEL.to_owned(), vec![S4_CHANNELS, MASK_CHANNELS]));
    out
}

// The named widths and the exact checkpoint shapes are one fact; a mismatch is a compile error.
const _: () = {
    assert!(MASK_CHANNELS == 128 && PROTOTYPES == 32 && COEFFICIENT_RESOLUTION == 64);
    assert!(S4_CHANNELS == 64 && MASK_RESOLUTION == 128);
    assert!(DEPTHWISE_KERNEL == 3);
};

fn load<C: Backend, const D: usize>(
    archive: &SafeTensors<'_>,
    name: &str,
    expected: [usize; D],
    device: &C::Device,
) -> MaskResult<Tensor<C, D>> {
    let view = archive.tensor(name).map_err(|e| MaskError::Parameter {
        name: name.to_owned(),
        problem: format!("absent from checkpoint ({e:?})"),
    })?;
    if view.dtype() != Dtype::F32 {
        return Err(MaskError::Parameter {
            name: name.to_owned(),
            problem: format!("dtype {:?}, F32 required", view.dtype()),
        });
    }
    if view.shape() != expected.as_slice() {
        return Err(MaskError::Shape {
            context: name.to_owned(),
            expected: expected.to_vec(),
            found: view.shape().to_vec(),
        });
    }
    let data: Vec<f32> = view
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let want = expected.iter().product::<usize>();
    if data.len() != want {
        return Err(MaskError::Parameter {
            name: name.to_owned(),
            problem: format!("{} values, {want} expected", data.len()),
        });
    }
    if !data.iter().all(|v| v.is_finite()) {
        return Err(MaskError::Parameter {
            name: name.to_owned(),
            problem: "nonfinite weights".to_owned(),
        });
    }
    Ok(Tensor::from_data(TensorData::new(data, expected), device).require_grad())
}

fn load_head<C: Backend>(
    archive: &SafeTensors<'_>,
    prefix: &str,
    device: &C::Device,
) -> MaskResult<HeadParams<C>> {
    let names = head_names(prefix);
    let dw_shape = [DEPTHWISE_KERNEL, DEPTHWISE_KERNEL, 1, MASK_CHANNELS];
    let pw_shape = [MASK_CHANNELS, MASK_CHANNELS];
    Ok(HeadParams {
        norm: [
            load::<C, 1>(archive, &names[0], [MASK_CHANNELS], device)?,
            load::<C, 1>(archive, &names[1], [MASK_CHANNELS], device)?,
        ],
        dw: [
            load::<C, 4>(archive, &names[2], dw_shape, device)?,
            load::<C, 4>(archive, &names[3], dw_shape, device)?,
        ],
        pw: [
            load::<C, 2>(archive, &names[4], pw_shape, device)?,
            load::<C, 2>(archive, &names[5], pw_shape, device)?,
        ],
        final_norm: load::<C, 1>(archive, &names[6], [MASK_CHANNELS], device)?,
        kernel: load::<C, 2>(archive, &names[7], [MASK_CHANNELS, PROTOTYPES], device)?,
    })
}

impl<C: Backend> MaskParams<C> {
    /// Load the seventeen mask tensors by exact name and exact shape.
    ///
    /// Fails closed on a missing tensor, a non-F32 tensor, a wrong shape, a wrong element count
    /// or a non-finite weight. Every parameter is marked for gradients.
    pub fn from_bytes(bytes: &[u8], device: &C::Device) -> MaskResult<Self> {
        let archive =
            SafeTensors::deserialize(bytes).map_err(|e| MaskError::Checkpoint(format!("{e:?}")))?;
        let proto = load_head::<C>(&archive, "proto", device)?;
        let coef = load_head::<C>(&archive, "coef", device)?;
        let edge = load::<C, 2>(&archive, EDGE_KERNEL, [S4_CHANNELS, MASK_CHANNELS], device)?;
        Ok(Self { proto, coef, edge })
    }

    /// Load from a safetensors checkpoint on disk.
    pub fn from_checkpoint(path: &Path, device: &C::Device) -> MaskResult<Self> {
        let bytes = std::fs::read(path).map_err(|source| MaskError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::from_bytes(&bytes, device)
    }

    /// Every parameter element count, for reporting.
    pub fn elements(&self) -> usize {
        parameter_shapes()
            .iter()
            .map(|(_, shape)| shape.iter().product::<usize>())
            .sum()
    }
}

fn expect_shape(context: &str, found: &[usize], expected: &[usize]) -> MaskResult<()> {
    if found == expected {
        Ok(())
    } else {
        Err(MaskError::Shape {
            context: context.to_owned(),
            expected: expected.to_vec(),
            found: found.to_vec(),
        })
    }
}

/// `Mirage.head`: two residual blocks, then `pw(silu(cnorm(.)))`.
///
/// `features` is `U` for the prototype head and `D` for the coefficient head; `mask` is that
/// head's own valid mask (`ms[4]` or `ms[8]`) and is applied by every residual block, exactly as
/// `Mirage.res_block:646` does. The spatial extent is generic here (the reference's `head` is);
/// it is required to match `mask`'s and the channel width.
pub fn head<C: Backend>(
    features: Tensor<C, 4>,
    params: &HeadParams<C>,
    mask: Tensor<C, 4>,
) -> MaskResult<Tensor<C, 4>> {
    let [batch, channels, height, width] = features.dims();
    expect_shape(
        "mask head input",
        &[batch, channels, height, width],
        &[1, MASK_CHANNELS, height, width],
    )?;
    expect_shape("mask head valid mask", &mask.dims(), &[1, 1, height, width])?;
    let mut features = features;
    for index in 0..2 {
        features = res_block(
            features,
            params.norm[index].clone(),
            params.dw[index].clone(),
            params.pw[index].clone(),
            mask.clone(),
        )?;
    }
    Ok(neck_pw(
        activation::silu(stem_cnorm(features, params.final_norm.clone())),
        params.kernel.clone(),
    )?)
}

/// The two mask-head outputs.
#[derive(Debug)]
pub struct Masks<C: Backend> {
    /// `P`, `[1,32,128,128]`.
    pub proto: Tensor<C, 4>,
    /// `C`, `[1,32,64,64]`.
    pub coef: Tensor<C, 4>,
}

/// `Mirage.masks` projection stage: `U -> P` and `D -> C`.
///
/// `dense` is the neck output `D [1,128,64,64]`, `s4` the stride-4 skip `[1,64,128,128]`,
/// `mask4`/`mask8` the reference's own `ms[4]`/`ms[8]`. Every extent here is part of the frozen
/// contract (the frozen detection contract §5) and is asserted, not adapted.
pub fn masks<C: Backend>(
    dense: Tensor<C, 4>,
    s4: Tensor<C, 4>,
    mask4: Tensor<C, 4>,
    mask8: Tensor<C, 4>,
    params: &MaskParams<C>,
) -> MaskResult<Masks<C>> {
    expect_shape(
        "mask D (dense neck output)",
        &dense.dims(),
        &[
            1,
            MASK_CHANNELS,
            COEFFICIENT_RESOLUTION,
            COEFFICIENT_RESOLUTION,
        ],
    )?;
    expect_shape(
        "mask S4 (stride-4 skip)",
        &s4.dims(),
        &[1, S4_CHANNELS, MASK_RESOLUTION, MASK_RESOLUTION],
    )?;
    expect_shape(
        "mask ms[4]",
        &mask4.dims(),
        &[1, 1, MASK_RESOLUTION, MASK_RESOLUTION],
    )?;
    expect_shape(
        "mask ms[8]",
        &mask8.dims(),
        &[1, 1, COEFFICIENT_RESOLUTION, COEFFICIENT_RESOLUTION],
    )?;
    // U = ms[4] * (nearest2(D) + pw(S4, dense/edge/kernel))
    let edge = neck_pw(s4, params.edge.clone())?;
    let up = mask4.clone() * (nearest_upsample(dense.clone(), 2)? + edge);
    let proto = head(up, &params.proto, mask4)?;
    let coef = head(dense, &params.coef, mask8)?;
    expect_shape(
        "mask prototypes P",
        &proto.dims(),
        &[1, PROTOTYPES, MASK_RESOLUTION, MASK_RESOLUTION],
    )?;
    expect_shape(
        "mask coefficients C",
        &coef.dims(),
        &[
            1,
            PROTOTYPES,
            COEFFICIENT_RESOLUTION,
            COEFFICIENT_RESOLUTION,
        ],
    )?;
    Ok(Masks { proto, coef })
}

/// The mask-grid coordinate of pixel index `k`: `(k + 0.5) / 128`, exact in `f32` because every
/// value is a dyadic rational with a denominator below `2^24`.
pub fn grid_coordinate(index: usize) -> f32 {
    (index as f32 + 0.5) / MASK_RESOLUTION as f32
}

/// The reference's centre pixel on the 128 grid: `min(127, int(centre * 128))` per axis.
///
/// `int()` truncates toward zero and only the upper bound is clamped, exactly as in
/// `reference.py:717`. For a canvas-fraction box both coordinates are non-negative, so
/// truncation and floor coincide; a negative centre would index from the end in PyTorch and is
/// reproduced here with `rem_euclid` rather than clamped to zero.
pub fn centre_pixel(canvas_box: [f32; 4]) -> [usize; 2] {
    let axis = |low: f32, high: f32| -> usize {
        let value = (f64::from(low) + f64::from(high)) / 2.0 * MASK_RESOLUTION as f64;
        let truncated = value.trunc() as i64;
        truncated
            .min(MASK_RESOLUTION as i64 - 1)
            .rem_euclid(MASK_RESOLUTION as i64) as usize
    };
    [
        axis(canvas_box[1], canvas_box[3]),
        axis(canvas_box[0], canvas_box[2]),
    ]
}

/// The stride-8 centre cell of a canvas-fraction box: `floor(centre * 64)`, clipped to `[0,63]`.
///
/// This is `crate::detection`'s frozen centre-cell rule (§2) evaluated on `D`'s grid, offered so a
/// caller holding only a gold box can obtain the cell that [`instance`] needs. [`instance`] itself
/// never derives a cell; it receives one.
pub fn centre_cell(canvas_box: [f32; 4]) -> [usize; 2] {
    let axis = |low: f32, high: f32| -> usize {
        if !low.is_finite() || !high.is_finite() {
            return 0;
        }
        let value = (f64::from(low) + f64::from(high)) / 2.0 * COEFFICIENT_RESOLUTION as f64;
        value
            .floor()
            .clamp(0.0, (COEFFICIENT_RESOLUTION - 1) as f64) as usize
    };
    [
        axis(canvas_box[1], canvas_box[3]),
        axis(canvas_box[0], canvas_box[2]),
    ]
}

/// One gold box's rasterised extent on the mask grid.
#[derive(Debug, Clone)]
pub struct BoxRegion {
    /// Row-major `[128,128]` indicator: `1.0` inside the box, `0.0` outside.
    inside: Vec<f32>,
    /// The forced centre pixel `(row, column)`.
    pub centre: [usize; 2],
    /// Number of pixels that are `1.0`, i.e. `sum(inside)`.
    pub cells: usize,
}

impl BoxRegion {
    /// The row-major indicator, `128 * 128` values of `0.0`/`1.0`.
    pub fn inside(&self) -> &[f32] {
        &self.inside
    }

    /// The indicator as a `[128,128]` tensor, for the `sigmoid(logit) * inside` product.
    pub fn weight<C: Backend>(&self, device: &C::Device) -> Tensor<C, 2> {
        Tensor::from_data(
            TensorData::new(self.inside.clone(), [MASK_RESOLUTION, MASK_RESOLUTION]),
            device,
        )
    }
}

/// `inside(box)` on the 128 grid, plus the forced centre pixel.
///
/// Row `r` has coordinate `(r+0.5)/128` and is compared with `[y0, y1]`; column `c` likewise with
/// `[x0, x1]`. Both bounds are **inclusive**, matching `reference.py:716`'s `>=`/`<=`, so a box
/// edge exactly on a pixel centre includes that pixel. After the extent test the centre pixel
/// `centre_pixel(box)` is force-set true (`reference.py:717`), which is what keeps a degenerate or
/// sub-pixel box from producing an all-zero mask. The order matters: the rule is "extent OR
/// centre", never "extent AND centre".
pub fn inside_box(canvas_box: [f32; 4]) -> MaskResult<BoxRegion> {
    if let Some(bad) = canvas_box.iter().find(|v| !v.is_finite()) {
        return Err(MaskError::Box {
            coordinates: canvas_box,
            problem: format!("nonfinite coordinate {bad}"),
        });
    }
    let [x0, y0, x1, y1] = canvas_box;
    let mut inside = vec![0.0f32; MASK_RESOLUTION * MASK_RESOLUTION];
    let mut cells = 0usize;
    for row in 0..MASK_RESOLUTION {
        let y = grid_coordinate(row);
        if y < y0 || y > y1 {
            continue;
        }
        for column in 0..MASK_RESOLUTION {
            let x = grid_coordinate(column);
            if x >= x0 && x <= x1 {
                inside[row * MASK_RESOLUTION + column] = 1.0;
                cells += 1;
            }
        }
    }
    let centre = centre_pixel(canvas_box);
    let index = centre[0] * MASK_RESOLUTION + centre[1];
    if inside[index] == 0.0 {
        inside[index] = 1.0;
        cells += 1;
    }
    Ok(BoxRegion {
        inside,
        centre,
        cells,
    })
}

fn grid_tensor<C: Backend>(values: &[f32], device: &C::Device) -> MaskResult<Tensor<C, 2>> {
    if values.len() != MASK_RESOLUTION * MASK_RESOLUTION {
        return Err(MaskError::Shape {
            context: "mask grid".to_owned(),
            expected: vec![MASK_RESOLUTION * MASK_RESOLUTION],
            found: vec![values.len()],
        });
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(MaskError::Fixture("nonfinite mask grid".to_owned()));
    }
    Ok(Tensor::from_data(
        TensorData::new(values.to_vec(), [MASK_RESOLUTION, MASK_RESOLUTION]),
        device,
    ))
}

/// One gold instance: its logits, its probability, and the region that produced them.
#[derive(Debug)]
pub struct Instance<C: Backend> {
    /// `einsum("r,rhw->hw", C[:, i, j], P)`, `[128,128]`.
    pub logits: Tensor<C, 2>,
    /// `sigmoid(logits) * inside(box)`, `[128,128]`.
    pub probability: Tensor<C, 2>,
    /// The rasterised gold-box extent.
    pub region: BoxRegion,
}

/// Per-instance mask composition at a gold box.
///
/// `cell` is `(row, column)` on the stride-8 grid: the cell containing the box centre, as
/// produced by target assignment. `canvas_box` is `[x0,y0,x1,y1]` in canvas fractions. The mask
/// grid is row-major `y` then `x`, so `logit[h, w] = sum_r C[r, i, j] * P[r, h, w]`.
pub fn instance<C: Backend>(
    prototypes: Tensor<C, 4>,
    coefficients: Tensor<C, 4>,
    canvas_box: [f32; 4],
    cell: [usize; 2],
) -> MaskResult<Instance<C>> {
    expect_shape(
        "mask prototypes P",
        &prototypes.dims(),
        &[1, PROTOTYPES, MASK_RESOLUTION, MASK_RESOLUTION],
    )?;
    expect_shape(
        "mask coefficients C",
        &coefficients.dims(),
        &[
            1,
            PROTOTYPES,
            COEFFICIENT_RESOLUTION,
            COEFFICIENT_RESOLUTION,
        ],
    )?;
    if cell[0] >= COEFFICIENT_RESOLUTION || cell[1] >= COEFFICIENT_RESOLUTION {
        return Err(MaskError::Shape {
            context: "mask coefficient cell".to_owned(),
            expected: vec![COEFFICIENT_RESOLUTION, COEFFICIENT_RESOLUTION],
            found: cell.to_vec(),
        });
    }
    let region = inside_box(canvas_box)?;
    // C[:, i, j] as a [1,32,1,1] column, broadcast over the prototype grid, reduced over r.
    let column = coefficients.narrow(2, cell[0], 1).narrow(3, cell[1], 1);
    let logits = (prototypes * column)
        .sum_dim(1)
        .reshape([MASK_RESOLUTION, MASK_RESOLUTION]);
    let weight = region.weight(&logits.device());
    let probability = activation::sigmoid(logits.clone()) * weight;
    Ok(Instance {
        logits,
        probability,
        region,
    })
}

/// Pixelwise BCE-with-logits, `(1 - z) * x - log_sigmoid(x)`, averaged over `scope`.
///
/// `target` is the gold binary mask at `128x128`, row-major. `scope = None` averages over all
/// 16384 pixels (the reported "full" variant); `scope = Some(inside)` averages over the box cells
/// only (the reported "box" variant). The evaluation form is `log_sigmoid`, so the value is finite
/// for every finite logit and no epsilon or clamp appears.
pub fn bce_with_logits<C: Backend>(
    logits: Tensor<C, 2>,
    target: &[f32],
    scope: Option<&[f32]>,
) -> MaskResult<Tensor<C, 1>> {
    expect_shape(
        "mask BCE logits",
        &logits.dims(),
        &[MASK_RESOLUTION, MASK_RESOLUTION],
    )?;
    let device = logits.device();
    if !target.iter().all(|v| v.is_finite()) {
        return Err(MaskError::Fixture("nonfinite mask target".to_owned()));
    }
    let target = grid_tensor::<C>(target, &device)?;
    let terms = target.neg().add_scalar(1.0) * logits.clone() - activation::log_sigmoid(logits);
    match scope {
        None => {
            let count = (MASK_RESOLUTION * MASK_RESOLUTION) as f32;
            Ok(terms.sum().div_scalar(count))
        }
        Some(weights) => {
            let count: f32 = weights.iter().sum();
            if !(count.is_finite() && count > 0.0) {
                return Err(MaskError::Fixture(format!(
                    "mask box scope has {count} cells"
                )));
            }
            let weight = grid_tensor::<C>(weights, &device)?;
            Ok((terms * weight).sum().div_scalar(count))
        }
    }
}

/// Mean squared error between reconstructed mask logits on a declared support.
///
/// The teacher is a fixed logit grid, not a coefficient-vector target. Distinct
/// coefficient vectors that reconstruct the same grid therefore have zero loss.
/// Both grids must be finite 128 by 128 arrays. Support weights must be finite,
/// nonnegative, and have positive sum. Invalid input returns a fixture error.
/// The teacher tensor is detached, so gradients reach only predicted logits.
pub fn reconstructed_logit_loss<C: Backend>(
    logits: Tensor<C, 2>,
    teacher: Tensor<C, 2>,
    support: &[f32],
) -> MaskResult<Tensor<C, 1>> {
    let shape = [MASK_RESOLUTION, MASK_RESOLUTION];
    expect_shape("mask teacher prediction", &logits.dims(), &shape)?;
    expect_shape("mask teacher target", &teacher.dims(), &shape)?;
    if support.len() != MASK_RESOLUTION * MASK_RESOLUTION
        || support.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(MaskError::Fixture("invalid mask teacher support".into()));
    }
    let count: f32 = support.iter().sum();
    if !count.is_finite() || count <= 0.0 {
        return Err(MaskError::Fixture("empty mask teacher support".into()));
    }
    for values in [logits.clone().into_data(), teacher.clone().into_data()] {
        let data = values
            .as_slice::<f32>()
            .map_err(|e| MaskError::Fixture(format!("mask teacher dtype: {e:?}")))?;
        if data.iter().any(|v| !v.is_finite()) {
            return Err(MaskError::Fixture("nonfinite mask teacher logits".into()));
        }
    }
    let device = logits.device();
    let delta = logits - teacher.detach();
    Ok(
        (delta.clone() * delta * grid_tensor::<C>(support, &device)?)
            .sum()
            .div_scalar(count),
    )
}

/// Binary IoU/Dice of one instance at a declared threshold.
#[derive(Debug, Clone, Serialize)]
pub struct MaskMetrics {
    /// The probability threshold used, declared before measurement.
    pub threshold: f32,
    /// Cells or pixels both set.
    pub intersection: usize,
    /// Cells or pixels set by either.
    pub union: usize,
    /// Cells or pixels the prediction set.
    pub predicted: usize,
    /// Cells or pixels the expected values set.
    pub gold: usize,
    /// `intersection / union`, with `1.0` when both sides are empty.
    pub iou: f64,
    /// `2 * intersection / (predicted + gold)`, with `1.0` when both sides are empty.
    pub dice: f64,
}

/// IoU and Dice of a composed mask against a gold binary mask, at `probability >= threshold`.
///
/// Both arrays are row-major `128 * 128`. A pixel outside the gold box is never predicted
/// (`mask = sigmoid(logit) * inside`), so "empty prediction against empty gold" is reachable only
/// for a box whose inside is empty and is reported as `1.0`, the standard convention.
pub fn mask_metrics(prediction: &[f32], gold: &[f32], threshold: f32) -> MaskResult<MaskMetrics> {
    let expected = MASK_RESOLUTION * MASK_RESOLUTION;
    if prediction.len() != expected || gold.len() != expected {
        return Err(MaskError::Shape {
            context: "mask metrics".to_owned(),
            expected: vec![expected],
            found: vec![prediction.len(), gold.len()],
        });
    }
    if !threshold.is_finite() {
        return Err(MaskError::Fixture("nonfinite threshold".to_owned()));
    }
    let (mut intersection, mut union, mut predicted, mut gold_cells) = (0usize, 0usize, 0, 0);
    for (p, g) in prediction.iter().zip(gold) {
        let p = *p >= threshold;
        let g = *g > 0.5;
        predicted += usize::from(p);
        gold_cells += usize::from(g);
        intersection += usize::from(p && g);
        union += usize::from(p || g);
    }
    let iou = if union == 0 {
        1.0
    } else {
        intersection as f64 / union as f64
    };
    let denominator = predicted + gold_cells;
    let dice = if denominator == 0 {
        1.0
    } else {
        2.0 * intersection as f64 / denominator as f64
    };
    Ok(MaskMetrics {
        threshold,
        intersection,
        union,
        predicted,
        gold: gold_cells,
        iou,
        dice,
    })
}

// ------------------------------------------------------------------------------------ fixture

/// One gold box in the pinned-reference fixture.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxCase {
    /// Identifier of the thing this entry describes.
    pub name: String,
    /// Description of what this case exercises.
    pub description: String,
    /// The box in canvas pixels, as `[xmin, ymin, xmax, ymax]`.
    pub canvas_box: [f32; 4],
    /// Centre cell on the stride-8 (64) grid.
    pub cell: [usize; 2],
    /// The forced centre pixel on the mask (128) grid.
    pub centre: [usize; 2],
    /// Cells whose centre falls inside the box, by closed-form arithmetic.
    pub inside_cells: usize,
    /// Expected mask values from the reference.
    pub gold: Vec<f32>,
    /// Computed mask values.
    pub mask: Vec<f32>,
    /// Only the first box of a case carries the logit grid, to keep the fixture bounded.
    #[serde(default)]
    pub logits: Option<Vec<f32>>,
    /// Loss over the full canvas.
    pub loss_full: f64,
    /// Loss over the box region only.
    pub loss_box: f64,
    /// Intersection over union against the expected mask.
    pub iou: f64,
    /// Dice coefficient against the expected mask.
    pub dice: f64,
    /// Cells or pixels both set.
    pub intersection: usize,
    /// Cells or pixels set by either.
    pub union: usize,
    /// Cells or pixels the prediction set.
    pub predicted: usize,
    /// Cells the expected mask sets.
    pub gold_cells: usize,
}

/// One fixture case: complete inputs, outputs, gold boxes, losses and gradients.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// The box in canvas pixels, as `[xmin, ymin, xmax, ymax]`.
    pub valid_extent: [usize; 2],
    /// Declared shape of the recorded dense feature `d`.
    pub d_shape: Vec<usize>,
    /// Recorded dense encoder feature values.
    pub d: Vec<f32>,
    /// Declared shape of the stride-4 feature.
    pub s4_shape: Vec<usize>,
    /// Recorded stride-4 feature values.
    pub s4: Vec<f32>,
    /// Cells whose centre falls inside the box, by closed-form arithmetic.
    pub mask4_shape: Vec<usize>,
    /// Expected mask values from the reference.
    pub mask4: Vec<f32>,
    /// Computed mask values.
    pub mask8_shape: Vec<usize>,
    /// Recorded stride-8 mask feature values.
    pub mask8: Vec<f32>,
    /// Declared shape of the prototype tensor.
    pub proto_shape: Vec<usize>,
    /// Recorded prototype tensor values.
    pub proto: Vec<f32>,
    /// Loss over the full canvas.
    pub coef_shape: Vec<usize>,
    /// Loss over the box region only.
    pub coef: Vec<f32>,
    /// Per-output `max|exec'd harness - untouched reference method|`, both on the same
    /// `float32` `torch` inference-mode path. An identity check, not a tolerance.
    pub reference_identity: BTreeMap<String, f64>,
    /// Per-output `max|value under grad mode - value under inference mode|`: a diagnostic of
    /// float32 kernel dispatch, recorded and reported but never used as a tolerance.
    pub grad_mode_gap: BTreeMap<String, f64>,
    /// The cases, one per box.
    pub boxes: Vec<BoxCase>,
    /// Scalar loss the reference produced.
    pub loss: f64,
    /// Gradient summaries by input tensor name.
    pub input_gradients: BTreeMap<String, Summary>,
    /// Gradient summaries by parameter name.
    pub gradients: BTreeMap<String, Summary>,
}

/// The pinned-reference fixture consumed by [`verify_parity`].
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    /// Recorded values for `s4`.
    pub schema_version: u32,
    #[allow(dead_code)]
    /// Recorded values for `mask4`.
    pub component: String,
    /// Declared shape of the recorded array. (mask8_shape)
    pub reference_sha256: String,
    /// Recorded values for `mask8`.
    pub reference_revision: String,
    /// Declared shape of the recorded array. (proto_shape)
    pub model_sha256: String,
    #[allow(dead_code)]
    /// Declared shape of the recorded array. (coef_shape)
    pub torch_version: String,
    #[allow(dead_code)]
    /// Seed used to generate the case inputs.
    pub seed: u64,
    #[allow(dead_code)]
    /// Numeric type the expectations were recorded at.
    pub dtype: String,
    /// Mask grid resolution, in cells per side.
    pub mask_resolution: usize,
    /// Coefficient grid resolution, in cells per side.
    pub coefficient_resolution: usize,
    /// Number of prototype channels.
    pub prototypes: usize,
    /// The cases, one per box.
    pub parameter_shapes: BTreeMap<String, Vec<usize>>,
    #[allow(dead_code)]
    /// Gradient summaries by input tensor name.
    pub inputs: String,
    #[allow(dead_code)]
    /// The loss definition the expected value follows, recorded because two reasonable definitions disagree in the fourth decimal.
    pub loss_definition: String,
    /// The cases, keyed by name.
    pub cases: BTreeMap<String, Case>,
    /// The exec'd source text and the parameter-swap technique, recorded so the substitution
    /// between "the pinned reference" and "the differentiable harness" is auditable.
    pub adaptations: Vec<serde_json::Value>,
    #[allow(dead_code)]
    /// Fixture schema version. A different value is refused rather than guessed at.
    pub note: String,
}

impl Fixture {
    /// Read and structurally validate a fixture.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let fixture: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        anyhow::ensure!(
            fixture.schema_version == 1,
            "unsupported mask fixture version"
        );
        anyhow::ensure!(
            fixture.reference_revision == "3d7967510c10fcdbca48a6ab325287ce3307d9fb"
                && fixture.reference_sha256
                    == "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62",
            "mask fixture does not come from the pinned reference revision"
        );
        anyhow::ensure!(
            fixture.mask_resolution == MASK_RESOLUTION
                && fixture.coefficient_resolution == COEFFICIENT_RESOLUTION
                && fixture.prototypes == PROTOTYPES,
            "mask fixture declares a different fixed resolution"
        );
        anyhow::ensure!(!fixture.cases.is_empty(), "mask fixture has no cases");
        for (name, case) in &fixture.cases {
            for (label, shape, values) in [
                ("d", &case.d_shape, &case.d),
                ("s4", &case.s4_shape, &case.s4),
                ("mask4", &case.mask4_shape, &case.mask4),
                ("mask8", &case.mask8_shape, &case.mask8),
                ("proto", &case.proto_shape, &case.proto),
                ("coef", &case.coef_shape, &case.coef),
            ] {
                anyhow::ensure!(
                    shape.iter().product::<usize>() == values.len(),
                    "case {name}: {label} disagrees with its declared shape"
                );
                anyhow::ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "case {name}: nonfinite {label}"
                );
            }
            anyhow::ensure!(
                !case.boxes.is_empty(),
                "case {name}: no gold boxes in the fixture"
            );
            for box_case in &case.boxes {
                anyhow::ensure!(
                    box_case.gold.len() == MASK_RESOLUTION * MASK_RESOLUTION
                        && box_case.mask.len() == MASK_RESOLUTION * MASK_RESOLUTION,
                    "case {name} box {}: mask arrays are not 128x128",
                    box_case.name
                );
                anyhow::ensure!(
                    box_case.canvas_box.iter().all(|v| v.is_finite())
                        && box_case.cell.iter().all(|v| *v < COEFFICIENT_RESOLUTION),
                    "case {name} box {}: malformed gold box",
                    box_case.name
                );
            }
        }
        Ok(fixture)
    }
}

/// Full-array parity evidence.
#[derive(Debug, Serialize)]
pub struct Comparison {
    /// Number of elements compared; the whole array, never a sample.
    pub elements: usize,
    /// Worst absolute difference, the binding criterion.
    pub max_absolute: f64,
    /// Mean absolute difference.
    pub mean_absolute: f64,
    /// Worst per-element `|Δ| / max(|reference|, 1e-8)`; diagnostic, unbounded near zero.
    pub max_relative: f64,
    /// L2 distance between the two arrays.
    pub l2_delta: f64,
    /// L2 norm of the reference array, used as the relative denominator.
    pub reference_l2: f64,
    /// Largest absolute value in the reference, used as the relative denominator.
    pub reference_max_absolute: f64,
    /// `max|Δ| / (RELATIVE * reference_max_absolute)`: relative-criterion headroom.
    pub relative_ratio: f64,
    /// Absolute tolerance this comparison was judged against.
    pub absolute_tolerance: f64,
    /// Observed absolute error divided by the allowed absolute error. Above 1.0 is a failure.
    pub absolute_ratio: f64,
    /// SHA-256 of the Rust array's `f32` little-endian bytes.
    pub rust_sha256: String,
    /// SHA-256 of the reference array's `f32` little-endian bytes.
    pub reference_sha256: String,
    /// Whether this comparison met its tolerances. Recorded so a failure stays visible in the evidence rather than only in a log.
    pub passed: bool,
}

fn array_sha256(values: &[f32]) -> String {
    paramend_sha256(
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
}

fn compare(actual: &[f32], expected: &[f32], absolute: f64) -> anyhow::Result<Comparison> {
    anyhow::ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "parity lengths differ: {} vs {}",
        actual.len(),
        expected.len()
    );
    anyhow::ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "nonfinite parity values"
    );
    let mut max_absolute = 0.0f64;
    let mut sum = 0.0f64;
    let mut max_relative = 0.0f64;
    let mut delta_squares = 0.0f64;
    let mut reference_squares = 0.0f64;
    let mut reference_max = 0.0f64;
    for (a, e) in actual.iter().zip(expected) {
        let delta = (*a as f64 - *e as f64).abs();
        max_absolute = max_absolute.max(delta);
        sum += delta;
        delta_squares += delta * delta;
        max_relative = max_relative.max(delta / (*e as f64).abs().max(RELATIVE_FLOOR));
        reference_squares += (*e as f64) * (*e as f64);
        reference_max = reference_max.max((*e as f64).abs());
    }
    let l2_delta = delta_squares.sqrt();
    let reference_l2 = reference_squares.sqrt();
    let relative_ok = l2_delta <= RELATIVE * reference_l2 + NORM_FLOOR;
    let absolute_ok = max_absolute <= absolute;
    Ok(Comparison {
        elements: actual.len(),
        max_absolute,
        mean_absolute: sum / actual.len() as f64,
        max_relative,
        l2_delta,
        reference_l2,
        reference_max_absolute: reference_max,
        relative_ratio: max_absolute / (RELATIVE * reference_max).max(f64::MIN_POSITIVE),
        absolute_tolerance: absolute,
        absolute_ratio: max_absolute / absolute,
        rust_sha256: array_sha256(actual),
        reference_sha256: array_sha256(expected),
        passed: absolute_ok && relative_ok,
    })
}

/// Parameter-gradient parity evidence: a six-entry sample plus full-tensor magnitudes.
#[derive(Debug, Serialize)]
pub struct GradientComparison {
    /// Number of elements compared.
    pub elements: usize,
    /// Largest absolute difference over the sampled entries.
    pub sample_max_absolute: f64,
    /// Mean absolute difference over the sampled entries.
    pub sample_mean_absolute: f64,
    /// L2 distance between the two arrays.
    pub l2: f64,
    /// L2 norm of the reference array, used as the relative denominator.
    pub reference_l2: f64,
    /// L2 distance between the two arrays.
    pub l2_absolute_error: f64,
    /// Largest absolute difference.
    pub max_absolute: f64,
    /// Largest absolute value in the reference, used as the relative denominator.
    pub reference_max_absolute: f64,
    /// Absolute tolerance this comparison was judged against.
    pub absolute_tolerance: f64,
    /// Observed absolute error divided by the allowed absolute error. Above 1.0 is a failure.
    pub absolute_ratio: f64,
    /// Entries of the Rust gradient that are not exactly zero.
    pub nonzero: usize,
    /// Whether this comparison met its tolerances. Recorded so a failure stays visible in the evidence rather than only in a log.
    pub passed: bool,
}

fn compare_gradient(actual: &[f32], expected: &Summary) -> anyhow::Result<GradientComparison> {
    anyhow::ensure!(
        expected.indices.len() == expected.values.len()
            && expected.indices.iter().all(|i| *i < actual.len()),
        "gradient sample indices are invalid"
    );
    anyhow::ensure!(
        actual.iter().all(|v| v.is_finite()) && expected.l2.is_finite(),
        "nonfinite gradient values"
    );
    let sample: Vec<f32> = expected.indices.iter().map(|i| actual[*i]).collect();
    let sample_compare = compare(&sample, &expected.values, PARAMETER_GRADIENT_ABSOLUTE)?;
    let l2 = actual
        .iter()
        .map(|v| (*v as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let max_absolute = actual
        .iter()
        .map(|v| (*v as f64).abs())
        .fold(0.0f64, f64::max);
    if !l2.is_finite() || !max_absolute.is_finite() {
        anyhow::bail!("nonfinite gradient norm");
    }
    let l2_absolute_error = (l2 - expected.l2).abs();
    let norms_ok = l2_absolute_error <= RELATIVE * expected.l2 + NORM_FLOOR
        && (max_absolute - expected.max_abs).abs() <= RELATIVE * expected.max_abs + NORM_FLOOR;
    let nonzero = actual.iter().filter(|v| **v != 0.0).count();
    Ok(GradientComparison {
        elements: actual.len(),
        sample_max_absolute: sample_compare.max_absolute,
        sample_mean_absolute: sample_compare.mean_absolute,
        l2,
        reference_l2: expected.l2,
        l2_absolute_error,
        max_absolute,
        reference_max_absolute: expected.max_abs,
        absolute_tolerance: PARAMETER_GRADIENT_ABSOLUTE,
        absolute_ratio: sample_compare.max_absolute / PARAMETER_GRADIENT_ABSOLUTE,
        nonzero,
        passed: sample_compare.passed && norms_ok,
    })
}

fn values<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> anyhow::Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data: {e:?}"))?
        .to_vec())
}

fn maximum_absolute(actual: &[f32], expected: &[f32]) -> anyhow::Result<f64> {
    anyhow::ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "comparison lengths differ: {} vs {}",
        actual.len(),
        expected.len()
    );
    anyhow::ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "nonfinite comparison"
    );
    Ok(actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (*a as f64 - *e as f64).abs())
        .fold(0.0f64, f64::max))
}

fn rank<const M: usize>(shape: &[usize]) -> anyhow::Result<[usize; M]> {
    shape.try_into().map_err(|_| {
        anyhow::anyhow!(
            "fixture shape {shape:?} has rank {}, expected {M}",
            shape.len()
        )
    })
}

// ----------------------------------------------------------------------------------- controls

/// Deliberately wrong variants of the reference composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WrongVariant {
    /// Exclusive bounds instead of the reference's inclusive `>=`/`<=`.
    ExcludingBounds,
    /// `k / 128` instead of the reference's `(k + 0.5) / 128`.
    ShiftedGrid,
    /// The box extent transposed: `x` tested against rows and `y` against columns.
    TransposedBounds,
    /// The reference's forced centre pixel dropped.
    NoCentreRule,
    /// The coefficient column taken from `(i, j+1)`.
    WrongCell,
}

impl WrongVariant {
    const ALL: [WrongVariant; 5] = [
        WrongVariant::ExcludingBounds,
        WrongVariant::ShiftedGrid,
        WrongVariant::TransposedBounds,
        WrongVariant::NoCentreRule,
        WrongVariant::WrongCell,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::ExcludingBounds => "excluding_bounds",
            Self::ShiftedGrid => "shifted_grid",
            Self::TransposedBounds => "transposed_bounds",
            Self::NoCentreRule => "no_centre_rule",
            Self::WrongCell => "wrong_cell",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::ExcludingBounds => {
                "box extent with exclusive bounds instead of the reference's inclusive test"
            }
            Self::ShiftedGrid => "pixel coordinate k/128 instead of the reference's (k + 0.5)/128",
            Self::TransposedBounds => {
                "box extent transposed: x tested against rows and y against columns"
            }
            Self::NoCentreRule => "the reference's forced centre pixel is not applied",
            Self::WrongCell => {
                "coefficient column from cell (i, j+1) instead of the box's own cell"
            }
        }
    }
}

/// Rasterise a deliberately wrong region, mirroring [`inside_box`]'s arithmetic.
fn wrong_region(canvas_box: [f32; 4], variant: WrongVariant) -> Vec<f32> {
    let [x0, y0, x1, y1] = canvas_box;
    let mut inside = vec![0.0f32; MASK_RESOLUTION * MASK_RESOLUTION];
    let (row_low, row_high, column_low, column_high) = match variant {
        WrongVariant::TransposedBounds => (x0, x1, y0, y1),
        _ => (y0, y1, x0, x1),
    };
    for row in 0..MASK_RESOLUTION {
        let y = match variant {
            WrongVariant::ShiftedGrid => row as f32 / MASK_RESOLUTION as f32,
            _ => grid_coordinate(row),
        };
        let row_ok = match variant {
            WrongVariant::ExcludingBounds => y > row_low && y < row_high,
            _ => y >= row_low && y <= row_high,
        };
        if !row_ok {
            continue;
        }
        for column in 0..MASK_RESOLUTION {
            let x = match variant {
                WrongVariant::ShiftedGrid => column as f32 / MASK_RESOLUTION as f32,
                _ => grid_coordinate(column),
            };
            let column_ok = match variant {
                WrongVariant::ExcludingBounds => x > column_low && x < column_high,
                _ => x >= column_low && x <= column_high,
            };
            if column_ok {
                inside[row * MASK_RESOLUTION + column] = 1.0;
            }
        }
    }
    if variant != WrongVariant::NoCentreRule {
        let centre = centre_pixel(canvas_box);
        inside[centre[0] * MASK_RESOLUTION + centre[1]] = 1.0;
    }
    inside
}

/// The five wrong variants plus a determinism control, measured on the fixture's own gold boxes.
///
/// **Applicability is structural and is decided before any mask is compared.** A variant is
/// scored on a box only if it actually changes the composition's inputs for that box: its
/// rasterised region differs, or its coefficient column differs. A variant that is identical to
/// the reference there (exclusive bounds differ only where a box edge lands exactly on a pixel
/// centre) is reported as inapplicable rather than counted as a pass.
///
/// **The pass criterion is per variant across the whole fixture**: each variant must miss the
/// reference mask by at least [`CONTROL_MINIMUM`] on *at least one* gold box, and must be
/// structurally applicable to at least one. Every per-box measurement is recorded, including the
/// ones below the floor — a small-support box (a degenerate mask is one pixel) bounds the
/// difference a variant can produce regardless of how wrong the variant is, so demanding the
/// floor on *every* box would be a demand on the fixture, not on the port. The aggregate
/// `worst`/`best` per variant is what carries the discriminating-power claim.
fn controls<B: Backend>(
    fixture: &Fixture,
    params: &MaskParams<B>,
) -> anyhow::Result<serde_json::Value> {
    let device: B::Device = Default::default();
    let mut results = serde_json::Map::new();
    let mut determinism_passed = true;
    let mut deltas: BTreeMap<&'static str, Vec<f64>> = WrongVariant::ALL
        .iter()
        .map(|variant| (variant.name(), Vec::new()))
        .collect();
    for (case_name, case) in &fixture.cases {
        let d = Tensor::<B, 4>::from_data(
            TensorData::new(case.d.clone(), rank::<4>(&case.d_shape)?),
            &device,
        );
        let s4 = Tensor::<B, 4>::from_data(
            TensorData::new(case.s4.clone(), rank::<4>(&case.s4_shape)?),
            &device,
        );
        let mask4 = Tensor::<B, 4>::from_data(
            TensorData::new(case.mask4.clone(), rank::<4>(&case.mask4_shape)?),
            &device,
        );
        let mask8 = Tensor::<B, 4>::from_data(
            TensorData::new(case.mask8.clone(), rank::<4>(&case.mask8_shape)?),
            &device,
        );
        let outputs = masks(d, s4, mask4, mask8, params)?;
        for box_case in &case.boxes {
            let composed = instance(
                outputs.proto.clone(),
                outputs.coef.clone(),
                box_case.canvas_box,
                box_case.cell,
            )?;
            let repeat = instance(
                outputs.proto.clone(),
                outputs.coef.clone(),
                box_case.canvas_box,
                box_case.cell,
            )?;
            let identity = maximum_absolute(
                &values(composed.probability.clone())?,
                &values(repeat.probability)?,
            )?;
            let identity_ok = identity == 0.0;
            determinism_passed &= identity_ok;
            let correct_inside = composed.region.inside().to_vec();
            let mut variants = serde_json::Map::new();
            for variant in WrongVariant::ALL {
                let wrong_inside = wrong_region(box_case.canvas_box, variant);
                let cell = if variant == WrongVariant::WrongCell {
                    [
                        box_case.cell[0],
                        (box_case.cell[1] + 1) % COEFFICIENT_RESOLUTION,
                    ]
                } else {
                    box_case.cell
                };
                let wrong = instance(
                    outputs.proto.clone(),
                    outputs.coef.clone(),
                    box_case.canvas_box,
                    cell,
                )?;
                let weight = grid_tensor::<B>(&wrong_inside, &device)?;
                let probability = activation::sigmoid(wrong.logits) * weight;
                let delta = maximum_absolute(&values(probability)?, &box_case.mask)?;
                let structural = maximum_absolute(&wrong_inside, &correct_inside)?;
                let column_delta = maximum_absolute(
                    &values(coefficient_column::<B>(&outputs.coef, box_case.cell)?)?,
                    &values(coefficient_column::<B>(&outputs.coef, cell)?)?,
                )?;
                if structural == 0.0 && column_delta == 0.0 {
                    variants.insert(
                        variant.name().to_owned(),
                        serde_json::json!({
                            "description": variant.description(),
                            "applicable": false,
                            "reason": "this variant is identical to the reference composition \
                                       for this box",
                        }),
                    );
                    continue;
                }
                deltas
                    .get_mut(variant.name())
                    .ok_or_else(|| anyhow::anyhow!("unknown control {}", variant.name()))?
                    .push(delta);
                variants.insert(
                    variant.name().to_owned(),
                    serde_json::json!({
                        "description": variant.description(),
                        "applicable": true,
                        "max_absolute_vs_reference_mask": delta,
                        "above_minimum": delta >= CONTROL_MINIMUM,
                        "minimum": CONTROL_MINIMUM,
                    }),
                );
            }
            results.insert(
                format!("{case_name}/{}", box_case.name),
                serde_json::json!({
                    "inside_cells": box_case.inside_cells,
                    "determinism_max_absolute": identity,
                    "determinism_passed": identity_ok,
                    "variants": variants,
                }),
            );
        }
    }
    let mut per_variant = serde_json::Map::new();
    let mut passed = determinism_passed;
    let mut underpowered: Vec<&str> = Vec::new();
    for (name, measured) in &deltas {
        let worst = measured.iter().copied().fold(0.0f64, f64::max);
        let best = measured.iter().copied().fold(f64::INFINITY, f64::min);
        let above = measured
            .iter()
            .filter(|delta| **delta >= CONTROL_MINIMUM)
            .count();
        let ok = above > 0;
        passed &= ok;
        if measured.is_empty() {
            underpowered.push(name);
        }
        per_variant.insert(
            (*name).to_owned(),
            serde_json::json!({
                "boxes_scored": measured.len(),
                "boxes_above_minimum": above,
                "worst_max_absolute": worst,
                "best_max_absolute": if best.is_finite() { best } else { 0.0 },
                "minimum": CONTROL_MINIMUM,
                "passed": ok,
            }),
        );
    }
    passed &= underpowered.is_empty();
    Ok(serde_json::json!({
        "description": "each plausible mistake must miss the reference mask by at least \
                        CONTROL_MINIMUM on at least one gold box, and recomposing the same \
                        instance must be bit-identical. Per-box measurements below the floor are \
                        reported and are expected wherever the box's support bounds the \
                        difference a variant can produce.",
        "variants": per_variant,
        "underpowered": underpowered,
        "cases": results,
        "minimum": CONTROL_MINIMUM,
        "passed": passed,
    }))
}

/// `C[:, i, j]` as a flat 32-vector, the coefficient column a box selects.
fn coefficient_column<B: Backend>(
    coefficients: &Tensor<B, 4>,
    cell: [usize; 2],
) -> MaskResult<Tensor<B, 1>> {
    Ok(coefficients
        .clone()
        .narrow(2, cell[0], 1)
        .narrow(3, cell[1], 1)
        .reshape([PROTOTYPES]))
}

// ------------------------------------------------------------------------------------ parity

/// Forward and backward parity of the mask pathway against the pinned-reference fixture.
///
/// Every full output array (`P`, `C`, each gold-box logit grid and each gold-box mask), each
/// scalar loss, each IoU/Dice pair with its integer counts, the two input-gradient summaries and
/// every one of the seventeen parameter gradients are compared. The discriminating-power controls
/// run in the same harness.
///
/// `arrays_path`, when given, receives the complete Rust and reference arrays (`P`, `C`, every
/// logit grid and every mask), so the comparison can be re-inspected outside this process. The
/// returned report also carries each pair's element count, full-array statistics and both SHA-256
/// digests, so the report alone proves the comparison covered the whole arrays.
///
/// Returns the machine-readable evidence; the caller decides what to do with `passed`.
pub fn verify_parity(
    fixture_path: &Path,
    checkpoint_path: &Path,
    arrays_path: Option<&Path>,
) -> anyhow::Result<serde_json::Value> {
    use burn::backend::{Autodiff, NdArray};
    type B = Autodiff<NdArray<f32>>;
    /// The inner backend of `B`, i.e. the type a gradient tensor comes back on.
    type IB = NdArray<f32>;
    let started = std::time::Instant::now();
    let fixture = Fixture::load(fixture_path)?;
    anyhow::ensure!(
        paramend_sha256(&std::fs::read(checkpoint_path)?) == fixture.model_sha256,
        "mask checkpoint hash differs from the fixture"
    );
    let declared: BTreeMap<String, Vec<usize>> = parameter_shapes().into_iter().collect();
    anyhow::ensure!(
        declared == fixture.parameter_shapes,
        "fixture parameter shapes differ from the module's exact shapes"
    );
    let device = Default::default();
    let params = MaskParams::<B>::from_checkpoint(checkpoint_path, &device)?;
    let mut cases = serde_json::Map::new();
    let mut arrays = serde_json::Map::new();
    let mut passed = true;
    let mut worst_identity = 0.0f64;

    for (name, case) in &fixture.cases {
        let d = Tensor::<B, 4>::from_data(
            TensorData::new(case.d.clone(), rank::<4>(&case.d_shape)?),
            &device,
        )
        .require_grad();
        let s4 = Tensor::<B, 4>::from_data(
            TensorData::new(case.s4.clone(), rank::<4>(&case.s4_shape)?),
            &device,
        )
        .require_grad();
        let mask4 = Tensor::<B, 4>::from_data(
            TensorData::new(case.mask4.clone(), rank::<4>(&case.mask4_shape)?),
            &device,
        );
        let mask8 = Tensor::<B, 4>::from_data(
            TensorData::new(case.mask8.clone(), rank::<4>(&case.mask8_shape)?),
            &device,
        );
        let outputs = masks(d.clone(), s4.clone(), mask4.clone(), mask8.clone(), &params)?;
        anyhow::ensure!(
            outputs.proto.dims().as_slice() == case.proto_shape.as_slice(),
            "case {name}: P shape {:?} differs from the fixture {:?}",
            outputs.proto.dims(),
            case.proto_shape
        );
        anyhow::ensure!(
            outputs.coef.dims().as_slice() == case.coef_shape.as_slice(),
            "case {name}: C shape {:?} differs from the fixture {:?}",
            outputs.coef.dims(),
            case.coef_shape
        );
        let proto_actual = values(outputs.proto.clone())?;
        let coef_actual = values(outputs.coef.clone())?;
        let proto_compare = compare(&proto_actual, &case.proto, FORWARD_ABSOLUTE)?;
        let coef_compare = compare(&coef_actual, &case.coef, FORWARD_ABSOLUTE)?;
        let mut case_arrays = serde_json::Map::new();
        case_arrays.insert(
            "proto".to_owned(),
            serde_json::json!({"rust": proto_actual, "reference": case.proto}),
        );
        case_arrays.insert(
            "coef".to_owned(),
            serde_json::json!({"rust": coef_actual, "reference": case.coef}),
        );
        let mut box_arrays = serde_json::Map::new();

        let mut boxes = serde_json::Map::new();
        let mut losses: Vec<Tensor<B, 1>> = Vec::new();
        for box_case in &case.boxes {
            let composed = instance(
                outputs.proto.clone(),
                outputs.coef.clone(),
                box_case.canvas_box,
                box_case.cell,
            )?;
            anyhow::ensure!(
                composed.region.centre == box_case.centre,
                "case {name} box {}: centre pixel {:?} differs from the fixture {:?}",
                box_case.name,
                composed.region.centre,
                box_case.centre
            );
            anyhow::ensure!(
                composed.region.cells == box_case.inside_cells,
                "case {name} box {}: inside cells {} differs from the fixture {}",
                box_case.name,
                composed.region.cells,
                box_case.inside_cells
            );
            let logits = values(composed.logits.clone())?;
            let mask = values(composed.probability.clone())?;
            let mask_compare = compare(&mask, &box_case.mask, MASK_ABSOLUTE)?;
            let logits_compare = match &box_case.logits {
                Some(stored) => Some(compare(&logits, stored, LOGIT_ABSOLUTE)?),
                None => None,
            };
            let full = bce_with_logits(composed.logits.clone(), &box_case.gold, None)?;
            let scoped = bce_with_logits(
                composed.logits.clone(),
                &box_case.gold,
                Some(composed.region.inside()),
            )?;
            let full_scalar = full.clone().into_scalar() as f64;
            let scoped_scalar = scoped.clone().into_scalar() as f64;
            let full_error = (full_scalar - box_case.loss_full).abs();
            let scoped_error = (scoped_scalar - box_case.loss_box).abs();
            let metrics = mask_metrics(&mask, &box_case.gold, 0.5)?;
            let metric_error = (metrics.iou - box_case.iou)
                .abs()
                .max((metrics.dice - box_case.dice).abs());
            let counts_match = metrics.intersection == box_case.intersection
                && metrics.union == box_case.union
                && metrics.predicted == box_case.predicted
                && metrics.gold == box_case.gold_cells;
            let box_passed = mask_compare.passed
                && logits_compare
                    .as_ref()
                    .is_none_or(|comparison| comparison.passed)
                && full_error <= LOSS_ABSOLUTE
                && scoped_error <= LOSS_ABSOLUTE
                && metric_error <= RELATIVE
                && counts_match;
            passed &= box_passed;
            box_arrays.insert(
                box_case.name.clone(),
                serde_json::json!({
                    "logits": {"rust": logits, "reference": box_case.logits},
                    "mask": {"rust": mask, "reference": box_case.mask},
                }),
            );
            losses.push(full);
            losses.push(scoped);
            boxes.insert(
                box_case.name.clone(),
                serde_json::json!({
                    "description": box_case.description,
                    "canvas_box": box_case.canvas_box,
                    "cell": box_case.cell,
                    "centre_pixel": composed.region.centre,
                    "inside_cells": composed.region.cells,
                    "mask": mask_compare,
                    "logits": logits_compare,
                    "loss_full": {
                        "rust": full_scalar, "reference": box_case.loss_full,
                        "absolute_error": full_error, "absolute_tolerance": LOSS_ABSOLUTE,
                    },
                    "loss_box": {
                        "rust": scoped_scalar, "reference": box_case.loss_box,
                        "absolute_error": scoped_error, "absolute_tolerance": LOSS_ABSOLUTE,
                    },
                    "metrics": {
                        "rust": metrics,
                        "reference": {
                            "iou": box_case.iou, "dice": box_case.dice,
                            "intersection": box_case.intersection, "union": box_case.union,
                            "predicted": box_case.predicted, "gold": box_case.gold_cells,
                        },
                        "counts_match": counts_match,
                    },
                    "passed": box_passed,
                }),
            );
        }
        case_arrays.insert("boxes".to_owned(), serde_json::Value::Object(box_arrays));
        arrays.insert(name.clone(), serde_json::Value::Object(case_arrays));

        let mut total = losses[0].clone();
        for term in &losses[1..] {
            total = total + term.clone();
        }
        let loss = total.div_scalar(losses.len() as f32);
        let scalar = loss.clone().into_scalar() as f64;
        let loss_error = (scalar - case.loss).abs();
        let grads = loss.backward();
        let input_d = compare_gradient(
            &values(
                d.grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("missing dD"))?,
            )?,
            case.input_gradients
                .get("d")
                .ok_or_else(|| anyhow::anyhow!("fixture has no dD summary"))?,
        )?;
        let input_s4 = compare_gradient(
            &values(
                s4.grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("missing dS4"))?,
            )?,
            case.input_gradients
                .get("s4")
                .ok_or_else(|| anyhow::anyhow!("fixture has no dS4 summary"))?,
        )?;
        let mut parameter_gradients = serde_json::Map::new();
        let mut sparsity: Vec<serde_json::Value> = Vec::new();
        let mut worst = 0.0f64;
        let mut gradients_passed = true;
        // Every gradient is pulled out of `grads` first, then compared: one borrow of the
        // gradient map and one mutable record closure, with no ordering surprise.
        let mut dws: Vec<(String, Option<Tensor<IB, 4>>)> = Vec::new();
        let mut matrices: Vec<(String, Option<Tensor<IB, 2>>)> = Vec::new();
        let mut norms: Vec<(String, Option<Tensor<IB, 1>>)> = Vec::new();
        for (prefix, head) in [("proto", &params.proto), ("coef", &params.coef)] {
            for (index, label) in head_names(prefix).into_iter().enumerate() {
                match index {
                    0 => norms.push((label, head.norm[0].clone().grad(&grads))),
                    1 => norms.push((label, head.norm[1].clone().grad(&grads))),
                    2 => dws.push((label, head.dw[0].clone().grad(&grads))),
                    3 => dws.push((label, head.dw[1].clone().grad(&grads))),
                    4 => matrices.push((label, head.pw[0].clone().grad(&grads))),
                    5 => matrices.push((label, head.pw[1].clone().grad(&grads))),
                    6 => norms.push((label, head.final_norm.clone().grad(&grads))),
                    _ => matrices.push((label, head.kernel.clone().grad(&grads))),
                }
            }
        }
        matrices.push((EDGE_KERNEL.to_owned(), params.edge.clone().grad(&grads)));
        let mut record = |label: &str, actual: Vec<f32>, expected: &Summary| {
            let comparison = compare_gradient(&actual, expected)?;
            worst = worst.max(comparison.sample_max_absolute);
            sparsity.push(serde_json::json!({
                "tensor": label,
                "elements": comparison.elements,
                "nonzero": comparison.nonzero,
            }));
            let ok = comparison.passed;
            parameter_gradients.insert(label.to_owned(), serde_json::to_value(comparison)?);
            gradients_passed &= ok;
            Ok::<(), anyhow::Error>(())
        };
        for (label, gradient) in dws {
            let gradient = gradient.ok_or_else(|| anyhow::anyhow!("missing gradient {label}"))?;
            let expected = case
                .gradients
                .get(&label)
                .ok_or_else(|| anyhow::anyhow!("fixture gradient {label} missing"))?;
            record(&label, values(gradient)?, expected)?;
        }
        for (label, gradient) in matrices {
            let gradient = gradient.ok_or_else(|| anyhow::anyhow!("missing gradient {label}"))?;
            let expected = case
                .gradients
                .get(&label)
                .ok_or_else(|| anyhow::anyhow!("fixture gradient {label} missing"))?;
            record(&label, values(gradient)?, expected)?;
        }
        for (label, gradient) in norms {
            let gradient = gradient.ok_or_else(|| anyhow::anyhow!("missing gradient {label}"))?;
            let expected = case
                .gradients
                .get(&label)
                .ok_or_else(|| anyhow::anyhow!("fixture gradient {label} missing"))?;
            record(&label, values(gradient)?, expected)?;
        }
        anyhow::ensure!(
            case.gradients.len() == parameter_shapes().len(),
            "case {name}: fixture covers {} of {} parameters",
            case.gradients.len(),
            parameter_shapes().len()
        );
        let identity_worst = case
            .reference_identity
            .values()
            .fold(0.0f64, |worst, value| worst.max(*value));
        worst_identity = worst_identity.max(identity_worst);
        let case_passed = proto_compare.passed
            && coef_compare.passed
            && loss_error <= LOSS_ABSOLUTE
            && input_d.passed
            && input_s4.passed
            && gradients_passed
            && identity_worst <= IDENTITY_ABSOLUTE
            && boxes
                .values()
                .all(|value| value["passed"].as_bool() == Some(true));
        passed &= case_passed;
        cases.insert(
            name.clone(),
            serde_json::json!({
                "valid_extent": case.valid_extent,
                "d_shape": case.d_shape,
                "s4_shape": case.s4_shape,
                "proto_shape": case.proto_shape,
                "coef_shape": case.coef_shape,
                "reference_identity": case.reference_identity,
                "grad_mode_gap": case.grad_mode_gap,
                "proto": proto_compare,
                "coef": coef_compare,
                "boxes": boxes,
                "loss": {
                    "rust": scalar, "reference": case.loss, "absolute_error": loss_error,
                    "absolute_tolerance": LOSS_ABSOLUTE,
                    "definition": "mean over boxes of (bce_full + bce_box)/2",
                },
                "input_gradients": {"d": input_d, "s4": input_s4},
                "parameter_gradients": parameter_gradients,
                "parameter_gradient_sparsity": sparsity,
                "worst_parameter_sample_absolute": worst,
                "passed": case_passed,
            }),
        );
    }

    let controls = controls(&fixture, &params)?;
    passed &= controls["passed"].as_bool() == Some(true);
    if let Some(path) = arrays_path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let pending = path.with_extension("pending");
        std::fs::write(
            &pending,
            serde_json::to_vec(&serde_json::Value::Object(arrays))?,
        )?;
        std::fs::rename(&pending, path)?;
    }
    Ok(serde_json::json!({
        "schema_version": 1,
        "component": "Mirage mask / prototype pathway (gold boxes)",
        "generated_by": "crates/paramend/examples/mask_probe.rs",
        "backend": "Burn 0.20.1 Autodiff<NdArray<f32>> F32 CPU",
        "fixture_sha256": paramend_sha256(&std::fs::read(fixture_path)?),
        "checkpoint_sha256": fixture.model_sha256,
        "reference_sha256": fixture.reference_sha256,
        "reference_revision": fixture.reference_revision,
        "mask_resolution": MASK_RESOLUTION,
        "coefficient_resolution": COEFFICIENT_RESOLUTION,
        "prototypes": PROTOTYPES,
        "parameter_count": parameter_shapes().len(),
        "parameter_elements": params.elements(),
        "arrays_file": arrays_path.map(|path| path.display().to_string()),
        "gold_box_scope": "Gold boxes only. The box extent and its centre cell are inputs to \
                           every mask here. No raw detection output is decoded, no confidence \
                           threshold is chosen, no NMS runs, and nothing here is a predicted-box \
                           or end-to-end segmentation claim.",
        "tolerances": {
            "forward_absolute": FORWARD_ABSOLUTE,
            "logit_absolute": LOGIT_ABSOLUTE,
            "mask_absolute": MASK_ABSOLUTE,
            "loss_absolute": LOSS_ABSOLUTE,
            "parameter_gradient_absolute": PARAMETER_GRADIENT_ABSOLUTE,
            "relative": RELATIVE,
            "norm_floor": NORM_FLOOR,
            "identity_absolute": IDENTITY_ABSOLUTE,
            "control_minimum": CONTROL_MINIMUM,
        },
        "cases": cases,
        "controls": controls,
        "adaptations": fixture.adaptations,
        "worst_reference_identity": worst_identity,
        "seconds": started.elapsed().as_secs_f64(),
        "passed": passed,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, NdArray};

    type B = NdArray<f32>;
    type AB = Autodiff<NdArray<f32>>;

    #[test]
    fn reconstructed_logit_teacher_has_closed_form_derivative() -> MaskResult<()> {
        let device = Default::default();
        let mut predicted = vec![0.0f32; 128 * 128];
        let mut target = vec![0.0f32; 128 * 128];
        let mut support = vec![0.0f32; 128 * 128];
        predicted[9] = 3.0;
        predicted[10] = -2.0;
        target[9] = 1.0;
        target[10] = 2.0;
        support[9] = 1.0;
        support[10] = 3.0;
        let predicted = Tensor::<AB, 2>::from_data(TensorData::new(predicted, [128, 128]), &device)
            .require_grad();
        let target =
            Tensor::<AB, 2>::from_data(TensorData::new(target, [128, 128]), &device).require_grad();
        let loss = reconstructed_logit_loss(predicted.clone(), target.clone(), &support)?;
        assert_eq!(loss.clone().into_scalar(), 13.0);
        let gradient = loss.backward();
        let derivative = flat(
            predicted
                .grad(&gradient)
                .ok_or_else(|| MaskError::Fixture("missing teacher derivative".into()))?,
        );
        assert_eq!(derivative[9], 1.0);
        assert_eq!(derivative[10], -6.0);
        assert_eq!(derivative.iter().filter(|v| **v != 0.0).count(), 2);
        assert!(target.grad(&gradient).is_none(), "teacher must be detached");
        // An explicit wrong-sign derivative cannot satisfy the closed form.
        assert!((-derivative[10] - (-6.0f32)).abs() > 1.0);
        Ok(())
    }

    #[test]
    fn reconstructed_logit_teacher_rejects_invalid_support() {
        let device = Default::default();
        let logits = Tensor::<B, 2>::zeros([128, 128], &device);
        assert!(reconstructed_logit_loss(logits.clone(), logits.clone(), &[1.0]).is_err());
        let empty = vec![0.0f32; 128 * 128];
        assert!(reconstructed_logit_loss(logits.clone(), logits.clone(), &empty).is_err());
        let mut negative = vec![1.0f32; 128 * 128];
        negative[7] = -1.0;
        assert!(reconstructed_logit_loss(logits.clone(), logits.clone(), &negative).is_err());
        negative[7] = f32::NAN;
        assert!(reconstructed_logit_loss(logits.clone(), logits, &negative).is_err());
    }

    fn flat<Bk: Backend, const D: usize>(tensor: Tensor<Bk, D>) -> Vec<f32> {
        tensor
            .into_data()
            .as_slice::<f32>()
            .map(<[f32]>::to_vec)
            .unwrap_or_default()
    }

    /// A deterministic small-valued stream, so tests need no checkpoint and no RNG crate.
    fn stream() -> impl FnMut() -> f32 {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.2
        }
    }

    fn draw<F: FnMut() -> f32>(next: &mut F, count: usize) -> Vec<f32> {
        (0..count).map(|_| next()).collect()
    }

    fn head_params<Bk: Backend>(
        next: &mut impl FnMut() -> f32,
        device: &Bk::Device,
        gain: f32,
    ) -> HeadParams<Bk> {
        let dw_shape = [DEPTHWISE_KERNEL, DEPTHWISE_KERNEL, 1, MASK_CHANNELS];
        let pw_shape = [MASK_CHANNELS, MASK_CHANNELS];
        let kernel_shape = [MASK_CHANNELS, PROTOTYPES];
        let tensor4 = |values: Vec<f32>, shape: [usize; 4]| {
            Tensor::<Bk, 4>::from_data(TensorData::new(values, shape), device).require_grad()
        };
        let tensor2 = |values: Vec<f32>, shape: [usize; 2]| {
            Tensor::<Bk, 2>::from_data(TensorData::new(values, shape), device).require_grad()
        };
        let scale = |values: Vec<f32>| {
            let values: Vec<f32> = values.into_iter().map(|value| value + gain).collect();
            Tensor::<Bk, 1>::from_data(TensorData::new(values, [MASK_CHANNELS]), device)
                .require_grad()
        };
        let dw_count = DEPTHWISE_KERNEL * DEPTHWISE_KERNEL * MASK_CHANNELS;
        let pw_count = MASK_CHANNELS * MASK_CHANNELS;
        let kernel_count = MASK_CHANNELS * PROTOTYPES;
        HeadParams {
            norm: [
                scale(draw(next, MASK_CHANNELS)),
                scale(draw(next, MASK_CHANNELS)),
            ],
            dw: [
                tensor4(draw(next, dw_count), dw_shape),
                tensor4(draw(next, dw_count), dw_shape),
            ],
            pw: [
                tensor2(draw(next, pw_count), pw_shape),
                tensor2(draw(next, pw_count), pw_shape),
            ],
            final_norm: scale(draw(next, MASK_CHANNELS)),
            kernel: tensor2(draw(next, kernel_count), kernel_shape),
        }
    }

    fn mask_params<Bk: Backend>(device: &Bk::Device) -> MaskParams<Bk> {
        let mut next = stream();
        MaskParams {
            proto: head_params::<Bk>(&mut next, device, 0.5),
            coef: head_params::<Bk>(&mut next, device, 0.5),
            edge: Tensor::<Bk, 2>::from_data(
                TensorData::new(
                    draw(&mut next, S4_CHANNELS * MASK_CHANNELS),
                    [S4_CHANNELS, MASK_CHANNELS],
                ),
                device,
            )
            .require_grad(),
        }
    }

    fn contract_inputs<Bk: Backend>(
        next: &mut impl FnMut() -> f32,
        device: &Bk::Device,
    ) -> (Tensor<Bk, 4>, Tensor<Bk, 4>, Tensor<Bk, 4>, Tensor<Bk, 4>) {
        let d = Tensor::<Bk, 4>::from_data(
            TensorData::new(
                draw(
                    next,
                    MASK_CHANNELS * COEFFICIENT_RESOLUTION * COEFFICIENT_RESOLUTION,
                ),
                [
                    1,
                    MASK_CHANNELS,
                    COEFFICIENT_RESOLUTION,
                    COEFFICIENT_RESOLUTION,
                ],
            ),
            device,
        );
        let s4 = Tensor::<Bk, 4>::from_data(
            TensorData::new(
                draw(next, S4_CHANNELS * MASK_RESOLUTION * MASK_RESOLUTION),
                [1, S4_CHANNELS, MASK_RESOLUTION, MASK_RESOLUTION],
            ),
            device,
        );
        let mask4 = Tensor::<Bk, 4>::ones([1, 1, MASK_RESOLUTION, MASK_RESOLUTION], device);
        let mask8 = Tensor::<Bk, 4>::ones(
            [1, 1, COEFFICIENT_RESOLUTION, COEFFICIENT_RESOLUTION],
            device,
        );
        (d, s4, mask4, mask8)
    }

    /// A structured gold mask: a disc inside the box, so the loss sees both gold classes.
    fn gold_disc(canvas_box: [f32; 4]) -> Vec<f32> {
        let centre = [
            (canvas_box[0] + canvas_box[2]) / 2.0,
            (canvas_box[1] + canvas_box[3]) / 2.0,
        ];
        let radius = (canvas_box[2] - canvas_box[0]).min(canvas_box[3] - canvas_box[1]) * 0.3;
        let mut gold = vec![0.0f32; MASK_RESOLUTION * MASK_RESOLUTION];
        for row in 0..MASK_RESOLUTION {
            for column in 0..MASK_RESOLUTION {
                let dy = grid_coordinate(row) - centre[1];
                let dx = grid_coordinate(column) - centre[0];
                if (dx * dx + dy * dy).sqrt() <= radius {
                    gold[row * MASK_RESOLUTION + column] = 1.0;
                }
            }
        }
        gold
    }

    #[test]
    fn parameter_table_covers_seventeen_tensors() {
        let shapes = parameter_shapes();
        assert_eq!(shapes.len(), 17);
        let elements: usize = shapes
            .iter()
            .map(|(_, shape)| shape.iter().product::<usize>())
            .sum();
        assert_eq!(elements, 87_296);
        let names: Vec<&str> = shapes.iter().map(|(name, _)| name.as_str()).collect();
        // The reference's naming quirk, pinned: plural `protos`, singular `coef`.
        assert!(names.contains(&"dense/protos/kernel"));
        assert!(names.contains(&"dense/coef/kernel"));
        assert!(!names.contains(&"dense/proto/kernel"));
        assert!(!names.contains(&"dense/coefs/kernel"));
        let kernel = shapes
            .iter()
            .find(|(name, _)| name == PROTO_KERNEL)
            .map(|(_, shape)| shape.clone())
            .unwrap_or_default();
        assert_eq!(kernel, vec![MASK_CHANNELS, PROTOTYPES]);
    }

    #[test]
    fn every_parameter_shape_is_fixed() {
        for (name, shape) in parameter_shapes() {
            match shape.len() {
                1 => assert_eq!(shape, vec![MASK_CHANNELS], "{name}"),
                2 if name == EDGE_KERNEL => {
                    assert_eq!(shape, vec![S4_CHANNELS, MASK_CHANNELS], "{name}");
                }
                2 if name.ends_with("_pw_0/kernel") || name.ends_with("_pw_1/kernel") => {
                    assert_eq!(shape, vec![MASK_CHANNELS, MASK_CHANNELS], "{name}");
                }
                2 => assert_eq!(shape, vec![MASK_CHANNELS, PROTOTYPES], "{name}"),
                4 => assert_eq!(
                    shape,
                    vec![DEPTHWISE_KERNEL, DEPTHWISE_KERNEL, 1, MASK_CHANNELS],
                    "{name}"
                ),
                other => panic!("{name}: unexpected rank {other}"),
            }
        }
    }

    #[test]
    fn masks_reproduce_the_contract_shapes() -> MaskResult<()> {
        let device = Default::default();
        let mut next = stream();
        let params = mask_params::<B>(&device);
        let (d, s4, mask4, mask8) = contract_inputs(&mut next, &device);
        let outputs = masks(d, s4, mask4, mask8, &params)?;
        assert_eq!(outputs.proto.dims(), [1, PROTOTYPES, 128, 128]);
        assert_eq!(outputs.coef.dims(), [1, PROTOTYPES, 64, 64]);
        let proto = flat(outputs.proto);
        assert!(proto.iter().all(|v| v.is_finite()));
        assert!(
            proto.iter().any(|v| *v != proto[0]),
            "P is constant in space"
        );
        Ok(())
    }

    #[test]
    fn masks_reject_a_rescaled_input() -> MaskResult<()> {
        let device = Default::default();
        let mut next = stream();
        let params = mask_params::<B>(&device);
        let (d, s4, mask4, mask8) = contract_inputs(&mut next, &device);
        // A canvas-64 neck output is 8x8, not 64x64: the fixed grid must reject it, not rescale.
        let small = Tensor::<B, 4>::zeros([1, MASK_CHANNELS, 8, 8], &device);
        match masks(small, s4.clone(), mask4.clone(), mask8.clone(), &params) {
            Err(MaskError::Shape { context, .. }) => {
                assert_eq!(context, "mask D (dense neck output)");
            }
            other => panic!("expected a shape error, got {other:?}"),
        }
        // A stride-8 skip handed in place of S4 is rejected too.
        let wrong_s4 = Tensor::<B, 4>::zeros([1, MASK_CHANNELS, 64, 64], &device);
        assert!(masks(d, wrong_s4, mask4, mask8, &params).is_err());
        Ok(())
    }

    #[test]
    fn a_zero_mask_makes_the_prototypes_exactly_zero() -> MaskResult<()> {
        let device = Default::default();
        let mut next = stream();
        let params = mask_params::<B>(&device);
        let (d, s4, _, mask8) = contract_inputs(&mut next, &device);
        let mask4 = Tensor::<B, 4>::zeros([1, 1, MASK_RESOLUTION, MASK_RESOLUTION], &device);
        let outputs = masks(d, s4, mask4, mask8, &params)?;
        assert!(
            flat(outputs.proto).iter().all(|v| *v == 0.0),
            "P is not exactly zero"
        );
        // C is built from D with ms[8] still ones, so it must carry signal.
        assert!(flat(outputs.coef).iter().any(|v| *v != 0.0));
        Ok(())
    }

    #[test]
    fn inside_box_matches_the_reference_rule_for_a_solid_square() -> MaskResult<()> {
        let region = inside_box([0.25, 0.25, 0.75, 0.75])?;
        // (k + 0.5)/128 in [0.25, 0.75] <=> k + 0.5 in [32, 96] <=> k in 32..=95: 64 cells.
        assert_eq!(region.cells, 64 * 64);
        assert_eq!(region.centre, [64, 64]);
        let inside = region.inside();
        assert_eq!(inside[32 * 128 + 32], 1.0);
        assert_eq!(inside[95 * 128 + 95], 1.0);
        assert_eq!(inside[31 * 128 + 64], 0.0, "row 31 is outside the box");
        assert_eq!(inside[96 * 128 + 64], 0.0, "row 96 is outside the box");
        assert_eq!(inside[64 * 128 + 31], 0.0, "column 31 is outside the box");
        assert_eq!(inside[64 * 128 + 96], 0.0, "column 96 is outside the box");
        Ok(())
    }

    #[test]
    fn inside_box_covers_the_whole_grid_at_the_unit_box() -> MaskResult<()> {
        let region = inside_box([0.0, 0.0, 1.0, 1.0])?;
        assert_eq!(region.cells, 128 * 128);
        assert_eq!(region.centre, [64, 64]);
        assert!(region.inside().iter().all(|v| *v == 1.0));
        Ok(())
    }

    #[test]
    fn inside_box_includes_a_bound_exactly_on_a_pixel_centre() -> MaskResult<()> {
        // Rows 40..=88 and columns 32..=96 have their pixel centres exactly on the bounds, which
        // is exactly the case the reference's inclusive `>=`/`<=` decides.
        let at = |index: usize| (index as f32 + 0.5) / 128.0;
        let region = inside_box([at(32), at(40), at(96), at(88)])?;
        assert_eq!(region.cells, 49 * 65);
        assert_eq!(region.centre, [64, 64]);
        let inside = region.inside();
        assert_eq!(inside[40 * 128 + 32], 1.0);
        assert_eq!(inside[39 * 128 + 32], 0.0);
        assert_eq!(inside[88 * 128 + 96], 1.0);
        assert_eq!(inside[89 * 128 + 96], 0.0);
        assert_eq!(inside[64 * 128 + 31], 0.0);
        assert_eq!(inside[64 * 128 + 97], 0.0);
        Ok(())
    }

    #[test]
    fn inside_box_forces_the_centre_pixel_of_a_degenerate_box() -> MaskResult<()> {
        // (k + 0.5)/128 is never exactly 0.5, so the extent test matches nothing and the
        // reference's forced centre pixel is the entire mask.
        let region = inside_box([0.5, 0.5, 0.5, 0.5])?;
        assert_eq!(region.cells, 1);
        assert_eq!(region.centre, [64, 64]);
        let ones: Vec<usize> = region
            .inside()
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.0)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(ones, vec![64 * 128 + 64]);
        // An inverted box (x1 < x0) is empty for the same reason; the centre rule still fires.
        let inverted = inside_box([0.7, 0.3, 0.5, 0.6])?;
        assert_eq!(inverted.cells, 1);
        assert_eq!(inverted.centre, [57, 76]);
        Ok(())
    }

    #[test]
    fn centre_pixel_clamps_and_truncates_like_the_reference() {
        // int(0.59375 * 128) = 76, int(0.8125 * 128) = 104.
        assert_eq!(centre_pixel([0.25, 0.375, 0.75, 0.8125]), [76, 64]);
        // The upper clamp is 127, so a box centred on 1.0 lands on the last pixel.
        assert_eq!(centre_pixel([1.0, 1.0, 1.0, 1.0]), [127, 127]);
        // Truncation, not rounding: 0.2 * 128 = 25.6 -> 25.
        assert_eq!(centre_pixel([0.2, 0.2, 0.2, 0.2]), [25, 25]);
        // A zero-size box at the origin still has a pixel.
        assert_eq!(centre_pixel([0.0, 0.0, 0.0, 0.0]), [0, 0]);
    }

    #[test]
    fn centre_cell_is_the_stride_eight_floored_centre() {
        // A 0.25..0.75 box is centred on 0.5, i.e. cell 32 on a 64 grid.
        assert_eq!(centre_cell([0.25, 0.25, 0.75, 0.75]), [32, 32]);
        // 0.1 * 64 = 6.4 floors to 6: the cell containing the centre.
        assert_eq!(centre_cell([0.0, 0.0, 0.2, 0.2]), [6, 6]);
        // A centre on the last cell clamps to 63, not 64.
        assert_eq!(centre_cell([0.99, 0.99, 1.0, 1.0]), [63, 63]);
        // Nonfinite input cannot produce a cell; it degrades to 0 rather than panicking.
        assert_eq!(centre_cell([f32::NAN, 0.0, 1.0, 1.0]), [32, 0]);
    }

    #[test]
    fn inside_box_rejects_nonfinite_coordinates() {
        assert!(inside_box([f32::NAN, 0.0, 1.0, 1.0]).is_err());
        assert!(inside_box([0.0, 0.0, f32::INFINITY, 1.0]).is_err());
    }

    /// `P` is addressed rows = y, columns = x, and `logit = sum_r C_r(i, j) P_r`.
    #[test]
    fn instance_logits_index_rows_by_y_and_columns_by_x() -> MaskResult<()> {
        let device = Default::default();
        // One prototype carries signal: P[0, row, column] = row + 1000 * column.
        let mut proto_values = vec![0.0f32; PROTOTYPES * 128 * 128];
        for row in 0..MASK_RESOLUTION {
            for column in 0..MASK_RESOLUTION {
                proto_values[row * MASK_RESOLUTION + column] = row as f32 + 1000.0 * column as f32;
            }
        }
        let prototypes = Tensor::<B, 4>::from_data(
            TensorData::new(proto_values, [1, PROTOTYPES, 128, 128]),
            &device,
        );
        // C[0, 7, 5] = 1 and nothing else, so only cell (7, 5) has signal.
        let mut coef_values = vec![0.0f32; PROTOTYPES * 64 * 64];
        coef_values[7 * COEFFICIENT_RESOLUTION + 5] = 1.0;
        let coefficients = Tensor::<B, 4>::from_data(
            TensorData::new(coef_values, [1, PROTOTYPES, 64, 64]),
            &device,
        );
        let composed = instance(
            prototypes.clone(),
            coefficients.clone(),
            [0.0, 0.0, 1.0, 1.0],
            [7, 5],
        )?;
        let logits = flat(composed.logits);
        assert_eq!(logits[0], 0.0);
        assert_eq!(logits[5 * 128 + 7], 5.0 + 7000.0);
        assert_eq!(logits[127 * 128 + 127], 127.0 + 127_000.0);
        // A cell whose coefficient column is all zero gives a constant 0.5 probability inside
        // the box and exactly 0 outside it.
        let other = instance(prototypes, coefficients, [0.0, 0.0, 1.0, 1.0], [0, 0])?;
        assert!(flat(other.logits).iter().all(|v| *v == 0.0));
        let probability = flat(other.probability);
        assert!(probability.iter().all(|v| *v == 0.5));
        Ok(())
    }

    #[test]
    fn instance_rejects_a_cell_outside_the_coefficient_grid() {
        let device = Default::default();
        let prototypes = Tensor::<B, 4>::zeros([1, PROTOTYPES, 128, 128], &device);
        let coefficients = Tensor::<B, 4>::zeros([1, PROTOTYPES, 64, 64], &device);
        assert!(instance(prototypes, coefficients, [0.0, 0.0, 1.0, 1.0], [64, 0]).is_err());
    }

    #[test]
    fn overlapping_instances_stay_separate() -> MaskResult<()> {
        let device = Default::default();
        let mut next = stream();
        let params = mask_params::<B>(&device);
        let (d, s4, mask4, mask8) = contract_inputs(&mut next, &device);
        let outputs = masks(d, s4, mask4, mask8, &params)?;
        let gold_box = [0.25, 0.25, 0.75, 0.75];
        let first = instance(
            outputs.proto.clone(),
            outputs.coef.clone(),
            gold_box,
            [10, 12],
        )?;
        let first_values = flat(first.probability.clone());
        let second = instance(
            outputs.proto.clone(),
            outputs.coef.clone(),
            gold_box,
            [40, 44],
        )?;
        let second_values = flat(second.probability.clone());
        assert_eq!(first.region.inside(), second.region.inside());
        assert_ne!(
            first_values, second_values,
            "two cells with distinct coefficients must not share one mask"
        );
        // Composing the second instance must not disturb the first.
        let repeat = instance(
            outputs.proto.clone(),
            outputs.coef.clone(),
            gold_box,
            [10, 12],
        )?;
        assert_eq!(flat(repeat.probability), first_values);
        // Outside the box both instances are exactly zero: they are clipped, not mixed.
        for index in [0usize, 127, 127 * 128 + 127] {
            assert_eq!(first_values[index], 0.0);
            assert_eq!(second_values[index], 0.0);
        }
        Ok(())
    }

    #[test]
    fn a_degenerate_box_keeps_a_single_pixel_of_signal() -> MaskResult<()> {
        let device = Default::default();
        let mut next = stream();
        let params = mask_params::<B>(&device);
        let (d, s4, mask4, mask8) = contract_inputs(&mut next, &device);
        let outputs = masks(d, s4, mask4, mask8, &params)?;
        let composed = instance(
            outputs.proto.clone(),
            outputs.coef.clone(),
            [0.5, 0.5, 0.5, 0.5],
            [32, 32],
        )?;
        let probability = flat(composed.probability);
        let nonzero: Vec<usize> = probability
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.0)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(nonzero, vec![64 * 128 + 64]);
        let value = probability[64 * 128 + 64];
        assert!(value > 0.0 && value < 1.0, "sigmoid must be interior");
        Ok(())
    }

    #[test]
    fn bce_with_logits_matches_the_closed_form() -> MaskResult<()> {
        let device = Default::default();
        let logits = Tensor::<B, 2>::zeros([MASK_RESOLUTION, MASK_RESOLUTION], &device);
        let ones = vec![1.0f32; MASK_RESOLUTION * MASK_RESOLUTION];
        let zeros = vec![0.0f32; MASK_RESOLUTION * MASK_RESOLUTION];
        // Zero logits: exactly ln 2 per pixel, for either target.
        // A 128x128 reduction in f32 accumulates rounding, hence the 1e-5 band rather than
        // machine epsilon; the exact answer is ln 2.
        for gold in [&ones, &zeros] {
            let full = bce_with_logits(logits.clone(), gold, None)?.into_scalar() as f64;
            assert!((full - std::f64::consts::LN_2).abs() < 1e-5, "got {full}");
        }
        // A box scope that selects one pixel averages that pixel only.
        let mut scope = vec![0.0f32; MASK_RESOLUTION * MASK_RESOLUTION];
        scope[64 * 128 + 64] = 1.0;
        let scoped = bce_with_logits(logits, &ones, Some(&scope))?.into_scalar() as f64;
        assert!((scoped - std::f64::consts::LN_2).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn bce_box_scope_ignores_pixels_outside_the_box() -> MaskResult<()> {
        let device = Default::default();
        let region = inside_box([0.25, 0.25, 0.75, 0.75])?;
        let mut logits = vec![0.0f32; MASK_RESOLUTION * MASK_RESOLUTION];
        // A huge negative logit outside the box must not move the box-scoped loss at all: with a
        // positive target, `-log_sigmoid(-100) = 100` is the term such an outlier contributes.
        logits[0] = -100.0;
        let logits = Tensor::<B, 2>::from_data(TensorData::new(logits, [128, 128]), &device);
        let gold = vec![1.0f32; MASK_RESOLUTION * MASK_RESOLUTION];
        let full = bce_with_logits(logits.clone(), &gold, None)?.into_scalar() as f64;
        let scoped = bce_with_logits(logits, &gold, Some(region.inside()))?.into_scalar() as f64;
        assert!(
            (scoped - std::f64::consts::LN_2).abs() < 1e-5,
            "got {scoped}"
        );
        assert!(full > scoped, "the outlier must affect the full variant");
        // An empty scope is rejected rather than producing NaN.
        let empty = vec![0.0f32; MASK_RESOLUTION * MASK_RESOLUTION];
        assert!(
            bce_with_logits(
                Tensor::<B, 2>::zeros([128, 128], &device),
                &gold,
                Some(&empty)
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn mask_metrics_have_known_answers() -> MaskResult<()> {
        let mut gold = vec![0.0f32; 128 * 128];
        for row in 0..10 {
            for column in 0..10 {
                gold[row * 128 + column] = 1.0;
            }
        }
        let perfect = mask_metrics(&gold, &gold, 0.5)?;
        assert_eq!(perfect.intersection, 100);
        assert_eq!(perfect.union, 100);
        assert_eq!(perfect.iou, 1.0);
        assert_eq!(perfect.dice, 1.0);

        // A 10x20 prediction against 10x10 gold: intersection 100, union 200.
        let mut half = vec![0.0f32; 128 * 128];
        for row in 0..10 {
            for column in 0..20 {
                half[row * 128 + column] = 1.0;
            }
        }
        let partial = mask_metrics(&half, &gold, 0.5)?;
        assert_eq!(partial.intersection, 100);
        assert_eq!(partial.union, 200);
        assert_eq!(partial.predicted, 200);
        assert_eq!(partial.gold, 100);
        assert!((partial.iou - 0.5).abs() < 1e-12);
        assert!((partial.dice - 2.0 / 3.0).abs() < 1e-12);

        let empty = vec![0.0f32; 128 * 128];
        let disjoint = mask_metrics(&empty, &gold, 0.5)?;
        assert_eq!(disjoint.iou, 0.0);
        assert_eq!(disjoint.dice, 0.0);
        let both_empty = mask_metrics(&empty, &empty, 0.5)?;
        assert_eq!(both_empty.iou, 1.0);
        assert_eq!(both_empty.dice, 1.0);
        // The threshold is a declared selection parameter: 0.9 excludes a 0.6 prediction.
        let below = vec![0.6f32; 128 * 128];
        assert_eq!(mask_metrics(&below, &gold, 0.9)?.predicted, 0);
        assert_eq!(mask_metrics(&below, &gold, 0.5)?.predicted, 128 * 128);
        Ok(())
    }

    /// The gradient claim, at a spatial extent small enough to stay inside a unit test: the loss
    /// reaches every kind of mask parameter, finitely, with nonzero entries.
    ///
    /// The same graph at the contract's 128 grid is what `verify_parity` runs, with all seventeen
    /// parameter gradients compared against the reference; this test proves the property cheaply
    /// on every path (`edge`, both residual blocks, both norms, both kernels).
    #[test]
    fn mask_loss_reaches_proto_coef_and_edge() -> MaskResult<()> {
        let device = Default::default();
        let mut next = stream();
        let params = mask_params::<AB>(&device);
        // A 16x16 mask grid and an 8x8 coefficient grid: the same 2:1 relationship as 128:64.
        let side = 16usize;
        let d = Tensor::<AB, 4>::from_data(
            TensorData::new(
                draw(&mut next, MASK_CHANNELS * 8 * 8),
                [1, MASK_CHANNELS, 8, 8],
            ),
            &device,
        );
        let s4 = Tensor::<AB, 4>::from_data(
            TensorData::new(
                draw(&mut next, S4_CHANNELS * side * side),
                [1, S4_CHANNELS, side, side],
            ),
            &device,
        );
        let mask4 = Tensor::<AB, 4>::ones([1, 1, side, side], &device);
        let mask8 = Tensor::<AB, 4>::ones([1, 1, 8, 8], &device);
        // The exact `masks` stages at the reduced extent (the public `masks` asserts 128/64).
        let edge = neck_pw(s4, params.edge.clone())?;
        let up = mask4.clone() * (nearest_upsample(d.clone(), 2)? + edge);
        let proto = head(up, &params.proto, mask4)?;
        let coef = head(d, &params.coef, mask8)?;
        // Composition and a BCE-with-logits loss, both at the reduced extent.
        let column = coef.narrow(2, 3, 1).narrow(3, 5, 1);
        let logits: Tensor<AB, 2> = (proto * column).sum_dim(1).reshape([side, side]);
        let mut target = vec![0.0f32; side * side];
        for row in 4..12 {
            for column in 4..12 {
                target[row * side + column] = 1.0;
            }
        }
        let target = Tensor::<AB, 2>::from_data(TensorData::new(target, [side, side]), &device);
        let terms =
            target.clone().neg().add_scalar(1.0) * logits.clone() - activation::log_sigmoid(logits);
        let loss = terms.sum().div_scalar((side * side) as f32);
        let scalar = loss.clone().into_scalar() as f32;
        assert!(scalar.is_finite() && scalar > 0.0, "loss {scalar}");
        let grads = loss.backward();

        let mut checked = 0usize;
        let mut check4 = |label: &str, tensor: Tensor<AB, 4>| {
            let gradient = tensor
                .grad(&grads)
                .unwrap_or_else(|| panic!("missing gradient {label}"));
            let values = flat(gradient);
            assert!(values.iter().all(|v| v.is_finite()), "{label} nonfinite");
            assert!(
                values.iter().any(|v| *v != 0.0),
                "{label} gradient has no nonzero entry"
            );
            checked += 1;
        };
        check4("proto/dw_0", params.proto.dw[0].clone());
        check4("proto/dw_1", params.proto.dw[1].clone());
        check4("coef/dw_0", params.coef.dw[0].clone());
        check4("coef/dw_1", params.coef.dw[1].clone());
        let mut check2 = |label: &str, tensor: Tensor<AB, 2>| {
            let gradient = tensor
                .grad(&grads)
                .unwrap_or_else(|| panic!("missing gradient {label}"));
            let values = flat(gradient);
            assert!(values.iter().all(|v| v.is_finite()), "{label} nonfinite");
            assert!(
                values.iter().any(|v| *v != 0.0),
                "{label} gradient has no nonzero entry"
            );
            checked += 1;
        };
        check2("proto/pw_0", params.proto.pw[0].clone());
        check2("proto/pw_1", params.proto.pw[1].clone());
        check2("proto/kernel", params.proto.kernel.clone());
        check2("coef/pw_0", params.coef.pw[0].clone());
        check2("coef/pw_1", params.coef.pw[1].clone());
        check2("coef/kernel", params.coef.kernel.clone());
        check2("edge", params.edge.clone());
        let mut check1 = |label: &str, tensor: Tensor<AB, 1>| {
            let gradient = tensor
                .grad(&grads)
                .unwrap_or_else(|| panic!("missing gradient {label}"));
            let values = flat(gradient);
            assert!(values.iter().all(|v| v.is_finite()), "{label} nonfinite");
            assert!(
                values.iter().any(|v| *v != 0.0),
                "{label} gradient has no nonzero entry"
            );
            checked += 1;
        };
        check1("proto/norm_0", params.proto.norm[0].clone());
        check1("proto/norm_1", params.proto.norm[1].clone());
        check1("proto/final_norm", params.proto.final_norm.clone());
        check1("coef/norm_0", params.coef.norm[0].clone());
        check1("coef/norm_1", params.coef.norm[1].clone());
        check1("coef/final_norm", params.coef.final_norm.clone());
        assert_eq!(checked, 17, "not every mask tensor was checked");
        Ok(())
    }

    /// The prototype tensor receives gradient through the composition and the loss even when only
    /// one coefficient column is nonzero: the two sides of `einsum("r,rhw->hw", C, P)` are
    /// attached independently and neither is detached.
    #[test]
    fn the_composition_backpropagates_into_the_prototypes() -> MaskResult<()> {
        let device = Default::default();
        let mut next = stream();
        let proto = Tensor::<AB, 4>::from_data(
            TensorData::new(
                draw(&mut next, PROTOTYPES * MASK_RESOLUTION * MASK_RESOLUTION),
                [1, PROTOTYPES, MASK_RESOLUTION, MASK_RESOLUTION],
            ),
            &device,
        )
        .require_grad();
        // One nonzero coefficient column: P is reachable only through cell (32, 32) of C.
        let mut coefficient_values = vec![0.0f32; PROTOTYPES * 64 * 64];
        for prototype in 0..PROTOTYPES {
            coefficient_values[prototype * 64 * 64 + 32 * 64 + 32] = 0.1 * (prototype as f32 + 1.0);
        }
        let coefficients = Tensor::<AB, 4>::from_data(
            TensorData::new(coefficient_values, [1, PROTOTYPES, 64, 64]),
            &device,
        )
        .require_grad();
        let gold_box = [0.25, 0.25, 0.75, 0.75];
        let composed = instance(proto.clone(), coefficients.clone(), gold_box, [32, 32])?;
        let gold = gold_disc(gold_box);
        assert!(gold.iter().any(|v| *v != 0.0), "gold disc is empty");
        let loss = bce_with_logits(composed.logits, &gold, None)?;
        let grads = loss.backward();
        for (label, tensor) in [("P", proto), ("C", coefficients)] {
            let gradient = tensor
                .grad(&grads)
                .unwrap_or_else(|| panic!("missing gradient for {label}"));
            let values = flat(gradient);
            assert!(values.iter().all(|v| v.is_finite()), "{label} nonfinite");
            assert!(
                values.iter().any(|v| *v != 0.0),
                "{label} received no gradient"
            );
        }
        Ok(())
    }
}
