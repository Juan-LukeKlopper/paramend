//! Model-independent optimizers, learning-rate schedules and parameter groups.
//!
//! Nothing here knows about Burn, SQLite, the CLI, the experiment manager or OMP-RQ. A step is
//! a numeric function of three things only:
//!
//! * a **parameter map** — name -> [`FlatTensor`], the values that will be replaced,
//! * a **gradient map** — name -> [`FlatTensor`], the loss gradient of each parameter,
//! * a **step index** and a [`Scheduler`], which together determine the learning rate.
//!
//! A caller converts its tensors to and from [`FlatTensor`] (row-major `f32` values plus a
//! shape); that bridge is one `into_data`/`TensorData::new` pair on each side and is the only
//! thing model code has to supply.
//!
//! # Numeric policy
//!
//! Parameters and optimizer slots are stored as `f32`, matching the model dtype, so Adam state
//! is `2x` the parameter size. Every arithmetic operation of a rule is evaluated in `f64` and
//! rounded back to `f32` **once per stored value**, in the order the formula below writes it.
//! That order is part of the contract: the analytic tests compare exact values, and resume
//! equality depends on it.
//!
//! # Update rules
//!
//! Let `t` be the 1-based index of the update being performed (`t = step + 1`, where `step` is
//! the number of updates already completed, i.e. the value a checkpoint carries), `lr` the
//! effective learning rate `group.learning_rate * schedule.factor(step)`, `λ` the group's weight
//! decay, `g` the gradient **after clipping** (see below) and `θ` the parameter.
//!
//! [`Sgd`]
//!
//! ```text
//! g~ = g + λ·θ                    (weight decay is a coupled L2 penalty)
//! θ' = θ − lr·g~
//! ```
//!
//! [`SgdMomentum`], with buffer `b₀ = 0` and momentum `μ`:
//!
//! ```text
//! g~  = g + λ·θ
//! b'  = μ·b + g~                  (no dampening, and no first-step special case)
//! θ'  = θ − lr·b'
//! ```
//!
//! Because `b₀ = 0`, the first momentum step is exactly the plain SGD step; that identity is
//! asserted by `sgd_momentum_first_step_matches_plain_sgd`.
//!
//! [`Adam`] (Kingma & Ba, 2015, algorithm 1) with `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8` by
//! default, all readable, all settable and all recorded in [`OptimizerState`]:
//!
//! ```text
//! g~  = g + λ·θ                   (coupled L2, as in torch.optim.Adam(weight_decay=λ))
//! m'  = β₁·m + (1−β₁)·g~
//! v'  = β₂·v + (1−β₂)·g~²
//! m^  = m' / (1−β₁ᵗ)              (bias correction, t counted from 1)
//! v^  = v' / (1−β₂ᵗ)
//! θ'  = θ − lr·m^ / (√v^ + ε)
//! ```
//!
//! [`AdamW`] (Loshchilov & Hutter, 2019, decoupled weight decay):
//!
//! ```text
//! m'  = β₁·m + (1−β₁)·g           (no λ in the gradient)
//! v'  = β₂·v + (1−β₂)·g²
//! m^  = m' / (1−β₁ᵗ)
//! v^  = v' / (1−β₂ᵗ)
//! θ'  = θ − lr·( λ·θ + m^ / (√v^ + ε) )
//! ```
//!
//! The difference from [`Adam`] is not cosmetic. In [`Adam`] the decay term is a gradient and is
//! therefore divided by `√v^ + ε`; in [`AdamW`] the decay is subtracted from the parameter
//! directly, so its magnitude is `lr·λ·|θ|` **independent of the second moment**. Folding
//! `λ·θ` into the gradient while calling the result AdamW is the classic bug; tests
//! `adamw_zero_gradient_decays_while_adam_zero_gradient_does_not` and
//! `coupled_l2_decay_differs_from_decoupled_decay_under_a_small_gradient` measure both forms and
//! prove they differ.
//!
//! `ε` is added **outside** the square root and is never defaulted anywhere except
//! [`DEFAULT_EPSILON`], which is written into every serialized state. There is no second, hidden
//! epsilon anywhere in this module.
//!
//! # Clipping order
//!
//! Per-tensor clipping and global-norm clipping are separate controls, applied by
//! [`clip_gradients`] in this order and never conflated:
//!
//! 1. each gradient tensor is scaled to at most its group's
//!    [`ClipConfig::per_tensor_norm`] (`scale_i = min(1, c_i / ‖g_i‖)`);
//! 2. the **global** norm `N = sqrt(Σ_i ‖g_i·scale_i‖²)` is computed over **every** tensor in
//!    the step, and all tensors are scaled by `min(1, C / N)`.
//!
//! A per-tensor implementation of the global limit is a different operator: two tensors with
//! norm 0.9 each are left untouched by a per-tensor limit of 1.0 but clipped by a global limit
//! of 1.0, because their joint norm is 1.27. Test `global_clip_is_not_per_tensor_clipping` pins
//! that. The clipped gradient is written back as `f32` (one rounding, the parameter dtype), so
//! the rule sees exactly the numbers a report describes.
//!
//! # Schedules
//!
//! A [`Scheduler`] is a **pure function of the step index**: it holds no cursor, no mutable
//! state and no memory of the last call. `factor(step)` therefore returns the same number
//! whether it is called once, called out of order, called twice, or recomputed in a fresh
//! process after a checkpoint restore. The only scheduler "state" a checkpoint needs is the
//! definition itself plus the update step it is combined with.
//!
//! `step` is always the number of updates **already completed**, so the first update of a run
//! evaluates the schedule at step 0.
//!
//! | `Scheduler` | `factor(step)` |
//! |---|---|
//! | `Constant` | `1` |
//! | `LinearWarmup { warmup_steps: W, after }` | `(step+1)/W` for `step < W`, else `after.factor(step − W)` |
//! | `CosineDecay { total_steps: T, min_ratio: r }` | `r + (1−r)·(1+cos(π·min(step,T)/T))/2` |
//! | `StepDecay { step_size: S, gamma: γ }` | `γ^(step / S)` (integer division) |
//!
//! `LinearWarmup` reaches `1` on its last warmup step (`step = W−1`) and hands step `W` to the
//! inner schedule at its own step 0, which is also `1` for every schedule in this module, so the
//! composed curve is continuous at the hand-over.
//!
//! # Fail-closed behaviour
//!
//! [`ParameterUpdate::step`] returns [`OptimResult<UpdateReport>`] rather than a bare report.
//! The frozen sketch in the frozen contract §4 writes `-> UpdateReport`; a fallible step
//! is required instead because this crate forbids panicking (`unwrap_used`, `expect_used` are
//! `deny`d) and because a missing, non-finite or mis-shaped gradient must not become a silently
//! dead parameter. Every validation runs before any parameter is written, so a refused step
//! leaves the parameters exactly as they were.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A parameter map: name -> values, in name order.
pub type ParamMap = BTreeMap<String, FlatTensor>;
/// A gradient map: name -> values, in name order. Must cover the parameter map exactly.
pub type GradMap = BTreeMap<String, FlatTensor>;

/// Typed failure of an optimizer, a schedule or a serialized optimizer state.
///
/// Every arm is a refused step, never a partially written one.
#[derive(Debug, thiserror::Error)]
pub enum OptimError {
    /// A parameter or gradient is unusable.
    #[error("optimizer tensor `{name}`: {problem}")]
    Tensor {
        /// Checkpoint name of the offending tensor.
        name: String,
        /// What is wrong with it.
        problem: String,
    },
    /// The optimizer, group or schedule configuration is not usable.
    #[error("optimizer configuration: {0}")]
    Configuration(String),
    /// A serialized state does not match the optimizer that is loading it.
    #[error("optimizer state: {0}")]
    State(String),
}

/// Result of an optimizer operation.
pub type OptimResult<T> = std::result::Result<T, OptimError>;

/// A rank-agnostic float tensor by value: shape plus row-major values.
///
/// `shape` is carried only for validation and for state round-tripping; every rule in this
/// module is elementwise and never reshapes. A hand-built tensor whose `shape` and `values`
/// disagree, or that carries a non-finite value, is a typed error at the next step rather than a
/// panic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlatTensor {
    /// Row-major extent of `values`.
    pub shape: Vec<usize>,
    /// Values in row-major order.
    pub values: Vec<f32>,
}

impl FlatTensor {
    /// A tensor from a shape and its values; rejects a length that does not match the shape.
    pub fn new(shape: Vec<usize>, values: Vec<f32>) -> OptimResult<Self> {
        let expected: usize = shape.iter().product();
        if shape.is_empty() || expected != values.len() {
            return Err(OptimError::Configuration(format!(
                "tensor shape {shape:?} needs {expected} values, found {}",
                values.len()
            )));
        }
        Ok(Self { shape, values })
    }

    /// A rank-1 tensor holding `values`.
    pub fn vector(values: Vec<f32>) -> Self {
        Self {
            shape: vec![values.len()],
            values,
        }
    }

    /// A zero tensor of the given shape.
    pub fn zeros(shape: Vec<usize>) -> OptimResult<Self> {
        let count: usize = shape.iter().product();
        Self::new(shape, vec![0.0; count])
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.values.len()
    }

    /// L2 norm of the values, accumulated in `f64`.
    pub fn l2_norm(&self) -> f64 {
        l2(&self.values)
    }

    /// This tensor scaled by `factor`, evaluated in `f64` and stored as `f32`.
    pub fn scaled(&self, factor: f64) -> Self {
        Self {
            shape: self.shape.clone(),
            values: self
                .values
                .iter()
                .map(|v| (f64::from(*v) * factor) as f32)
                .collect(),
        }
    }

    /// Reject a tensor whose shape and values disagree or that carries a non-finite value.
    fn validate(&self, name: &str, role: &str) -> OptimResult<()> {
        let expected: usize = self.shape.iter().product();
        if self.shape.is_empty() || expected != self.values.len() {
            return Err(OptimError::Tensor {
                name: name.to_owned(),
                problem: format!(
                    "{role} shape {:?} needs {expected} values, found {}",
                    self.shape,
                    self.values.len()
                ),
            });
        }
        if let Some(index) = self.values.iter().position(|v| !v.is_finite()) {
            return Err(OptimError::Tensor {
                name: name.to_owned(),
                problem: format!("non-finite {role} value at index {index}"),
            });
        }
        Ok(())
    }
}

/// `sqrt(Σ v²)`, accumulated in `f64`.
fn l2(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
}

/// Gradient clipping limits. `None` disables that limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipConfig {
    /// Maximum L2 norm over the **whole** gradient set of the step.
    pub global_norm: Option<f64>,
    /// Maximum L2 norm of a single gradient tensor.
    pub per_tensor_norm: Option<f64>,
}

impl ClipConfig {
    /// No clipping.
    pub fn none() -> Self {
        Self::default()
    }

    /// Global-norm clipping only.
    pub fn global(limit: f64) -> Self {
        Self {
            global_norm: Some(limit),
            per_tensor_norm: None,
        }
    }

    /// Per-tensor clipping only.
    pub fn per_tensor(limit: f64) -> Self {
        Self {
            global_norm: None,
            per_tensor_norm: Some(limit),
        }
    }

    fn validate(&self) -> OptimResult<()> {
        for (label, limit) in [
            ("global_norm", self.global_norm),
            ("per_tensor_norm", self.per_tensor_norm),
        ] {
            if let Some(limit) = limit
                && !(limit.is_finite() && limit > 0.0)
            {
                return Err(OptimError::Configuration(format!(
                    "clip {label} must be finite and positive, found {limit}"
                )));
            }
        }
        Ok(())
    }
}

/// One parameter group: learning rate, weight decay, clipping and membership.
///
/// Membership is prefix-based and **first match wins** in declaration order, the same rule
/// [`crate::encoder::TrainableGroups`] uses. A prefix of `""` matches every parameter, so one
/// [`GroupConfig::all`] group is the "one group for everything" configuration. A parameter that
/// matches no group is a typed error, never a silent skip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupConfig {
    /// Group label, reported per step and used as the key of the learning-rate map.
    pub name: String,
    /// Base learning rate, multiplied by the schedule factor.
    pub learning_rate: f64,
    /// Weight decay `λ`: coupled L2 for [`Sgd`], [`SgdMomentum`] and [`Adam`]; decoupled for
    /// [`AdamW`].
    pub weight_decay: f64,
    /// Gradient clipping for the members of this group.
    pub clip: ClipConfig,
    /// Name prefixes that select the members; first match wins across groups.
    pub prefixes: Vec<String>,
}

impl GroupConfig {
    /// One group that matches every parameter.
    pub fn all(learning_rate: f64) -> Self {
        Self {
            name: "all".to_owned(),
            learning_rate,
            weight_decay: 0.0,
            clip: ClipConfig::none(),
            prefixes: vec![String::new()],
        }
    }

    /// A named group selecting `prefixes`.
    pub fn new(name: &str, learning_rate: f64, prefixes: &[&str]) -> Self {
        Self {
            name: name.to_owned(),
            learning_rate,
            weight_decay: 0.0,
            clip: ClipConfig::none(),
            prefixes: prefixes.iter().map(|p| (*p).to_owned()).collect(),
        }
    }

    /// Set the weight decay.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Set the clipping limits.
    pub fn with_clip(mut self, clip: ClipConfig) -> Self {
        self.clip = clip;
        self
    }

    /// Does this group own `name`?
    pub fn matches(&self, name: &str) -> bool {
        self.prefixes
            .iter()
            .any(|prefix| name.starts_with(prefix.as_str()))
    }

    fn validate(&self) -> OptimResult<()> {
        if !(self.learning_rate.is_finite() && self.learning_rate >= 0.0) {
            return Err(OptimError::Configuration(format!(
                "group `{}` learning rate must be finite and non-negative, found {}",
                self.name, self.learning_rate
            )));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(OptimError::Configuration(format!(
                "group `{}` weight decay must be finite and non-negative, found {}",
                self.name, self.weight_decay
            )));
        }
        if self.prefixes.is_empty() {
            return Err(OptimError::Configuration(format!(
                "group `{}` selects nothing: its prefix list is empty",
                self.name
            )));
        }
        self.clip.validate()
    }
}

/// First group, in declaration order, that owns `name`.
pub fn group_of<'a>(groups: &'a [GroupConfig], name: &str) -> OptimResult<&'a GroupConfig> {
    groups
        .iter()
        .find(|group| group.matches(name))
        .ok_or_else(|| {
            OptimError::Configuration(format!("parameter `{name}` matches no parameter group"))
        })
}

/// The result of [`clip_gradients`]: the clipped map plus the numbers that justify it.
#[derive(Clone, Debug, PartialEq)]
pub struct ClippedGradients {
    /// The gradient map after per-tensor and global scaling, stored as `f32`.
    pub grads: GradMap,
    /// Joint L2 norm over the whole set, before any clipping.
    pub global_norm_before: f64,
    /// Joint L2 norm over the whole set, measured on the clipped values.
    pub global_norm_after: f64,
    /// Coefficient the global limit applied to every tensor (`1` when it did not fire).
    pub global_scale: f64,
    /// Total coefficient applied to each tensor, the per-tensor limit included.
    pub tensor_scales: BTreeMap<String, f64>,
}

/// Clip a gradient map: per-tensor limits first, then **one** global coefficient.
///
/// The global norm is computed over every tensor in the set, after the per-tensor limits have
/// been applied, and a single coefficient is applied to all of them, so the direction of the
/// joint gradient is preserved exactly and `global_norm_after <= limit` up to `f32` rounding.
/// The global limit is the smallest one declared by any group, because clipping is a property of
/// the step rather than of a group; `None` when no group declares one.
pub fn clip_gradients(grads: &GradMap, groups: &[GroupConfig]) -> OptimResult<ClippedGradients> {
    if groups.is_empty() {
        return Err(OptimError::Configuration(
            "gradient clipping needs at least one parameter group".to_owned(),
        ));
    }
    for group in groups {
        group.validate()?;
    }
    let mut per_tensor = BTreeMap::new();
    let mut joint = 0.0f64;
    let mut before = 0.0f64;
    for (name, grad) in grads {
        grad.validate(name, "gradient")?;
        let group = group_of(groups, name)?;
        let norm = grad.l2_norm();
        before += norm * norm;
        let scale = match group.clip.per_tensor_norm {
            Some(limit) if norm > limit => limit / norm,
            _ => 1.0,
        };
        joint += (norm * scale) * (norm * scale);
        per_tensor.insert(name.clone(), scale);
    }
    let joint_norm = joint.sqrt();
    let declared = groups
        .iter()
        .filter_map(|group| group.clip.global_norm)
        .fold(f64::INFINITY, f64::min);
    let global_scale = if declared.is_finite() && joint_norm > declared && joint_norm > 0.0 {
        declared / joint_norm
    } else {
        1.0
    };
    let mut clipped: GradMap = BTreeMap::new();
    let mut tensor_scales = BTreeMap::new();
    for (name, grad) in grads {
        let scale = per_tensor[name] * global_scale;
        clipped.insert(name.clone(), grad.scaled(scale));
        tensor_scales.insert(name.clone(), scale);
    }
    let after = clipped
        .values()
        .map(|grad| grad.l2_norm().powi(2))
        .sum::<f64>()
        .sqrt();
    Ok(ClippedGradients {
        grads: clipped,
        global_norm_before: before.sqrt(),
        global_norm_after: after,
        global_scale,
        tensor_scales,
    })
}

/// A step-indexed, pure learning-rate schedule.
///
/// `factor(step)` depends on `step` and on the schedule's own definition and on nothing else, so
/// it can be recomputed identically in a fresh process after a restore. `step` is the number of
/// updates already completed: the first update of a run evaluates `factor(0)`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum Scheduler {
    /// `factor = 1` at every step. The default, so an absent schedule is a flat one.
    #[default]
    Constant,
    /// Linear ramp `(step+1)/W` over the first `W` steps, then `after` on the post-warmup step.
    LinearWarmup {
        /// Number of warmup steps, at least 1.
        warmup_steps: u64,
        /// Schedule used once the warmup has finished.
        after: Box<Scheduler>,
    },
    /// Cosine decay from `1` at step 0 to `min_ratio` at `total_steps`, then clamped.
    CosineDecay {
        /// Length of the decay, at least 1.
        total_steps: u64,
        /// Floor of the curve, in `[0, 1]`.
        min_ratio: f64,
    },
    /// Multiply by `gamma` every `step_size` steps.
    StepDecay {
        /// Steps between decays, at least 1.
        step_size: u64,
        /// Multiplicative decay per interval, positive and finite.
        gamma: f64,
    },
}

impl Scheduler {
    /// The multiplicative factor at `step`. Pure: no state is read or written.
    pub fn factor(&self, step: u64) -> f64 {
        match self {
            Self::Constant => 1.0,
            Self::LinearWarmup {
                warmup_steps,
                after,
            } => {
                if step < *warmup_steps {
                    (step + 1) as f64 / *warmup_steps as f64
                } else {
                    // The inner schedule starts at its own step 0 on the hand-over step, which
                    // keeps `LinearWarmup { after: Constant }` flat at 1 from then on.
                    after.factor(step - warmup_steps)
                }
            }
            Self::CosineDecay {
                total_steps,
                min_ratio,
            } => {
                let clamped = step.min(*total_steps) as f64;
                let total = *total_steps as f64;
                let progress = if total > 0.0 { clamped / total } else { 1.0 };
                min_ratio
                    + (1.0 - min_ratio) * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos())
            }
            Self::StepDecay { step_size, gamma } => {
                let intervals = step / (*step_size).max(1);
                gamma.powf(intervals as f64)
            }
        }
    }

    /// `base * factor(step)`.
    pub fn learning_rate(&self, base: f64, step: u64) -> f64 {
        base * self.factor(step)
    }

    /// Reject a schedule that cannot produce a usable factor.
    pub fn validate(&self) -> OptimResult<()> {
        match self {
            Self::Constant => Ok(()),
            Self::LinearWarmup {
                warmup_steps,
                after,
            } => {
                if *warmup_steps == 0 {
                    return Err(OptimError::Configuration(
                        "LinearWarmup needs warmup_steps >= 1".to_owned(),
                    ));
                }
                after.validate()
            }
            Self::CosineDecay {
                total_steps,
                min_ratio,
            } => {
                if *total_steps == 0 {
                    return Err(OptimError::Configuration(
                        "CosineDecay needs total_steps >= 1".to_owned(),
                    ));
                }
                if !(0.0..=1.0).contains(min_ratio) {
                    return Err(OptimError::Configuration(format!(
                        "CosineDecay min_ratio must be in [0, 1], found {min_ratio}"
                    )));
                }
                Ok(())
            }
            Self::StepDecay { step_size, gamma } => {
                if *step_size == 0 {
                    return Err(OptimError::Configuration(
                        "StepDecay needs step_size >= 1".to_owned(),
                    ));
                }
                if !(gamma.is_finite() && *gamma > 0.0) {
                    return Err(OptimError::Configuration(format!(
                        "StepDecay gamma must be finite and positive, found {gamma}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// A named optimizer state slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Slot {
    /// The SGD-momentum buffer `b`.
    Momentum,
    /// Adam's first moment `m`.
    FirstMoment,
    /// Adam's second moment `v`.
    SecondMoment,
}

/// The serialized slots of one tensor: shape plus one buffer per slot.
///
/// Slots are declared by [`OptimizerKind::slots`], never inferred from what happens to be
/// present, so a state that lost a slot is rejected by [`OptimizerState::validate`] instead of
/// silently behaving like a first step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorSlots {
    /// Shape of the parameter the slots belong to.
    pub shape: Vec<usize>,
    /// Slot -> values, the same length as the parameter.
    pub slots: BTreeMap<Slot, Vec<f32>>,
}

impl TensorSlots {
    /// Zero-filled slots for `kind` over `shape`.
    pub fn zeros(shape: Vec<usize>, kind: OptimizerKind) -> Self {
        let count: usize = shape.iter().product();
        Self {
            shape,
            slots: kind
                .slots()
                .iter()
                .map(|slot| (*slot, vec![0.0f32; count]))
                .collect(),
        }
    }

    /// The values of one slot, or an empty slice when the slot is absent.
    pub fn get(&self, slot: Slot) -> &[f32] {
        self.slots.get(&slot).map_or(&[], Vec::as_slice)
    }
}

/// Which rule an [`OptimizerState`] belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimizerKind {
    /// Plain SGD with coupled L2 weight decay.
    Sgd,
    /// SGD with a momentum buffer.
    SgdMomentum,
    /// Adam with coupled L2 weight decay.
    Adam,
    /// Adam with decoupled weight decay.
    AdamW,
}

impl OptimizerKind {
    /// The slots this kind maintains.
    pub fn slots(self) -> &'static [Slot] {
        match self {
            Self::Sgd => &[],
            Self::SgdMomentum => &[Slot::Momentum],
            Self::Adam | Self::AdamW => &[Slot::FirstMoment, Slot::SecondMoment],
        }
    }

    /// The rule's name, as it appears in reports and state files.
    pub fn name(self) -> &'static str {
        match self {
            Self::Sgd => "sgd",
            Self::SgdMomentum => "sgd_momentum",
            Self::Adam => "adam",
            Self::AdamW => "adam_w",
        }
    }

    /// Does this rule use the Adam hyperparameters?
    pub fn uses_adam(self) -> bool {
        matches!(self, Self::Adam | Self::AdamW)
    }
}

/// Everything needed to continue a run: hyperparameters, groups, step count and slots.
///
/// The fields a given kind does not use are still written out, so the rule that produced a state
/// is fully determined by the file. There is no hidden epsilon: the value [`Adam`] and [`AdamW`]
/// use is the one in this struct.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizerState {
    /// Rule this state belongs to.
    pub kind: OptimizerKind,
    /// Number of completed updates; the next update uses `t = step + 1`.
    pub step: u64,
    /// SGD momentum `μ`, used by [`SgdMomentum`].
    pub momentum: f64,
    /// Adam first-moment decay `β₁`.
    pub beta1: f64,
    /// Adam second-moment decay `β₂`.
    pub beta2: f64,
    /// Adam denominator offset `ε`, added **outside** the square root.
    pub epsilon: f64,
    /// Parameter groups, in first-match order.
    pub groups: Vec<GroupConfig>,
    /// Per-tensor, per-slot state in name order.
    pub slots: BTreeMap<String, TensorSlots>,
}

impl OptimizerState {
    /// Reject a state that is internally inconsistent for its kind.
    pub fn validate(&self) -> OptimResult<()> {
        let expected = self.kind.slots();
        for (name, tensor) in &self.slots {
            let count: usize = tensor.shape.iter().product();
            if tensor.shape.is_empty() || count == 0 {
                return Err(OptimError::State(format!(
                    "tensor `{name}` has an empty shape {:?}",
                    tensor.shape
                )));
            }
            for (slot, values) in &tensor.slots {
                if values.len() != count {
                    return Err(OptimError::State(format!(
                        "tensor `{name}` slot {slot:?} has {} values, expected {count}",
                        values.len()
                    )));
                }
                if let Some(index) = values.iter().position(|v| !v.is_finite()) {
                    return Err(OptimError::State(format!(
                        "tensor `{name}` slot {slot:?} is non-finite at index {index}"
                    )));
                }
            }
            for slot in expected {
                if !tensor.slots.contains_key(slot) {
                    return Err(OptimError::State(format!(
                        "tensor `{name}` is missing the {slot:?} slot required by {:?}",
                        self.kind
                    )));
                }
            }
            for slot in tensor.slots.keys() {
                if !expected.contains(slot) {
                    return Err(OptimError::State(format!(
                        "tensor `{name}` carries slot {slot:?}, which {:?} does not use",
                        self.kind
                    )));
                }
            }
        }
        Ok(())
    }
}

/// What one tensor did during a step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TensorUpdate {
    /// Group that owns the parameter.
    pub group: String,
    /// Effective learning rate used by this tensor.
    pub learning_rate: f64,
    /// Weight decay `λ` used by this tensor.
    pub weight_decay: f64,
    /// L2 norm of the gradient as received.
    pub gradient_norm: f64,
    /// L2 norm of the gradient after per-tensor and global clipping.
    pub gradient_norm_clipped: f64,
    /// Total coefficient applied to the gradient (`1` when no clip fired).
    pub clip_scale: f64,
    /// L2 norm of the parameter before the update.
    pub parameter_norm_before: f64,
    /// L2 norm of the parameter after the update.
    pub parameter_norm_after: f64,
    /// `‖θ' − θ‖` measured over the stored `f32` values.
    pub update_norm: f64,
}

/// What one step did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UpdateReport {
    /// Kind of the rule that ran.
    pub kind: OptimizerKind,
    /// 1-based index of the update that ran; `0` when the step had no parameters.
    pub step: u64,
    /// `schedule.factor(step_before)`.
    pub schedule_factor: f64,
    /// Effective learning rate per group name.
    pub learning_rates: BTreeMap<String, f64>,
    /// Global gradient norm over the whole set, before any clipping.
    pub global_norm_before: f64,
    /// Global gradient norm over the whole set, measured after clipping.
    pub global_norm_after: f64,
    /// Coefficient the global limit applied to every tensor (`1` when it did not fire).
    pub global_scale: f64,
    /// Per-tensor detail.
    pub tensors: BTreeMap<String, TensorUpdate>,
    /// Slots allocated for the first time in this step, per tensor.
    ///
    /// Non-empty exactly when the optimizer had no state for that parameter, which is what makes
    /// a silently reset optimizer distinguishable from a correctly restored one without
    /// inspecting any number.
    pub initialised_slots: BTreeMap<String, Vec<Slot>>,
}

impl UpdateReport {
    fn empty(kind: OptimizerKind, step: u64, factor: f64) -> Self {
        Self {
            kind,
            step,
            schedule_factor: factor,
            learning_rates: BTreeMap::new(),
            global_norm_before: 0.0,
            global_norm_after: 0.0,
            global_scale: 1.0,
            tensors: BTreeMap::new(),
            initialised_slots: BTreeMap::new(),
        }
    }
}

/// Per-value update ownership. False preserves the parameter and every state
/// slot bit-for-bit, including momentum and weight decay. Every parameter must
/// have an equally sized mask. The optimizer's global step still advances once.
pub type UpdateMask = BTreeMap<String, Vec<bool>>;

/// A model-independent update rule over a name -> tensor parameter map.
pub trait ParameterUpdate {
    /// Apply one update in place and report what happened.
    ///
    /// Fail-closed: a missing, mis-shaped or non-finite gradient, a parameter that no group
    /// owns, or a malformed schedule is an error and leaves both the parameters and the
    /// optimizer state untouched.
    fn step(
        &mut self,
        params: &mut ParamMap,
        grads: &GradMap,
        schedule: &Scheduler,
    ) -> OptimResult<UpdateReport>;

    /// Apply one update with explicit value ownership.
    ///
    /// Inactive values and moments remain unchanged. Inactive gradients are
    /// excluded from clipping. Adam bias correction uses the global update
    /// counter, including inactive steps. Invalid masks fail before mutation.
    /// Custom rules that do not override this method return an unsupported
    /// configuration error without mutation. Existing custom rules still compile.
    fn step_masked(
        &mut self,
        _params: &mut ParamMap,
        _grads: &GradMap,
        _schedule: &Scheduler,
        _mask: &UpdateMask,
    ) -> OptimResult<UpdateReport> {
        Err(OptimError::Configuration(
            "optimizer does not implement value masks".into(),
        ))
    }

    /// The rule's kind.
    fn kind(&self) -> OptimizerKind;

    /// Number of completed updates.
    fn step_count(&self) -> u64;

    /// A serializable snapshot: hyperparameters, groups, step and slots.
    fn state(&self) -> OptimizerState;

    /// Rebuild a rule, with its state, from a snapshot.
    fn from_state(state: OptimizerState) -> OptimResult<Self>
    where
        Self: Sized;
}

/// `β₁` of Adam and AdamW.
pub const DEFAULT_BETA1: f64 = 0.9;
/// `β₂` of Adam and AdamW.
pub const DEFAULT_BETA2: f64 = 0.999;
/// `ε` of Adam and AdamW, added outside the square root.
pub const DEFAULT_EPSILON: f64 = 1e-8;
/// Momentum of [`SgdMomentum`].
pub const DEFAULT_MOMENTUM: f64 = 0.9;

/// The one arithmetic path all four rules share, including validation and bookkeeping.
#[derive(Clone, Debug)]
struct Engine {
    kind: OptimizerKind,
    groups: Vec<GroupConfig>,
    momentum: f64,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    step: u64,
    slots: BTreeMap<String, TensorSlots>,
}

impl Engine {
    fn new(kind: OptimizerKind, groups: Vec<GroupConfig>) -> Self {
        Self {
            kind,
            groups,
            momentum: DEFAULT_MOMENTUM,
            beta1: DEFAULT_BETA1,
            beta2: DEFAULT_BETA2,
            epsilon: DEFAULT_EPSILON,
            step: 0,
            slots: BTreeMap::new(),
        }
    }

    fn validate(&self) -> OptimResult<()> {
        if self.groups.is_empty() {
            return Err(OptimError::Configuration(
                "an optimizer needs at least one parameter group".to_owned(),
            ));
        }
        for group in &self.groups {
            group.validate()?;
        }
        if !(0.0..1.0).contains(&self.momentum) {
            return Err(OptimError::Configuration(format!(
                "momentum must be in [0, 1), found {}",
                self.momentum
            )));
        }
        if self.kind.uses_adam() {
            for (label, beta) in [("beta1", self.beta1), ("beta2", self.beta2)] {
                if !(0.0..1.0).contains(&beta) {
                    return Err(OptimError::Configuration(format!(
                        "{label} must be in [0, 1), found {beta}"
                    )));
                }
            }
            if !(self.epsilon.is_finite() && self.epsilon > 0.0) {
                return Err(OptimError::Configuration(format!(
                    "epsilon must be finite and positive, found {}",
                    self.epsilon
                )));
            }
        }
        Ok(())
    }

    fn state(&self) -> OptimizerState {
        OptimizerState {
            kind: self.kind,
            step: self.step,
            momentum: self.momentum,
            beta1: self.beta1,
            beta2: self.beta2,
            epsilon: self.epsilon,
            groups: self.groups.clone(),
            slots: self.slots.clone(),
        }
    }

    fn load(state: OptimizerState, kind: OptimizerKind) -> OptimResult<Self> {
        if state.kind != kind {
            return Err(OptimError::State(format!(
                "state belongs to {:?}, not {kind:?}",
                state.kind
            )));
        }
        state.validate()?;
        let engine = Self {
            kind,
            groups: state.groups,
            momentum: state.momentum,
            beta1: state.beta1,
            beta2: state.beta2,
            epsilon: state.epsilon,
            step: state.step,
            slots: state.slots,
        };
        engine.validate()?;
        Ok(engine)
    }

    fn run(
        &mut self,
        params: &mut ParamMap,
        grads: &GradMap,
        schedule: &Scheduler,
    ) -> OptimResult<UpdateReport> {
        self.run_masked(params, grads, schedule, None)
    }

    fn run_masked(
        &mut self,
        params: &mut ParamMap,
        grads: &GradMap,
        schedule: &Scheduler,
        mask: Option<&UpdateMask>,
    ) -> OptimResult<UpdateReport> {
        if let Some(mask) = mask
            && (mask.len() != params.len()
                || params
                    .iter()
                    .any(|(n, p)| mask.get(n).is_none_or(|m| m.len() != p.values.len())))
        {
            return Err(OptimError::Configuration(
                "update mask coverage differs".into(),
            ));
        }
        self.validate()?;
        schedule.validate()?;
        let factor = schedule.factor(self.step);
        if !(factor.is_finite() && factor >= 0.0) {
            return Err(OptimError::Configuration(format!(
                "schedule factor at step {} is {factor}",
                self.step
            )));
        }
        // Exact coverage in both directions: a gradient without a parameter and a parameter
        // without a gradient are both configuration bugs that would otherwise train silently.
        for name in grads.keys() {
            if !params.contains_key(name) {
                return Err(OptimError::Configuration(format!(
                    "the gradient map covers `{name}`, which is not in the parameter map"
                )));
            }
        }
        if params.is_empty() {
            return Ok(UpdateReport::empty(self.kind, self.step, factor));
        }

        // 1. Ownership and validation, all of it before anything is written.
        let mut owners: BTreeMap<String, usize> = BTreeMap::new();
        for name in params.keys() {
            let index = self
                .groups
                .iter()
                .position(|group| group.matches(name))
                .ok_or_else(|| {
                    OptimError::Configuration(format!(
                        "parameter `{name}` matches no parameter group"
                    ))
                })?;
            owners.insert(name.clone(), index);
        }
        for (name, theta) in params.iter() {
            theta.validate(name, "parameter")?;
            let grad = grads.get(name).ok_or_else(|| OptimError::Tensor {
                name: name.clone(),
                problem: "no gradient in the step's gradient map".to_owned(),
            })?;
            grad.validate(name, "gradient")?;
            if grad.shape != theta.shape {
                return Err(OptimError::Tensor {
                    name: name.clone(),
                    problem: format!(
                        "gradient shape {:?} differs from parameter shape {:?}",
                        grad.shape, theta.shape
                    ),
                });
            }
        }

        // 2. Clipping, through the same function the clipping tests call directly.
        let owned_grads = mask.map(|mask| {
            let mut g = grads.clone();
            for (name, tensor) in &mut g {
                for (value, active) in tensor.values.iter_mut().zip(&mask[name]) {
                    if !active {
                        *value = 0.;
                    }
                }
            }
            g
        });
        let clipped = clip_gradients(owned_grads.as_ref().unwrap_or(grads), &self.groups)?;

        // 3. Apply the rule.
        let learning_rates: BTreeMap<String, f64> = self
            .groups
            .iter()
            .map(|group| (group.name.clone(), group.learning_rate * factor))
            .collect();
        let t = self.step + 1;
        let bias1 = 1.0 - self.beta1.powf(t as f64);
        let bias2 = 1.0 - self.beta2.powf(t as f64);
        let (beta1, beta2, epsilon, momentum) =
            (self.beta1, self.beta2, self.epsilon, self.momentum);
        let kind = self.kind;
        let mut tensors = BTreeMap::new();
        let mut initialised_slots = BTreeMap::new();
        for (name, theta) in params.iter_mut() {
            let owner = self.groups[owners[name.as_str()]].clone();
            let lr = owner.learning_rate * factor;
            let decay = owner.weight_decay;
            let scale = clipped.tensor_scales[name.as_str()];
            let gradient = &clipped.grads[name].values;
            let before = theta.l2_norm();
            // The tensor's slots are taken out of the map for the duration of the update and put
            // back afterwards. That gives one mutable borrow instead of several, and a missing
            // slot becomes an explicit `Err` rather than a silent zero.
            //
            // A rule with no slots (`Sgd`) keeps no entry at all, so its serialized state is an
            // empty map rather than a map of empty slot lists.
            let mut cost = match self.slots.remove(name) {
                Some(cost) => {
                    if cost.shape != theta.shape {
                        return Err(OptimError::Tensor {
                            name: name.clone(),
                            problem: format!(
                                "optimizer state shape {:?} differs from parameter shape {:?}",
                                cost.shape, theta.shape
                            ),
                        });
                    }
                    Some(cost)
                }
                None if kind.slots().is_empty() => None,
                None => {
                    let cost = TensorSlots::zeros(theta.shape.clone(), kind);
                    initialised_slots.insert(
                        name.clone(),
                        cost.slots.keys().copied().collect::<Vec<Slot>>(),
                    );
                    Some(cost)
                }
            };
            let shift_sq = match kind {
                OptimizerKind::Sgd => {
                    let mut shift_sq = 0.0f64;
                    for (index, (value, grad)) in theta.values.iter_mut().zip(gradient).enumerate()
                    {
                        if mask.is_some_and(|m| !m[name][index]) {
                            continue;
                        }
                        let old = f64::from(*value);
                        let combined = f64::from(*grad) + decay * old;
                        let next = (old - lr * combined) as f32;
                        shift_sq += (f64::from(next) - old).powi(2);
                        *value = next;
                    }
                    shift_sq
                }
                OptimizerKind::SgdMomentum => {
                    let cost = cost.as_mut().ok_or_else(|| {
                        OptimError::State(format!("`{name}` carries no optimizer state"))
                    })?;
                    let buffer = cost.slots.get_mut(&Slot::Momentum).ok_or_else(|| {
                        OptimError::State(format!("`{name}` is missing the Momentum slot"))
                    })?;
                    let mut shift_sq = 0.0f64;
                    for (index, ((value, grad), slot)) in theta
                        .values
                        .iter_mut()
                        .zip(gradient)
                        .zip(buffer.iter_mut())
                        .enumerate()
                    {
                        if mask.is_some_and(|m| !m[name][index]) {
                            continue;
                        }
                        let old = f64::from(*value);
                        let combined = f64::from(*grad) + decay * old;
                        let next = momentum * f64::from(*slot) + combined;
                        *slot = next as f32;
                        let updated = (old - lr * next) as f32;
                        shift_sq += (f64::from(updated) - old).powi(2);
                        *value = updated;
                    }
                    shift_sq
                }
                OptimizerKind::Adam | OptimizerKind::AdamW => {
                    let cost = cost.as_mut().ok_or_else(|| {
                        OptimError::State(format!("`{name}` carries no optimizer state"))
                    })?;
                    // `remove` rather than two `get_mut`s: a `BTreeMap` cannot hand out two
                    // mutable borrows, and a removed slot that is not put back is a bug this
                    // shape cannot express.
                    let mut first = cost.slots.remove(&Slot::FirstMoment).ok_or_else(|| {
                        OptimError::State(format!("`{name}` is missing the FirstMoment slot"))
                    })?;
                    let mut second = cost.slots.remove(&Slot::SecondMoment).ok_or_else(|| {
                        OptimError::State(format!("`{name}` is missing the SecondMoment slot"))
                    })?;
                    let decoupled = kind == OptimizerKind::AdamW;
                    let mut shift_sq = 0.0f64;
                    for (index, value) in theta.values.iter_mut().enumerate() {
                        if mask.is_some_and(|m| !m[name][index]) {
                            continue;
                        }
                        let old = f64::from(*value);
                        let raw = f64::from(gradient[index]);
                        let combined = if decoupled { raw } else { raw + decay * old };
                        let m = beta1 * f64::from(first[index]) + (1.0 - beta1) * combined;
                        let v =
                            beta2 * f64::from(second[index]) + (1.0 - beta2) * combined * combined;
                        first[index] = m as f32;
                        second[index] = v as f32;
                        // `v >= 0` by construction, so the clamp only guards a bit pattern no
                        // rule can produce; it keeps `sqrt` total without an epsilon change.
                        let adaptive = (m / bias1) / ((v / bias2).max(0.0).sqrt() + epsilon);
                        let delta = if decoupled {
                            lr * (decay * old + adaptive)
                        } else {
                            lr * adaptive
                        };
                        let next = (old - delta) as f32;
                        shift_sq += (f64::from(next) - old).powi(2);
                        *value = next;
                    }
                    cost.slots.insert(Slot::FirstMoment, first);
                    cost.slots.insert(Slot::SecondMoment, second);
                    shift_sq
                }
            };
            if let Some(cost) = cost {
                self.slots.insert(name.clone(), cost);
            }
            let after = theta.l2_norm();
            tensors.insert(
                name.clone(),
                TensorUpdate {
                    group: owner.name.clone(),
                    learning_rate: lr,
                    weight_decay: decay,
                    gradient_norm: l2(&grads[name].values),
                    gradient_norm_clipped: clipped.grads[name].l2_norm(),
                    clip_scale: scale,
                    parameter_norm_before: before,
                    parameter_norm_after: after,
                    update_norm: shift_sq.sqrt(),
                },
            );
        }
        self.step = t;
        Ok(UpdateReport {
            kind,
            step: t,
            schedule_factor: factor,
            learning_rates,
            global_norm_before: clipped.global_norm_before,
            global_norm_after: clipped.global_norm_after,
            global_scale: clipped.global_scale,
            tensors,
            initialised_slots,
        })
    }
}

/// Declare one optimizer struct over the shared [`Engine`].
macro_rules! rule {
    ($name:ident, $kind:expr, $label:literal) => {
        #[doc = concat!("The ", $label, ". See the module documentation for its formula.")]
        #[derive(Clone, Debug)]
        pub struct $name {
            engine: Engine,
        }

        impl $name {
            /// A rule over `groups`, with this module's default hyperparameters.
            pub fn new(groups: Vec<GroupConfig>) -> Self {
                Self {
                    engine: Engine::new($kind, groups),
                }
            }

            /// The groups this rule applies.
            pub fn groups(&self) -> &[GroupConfig] {
                &self.engine.groups
            }

            /// The full serializable state.
            pub fn snapshot(&self) -> OptimizerState {
                self.engine.state()
            }
        }

        impl ParameterUpdate for $name {
            fn step(
                &mut self,
                params: &mut ParamMap,
                grads: &GradMap,
                schedule: &Scheduler,
            ) -> OptimResult<UpdateReport> {
                self.engine.run(params, grads, schedule)
            }

            fn step_masked(
                &mut self,
                params: &mut ParamMap,
                grads: &GradMap,
                schedule: &Scheduler,
                mask: &UpdateMask,
            ) -> OptimResult<UpdateReport> {
                self.engine.run_masked(params, grads, schedule, Some(mask))
            }

            fn kind(&self) -> OptimizerKind {
                $kind
            }

            fn step_count(&self) -> u64 {
                self.engine.step
            }

            fn state(&self) -> OptimizerState {
                self.engine.state()
            }

            fn from_state(state: OptimizerState) -> OptimResult<Self> {
                Ok(Self {
                    engine: Engine::load(state, $kind)?,
                })
            }
        }
    };
}

rule!(Sgd, OptimizerKind::Sgd, "plain SGD rule");
rule!(
    SgdMomentum,
    OptimizerKind::SgdMomentum,
    "SGD-with-momentum rule"
);

impl SgdMomentum {
    /// Set the momentum `μ`.
    pub fn with_momentum(mut self, momentum: f64) -> Self {
        self.engine.momentum = momentum;
        self
    }

    /// The momentum this rule uses.
    pub fn momentum(&self) -> f64 {
        self.engine.momentum
    }
}

/// Declare one Adam-family rule over the shared [`Engine`].
macro_rules! adam_rule {
    ($name:ident, $kind:expr, $label:literal) => {
        #[doc = concat!("The ", $label, ". See the module documentation for its formula.")]
        #[derive(Clone, Debug)]
        pub struct $name {
            engine: Engine,
        }

        impl $name {
            /// A rule over `groups` with `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`.
            pub fn new(groups: Vec<GroupConfig>) -> Self {
                Self {
                    engine: Engine::new($kind, groups),
                }
            }

            /// Set `β₁` and `β₂`.
            pub fn with_betas(mut self, beta1: f64, beta2: f64) -> Self {
                self.engine.beta1 = beta1;
                self.engine.beta2 = beta2;
                self
            }

            /// Set `ε`, which is added outside the square root.
            pub fn with_epsilon(mut self, epsilon: f64) -> Self {
                self.engine.epsilon = epsilon;
                self
            }

            /// The groups this rule applies.
            pub fn groups(&self) -> &[GroupConfig] {
                &self.engine.groups
            }

            /// `(β₁, β₂, ε)` of this rule.
            pub fn hyperparameters(&self) -> (f64, f64, f64) {
                (self.engine.beta1, self.engine.beta2, self.engine.epsilon)
            }

            /// The full serializable state.
            pub fn snapshot(&self) -> OptimizerState {
                self.engine.state()
            }
        }

        impl ParameterUpdate for $name {
            fn step(
                &mut self,
                params: &mut ParamMap,
                grads: &GradMap,
                schedule: &Scheduler,
            ) -> OptimResult<UpdateReport> {
                self.engine.run(params, grads, schedule)
            }

            fn step_masked(
                &mut self,
                params: &mut ParamMap,
                grads: &GradMap,
                schedule: &Scheduler,
                mask: &UpdateMask,
            ) -> OptimResult<UpdateReport> {
                self.engine.run_masked(params, grads, schedule, Some(mask))
            }

            fn kind(&self) -> OptimizerKind {
                $kind
            }

            fn step_count(&self) -> u64 {
                self.engine.step
            }

            fn state(&self) -> OptimizerState {
                self.engine.state()
            }

            fn from_state(state: OptimizerState) -> OptimResult<Self> {
                Ok(Self {
                    engine: Engine::load(state, $kind)?,
                })
            }
        }
    };
}

adam_rule!(
    Adam,
    OptimizerKind::Adam,
    "Adam rule with coupled L2 weight decay"
);
adam_rule!(
    AdamW,
    OptimizerKind::AdamW,
    "AdamW rule with decoupled weight decay"
);

/// Rebuild a boxed rule from a serialized state, for callers that restore a checkpoint and do
/// not know the rule at compile time.
pub fn rehydrate(state: OptimizerState) -> OptimResult<Box<dyn ParameterUpdate>> {
    Ok(match state.kind {
        OptimizerKind::Sgd => Box::new(Sgd::from_state(state)?),
        OptimizerKind::SgdMomentum => Box::new(SgdMomentum::from_state(state)?),
        OptimizerKind::Adam => Box::new(Adam::from_state(state)?),
        OptimizerKind::AdamW => Box::new(AdamW::from_state(state)?),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Context, Result, ensure};

    /// `θ ↦ ½ Σ_i w_i θ_i²`, whose exact gradient is `grad_i = w_i θ_i`.
    ///
    /// Every number in these fixtures is exactly representable in binary, so the analytic tests
    /// compare exact values and the only tolerances in this module are the handful the tests name
    /// and justify.
    struct Quadratic {
        weights: BTreeMap<String, Vec<f32>>,
    }

    impl Quadratic {
        fn gradient(&self, params: &ParamMap) -> GradMap {
            params
                .iter()
                .map(|(name, theta)| {
                    let weights = self.weights[name].clone();
                    (
                        name.clone(),
                        FlatTensor::vector(
                            theta
                                .values
                                .iter()
                                .zip(&weights)
                                .map(|(v, w)| v * w)
                                .collect(),
                        ),
                    )
                })
                .collect()
        }

        fn loss(&self, params: &ParamMap) -> f64 {
            params
                .iter()
                .map(|(name, theta)| {
                    theta
                        .values
                        .iter()
                        .zip(&self.weights[name])
                        .map(|(v, w)| 0.5 * f64::from(*v) * f64::from(*v) * f64::from(*w))
                        .sum::<f64>()
                })
                .sum()
        }
    }

    fn weights(pairs: &[(&str, &[f32])]) -> BTreeMap<String, Vec<f32>> {
        pairs
            .iter()
            .map(|(name, w)| ((*name).to_owned(), w.to_vec()))
            .collect()
    }

    /// The fixture every analytic test uses: `w = [1, 2, 0.5]`, `θ₀ = [2, −1.5, 0.5]`, so
    /// `grad = w·θ = [2, −3, 0.25]` exactly.
    fn analytic() -> Result<(ParamMap, Quadratic)> {
        let objective = Quadratic {
            weights: weights(&[("w", &[1.0, 2.0, 0.5])]),
        };
        let params = BTreeMap::from([(
            "w".to_owned(),
            FlatTensor::new(vec![3], vec![2.0, -1.5, 0.5])?,
        )]);
        Ok((params, objective))
    }

    fn values(params: &ParamMap, name: &str) -> Result<Vec<f32>> {
        let tensor = params
            .get(name)
            .with_context(|| format!("missing parameter {name}"))?;
        Ok(tensor.values.clone())
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) -> Result<()> {
        ensure!(
            (actual - expected).abs() <= tolerance,
            "{label}: expected {expected}, measured {actual} (tolerance {tolerance})"
        );
        Ok(())
    }

    #[test]
    fn sgd_update_is_exact_arithmetic() -> Result<()> {
        let (mut params, objective) = analytic()?;
        let grads = objective.gradient(&params);
        assert_eq!(
            grads["w"].values,
            vec![2.0, -3.0, 0.25],
            "the fixture gradient is the exact w·θ"
        );
        let mut rule = Sgd::new(vec![GroupConfig::all(0.25)]);
        let report = rule.step(&mut params, &grads, &Scheduler::Constant)?;
        // Hand computation: θ' = θ − 0.25·[2, −3, 0.25] = [1.5, −0.75, 0.4375], all exact in f32.
        assert_eq!(values(&params, "w")?, vec![1.5, -0.75, 0.4375]);
        assert_eq!(report.step, 1);
        assert_eq!(report.schedule_factor, 1.0);
        assert_eq!(report.learning_rates["all"], 0.25);
        let tensor = &report.tensors["w"];
        let gradient_norm = (4.0f64 + 9.0 + 0.0625).sqrt();
        assert_close(tensor.gradient_norm, gradient_norm, 0.0, "gradient norm")?;
        // ‖θ' − θ‖ = 0.25·‖g‖; the shifted values are exact, so this is a rounding-only gap.
        assert_close(
            tensor.update_norm,
            0.25 * gradient_norm,
            1e-12,
            "update norm",
        )?;
        assert_eq!(tensor.clip_scale, 1.0);
        assert_eq!(tensor.parameter_norm_before, 6.5f64.sqrt());
        assert!(report.initialised_slots.is_empty(), "SGD keeps no slots");
        ensure!(objective.loss(&params).is_finite(), "non-finite loss");
        Ok(())
    }

    #[test]
    fn sgd_momentum_two_steps_are_exact_arithmetic() -> Result<()> {
        let (mut params, objective) = analytic()?;
        let mut rule = SgdMomentum::new(vec![GroupConfig::all(0.25)]).with_momentum(0.5);
        assert_eq!(rule.momentum(), 0.5);

        // Step 1: b₁ = g₁ = [2, −3, 0.25]; θ₁ = θ₀ − 0.25·b₁ = [1.5, −0.75, 0.4375].
        let grads = objective.gradient(&params);
        rule.step(&mut params, &grads, &Scheduler::Constant)?;
        assert_eq!(values(&params, "w")?, vec![1.5, -0.75, 0.4375]);
        assert_eq!(
            rule.snapshot().slots["w"].get(Slot::Momentum).to_vec(),
            vec![2.0, -3.0, 0.25]
        );

        // Step 2: g₂ = w·θ₁ = [1.5, −1.5, 0.21875];
        //         b₂ = 0.5·b₁ + g₂ = [2.5, −3, 0.34375];
        //         θ₂ = θ₁ − 0.25·b₂ = [0.875, 0, 0.3515625].
        let grads = objective.gradient(&params);
        rule.step(&mut params, &grads, &Scheduler::Constant)?;
        assert_eq!(values(&params, "w")?, vec![0.875, 0.0, 0.3515625]);
        assert_eq!(
            rule.snapshot().slots["w"].get(Slot::Momentum).to_vec(),
            vec![2.5, -3.0, 0.34375]
        );
        ensure!(objective.loss(&params).is_finite(), "non-finite loss");
        Ok(())
    }

    #[test]
    fn adam_first_step_and_slots_are_exact_arithmetic() -> Result<()> {
        let objective = Quadratic {
            weights: weights(&[("w", &[1.0])]),
        };
        let mut params = BTreeMap::from([("w".to_owned(), FlatTensor::new(vec![1], vec![2.0])?)]);
        let grads = objective.gradient(&params);
        assert_eq!(grads["w"].values, vec![2.0]);
        let mut rule = Adam::new(vec![GroupConfig::all(0.1)]);
        rule.step(&mut params, &grads, &Scheduler::Constant)?;
        // m = (1−β₁)·g = 0.2, v = (1−β₂)·g² = 0.004, m^ = g, v^ = g², √v^ = |g| = 2, so the
        // step is 0.1·2/(2 + 1e-8) = 0.0999999995 and θ₁ = 1.9000000005, whose nearest f32 is 1.9.
        let state = rule.snapshot();
        assert_eq!(
            state.slots["w"].get(Slot::FirstMoment).to_vec(),
            vec![0.2f32]
        );
        assert_eq!(
            state.slots["w"].get(Slot::SecondMoment).to_vec(),
            vec![0.004f32]
        );
        assert_eq!(state.step, 1);
        assert_eq!(values(&params, "w")?, vec![1.9f32]);
        Ok(())
    }

    #[test]
    fn adam_bias_correction_makes_a_constant_gradient_move_by_exactly_lr() -> Result<()> {
        // For a constant gradient g every step has m^ = g and v^ = g², so each step moves by
        // exactly lr·g/(|g| + ε) whatever β₁, β₂ and t are. Five steps from 10 with lr = 1 and
        // g = 1 therefore land on 10 − 5/(1 + 1e-8) = 5.00000005, i.e. f32 5.0.
        // Without bias correction the first step alone would move 1/√(1−β₂) ≈ 31.6 times further,
        // so an uncorrected implementation cannot land anywhere near 5.
        let objective = Quadratic {
            weights: weights(&[("w", &[0.0])]),
        };
        let mut params = BTreeMap::from([("w".to_owned(), FlatTensor::new(vec![1], vec![10.0])?)]);
        let mut rule = Adam::new(vec![GroupConfig::all(1.0)]);
        let gradient = GradMap::from([("w".to_owned(), FlatTensor::new(vec![1], vec![1.0])?)]);
        for _ in 0..5 {
            rule.step(&mut params, &gradient, &Scheduler::Constant)?;
            ensure!(objective.loss(&params).is_finite(), "non-finite loss");
        }
        assert_close(
            f64::from(values(&params, "w")?[0]),
            5.0,
            1e-6,
            "five bias-corrected constant-gradient steps from 10",
        )?;
        assert_eq!(rule.step_count(), 5);
        Ok(())
    }

    #[test]
    fn adamw_zero_gradient_decays_while_adam_zero_gradient_does_not() -> Result<()> {
        // One parameter, exactly zero gradient, θ₀ = 1, lr = 0.1, λ = 0.1.
        let zero = || GradMap::from([("w".to_owned(), FlatTensor::vector(vec![0.0]))]);
        let start = || -> Result<ParamMap> {
            Ok(BTreeMap::from([(
                "w".to_owned(),
                FlatTensor::new(vec![1], vec![1.0])?,
            )]))
        };

        // (a) Adam with no weight decay must not move a zero-gradient parameter: m = v = 0 and
        //     ε > 0 make the adaptive term exactly 0.
        let mut plain = start()?;
        Adam::new(vec![GroupConfig::all(0.1)]).step(&mut plain, &zero(), &Scheduler::Constant)?;
        assert_eq!(
            values(&plain, "w")?,
            vec![1.0f32],
            "Adam with no decay moved a zero-gradient parameter"
        );

        // (b) AdamW with λ = 0.1 must decay multiplicatively: θ' = θ − lr·λ·θ = 0.99.
        let mut decoupled = start()?;
        let mut adamw = AdamW::new(vec![GroupConfig::all(0.1).with_weight_decay(0.1)]);
        let report = adamw.step(&mut decoupled, &zero(), &Scheduler::Constant)?;
        assert_eq!(report.tensors["w"].weight_decay, 0.1);
        assert_eq!(values(&decoupled, "w")?, vec![0.99f32]);
        assert_close(
            report.tensors["w"].update_norm,
            0.01,
            1e-7,
            "AdamW decay norm",
        )?;

        // (c) Adam with the *same* λ folds the decay into the gradient, where the adaptive
        //     denominator normalises it into a full ±lr step. The movement is ≈ 0.1, ten times
        //     AdamW's 0.01: the classic bug's signature.
        let mut coupled = start()?;
        Adam::new(vec![GroupConfig::all(0.1).with_weight_decay(0.1)]).step(
            &mut coupled,
            &zero(),
            &Scheduler::Constant,
        )?;
        let coupled_value = f64::from(values(&coupled, "w")?[0]);
        let decoupled_value = f64::from(values(&decoupled, "w")?[0]);
        assert_close(coupled_value, 0.9, 1e-6, "coupled L2 under Adam")?;
        ensure!(
            (coupled_value - decoupled_value).abs() > 0.05,
            "coupled and decoupled decay must differ measurably, got {coupled_value} vs \
             {decoupled_value}"
        );
        Ok(())
    }

    #[test]
    fn coupled_l2_decay_differs_from_decoupled_decay_under_a_small_gradient() -> Result<()> {
        // θ = 1, g = 1e-3, lr = 0.1, λ = 0.1.
        //   decoupled: θ' = θ − lr·(λ·θ + adaptive) ≈ 1 − 0.01 − 0.1  = 0.89
        //   coupled:   θ' = θ − lr·adaptive          ≈ 1 − 0.1        = 0.90
        // The coupled rule lets the adaptive denominator cancel the decay; the decoupled rule does
        // not. An "AdamW" that folded λ·θ into the gradient would land on 0.90 and fail this test.
        let grad = || GradMap::from([("w".to_owned(), FlatTensor::vector(vec![1e-3]))]);
        let start = || -> Result<ParamMap> {
            Ok(BTreeMap::from([(
                "w".to_owned(),
                FlatTensor::new(vec![1], vec![1.0])?,
            )]))
        };
        let groups = || vec![GroupConfig::all(0.1).with_weight_decay(0.1)];

        let mut decoupled = start()?;
        AdamW::new(groups()).step(&mut decoupled, &grad(), &Scheduler::Constant)?;
        let mut coupled = start()?;
        Adam::new(groups()).step(&mut coupled, &grad(), &Scheduler::Constant)?;

        let decoupled_value = f64::from(values(&decoupled, "w")?[0]);
        let coupled_value = f64::from(values(&coupled, "w")?[0]);
        assert_close(
            decoupled_value,
            0.89,
            1e-4,
            "AdamW keeps the undivided decay",
        )?;
        assert_close(
            coupled_value,
            0.90,
            1e-4,
            "coupled L2 divides by the 2nd moment",
        )?;
        // The gap is lr·λ·θ = 0.01, not a rounding difference.
        assert_close(
            coupled_value - decoupled_value,
            0.01,
            1e-4,
            "the decay gap is lr·λ·θ",
        )?;
        Ok(())
    }

    #[test]
    fn sgd_weight_decay_is_coupled_l2() -> Result<()> {
        // Zero gradient, lr = 0.5, λ = 0.1: θ' = θ − lr·λ·θ = 2 − 0.5·0.2 = 1.9 exactly.
        let start = || -> Result<ParamMap> {
            Ok(BTreeMap::from([(
                "w".to_owned(),
                FlatTensor::new(vec![1], vec![2.0])?,
            )]))
        };
        let zero = || GradMap::from([("w".to_owned(), FlatTensor::vector(vec![0.0]))]);
        let groups = || vec![GroupConfig::all(0.5).with_weight_decay(0.1)];
        let mut sgd = start()?;
        Sgd::new(groups()).step(&mut sgd, &zero(), &Scheduler::Constant)?;
        assert_eq!(values(&sgd, "w")?, vec![1.9f32]);
        let mut momentum = start()?;
        SgdMomentum::new(groups()).with_momentum(0.0).step(
            &mut momentum,
            &zero(),
            &Scheduler::Constant,
        )?;
        assert_eq!(values(&momentum, "w")?, vec![1.9f32]);
        Ok(())
    }

    #[test]
    fn sgd_momentum_first_step_matches_plain_sgd() -> Result<()> {
        // b₀ = 0 and b' = μ·b + g make the first step independent of μ.
        let (mut first, objective) = analytic()?;
        let mut second = analytic()?.0;
        let grads = objective.gradient(&first);
        Sgd::new(vec![GroupConfig::all(0.25)]).step(&mut first, &grads, &Scheduler::Constant)?;
        SgdMomentum::new(vec![GroupConfig::all(0.25)])
            .with_momentum(0.999)
            .step(&mut second, &grads, &Scheduler::Constant)?;
        assert_eq!(values(&first, "w")?, values(&second, "w")?);
        Ok(())
    }

    /// Two tensors, each with two equal elements, each of L2 norm exactly `norm_per_tensor`.
    fn two_tensor_gradient(norm_per_tensor: f64) -> Result<GradMap> {
        let element = (norm_per_tensor / 2.0f64.sqrt()) as f32;
        Ok(GradMap::from([
            (
                "a".to_owned(),
                FlatTensor::new(vec![2], vec![element, element])?,
            ),
            (
                "b".to_owned(),
                FlatTensor::new(vec![2], vec![element, element])?,
            ),
        ]))
    }

    fn cosine(raw: &[f32], scaled: &[f32]) -> f64 {
        let dot: f64 = raw
            .iter()
            .zip(scaled)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let norms: f64 = raw
            .iter()
            .map(|a| f64::from(*a).powi(2))
            .sum::<f64>()
            .sqrt()
            * scaled
                .iter()
                .map(|b| f64::from(*b).powi(2))
                .sum::<f64>()
                .sqrt();
        dot / norms
    }

    #[test]
    fn global_clip_is_not_per_tensor_clipping() -> Result<()> {
        // Two tensors of norm 0.9 each: joint norm 0.9·√2 = 1.2728.
        let gradients = two_tensor_gradient(0.9)?;
        let per = clip_gradients(
            &gradients,
            &[GroupConfig::all(0.1).with_clip(ClipConfig::per_tensor(1.0))],
        )?;
        assert_eq!(
            per.global_scale, 1.0,
            "a per-tensor limit must not scale globally"
        );
        ensure!(
            per.global_norm_after > 1.0,
            "per-tensor clipping leaves the joint norm at {}, which a global limit would refuse",
            per.global_norm_after
        );
        let global = clip_gradients(
            &gradients,
            &[GroupConfig::all(0.1).with_clip(ClipConfig::global(1.0))],
        )?;
        ensure!(global.global_scale < 1.0, "the global limit did not fire");
        ensure!(
            global.global_norm_after <= 1.0 + 1e-6,
            "global clipping left the joint norm at {}",
            global.global_norm_after
        );
        // Neither limit rotates a tensor.
        for name in ["a", "b"] {
            assert_eq!(
                global.grads[name].values[0], global.grads[name].values[1],
                "{name} lost its direction"
            );
        }
        assert_close(
            per.global_norm_before,
            0.9 * 2.0f64.sqrt(),
            1e-6,
            "joint norm before clipping",
        )?;
        Ok(())
    }

    #[test]
    fn global_clip_bounds_the_norm_and_preserves_direction() -> Result<()> {
        let gradients = two_tensor_gradient(4.0)?;
        let clipped = clip_gradients(
            &gradients,
            &[GroupConfig::all(0.1).with_clip(ClipConfig::global(1.0))],
        )?;
        for name in ["a", "b"] {
            let measured = cosine(&gradients[name].values, &clipped.grads[name].values);
            assert!(
                (measured - 1.0).abs() <= 1e-6,
                "{name} direction changed under clipping: cosine {measured}"
            );
        }
        ensure!(
            clipped.global_norm_after <= 1.0 + 1e-6,
            "clipped norm {} exceeds the limit",
            clipped.global_norm_after
        );
        assert_close(
            clipped.global_norm_before,
            4.0 * 2.0f64.sqrt(),
            1e-5,
            "joint norm before clipping",
        )?;
        Ok(())
    }

    #[test]
    fn clipped_step_differs_from_unclipped_step() -> Result<()> {
        let objective = Quadratic {
            weights: weights(&[("a", &[1.0, 1.0]), ("b", &[1.0, 1.0])]),
        };
        let start = || -> Result<ParamMap> {
            Ok(BTreeMap::from([
                ("a".to_owned(), FlatTensor::new(vec![2], vec![3.0, -2.0])?),
                ("b".to_owned(), FlatTensor::new(vec![2], vec![1.0, 4.0])?),
            ]))
        };
        let groups = |clip: ClipConfig| vec![GroupConfig::all(0.1).with_clip(clip)];
        let mut free = start()?;
        let mut bounded = start()?;
        let grads = objective.gradient(&free);
        let report_free =
            Sgd::new(groups(ClipConfig::none())).step(&mut free, &grads, &Scheduler::Constant)?;
        let report_clipped = Sgd::new(groups(ClipConfig::global(1.0))).step(
            &mut bounded,
            &grads,
            &Scheduler::Constant,
        )?;
        ensure!(
            report_clipped.global_norm_after <= 1.0 + 1e-6,
            "clipped step norm {} exceeds the limit",
            report_clipped.global_norm_after
        );
        ensure!(
            report_free.global_norm_after > 1.0,
            "the fixture must exceed the limit without clipping, got {}",
            report_free.global_norm_after
        );
        let difference = values(&free, "a")?
            .iter()
            .zip(values(&bounded, "a")?)
            .map(|(x, y)| (f64::from(*x) - f64::from(y)).abs())
            .fold(0.0f64, f64::max);
        ensure!(
            difference > 0.1,
            "clipped and unclipped steps must differ, max difference {difference}"
        );
        Ok(())
    }

    #[test]
    fn schedules_match_their_closed_forms() -> Result<()> {
        let constant = Scheduler::Constant;
        assert_eq!(constant.factor(0), 1.0);
        assert_eq!(constant.factor(1_000_000), 1.0);

        let warmup = Scheduler::LinearWarmup {
            warmup_steps: 4,
            after: Box::new(Scheduler::Constant),
        };
        assert_eq!(
            (0..6).map(|s| warmup.factor(s)).collect::<Vec<f64>>(),
            vec![0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
        );

        let cosine_decay = Scheduler::CosineDecay {
            total_steps: 4,
            min_ratio: 0.0,
        };
        assert_eq!(cosine_decay.factor(0), 1.0);
        assert_close(cosine_decay.factor(2), 0.5, 1e-12, "cosine midpoint")?;
        assert!(cosine_decay.factor(4).abs() <= 1e-12);
        assert_eq!(
            cosine_decay.factor(9),
            cosine_decay.factor(4),
            "cosine must clamp past total_steps"
        );
        let floored = Scheduler::CosineDecay {
            total_steps: 10,
            min_ratio: 0.1,
        };
        assert_close(floored.factor(10), 0.1, 1e-12, "cosine floor")?;
        assert_eq!(floored.factor(0), 1.0);

        let steps = Scheduler::StepDecay {
            step_size: 2,
            gamma: 0.5,
        };
        assert_eq!(
            (0..6).map(|s| steps.factor(s)).collect::<Vec<f64>>(),
            vec![1.0, 1.0, 0.5, 0.5, 0.25, 0.25]
        );

        // Composition is continuous at the hand-over and restarts the inner curve at its step 0.
        let composed = Scheduler::LinearWarmup {
            warmup_steps: 2,
            after: Box::new(Scheduler::CosineDecay {
                total_steps: 8,
                min_ratio: 0.0,
            }),
        };
        assert_eq!(composed.factor(0), 0.5);
        assert_eq!(composed.factor(1), 1.0);
        assert_eq!(composed.factor(2), 1.0);
        assert_close(composed.factor(6), 0.5, 1e-12, "composed midpoint")?;
        assert!(composed.factor(10).abs() <= 1e-12);
        assert_eq!(cosine_decay.learning_rate(0.3, 0), 0.3);

        assert!(
            Scheduler::LinearWarmup {
                warmup_steps: 0,
                after: Box::new(Scheduler::Constant)
            }
            .validate()
            .is_err()
        );
        assert!(
            Scheduler::CosineDecay {
                total_steps: 0,
                min_ratio: 0.5
            }
            .validate()
            .is_err()
        );
        assert!(
            Scheduler::CosineDecay {
                total_steps: 1,
                min_ratio: 2.0
            }
            .validate()
            .is_err()
        );
        assert!(
            Scheduler::StepDecay {
                step_size: 1,
                gamma: 0.0
            }
            .validate()
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn scheduler_is_a_pure_function_of_the_step() -> Result<()> {
        let schedule = Scheduler::LinearWarmup {
            warmup_steps: 3,
            after: Box::new(Scheduler::StepDecay {
                step_size: 4,
                gamma: 0.5,
            }),
        };
        let in_order: Vec<f64> = (0..24).map(|s| schedule.factor(s)).collect();
        // Recomputed out of order, twice each, and after a JSON round-trip of the definition.
        let decoded: Scheduler = serde_json::from_slice(&serde_json::to_vec(&schedule)?)?;
        assert_eq!(decoded, schedule);
        for step in [23u64, 0, 7, 1, 12, 7, 3, 22] {
            assert_eq!(
                decoded.factor(step),
                in_order[step as usize],
                "factor({step}) changed when recomputed"
            );
        }
        Ok(())
    }

    #[test]
    fn groups_apply_their_own_learning_rate_and_decay() -> Result<()> {
        let objective = Quadratic {
            weights: weights(&[("body_0/mix", &[1.0]), ("stem/w0", &[1.0])]),
        };
        let start = || -> Result<ParamMap> {
            Ok(BTreeMap::from([
                (
                    "body_0/mix".to_owned(),
                    FlatTensor::new(vec![1], vec![1.0])?,
                ),
                ("stem/w0".to_owned(), FlatTensor::new(vec![1], vec![1.0])?),
            ]))
        };
        let mut params = start()?;
        let groups = vec![
            GroupConfig::new("body", 0.1, &["body_"]),
            GroupConfig::new("stem", 0.5, &["stem/"]).with_weight_decay(0.2),
        ];
        let grads = objective.gradient(&params);
        let report = Sgd::new(groups).step(&mut params, &grads, &Scheduler::Constant)?;
        assert_eq!(report.tensors["body_0/mix"].learning_rate, 0.1);
        assert_eq!(report.tensors["stem/w0"].learning_rate, 0.5);
        assert_eq!(report.tensors["stem/w0"].weight_decay, 0.2);
        assert_eq!(report.learning_rates["body"], 0.1);
        assert_eq!(report.learning_rates["stem"], 0.5);
        // body: 1 − 0.1·1 = 0.9.  stem: 1 − 0.5·(1 + 0.2·1) = 0.4.
        assert_eq!(values(&params, "body_0/mix")?, vec![0.9f32]);
        assert_eq!(values(&params, "stem/w0")?, vec![0.4f32]);

        // First match wins: a group that also matches "stem/" steals the parameter.
        let mut stolen =
            BTreeMap::from([("stem/w0".to_owned(), FlatTensor::new(vec![1], vec![1.0])?)]);
        let groups = vec![
            GroupConfig::new("everything", 0.25, &[""]),
            GroupConfig::new("stem", 0.5, &["stem/"]),
        ];
        let grads = objective.gradient(&stolen);
        let report = Sgd::new(groups).step(&mut stolen, &grads, &Scheduler::Constant)?;
        assert_eq!(report.tensors["stem/w0"].group, "everything");
        assert_eq!(values(&stolen, "stem/w0")?, vec![0.75f32]);
        Ok(())
    }

    #[test]
    fn a_parameter_no_group_owns_is_a_typed_error() -> Result<()> {
        let objective = Quadratic {
            weights: weights(&[("body_0/mix", &[1.0])]),
        };
        let mut params = BTreeMap::from([(
            "body_0/mix".to_owned(),
            FlatTensor::new(vec![1], vec![1.0])?,
        )]);
        let grads = objective.gradient(&params);
        let error = Sgd::new(vec![GroupConfig::new("stem", 0.1, &["stem/"])])
            .step(&mut params, &grads, &Scheduler::Constant)
            .err()
            .context("a parameter no group owns was accepted")?;
        assert!(
            matches!(&error, OptimError::Configuration(message) if message.contains("body_0/mix")),
            "unexpected error {error}"
        );
        // Fail-closed: the parameter did not move.
        assert_eq!(values(&params, "body_0/mix")?, vec![1.0f32]);
        Ok(())
    }

    #[test]
    fn missing_or_malformed_gradients_fail_closed() -> Result<()> {
        let start = || -> Result<ParamMap> {
            Ok(BTreeMap::from([(
                "w".to_owned(),
                FlatTensor::new(vec![2], vec![1.0, 2.0])?,
            )]))
        };
        let cases: Vec<(&str, GradMap)> = vec![
            ("missing", GradMap::new()),
            (
                "non-finite",
                GradMap::from([(
                    "w".to_owned(),
                    FlatTensor::new(vec![2], vec![1.0, f32::NAN])?,
                )]),
            ),
            (
                "shape",
                GradMap::from([("w".to_owned(), FlatTensor::new(vec![4], vec![1.0; 4])?)]),
            ),
            (
                "extra",
                GradMap::from([
                    ("w".to_owned(), FlatTensor::new(vec![2], vec![1.0, 2.0])?),
                    ("ghost".to_owned(), FlatTensor::new(vec![1], vec![1.0])?),
                ]),
            ),
        ];
        for (label, grads) in cases {
            let mut params = start()?;
            let error = Sgd::new(vec![GroupConfig::all(0.1)])
                .step(&mut params, &grads, &Scheduler::Constant)
                .err()
                .with_context(|| format!("{label} gradient was accepted"))?;
            assert!(
                matches!(
                    error,
                    OptimError::Tensor { .. } | OptimError::Configuration(_)
                ),
                "{label}: unexpected error {error}"
            );
            assert_eq!(
                values(&params, "w")?,
                vec![1.0f32, 2.0],
                "{label}: a refused step moved the parameter"
            );
        }
        Ok(())
    }

    #[test]
    fn state_round_trips_through_json_and_continues_identically() -> Result<()> {
        let objective = Quadratic {
            weights: weights(&[("a", &[1.0, 2.0]), ("b", &[0.5])]),
        };
        let start = || -> Result<ParamMap> {
            Ok(BTreeMap::from([
                ("a".to_owned(), FlatTensor::new(vec![2], vec![0.75, -1.25])?),
                ("b".to_owned(), FlatTensor::new(vec![1], vec![2.5])?),
            ]))
        };
        let groups = vec![GroupConfig::all(0.05).with_weight_decay(0.01)];
        let schedule = Scheduler::CosineDecay {
            total_steps: 10,
            min_ratio: 0.01,
        };

        let mut continuous = start()?;
        let mut rule = Adam::new(groups);
        for _ in 0..3 {
            let grads = objective.gradient(&continuous);
            rule.step(&mut continuous, &grads, &schedule)?;
        }
        let decoded: OptimizerState =
            serde_json::from_slice(&serde_json::to_vec(&rule.snapshot())?)?;
        assert_eq!(decoded, rule.snapshot(), "the state changed in JSON");
        let mut restored = Adam::from_state(decoded)?;
        assert_eq!(restored.step_count(), 3);

        let mut resumed = continuous.clone();
        for _ in 0..4 {
            let grads = objective.gradient(&continuous);
            rule.step(&mut continuous, &grads, &schedule)?;
            let grads = objective.gradient(&resumed);
            restored.step(&mut resumed, &grads, &schedule)?;
        }
        assert_eq!(
            continuous, resumed,
            "a JSON round-trip of the optimizer state changed the trajectory"
        );
        Ok(())
    }

    #[test]
    fn initialised_slots_expose_a_silently_reset_optimizer() -> Result<()> {
        // The detector a resume gate needs: a correct continuation allocates no slot, a reset
        // optimizer reports every slot as newly initialised.
        let objective = Quadratic {
            weights: weights(&[("w", &[1.0])]),
        };
        let mut params = BTreeMap::from([("w".to_owned(), FlatTensor::new(vec![1], vec![1.0])?)]);
        let schedule = Scheduler::Constant;
        let mut rule = SgdMomentum::new(vec![GroupConfig::all(0.1)]);
        let grads = objective.gradient(&params);
        let first = rule.step(&mut params, &grads, &schedule)?;
        assert_eq!(first.initialised_slots["w"], vec![Slot::Momentum]);
        let second = rule.step(&mut params, &grads, &schedule)?;
        ensure!(
            second.initialised_slots.is_empty(),
            "a continued run re-initialised its slots"
        );

        let mut state = rule.snapshot();
        state.slots.clear();
        let mut reset = SgdMomentum::from_state(state)?;
        let third = reset.step(&mut params, &grads, &schedule)?;
        assert_eq!(
            third.initialised_slots["w"],
            vec![Slot::Momentum],
            "a cleared state must be visible in the report"
        );
        Ok(())
    }

    #[test]
    fn state_validation_rejects_a_missing_or_foreign_slot() -> Result<()> {
        let objective = Quadratic {
            weights: weights(&[("w", &[1.0])]),
        };
        let mut params = BTreeMap::from([("w".to_owned(), FlatTensor::new(vec![1], vec![1.0])?)]);
        let mut adam = Adam::new(vec![GroupConfig::all(0.1)]);
        let grads = objective.gradient(&params);
        adam.step(&mut params, &grads, &Scheduler::Constant)?;

        let mut missing = adam.snapshot();
        if let Some(slots) = missing.slots.get_mut("w") {
            slots.slots.remove(&Slot::SecondMoment);
        }
        assert!(matches!(
            Adam::from_state(missing).err(),
            Some(OptimError::State(_))
        ));

        let mut foreign = adam.snapshot();
        if let Some(slots) = foreign.slots.get_mut("w") {
            slots.slots.insert(Slot::Momentum, vec![0.0]);
        }
        assert!(matches!(
            Adam::from_state(foreign).err(),
            Some(OptimError::State(_))
        ));

        // A state of the wrong kind is refused rather than reinterpreted.
        assert!(matches!(
            Sgd::from_state(adam.snapshot()).err(),
            Some(OptimError::State(_))
        ));
        Ok(())
    }

    #[test]
    fn f32_state_values_survive_a_json_round_trip_bit_for_bit() -> Result<()> {
        // Resume equality rests on this: if the serializer lost a bit of an Adam slot, a restored
        // run could not reproduce the uninterrupted one.
        let probes = [
            0.0f32,
            1.0,
            -1.5,
            0.1,
            1.9,
            0.004,
            1e-8,
            f32::MIN_POSITIVE,
            f32::MIN_POSITIVE / 3.0,
            f32::MAX,
            -f32::MAX,
            -7.0e-30,
            3.402_823_5e38,
        ];
        let decoded: Vec<f32> = serde_json::from_slice(&serde_json::to_vec(&probes)?)?;
        for (index, (before, after)) in probes.iter().zip(&decoded).enumerate() {
            assert_eq!(
                before.to_bits(),
                after.to_bits(),
                "probe {index} ({before:e}) changed in JSON to {after:e}"
            );
        }
        Ok(())
    }

    #[test]
    fn rehydrate_rebuilds_the_rule_from_a_state() -> Result<()> {
        let objective = Quadratic {
            weights: weights(&[("w", &[1.0])]),
        };
        let groups = vec![GroupConfig::all(0.1)];
        for (label, state) in [
            ("sgd", Sgd::new(groups.clone()).snapshot()),
            ("sgd_momentum", SgdMomentum::new(groups.clone()).snapshot()),
            ("adam", Adam::new(groups.clone()).snapshot()),
            ("adam_w", AdamW::new(groups).snapshot()),
        ] {
            let mut rule = rehydrate(state).with_context(|| format!("{label}: rehydrate"))?;
            let mut params =
                BTreeMap::from([("w".to_owned(), FlatTensor::new(vec![1], vec![1.0])?)]);
            let grads = objective.gradient(&params);
            let report = rule.step(&mut params, &grads, &Scheduler::Constant)?;
            assert_eq!(report.kind.name(), label);
            assert_eq!(rule.step_count(), 1);
            ensure!(
                params["w"].values[0] != 1.0,
                "{label} did not move the parameter"
            );
        }
        Ok(())
    }

    #[test]
    fn empty_parameter_map_is_a_no_op_step() -> Result<()> {
        let mut params = ParamMap::new();
        let grads = GradMap::new();
        let mut rule = Adam::new(vec![GroupConfig::all(0.1)]);
        let report = rule.step(&mut params, &grads, &Scheduler::Constant)?;
        assert_eq!(
            report.step, 0,
            "an empty step must not consume a step index"
        );
        assert!(report.tensors.is_empty());
        assert_eq!(rule.step_count(), 0);
        Ok(())
    }
}

#[cfg(test)]
mod update_mask_tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn inactive_values_keep_nonzero_momentum_and_decay_state() -> Result<()> {
        for kind in [
            OptimizerKind::Sgd,
            OptimizerKind::SgdMomentum,
            OptimizerKind::Adam,
            OptimizerKind::AdamW,
        ] {
            let groups = vec![GroupConfig::all(0.01).with_weight_decay(0.3)];
            let mut rule: Box<dyn ParameterUpdate> = match kind {
                OptimizerKind::Sgd => Box::new(Sgd::new(groups)),
                OptimizerKind::SgdMomentum => Box::new(SgdMomentum::new(groups)),
                OptimizerKind::Adam => Box::new(Adam::new(groups)),
                OptimizerKind::AdamW => Box::new(AdamW::new(groups)),
            };
            let mut params =
                ParamMap::from([("dense/bias".into(), FlatTensor::new(vec![2], vec![1., 2.])?)]);
            let grads = GradMap::from([(
                "dense/bias".into(),
                FlatTensor::new(vec![2], vec![0.5, -0.25])?,
            )]);
            rule.step(&mut params, &grads, &Scheduler::Constant)?;
            let before = params.clone();
            let state = rule.state();
            if kind != OptimizerKind::Sgd {
                assert!(state.slots["dense/bias"].slots.values().all(|s| s[0] != 0.));
            }
            let mask = UpdateMask::from([("dense/bias".into(), vec![false, true])]);
            let zeros =
                GradMap::from([("dense/bias".into(), FlatTensor::new(vec![2], vec![0., 0.])?)]);
            let mut unmasked = rehydrate(state.clone())?;
            let mut negative = before.clone();
            unmasked.step(&mut negative, &zeros, &Scheduler::Constant)?;
            assert_ne!(
                negative["dense/bias"].values[0].to_bits(),
                before["dense/bias"].values[0].to_bits()
            );
            let mut recovered = rehydrate(state.clone())?;
            let mut replay = before.clone();
            rule.step_masked(&mut params, &zeros, &Scheduler::Constant, &mask)?;
            recovered.step_masked(&mut replay, &zeros, &Scheduler::Constant, &mask)?;
            assert_eq!(
                params,
                before
                    .iter()
                    .map(|(n, p)| {
                        let mut p = p.clone();
                        p.values[1] = replay[n].values[1];
                        (n.clone(), p)
                    })
                    .collect()
            );
            assert_eq!(params, replay);
            assert_eq!(rule.state(), recovered.state());
            assert_eq!(rule.step_count(), 2);
            for (slot, values) in &state
                .slots
                .get("dense/bias")
                .map(|s| s.slots.clone())
                .unwrap_or_default()
            {
                assert_eq!(
                    values[0].to_bits(),
                    rule.state().slots["dense/bias"].slots[slot][0].to_bits()
                );
            }
            let after = rule.state();
            let saved = params.clone();
            assert!(
                rule.step_masked(
                    &mut params,
                    &zeros,
                    &Scheduler::Constant,
                    &UpdateMask::new()
                )
                .is_err()
            );
            assert_eq!(params, saved);
            assert_eq!(rule.state(), after);
        }
        Ok(())
    }
}
