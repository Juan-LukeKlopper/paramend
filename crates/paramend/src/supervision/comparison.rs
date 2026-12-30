//! Executable experimental comparison contracts.
//!
//! A configured arm is not an executed arm. Two configs can declare the same
//! budget and still differ in their *instantiated* initial tensors, initial
//! optimizer state, training stream or effective forward representation. Prose
//! protocols cannot catch that; this module can.
//!
//! The design is deliberately small. A [`Protocol`](crate::supervision::comparison::Protocol) names the comparison and
//! declares, per arm, the factors that must be identical and the one factor that
//! is permitted to differ. [`admit`](crate::supervision::comparison::admit) materialises every arm through the real
//! training runtime, hashes what the runtime will actually use before the first
//! optimizer step, and rejects the comparison when a declared equality fails.
//!
//! Equality is checked on materialised identities, never on configuration
//! strings. The identities are:
//!
//! - the initial master tensor map, through the runtime's own `initial()` and the
//!   canonical `model_tensor_sha256`;
//! - the selected tensor values and the non-selected (frozen) tensor values;
//! - the initial optimizer state, which is a fresh `AdamW` with empty slots;
//! - the actual loaded manifest hashes and the eligible record-ID set;
//! - the declared draw inputs (seed, cycle, exposure quota, source order);
//! - the update and exposure budget;
//! - the evaluation split and manifest identity;
//! - the effective first-forward weight map, built by asking the runtime for
//!   every parameter exactly as the graph does.
//!
//! The changed factor is required to differ, so a run that silently ignored the
//! intervention cannot pass as an intervention.
//!
//! This module does not claim that an admitted comparison is scientifically
//! valid. It proves only that the declared equalities held and the declared
//! difference existed.
//! Supervision identities bind target policies and loaded source identities;
//! they do not materialise target arrays or prove that an assignment changes
//! a particular example. Principal experiments need that independent control.

use super::{B, Config, CqLearning, Objective, Selection, Task, engine::Runtime};
use crate::{
    optim::{AdamW, ParameterUpdate},
    resume::{config_digest, model_tensor_sha256},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// What kind of difference a protocol permits between arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Intervention {
    /// The arms differ in their effective training-forward weights only.
    ///
    /// Master tensors, optimizer, data stream and budget must match, and the
    /// first effective forward identity must differ. This is the corrected
    /// compact-learning comparison: identical start, different forward.
    EffectiveForward,
    /// The arms differ in their initial master tensor values only.
    ///
    /// This is the ordinary PTQ-versus-compact-derived contrast.
    InitialMaster,
    /// The arms differ in which supervised records they draw.
    Supervision,
    /// The arms differ in the optimizer configuration only.
    Optimizer,
    /// The arms differ in the training objective only.
    ///
    /// This is the training-only supervision contrast: the same initial master,
    /// selection, frozen dependencies, optimizer, data stream and budget, with an
    /// additional training-time loss term and its own parameters. The deployed
    /// architecture is not part of the intervention.
    TrainingObjective,
}

/// One declared factor that admission can compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Factor {
    /// Identical initial FP32 master tensor values.
    InitialMaster,
    /// Identical selected tensor identities and initial values.
    Selection,
    /// Identical non-selected model tensor values.
    FrozenDependency,
    /// Identical optimizer groups, schedule and training backend.
    OptimizerConfig,
    /// Identical initial optimizer state, including the empty slot set.
    OptimizerState,
    /// Identical loaded training manifests and their hashes.
    TrainingSource,
    /// Identical eligible supervised record-ID set.
    SupervisionTargets,
    /// Identical declared draw inputs.
    SampleOrder,
    /// Identical update, accumulation and exposure budget.
    Budget,
    /// Identical evaluation split and manifest identity.
    EvaluationInput,
    /// Identical effective first-forward weight map.
    EffectiveForward,
    /// Identical training objective: the declared task weights, task identities and
    /// any additional training-time loss declaration.
    ///
    /// A comparison that changes the objective must hash this factor, or the
    /// exactly that way for assignment policy; this is the objective counterpart.
    TrainingObjective,
}

impl Factor {
    fn label(self) -> &'static str {
        match self {
            Self::InitialMaster => "initial_master",
            Self::Selection => "selection",
            Self::FrozenDependency => "frozen_dependency",
            Self::OptimizerConfig => "optimizer_config",
            Self::OptimizerState => "optimizer_state",
            Self::TrainingSource => "training_source",
            Self::SupervisionTargets => "supervision_targets",
            Self::SampleOrder => "sample_order",
            Self::Budget => "budget",
            Self::EvaluationInput => "evaluation_input",
            Self::EffectiveForward => "effective_forward",
            Self::TrainingObjective => "training_objective",
        }
    }
}

/// One condition in a comparison.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arm {
    /// Stable condition name, e.g. `b2` or `b3`.
    pub name: String,
    /// Path to an ordinary [`Config`] JSON file.
    pub config: PathBuf,
}

/// A frozen comparison contract.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protocol {
    /// Unique protocol identity. Written into every receipt.
    pub name: String,
    /// What is being compared, in one sentence.
    pub question: String,
    /// The permitted difference between arms.
    pub intervention: Intervention,
    /// The factor the intervention must actually change.
    pub changed: Factor,
    /// Declared equalities. `changed` must not appear here.
    pub identical: Vec<Factor>,
    /// Forbidden confounders recorded verbatim. Never checked mechanically
    /// because a confounder is a claim about intent, not an identity.
    pub forbidden: Vec<String>,
    /// Arms in admission order. The first arm is the reference.
    pub arms: Vec<Arm>,
    /// Promotion rule. Recorded verbatim; admission does not evaluate it.
    pub promotion: serde_json::Value,
    /// Falsification rule. Recorded verbatim.
    pub falsification: String,
}

/// The instantiated identity of one arm before the first optimizer step.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArmIdentity {
    /// Condition name.
    pub name: String,
    /// Path to the config that was materialised.
    pub config: PathBuf,
    /// SHA-256 of the config bytes as loaded.
    pub config_sha256: String,
    /// Digest of the config with `output` blanked.
    pub config_digest: String,
    /// `model_tensor_sha256` of the initial selected master map.
    pub initial_master: String,
    /// Hashed selected tensor names and initial values.
    pub selection: String,
    /// Selected names, layer extents and update masks, excluding initial values.
    pub selection_policy: String,
    /// Hashed non-selected model tensor values.
    pub frozen_dependency: String,
    /// Tracked objective list.
    pub objectives: Vec<String>,
    /// Optimizer kind, groups and hyperparameters hash.
    pub optimizer_config: String,
    /// Initial optimizer state hash, excluding groups checked by optimizer_config.
    pub optimizer_state: String,
    /// Number of allocated optimizer slots at step zero.
    pub optimizer_slots: usize,
    /// Combined loaded-source identity.
    pub training_source: String,
    /// Per-source names and hashes.
    pub sources: Vec<(String, String)>,
    /// Hashed eligible supervised record-ID set.
    pub supervision_targets: String,
    /// Declared draw inputs hash.
    pub sample_order: String,
    /// Optimizer updates.
    pub steps: u64,
    /// Microsteps per update.
    pub accumulation: usize,
    /// Total example exposures.
    pub exposures: u64,
    /// Declared evaluation interval.
    pub interval: u64,
    /// Evaluation split name.
    pub split: String,
    /// Manifest identity used for evaluation.
    pub evaluation_input: String,
    /// Declared compact-learning mode, if any.
    pub cq_learning: Option<CqLearning>,
    /// Declared CQ record identities.
    pub cq_records: Vec<String>,
    /// `model_tensor_sha256` of the weight map the first forward sees.
    pub effective_forward: String,
    /// Whether the effective forward map equals the initial master map.
    pub effective_forward_equals_master: bool,
    /// Selected tensor names in declaration order.
    pub selected: Vec<String>,
    /// Training objective identity: declared task weights plus any additional
    /// training-time loss and its parameters.
    ///
    /// Hashed as a value rather than compared by label, because the auxiliary
    /// mechanism is a numeric declaration: `aux_supervision` and `aux_weight`
    /// change the optimised function without changing the deployed architecture.
    pub training_objective: String,
}

impl ArmIdentity {
    /// Value of a declared factor, as a comparable string.
    pub fn factor(&self, f: Factor) -> String {
        match f {
            Factor::InitialMaster => self.initial_master.clone(),
            Factor::Selection => self.selection.clone(),
            Factor::FrozenDependency => self.frozen_dependency.clone(),
            Factor::OptimizerConfig => self.optimizer_config.clone(),
            Factor::OptimizerState => {
                format!("{} slots={}", self.optimizer_state, self.optimizer_slots)
            }
            Factor::TrainingSource => self.training_source.clone(),
            Factor::SupervisionTargets => self.supervision_targets.clone(),
            Factor::SampleOrder => self.sample_order.clone(),
            Factor::Budget => format!(
                "steps={} accumulation={} microsteps={} interval={}",
                self.steps,
                self.accumulation,
                self.steps * self.accumulation as u64,
                self.interval
            ),
            Factor::EvaluationInput => format!("{}:{}", self.split, self.evaluation_input),
            Factor::EffectiveForward => self.effective_forward.clone(),
            Factor::TrainingObjective => self.training_objective.clone(),
        }
    }
}

/// One named equality violation between two arms.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mismatch {
    /// Arm whose value is reported.
    pub arm: String,
    /// Reference arm.
    pub reference: String,
    /// The factor that differed.
    pub factor: String,
    /// Reference value.
    pub expected: String,
    /// Actual value.
    pub actual: String,
}

/// Schema version of the admission verdict document.
pub const VERDICT_SCHEMA_VERSION: u32 = 1;

/// Admission verdict for one protocol.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Verdict {
    /// Schema version of this verdict document.
    pub schema_version: u32,
    /// Protocol name.
    pub name: String,
    /// The question recorded in the protocol.
    pub question: String,
    /// The permitted intervention.
    pub intervention: Intervention,
    /// The factor expected to differ.
    pub changed: Factor,
    /// Declared equalities.
    pub identical: Vec<String>,
    /// Declared forbidden confounders.
    pub forbidden: Vec<String>,
    /// Instantiated identities.
    pub arms: Vec<ArmIdentity>,
    /// Equality violations. Non-empty means admission failed.
    pub mismatches: Vec<Mismatch>,
    /// Whether the changed factor actually differed between arms.
    pub changed_observed: bool,
    /// Whether admission passed.
    pub admitted: bool,
    /// Promotion rule recorded verbatim.
    pub promotion: serde_json::Value,
    /// Falsification rule.
    pub falsification: String,
    /// What a pass proves.
    pub scope: &'static str,
}

/// Canonical hash of a name/value tensor set.
///
/// Sorted by name, then name length, name bytes, element count and little-endian
/// `f32` bits. Shape-free because every value here is a flat declared extent, and
/// the name already fixes the tensor identity.
fn tensor_set_hash(pairs: &[(String, Vec<f32>)]) -> String {
    let mut sorted = pairs.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"paramend-tensor-set-v2");
    for (name, values) in &sorted {
        let n = name.len() as u64;
        bytes.extend_from_slice(&n.to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for v in values {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    crate::data::hash(&bytes)
}

fn optimizer_config_hash(c: &Config) -> Result<String> {
    Ok(crate::data::hash(&serde_json::to_vec(
        &serde_json::json!({
            "groups": c.optimizer_groups,
            "schedule": c.schedule,
            "backend": c.backend,
        }),
    )?))
}

fn optimizer_state_hash(state: &crate::optim::OptimizerState) -> String {
    let mut state = state.clone();
    // Groups describe the update rule, not accumulated optimizer state. Keeping
    // them here would prevent a valid optimizer-only intervention at empty slots.
    state.groups.clear();
    crate::data::hash(&serde_json::to_vec(&state).unwrap_or_default())
}

/// Declared draw inputs. Not a materialised draw.
///
/// The sampler is a deterministic function of these inputs, so equal inputs
/// imply an equal stream. Recording the inputs is what admission can do without
/// duplicating the training loop.
fn draw_inputs(c: &Config, eligible: &[String]) -> Result<String> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"paramend-draw-v2");
    bytes.extend_from_slice(&c.seed.to_le_bytes());
    bytes.extend_from_slice(&c.sampling_cycle.unwrap_or(0).to_le_bytes());
    bytes.extend_from_slice(&c.steps.to_le_bytes());
    bytes.extend_from_slice(&(c.accumulation as u64).to_le_bytes());
    // These fields change which source or task the trainer draws even when
    // the seed, manifest bytes and eligible record set are unchanged.
    bytes.extend_from_slice(&serde_json::to_vec(&sampling_policy(c)?)?);
    for e in eligible {
        bytes.extend_from_slice(&(e.len() as u64).to_le_bytes());
        bytes.extend_from_slice(e.as_bytes());
    }
    for source in &c.load_sources()? {
        bytes.extend_from_slice(&(source.name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(source.name.as_bytes());
        bytes.extend_from_slice(source.sha256.as_bytes());
    }
    if let Some(order) = &c.sample_order {
        for id in order {
            bytes.extend_from_slice(&(id.len() as u64).to_le_bytes());
            bytes.extend_from_slice(id.as_bytes());
        }
    }
    Ok(crate::data::hash(&bytes))
}

fn sampling_policy(c: &Config) -> Result<serde_json::Value> {
    Ok(serde_json::json!({
        "task_sampling": c.task_sampling,
        "source_exposure": c.exposure(c.steps * c.accumulation as u64)?,
        "active_objectives": c.objectives().into_iter().map(|o| {
            (o.task, o.weight > 0., o.start_step, o.end_step)
        }).collect::<Vec<_>>(),
    }))
}

/// Materialise one arm and hash what the trainer will actually use.
///
/// # Errors
/// Rejects an unreadable config, an invalid runtime, a config whose selected
/// tensors are empty, or a manifest that cannot be read.
pub fn identify(arm: &Arm) -> Result<ArmIdentity> {
    let bytes = std::fs::read(&arm.config)?;
    let c: Config = serde_json::from_slice(&bytes)?;
    let runtime = Runtime::<B>::new(&c)?;
    let initial = runtime.initial()?;
    ensure!(!initial.is_empty(), "arm selects no tensors");
    let master = model_tensor_sha256(&initial)?;
    // The effective first-forward values of the trainable representation. Frozen
    // tensors are equal by construction and are checked separately, so including
    // them here would only dilute this identity.
    let effective_map = runtime.effective_initial()?;
    let effective_forward = model_tensor_sha256(&effective_map)?;
    let selected_values = tensor_set_hash(
        &initial
            .iter()
            .map(|(n, t)| (n.clone(), t.values.clone()))
            .collect::<Vec<_>>(),
    );
    let selection_policy = crate::data::hash(&serde_json::to_vec(&serde_json::json!({
        "selections": c.parameters,
        "trainable_columns": c.trainable_columns,
        "freeze_inactive": c.freeze_inactive,
    }))?);
    let selection_hash =
        crate::data::hash(&serde_json::to_vec(&(selected_values, &selection_policy))?);
    let frozen = runtime
        .base
        .iter()
        .filter(|(n, _)| !initial.contains_key(*n))
        .map(|(n, t)| (n.clone(), t.values.clone()))
        .collect::<Vec<_>>();
    let frozen_dependency = crate::data::hash(&serde_json::to_vec(&(
        tensor_set_hash(&frozen),
        &runtime.archive,
    ))?);
    let sources = c
        .load_sources()?
        .into_iter()
        .map(|s| (s.name.clone(), s.sha256.clone()))
        .collect::<Vec<_>>();
    let eligible = eligible_records(&c)?;
    let sample_order = draw_inputs(&c, &eligible)?;
    let supervision_targets = supervision_target_identity(&c, &eligible)?;
    let optimizer = AdamW::new(c.optimizer_groups.clone());
    let state = optimizer.state();
    let slots = state.slots.values().map(|t| t.slots.len()).sum::<usize>();
    Ok(ArmIdentity {
        name: arm.name.clone(),
        config: arm.config.clone(),
        config_sha256: crate::data::hash(&bytes),
        config_digest: config_digest(&arm.config)?,
        effective_forward_equals_master: effective_forward == master,
        initial_master: master,
        selection: selection_hash,
        selection_policy,
        frozen_dependency,
        objectives: c.objectives().iter().map(objective_label).collect(),
        training_objective: training_objective_identity(&c)?,
        optimizer_config: optimizer_config_hash(&c)?,
        optimizer_state: optimizer_state_hash(&state),
        optimizer_slots: slots,
        training_source: c.sources_identity()?,
        sources,
        supervision_targets,
        sample_order,
        steps: c.steps,
        accumulation: c.accumulation,
        exposures: c.steps * c.accumulation as u64,
        interval: c.interval,
        split: c.evaluation_split().to_owned(),
        evaluation_input: c.sources_identity()?,
        cq_learning: c.cq_learning,
        cq_records: c
            .cq_records
            .iter()
            .map(|r| format!("{}@{}", r.name, r.record))
            .collect(),
        effective_forward,
        selected: c.parameters.iter().map(selection_label).collect(),
    })
}

/// Which examples are supervised and how their targets are interpreted.
///
/// The supervised record set alone does not describe the targets: two arms can draw
/// the same records and still ask the head to predict different cells, so the
/// assignment policy is part of this identity. Omitting it would let a silently
/// ignored supervision intervention pass admission.
///
/// Loss-family declarations and their weights do NOT belong here. A loss weight
/// changes the optimised function, not the target set; hashing it here made an
/// objective comparison report a supervision mismatch while simultaneously
/// reporting no objective difference, so the declared intervention was invisible
/// to the factor it named.
fn supervision_target_identity(c: &Config, eligible: &[String]) -> Result<String> {
    let mut sorted = eligible.to_vec();
    sorted.sort();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"paramend-targets-v2");
    bytes.extend_from_slice(sorted.join("\u{0}").as_bytes());
    bytes.extend_from_slice(b"positive_radius=");
    bytes.extend_from_slice(&(c.positive_radius as u64).to_le_bytes());
    bytes.extend_from_slice(b"objectives=");
    for objective in c.objectives() {
        bytes.extend_from_slice(objective_label(&objective).as_bytes());
        bytes.push(0);
    }
    bytes.extend_from_slice(&serde_json::to_vec(&serde_json::json!({
        "max_sequence": c.max_sequence,
        "alternate_choice_order": c.alternate_choice_order,
        "supplied_semantic_region": c.supplied_semantic_region,
    }))?);
    Ok(crate::data::hash(&bytes))
}

/// What function the arm optimises: declared tasks plus every loss-family term.
///
/// Two arms can draw identical records and still optimise a different function, so
/// every declared loss and weight is hashed as a value rather than compared by
/// label.
/// Test-only accessor for the training-objective identity.
///
/// Exposed so a library test can assert that a newly declared objective term is
/// actually visible to admission. A private hash with no accessor is exactly how
/// an intervention becomes invisible to the comparison it exists to support.
#[cfg(test)]
pub fn training_objective_identity_for_test(c: &Config) -> String {
    training_objective_identity(c).unwrap_or_default()
}

fn training_objective_identity(c: &Config) -> Result<String> {
    Ok(crate::data::hash(&serde_json::to_vec(
        &serde_json::json!({
            "objectives": c.objectives().iter().map(objective_label).collect::<Vec<_>>(),
            "aux_supervision": c.aux_supervision,
            "aux_weight": c.aux_weight,
            "cq_learning": c.cq_learning,
            "mask_dice_weight": c.mask_dice_weight,
            "mask_teacher_weight": c.mask_teacher_weight,
            "mask_teacher_sha256": c.mask_teacher_sha256,
            "proposal_retention_weight": c.proposal_retention_weight,
            "semantic_objective": c.semantic_objective,
            "semantic_paired_weight": c.semantic_paired_weight,
            "semantic_paired_margin": c.semantic_paired_margin,
            "label_smoothing": c.label_smoothing,
        }),
    )?))
}

fn objective_label(o: &Objective) -> String {
    format!(
        "{:?}:{}:{}-{}",
        o.task,
        o.weight,
        o.start_step,
        o.end_step
            .map_or_else(|| "end".to_owned(), |e| e.to_string())
    )
}

fn selection_label(s: &Selection) -> String {
    match s.layer {
        Some(l) => format!("{}@{l}", s.name),
        None => s.name.clone(),
    }
}

/// Train records that at least one positive-weight objective can supervise.
fn eligible_records(c: &Config) -> Result<Vec<String>> {
    let mut ids = Vec::new();
    for source in c.load_sources()? {
        for record in &source.manifest.records {
            if record.split != "train" {
                continue;
            }
            let supervised = c.objectives().iter().any(|o| {
                o.weight > 0.
                    && o.start_step < c.steps
                    && o.end_step.is_none_or(|e| e > 0)
                    && super::engine::annotated(o.task, record)
            });
            if supervised {
                ids.push(record.id.clone());
            }
        }
    }
    ensure!(!ids.is_empty(), "no supervised training records");
    Ok(ids)
}

fn validate_protocol(protocol: &Protocol) -> Result<()> {
    ensure!(
        protocol.arms.len() >= 2,
        "a comparison needs at least two arms"
    );
    ensure!(
        !protocol.identical.contains(&protocol.changed),
        "the changed factor cannot also be declared identical"
    );
    let expected = match protocol.intervention {
        Intervention::EffectiveForward => Factor::EffectiveForward,
        Intervention::InitialMaster => Factor::InitialMaster,
        Intervention::Supervision => Factor::SupervisionTargets,
        Intervention::Optimizer => Factor::OptimizerConfig,
        Intervention::TrainingObjective => Factor::TrainingObjective,
    };
    ensure!(
        expected == protocol.changed,
        "intervention {:?} requires changed factor {:?}, not {:?}",
        protocol.intervention,
        expected,
        protocol.changed
    );
    let all = [
        Factor::InitialMaster,
        Factor::Selection,
        Factor::FrozenDependency,
        Factor::OptimizerConfig,
        Factor::OptimizerState,
        Factor::TrainingSource,
        Factor::SupervisionTargets,
        Factor::SampleOrder,
        Factor::Budget,
        Factor::EvaluationInput,
        Factor::EffectiveForward,
        Factor::TrainingObjective,
    ];
    for factor in all {
        // Changing master values also changes the value-bearing selection hash
        // and may change the effective forward. Selection structure is checked
        // separately below. All other interventions permit only one difference.
        let permitted = factor == expected
            || (protocol.intervention == Intervention::InitialMaster
                && matches!(factor, Factor::Selection | Factor::EffectiveForward));
        ensure!(
            permitted || protocol.identical.contains(&factor),
            "intervention {:?} requires identical factor {:?}",
            protocol.intervention,
            factor
        );
    }
    Ok(())
}

/// Materialise every arm, check mandatory equalities and check the intervention.
///
/// # Errors
/// Rejects incomplete or inconsistent protocols and invalid runtime inputs.
/// Failed materialised comparisons return a verdict with `admitted = false`.
pub fn admit(protocol: &Protocol) -> Result<Verdict> {
    validate_protocol(protocol)?;
    let arms = protocol
        .arms
        .iter()
        .map(identify)
        .collect::<Result<Vec<_>>>()?;
    let reference = &arms[0];
    let mut mismatches = Vec::new();
    for arm in &arms[1..] {
        if arm.selection_policy != reference.selection_policy {
            mismatches.push(Mismatch {
                arm: arm.name.clone(),
                reference: reference.name.clone(),
                factor: "selection_structure".into(),
                expected: reference.selection_policy.clone(),
                actual: arm.selection_policy.clone(),
            });
        }
        for factor in &protocol.identical {
            let (a, b) = (arm.factor(*factor), reference.factor(*factor));
            if a != b {
                mismatches.push(Mismatch {
                    arm: arm.name.clone(),
                    reference: reference.name.clone(),
                    factor: factor.label().to_owned(),
                    expected: b,
                    actual: a,
                });
            }
        }
    }
    let changed_observed = arms[1..]
        .iter()
        .all(|arm| arm.factor(protocol.changed) != reference.factor(protocol.changed));
    if !changed_observed {
        mismatches.push(Mismatch {
            arm: arms[1].name.clone(),
            reference: reference.name.clone(),
            factor: format!("{} (required to differ)", protocol.changed.label()),
            expected: "a different value from the reference".to_owned(),
            actual: "the same value".to_owned(),
        });
    }
    Ok(Verdict {
        schema_version: VERDICT_SCHEMA_VERSION,
        name: protocol.name.clone(),
        question: protocol.question.clone(),
        intervention: protocol.intervention,
        changed: protocol.changed,
        identical: protocol
            .identical
            .iter()
            .map(|f| f.label().to_owned())
            .collect(),
        forbidden: protocol.forbidden.clone(),
        admitted: mismatches.is_empty(),
        arms,
        mismatches,
        changed_observed,
        promotion: protocol.promotion.clone(),
        falsification: protocol.falsification.clone(),
        scope: "instantiated weights and state plus policy/input hashes; target arrays are not materialised; a pass does not establish scientific validity",
    })
}

/// Write an admission verdict, refusing to overwrite.
///
/// # Errors
/// Rejects an existing destination, or a failed write.
pub fn write_verdict(verdict: &Verdict, output: &std::path::Path) -> Result<()> {
    use std::io::Write;
    let bytes = serde_json::to_vec_pretty(verdict)?;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    file.write_all(&bytes)?;
    Ok(())
}

/// Names of the tasks a config declares, for reporting.
pub fn declared_tasks(c: &Config) -> Vec<Task> {
    c.objectives().iter().map(|o| o.task).collect()
}

/// Reasons a config cannot enter an effective-forward comparison.
///
/// A comparator that ignores these would admit a comparison whose "changed"
/// factor is a mode that cannot change anything.
pub fn effective_forward_blockers(c: &Config) -> Vec<String> {
    let mut out = Vec::new();
    if c.cq_learning.is_none() {
        out.push("no cq_learning mode declared".to_owned());
        return out;
    }
    let cq = c.cq_learning == Some(CqLearning::CompactInit);
    let selected: BTreeMap<&str, &Selection> =
        c.parameters.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut touched = 0usize;
    for record in &c.cq_records {
        if let Some(s) = selected.get(record.name.as_str()) {
            if s.layer.is_none() {
                touched += 1;
            } else {
                out.push(format!("{} uses a layer selection", record.name));
            }
        } else {
            out.push(format!("{} is declared but not selected", record.name));
        }
    }
    if touched == 0 {
        out.push("no declared CQ record is a selected whole tensor".to_owned());
    }
    if cq {
        out.push(
            "compact_init trains a continuous master; its first forward equals its init".to_owned(),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Result<Config> {
        Ok(serde_json::from_value(serde_json::json!({
            "model":"unused", "archive":"unused", "manifest":"unused",
            "cache":"unused", "output":"unused", "task":"detection",
            "parameters":[], "optimizer_groups":[], "schedule":"Constant",
            "steps":8, "accumulation":2, "interval":4, "seed":1,
            "max_sequence":128, "label_smoothing":0.0,
        }))?)
    }

    #[test]
    fn tensor_set_digest_matches_an_independent_tiny_calculation() {
        let pairs = vec![
            ("b".to_owned(), vec![0.0f32]),
            ("a".to_owned(), vec![1.0f32, -0.0f32]),
        ];
        assert_eq!(
            tensor_set_hash(&pairs),
            "669c3c74d4d0f6084261380ebb59c19523559d970bac9e385131e1647b218dc5"
        );
        // Signed zero is distinct in the f32 bit encoding.
        let signed = vec![
            ("b".to_owned(), vec![0.0f32]),
            ("a".to_owned(), vec![1.0f32, 0.0f32]),
        ];
        assert_ne!(tensor_set_hash(&pairs), tensor_set_hash(&signed));
    }

    #[test]
    fn a_changed_loss_weight_moves_the_objective_identity_and_not_the_target_set() -> Result<()> {
        // A loss-family declaration changes the optimised function. Hashing it as a
        // supervision-target change made an objective comparison claim a target
        // mismatch while reporting no objective difference, so the declared
        // intervention was invisible to the factor it named.
        let records = vec!["a".to_owned(), "b".to_owned()];
        let original = config()?;
        let mut changed = original.clone();
        changed.mask_teacher_weight = 0.00056;
        changed.mask_teacher_sha256 = Some("a".repeat(64));
        assert_eq!(
            supervision_target_identity(&original, &records)?,
            supervision_target_identity(&changed, &records)?,
            "a loss weight must not be reported as a target-set change"
        );
        assert_ne!(
            training_objective_identity(&original)?,
            training_objective_identity(&changed)?,
            "a loss weight must be visible to the objective identity"
        );
        // A pure target-set change must still move the target identity, and so
        // must a different record set.
        let mut retargeted = original.clone();
        retargeted.positive_radius = 1;
        retargeted.task = Task::Detection;
        assert_ne!(
            supervision_target_identity(&original, &records)?,
            supervision_target_identity(&retargeted, &records)?,
        );
        let mut other_records = records.clone();
        other_records.push("c".to_owned());
        assert_ne!(
            supervision_target_identity(&original, &records)?,
            supervision_target_identity(&original, &other_records)?,
        );
        // And the objective identity must not change on a target-set change alone.
        assert_eq!(
            training_objective_identity(&original)?,
            training_objective_identity(&retargeted)?,
        );
        Ok(())
    }

    #[test]
    fn optimizer_identity_rejects_schedule_drift() -> Result<()> {
        let original = config()?;
        let mut changed = original.clone();
        changed.schedule = crate::optim::Scheduler::StepDecay {
            step_size: 2,
            gamma: 0.5,
        };
        assert_ne!(
            optimizer_config_hash(&original)?,
            optimizer_config_hash(&changed)?
        );
        Ok(())
    }

    #[test]
    fn sample_identity_rejects_mixture_and_task_policy_drift() -> Result<()> {
        let mut original = config()?;
        original.manifest = None;
        original.sources = serde_json::from_value(serde_json::json!([
            {"name":"a", "manifest":"unused-a", "weight":1.0},
            {"name":"b", "manifest":"unused-b", "weight":1.0},
        ]))?;
        let identity = sampling_policy(&original)?;
        let mut changed = original.clone();
        changed.sources[0].weight = 3.0;
        assert_ne!(identity, sampling_policy(&changed)?);
        changed = original.clone();
        changed.task_sampling = super::super::TaskSampling::Balanced;
        assert_ne!(identity, sampling_policy(&changed)?);
        changed = original.clone();
        changed.objectives = vec![Objective {
            task: Task::Detection,
            weight: 1.,
            start_step: 1,
            end_step: None,
        }];
        assert_ne!(identity, sampling_policy(&changed)?);
        Ok(())
    }

    fn protocol(intervention: Intervention, changed: Factor) -> Protocol {
        Protocol {
            name: "fixture".into(),
            question: "fixture".into(),
            intervention,
            changed,
            identical: vec![
                Factor::InitialMaster,
                Factor::Selection,
                Factor::FrozenDependency,
                Factor::OptimizerConfig,
                Factor::OptimizerState,
                Factor::TrainingSource,
                Factor::SupervisionTargets,
                Factor::SampleOrder,
                Factor::Budget,
                Factor::EvaluationInput,
                Factor::EffectiveForward,
                Factor::TrainingObjective,
            ]
            .into_iter()
            .filter(|factor| *factor != changed)
            .collect(),
            forbidden: vec![],
            arms: vec![
                Arm {
                    name: "a".into(),
                    config: "unused-a".into(),
                },
                Arm {
                    name: "b".into(),
                    config: "unused-b".into(),
                },
            ],
            promotion: serde_json::Value::Null,
            falsification: "fixture".into(),
        }
    }

    #[test]
    fn protocols_cannot_omit_required_equalities() -> Result<()> {
        for (intervention, changed) in [
            (Intervention::EffectiveForward, Factor::EffectiveForward),
            (Intervention::Supervision, Factor::SupervisionTargets),
            (Intervention::Optimizer, Factor::OptimizerConfig),
            (Intervention::TrainingObjective, Factor::TrainingObjective),
        ] {
            let complete = protocol(intervention, changed);
            validate_protocol(&complete)?;
            for omitted in &complete.identical {
                let mut incomplete = complete.clone();
                incomplete.identical.retain(|factor| factor != omitted);
                assert!(
                    validate_protocol(&incomplete).is_err(),
                    "accepted missing {omitted:?}"
                );
            }
        }
        let mut wrong = protocol(Intervention::EffectiveForward, Factor::OptimizerConfig);
        assert!(validate_protocol(&wrong).is_err());
        wrong = protocol(Intervention::InitialMaster, Factor::InitialMaster);
        wrong
            .identical
            .retain(|factor| !matches!(factor, Factor::Selection | Factor::EffectiveForward));
        validate_protocol(&wrong)?;
        Ok(())
    }
}
