//! Real multi-task search using the maintained supervision and HPO engines.
//!
//! Paths in the TOML file are absolute. A resource queue is optional.
//! Training templates are existing supervision JSON configurations. Search changes
//! only the common learning rate and proposal-retention weight. Each retry starts
//! the same trial from its original source in a fresh attempt directory. Completed
//! trials are never executed again. See `docs/guides/EXPERIMENTS.md`.
use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use paramend::{deployment_eval, hpo::*, supervision};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

const FP32: &str = "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd";
const COMPACT: &str = "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237";

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}
#[derive(Subcommand)]
enum Action {
    /// Validate bound configuration and data without creating a study or training.
    Validate { config: PathBuf },
    /// Prepare a two-update engineering smoke from a valid experiment. No training.
    PrepareSmoke { config: PathBuf, output: PathBuf },
    /// Run or resume the frozen study. Missing required metrics remain infeasible.
    Run { config: PathBuf },
    /// Read the existing journal without executing any trial.
    Inspect { config: PathBuf },
    /// Re-run a recorded trial from the original source in a fresh directory.
    Reproduce {
        config: PathBuf,
        trial: u64,
        output: PathBuf,
    },
    /// Compare exact selected parameter ownership in two supervision configs.
    InspectOwnership {
        left: PathBuf,
        right: PathBuf,
        output: PathBuf,
        /// Exit with an error if the configurations overlap. No merge is done.
        #[arg(long)]
        require_disjoint: bool,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BoundFile {
    path: PathBuf,
    sha256: String,
}
impl BoundFile {
    fn verify(&self) -> Result<()> {
        ensure!(
            self.path.is_absolute(),
            "asset path must be absolute: {}",
            self.path.display()
        );
        ensure!(
            hash(&self.path)? == self.sha256,
            "asset hash mismatch: {}",
            self.path.display()
        );
        Ok(())
    }
    fn json(&self) -> Result<Value> {
        self.verify()?;
        Ok(serde_json::from_slice(&fs::read(&self.path)?)?)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Template {
    seed: u64,
    config: BoundFile,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Evaluation {
    /// Unique capability name. Raw metrics use `packed.NAME` and `.gain`.
    name: String,
    config: BoundFile,
    baseline: BoundFile,
    /// JSON pointer to the declared metric in each deployment summary.
    metric_pointer: String,
    /// Required annotation and metric-scope statement, retained in evidence.
    scope: String,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Admission {
    name: String,
    evidence: BoundFile,
    pointer: String,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Retention {
    evaluator: BoundFile,
    /// Existing evaluator config containing original-source reference and policy.
    config: BoundFile,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    schema_version: u32,
    name: String,
    output: PathBuf,
    study_seed: u64,
    max_configurations: usize,
    #[serde(default)]
    max_wall_seconds: Option<f64>,
    learning_rate: [f64; 2],
    retention_weights: Vec<f64>,
    templates: Vec<Template>,
    objectives: Vec<ObjectiveSpec>,
    #[serde(default)]
    constraints: Vec<MetricConstraint>,
    /// Python with the existing pinned local exporter/scorer dependencies.
    python: PathBuf,
    exporter: BoundFile,
    compact_origin: BoundFile,
    evaluations: Vec<Evaluation>,
    #[serde(default)]
    admissions: Vec<Admission>,
    #[serde(default)]
    retention: Option<Retention>,
}

fn hash(path: &Path) -> Result<String> {
    Ok(hex::encode(Sha256::digest(fs::read(path)?)))
}
fn write_new(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    serde_json::to_writer_pretty(&mut f, value)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    Ok(())
}
fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
fn bound(path: &Path) -> Result<BoundFile> {
    Ok(BoundFile {
        path: path.to_path_buf(),
        sha256: hash(path)?,
    })
}
fn numeric(value: &Value) -> Result<f64> {
    let n = if let Some(n) = value.as_f64() {
        n
    } else if let Some(b) = value.as_bool() {
        f64::from(u8::from(b))
    } else {
        bail!("metric is not numeric or boolean")
    };
    ensure!(n.is_finite(), "metric is nonfinite");
    Ok(n)
}

impl Config {
    fn load(path: &Path) -> Result<Self> {
        let c: Self = toml::from_str(&fs::read_to_string(path)?)?;
        ensure!(c.schema_version == 1, "unsupported experiment schema");
        ensure!(
            c.output.is_absolute() && c.python.is_absolute(),
            "output and Python paths must be absolute"
        );
        ensure!(
            c.compact_origin.sha256 == COMPACT,
            "original compact source required"
        );
        c.compact_origin.verify()?;
        c.exporter.verify()?;
        ensure!(!c.templates.is_empty(), "no training templates");
        ensure!(
            !c.retention_weights.is_empty()
                && c.retention_weights
                    .iter()
                    .all(|w| w.is_finite() && *w >= 0. && *w <= f32::MAX as f64),
            "retention choices must be finite nonnegative f32 values"
        );
        ensure!(c.learning_rate[0] > 0., "learning rate must be positive");
        let mut seeds = BTreeSet::new();
        let mut source = None;
        for t in &c.templates {
            ensure!(seeds.insert(t.seed), "duplicate training seed");
            t.config.verify()?;
            let base = supervision::Config::load(&t.config.path)?;
            ensure!(base.seed == t.seed, "template seed differs");
            ensure!(
                hash(&base.model)? == FP32 && hash(&base.archive)? == COMPACT,
                "template original source identity differs"
            );
            let sources = base.declared_sources()?;
            ensure!(
                base.model.is_absolute()
                    && base.archive.is_absolute()
                    && sources.iter().all(|s| s.manifest.is_absolute()
                        && s.cache
                            .clone()
                            .or_else(|| base.cache.clone())
                            .is_some_and(|c| c.is_absolute())),
                "template assets must use absolute paths"
            );
            verify_selections(&base.parameters)?;
            validate_samples(&base)?;
            ensure!(
                base.trainable_columns.is_none()
                    && base.backend == supervision::TrainingBackend::Cpu
                    && base.cq_learning.is_none(),
                "unsupported training mode"
            );
            ensure!(
                base.objectives.len() == 2
                    && base
                        .objectives
                        .iter()
                        .any(|o| o.task == supervision::Task::Detection && o.weight > 0.)
                    && base
                        .objectives
                        .iter()
                        .any(|o| o.task == supervision::Task::Text && o.weight > 0.),
                "both original detection/text objectives required"
            );
            let ids = base
                .sample_order
                .as_ref()
                .context("explicit sample order required")?;
            ensure!(
                ids.len() as u64
                    == base
                        .steps
                        .checked_mul(base.accumulation as u64)
                        .context("sample count overflow")?,
                "sample order length differs"
            );
            let mut identity = serde_json::to_value(&base)?;
            for key in ["seed", "sample_order", "output"] {
                identity
                    .as_object_mut()
                    .context("template must be an object")?
                    .remove(key);
            }
            if let Some(prior) = &source {
                ensure!(
                    prior == &identity,
                    "paired templates differ beyond seed/sample order/output"
                );
            } else {
                source = Some(identity);
            }
        }
        let mut names = BTreeSet::new();
        ensure!(
            !c.evaluations.is_empty(),
            "no actual deployment evaluations"
        );
        for e in &c.evaluations {
            ensure!(
                names.insert(&e.name)
                    && !e.name.is_empty()
                    && e.name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                    && !e.scope.is_empty(),
                "duplicate/unsafe evaluation name or empty scope"
            );
            let config: deployment_eval::Config = serde_json::from_value(e.config.json()?)?;
            let baseline = e.baseline.json()?;
            verify_baseline(&config, &baseline)?;
            numeric(
                baseline
                    .pointer(&e.metric_pointer)
                    .context("baseline metric absent")?,
            )?;
        }
        let mut admission_names = BTreeSet::new();
        for a in &c.admissions {
            ensure!(
                admission_names.insert(&a.name)
                    && !a.name.starts_with("packed.")
                    && ![
                        "packed_export",
                        "ownership_admission",
                        "segmentation_delta_lower95",
                        "trial_seconds"
                    ]
                    .contains(&a.name.as_str()),
                "duplicate or reserved admission metric name"
            );
            numeric(
                a.evidence
                    .json()?
                    .pointer(&a.pointer)
                    .context("admission metric absent")?,
            )?;
        }
        if let Some(r) = &c.retention {
            r.evaluator.verify()?;
            verify_retention_reference(&r.config.json()?)?;
        }
        // Validate the search and frozen constraints before creating output.
        Study::new(c.spec()?, Box::new(MemoryStorage::new()))?;
        Ok(c)
    }
    fn spec(&self) -> Result<StudySpec> {
        let space = SearchSpace::new()
            .param(ParamSpec::log_float(
                "learning_rate",
                self.learning_rate[0],
                self.learning_rate[1],
            ))
            .param(ParamSpec::categorical(
                "proposal_retention_weight",
                self.retention_weights
                    .iter()
                    .copied()
                    .map(ParamValue::Float),
            ))
            .validate()?;
        let mut spec = StudySpec::new(&self.name, space, self.objectives.clone());
        spec.constraints = self.constraints.clone();
        spec.seeds = self.templates.iter().map(|t| t.seed).collect();
        spec.seed = self.study_seed;
        spec.max_configurations = self.max_configurations;
        spec.max_wall_seconds = self.max_wall_seconds;
        spec.sampler = SamplerChoice::Random(RandomSampler::new(self.study_seed));
        spec.pruner = PrunerChoice::None(NopPruner);
        Ok(spec)
    }
    fn identity(&self, path: &Path) -> Result<Value> {
        let mut assets = Vec::new();
        for t in &self.templates {
            let base = supervision::Config::load(&t.config.path)?;
            assets.push(json!({"seed":t.seed,"config":t.config,"model":bound(&base.model)?,"archive":bound(&base.archive)?,"manifest":bound(&base.single_manifest()?)?,"cache":base.cache}));
        }
        Ok(
            json!({"schema_version":1,"config":bound(path)?,"source_fingerprint":env!("PARAMEND_SOURCE_SHA256"),"adapter_sha256":adapter_sha256(),"templates":assets,"trial_retry":"same trial identity, fresh attempt, original-source restart; no independent replicate claim"}),
        )
    }
}

fn adapter_sha256() -> String {
    hex::encode(Sha256::digest(include_bytes!("multitask_experiment.rs")))
}

fn validate_samples(base: &supervision::Config) -> Result<supervision::Manifest> {
    ensure!(
        base.steps > 0 && (1..=64).contains(&base.accumulation) && base.interval > 0,
        "invalid training resource budget"
    );
    ensure!(
        base.objectives
            .iter()
            .all(|o| o.weight.is_finite() && o.weight >= 0.),
        "objective weights must be finite and nonnegative"
    );
    let manifest = supervision::Manifest::load(&base.single_manifest()?)?;
    let order = base
        .sample_order
        .as_ref()
        .context("explicit sample order required")?;
    for (ordinal, id) in order.iter().enumerate() {
        let step = ordinal as u64 / base.accumulation as u64;
        ensure!(
            manifest.records.iter().any(|r| {
                r.id == *id
                    && r.split == "train"
                    && base.objectives.iter().any(|o| {
                        o.weight > 0.
                            && step >= o.start_step
                            && o.end_step.is_none_or(|end| step < end)
                            && match o.task {
                                supervision::Task::Detection => r.detection_supervised(),
                                supervision::Task::Text => r.text_supervised(),
                                _ => false,
                            }
                    })
            }),
            "planned sample {id} at ordinal {ordinal} has no active admitted training task"
        );
    }
    Ok(manifest)
}

fn validation_summary(c: &Config, path: &Path) -> Result<Value> {
    let mut templates = Vec::new();
    for t in &c.templates {
        let train = supervision::Config::load(&t.config.path)?;
        templates.push(json!({
            "seed": t.seed, "config": t.config, "updates": train.steps,
            "accumulation": train.accumulation, "objectives": train.objectives,
            "selected_parameters": train.parameters, "manifest": bound(&train.single_manifest()?)?,
            "sample_order": train.sample_order, "backend": train.backend,
        }));
    }
    Ok(json!({
        "valid": true, "config": bound(path)?, "study": c.name, "output": c.output,
        "templates": templates, "max_configurations": c.max_configurations,
        "learning_rate": c.learning_rate, "retention_weights": c.retention_weights,
        "objectives": c.objectives, "constraints": c.constraints,
        "study_created": false, "training_executed": false,
        "scope": "configuration, bound files, original assets, selected ownership, manifest and active sample schedule; runtime feature-cache and numerical admission are checked at execution",
    }))
}

fn prepare_smoke(config: &Path, output: &Path) -> Result<PathBuf> {
    ensure!(output.is_absolute(), "smoke output must be absolute");
    let mut c = Config::load(config)?;
    let first = c.templates.first().context("no training template")?.clone();
    let mut train = supervision::Config::load(&first.config.path)?;
    let manifest = validate_samples(&train)?;
    let order = train
        .sample_order
        .as_ref()
        .context("explicit sample order required")?;
    let choose = |text: bool| -> Result<String> {
        order
            .iter()
            .find(|id| {
                manifest.records.iter().any(|r| {
                    r.id == **id
                        && r.split == "train"
                        && if text {
                            r.text_supervised()
                        } else {
                            r.detection_supervised()
                        }
                })
            })
            .cloned()
            .context("sample order must contain both admitted detection and text samples")
    };
    let samples = vec![choose(false)?, choose(true)?];
    train.steps = 2;
    train.accumulation = 1;
    train.interval = 2;
    train.sample_order = Some(samples);
    train.proposal_retention_weight = 0.;
    train.output = output.join("training-template-output");
    for objective in &mut train.objectives {
        objective.start_step = 0;
        objective.end_step = None;
    }
    validate_samples(&train)?;
    fs::create_dir(output)?;
    let template = output.join("training.json");
    write_new(&template, &train)?;
    c.name = format!("{}-smoke", c.name);
    c.output = output.join("study");
    c.max_configurations = 1;
    c.learning_rate = [1e-4, 1e-4];
    c.retention_weights = vec![0.];
    c.templates = vec![Template {
        seed: first.seed,
        config: bound(&template)?,
    }];
    let destination = output.join("experiment.toml");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&destination)?;
    file.write_all(toml::to_string_pretty(&c)?.as_bytes())?;
    file.sync_all()?;
    write_new(
        &output.join("preparation.json"),
        &json!({
            "source": bound(config)?, "experiment": bound(&destination)?,
            "training": bound(&template)?, "training_executed": false,
            "scope": "two-update engineering smoke; first source seed; first admitted detection and text samples; both task schedules active; lr 1e-4; retention weight zero; source evaluations and constraints unchanged; not a useful-model claim",
        }),
    )?;
    Ok(destination)
}

fn verify_selections(parameters: &[supervision::Selection]) -> Result<()> {
    ensure!(
        parameters.len() == 18
            && parameters.iter().all(|p| p.layer.is_none())
            && parameters
                .iter()
                .map(|p| p.name.as_str())
                .collect::<BTreeSet<_>>()
                == paramend::neck::parameter_shapes()
                    .iter()
                    .map(|(name, _)| *name)
                    .collect(),
        "example admits only the exact original18 shared dense tensors"
    );
    Ok(())
}

fn verify_baseline(config: &deployment_eval::Config, baseline: &Value) -> Result<()> {
    ensure!(
        baseline["config"]["source"]["sha256"].as_str() == Some(COMPACT),
        "baseline must use original compact model"
    );
    let saved: deployment_eval::Config = serde_json::from_value(baseline["config"].clone())?;
    ensure!(
        saved.manifest == config.manifest
            && saved.manifest_sha256 == config.manifest_sha256
            && saved.dataset_root == config.dataset_root
            && saved.split == config.split
            && serde_json::to_value(saved.policy)? == serde_json::to_value(&config.policy)?,
        "baseline evaluation protocol differs"
    );
    Ok(())
}
fn verify_retention_reference(config: &Value) -> Result<Value> {
    let reference: BoundFile = serde_json::from_value(config["reference"].clone())
        .context("retention needs a hash-bound original reference")?;
    let report = reference.json()?;
    ensure!(
        report["config"]["source"]["sha256"].as_str() == Some(COMPACT),
        "retention reference is not original compact Mirage"
    );
    for key in ["manifest", "policy", "split", "parents", "binary"] {
        ensure!(
            report["config"].get(key) == config.get(key),
            "retention reference protocol differs: {key}"
        );
    }
    for key in ["manifest", "binary"] {
        serde_json::from_value::<BoundFile>(config[key].clone())?.verify()?;
    }
    verify_raw(&report)?;
    Ok(report)
}
fn verify_raw(report: &Value) -> Result<()> {
    let source: BoundFile = serde_json::from_value(report["config"]["source"].clone())?;
    source.verify()?;
    if !report["config"]["composition"].is_null() {
        serde_json::from_value::<BoundFile>(report["config"]["composition"].clone())?.verify()?;
    }
    let manifest: BoundFile = serde_json::from_value(report["config"]["manifest"].clone())?;
    let manifest = manifest.json()?;
    let records = manifest["records"]
        .as_array()
        .context("retention manifest records absent")?;
    let parent_rows = report["per_parent"]
        .as_array()
        .context("retention parents absent")?;
    let mut options = report["config"]["policy"].clone();
    for (name, value) in [
        ("semantics", json!(false)),
        ("masks", json!(true)),
        ("text", json!(false)),
        ("max_tokens", json!(0)),
        ("trace", json!(false)),
    ] {
        options[name] = value;
    }
    let mut ids = BTreeSet::new();
    let raws = report["raw_results"]
        .as_array()
        .context("raw retention results absent")?;
    ensure!(!raws.is_empty(), "empty retention reference");
    for row in raws {
        let id = row["id"].as_str().context("raw parent ID absent")?;
        ensure!(ids.insert(id), "duplicate raw parent ID");
        let raw = serde_json::from_value::<BoundFile>(
            json!({"path":row["path"],"sha256":row["sha256"]}),
        )?
        .json()?;
        let parent = parent_rows
            .iter()
            .find(|p| p["id"].as_str() == Some(id))
            .context("raw parent missing from summary")?;
        let record = records
            .iter()
            .find(|p| p["id"].as_str() == Some(id))
            .context("raw parent absent from manifest")?;
        ensure!(
            raw["archive_sha256"].as_str() == Some(&source.sha256)
                && raw["rgb_sha256"] == parent["rgb_sha256"]
                && raw["size"] == record["size"],
            "raw result model/RGB/size identity differs"
        );
        ensure!(
            options
                .as_object()
                .context("routing policy is not an object")?
                .iter()
                .all(|(key, value)| raw["options"].get(key) == Some(value)),
            "raw result routing policy differs"
        );
        ensure!(
            row["image_path"] == record["image"]
                && row["image_sha256"] == record["image_sha256"]
                && parent["group"] == record["group"],
            "raw result parent/image identity differs"
        );
        serde_json::from_value::<BoundFile>(
            json!({"path":row["image_path"],"sha256":row["image_sha256"]}),
        )?
        .verify()?;
    }
    ensure!(
        parent_rows.len() == ids.len(),
        "duplicate summary parent ID"
    );
    let parents: BTreeSet<_> = parent_rows
        .iter()
        .map(|p| p["id"].as_str().context("parent ID absent"))
        .collect::<Result<_>>()?;
    ensure!(parents == ids, "raw retention parent identities differ");
    Ok(())
}

fn python(
    c: &Config,
    directory: &Path,
    name: &str,
    script: &BoundFile,
    args: &[&std::ffi::OsStr],
) -> Result<()> {
    script.verify()?;
    let log = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(format!("{name}.log")))?;
    let start = Instant::now();
    let status = Command::new("/usr/bin/time")
        .args(["-v", "-o"])
        .arg(directory.join(format!("{name}-resources.txt")))
        .arg(&c.python)
        .arg(&script.path)
        .args(args)
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log))
        .status()?;
    write_new(
        &directory.join(format!("{name}-exit.json")),
        &json!({"script":script,"arguments":args.iter().map(|a|a.to_string_lossy()).collect::<Vec<_>>(),"seconds":start.elapsed().as_secs_f64(),"exit_code":status.code(),"success":status.success()}),
    )?;
    ensure!(status.success(), "{name} failed: {status}");
    Ok(())
}

fn execute(
    c: &Config,
    id: u64,
    seed: u64,
    attempt: u32,
    params: &ParamMap,
    root: &Path,
) -> Result<MetricSet> {
    let start = Instant::now();
    let t = c
        .templates
        .iter()
        .find(|t| t.seed == seed)
        .context("trial seed has no template")?;
    t.config.verify()?;
    let mut train = supervision::Config::load(&t.config.path)?;
    let lr = params
        .get("learning_rate")
        .and_then(ParamValue::as_f64)
        .context("learning rate absent")?;
    let retention = params
        .get("proposal_retention_weight")
        .and_then(ParamValue::as_f64)
        .context("retention weight absent")?;
    for group in &mut train.optimizer_groups {
        group.learning_rate = lr;
    }
    train.proposal_retention_weight = retention as f32;
    let directory = root.join(format!("trial-{id:06}-seed-{seed}-attempt-{attempt:03}"));
    fs::create_dir(&directory)?;
    train.output = directory.join("training");
    write_new(&directory.join("training-config.json"), &train)?;
    write_new(
        &directory.join("trial.json"),
        &json!({"trial_id":id,"seed":seed,"attempt":attempt,"params":params,"template":t.config,"selected_parameters":train.parameters,"source_model":bound(&train.model)?,"compact_origin":c.compact_origin,"scope":"FP32-first; frozen512canvas encoder;18originalsharedneck/head tensors; no capacity added"}),
    )?;
    let state = supervision::train(&train, None, None)?;
    let composed = directory.join("composed.safetensors");
    let composition = directory.join("dense-composition.json");
    supervision::compose(&train, &state, &composed, &composition)?;
    let dense = read(&composition)?;
    let selected = read(&state)?["weights"]
        .as_str()
        .context("selected weights absent")?
        .to_owned();
    let archive = directory.join("candidate.cact");
    let receipt = directory.join("compact-composition.json");
    python(
        c,
        &directory,
        "export",
        &c.exporter,
        &[
            "--archive".as_ref(),
            c.compact_origin.path.as_os_str(),
            "--origin".as_ref(),
            train.model.as_os_str(),
            "--selected".as_ref(),
            Path::new(&selected).as_os_str(),
            "--all-selected".as_ref(),
            "--output".as_ref(),
            archive.as_os_str(),
            "--report".as_ref(),
            receipt.as_os_str(),
        ],
    )?;
    let export = read(&receipt)?;
    let archive_hash = hash(&archive)?;
    ensure!(
        export["adapted_archive_sha256"].as_str() == Some(&archive_hash)
            && export["origin_archive_sha256"].as_str() == Some(COMPACT)
            && export["selected_sha256"].as_str() == Some(&hash(Path::new(&selected))?),
        "compact export identity differs"
    );
    ensure!(
        export["bytes"] == 21_611_043
            && fs::metadata(&archive)?.len() == 21_611_043
            && export["exporter_sha256"].as_str() == Some(c.exporter.sha256.as_str())
            && export["untouched_bytes_verified"]
                .as_u64()
                .is_some_and(|n| n > 0)
            && export["changed_records"]
                .as_array()
                .context("changed records absent")?
                .iter()
                .all(|n| n.as_u64().is_some_and(|n| (736..=753).contains(&n))),
        "compact ownership outside original18group"
    );
    let replacements = export["replacements"]
        .as_array()
        .context("export replacements absent")?;
    let names: BTreeSet<_> = replacements
        .iter()
        .map(|r| r["tensor"].as_str().context("export tensor absent"))
        .collect::<Result<_>>()?;
    ensure!(
        names == train.parameters.iter().map(|p| p.name.as_str()).collect()
            && replacements.len() == 18
            && replacements
                .iter()
                .filter_map(|r| r["record"].as_u64())
                .collect::<BTreeSet<_>>()
                == (736..=753).collect(),
        "exported tensor ownership differs"
    );
    let trainable_values = paramend::neck::parameter_shapes()
        .iter()
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum::<usize>();
    write_new(
        &directory.join("ownership.json"),
        &json!({"selected_parameters":train.parameters,"trainable_values":trainable_values,"compact_records":replacements.iter().map(|r|&r["record"]).collect::<Vec<_>>(),"source":bound(&train.model)?,"selected":bound(Path::new(&selected))?,"state":bound(&state)?,"dense_composition":bound(&composition)?,"compact_composition":bound(&receipt)?,"candidate":bound(&archive)?,"frozen_tensors_exact":dense["frozen_tensors_exact"],"frozen_elements_exact":dense["frozen_elements_exact"],"unchanged_compact_bytes":export["untouched_bytes_verified"]}),
    )?;
    let mut metrics = MetricSet::new()
        .with("packed_export", 1.)
        .with("ownership_admission", 1.);
    for evaluation in &c.evaluations {
        let baseline = evaluation.baseline.json()?;
        let mut config: deployment_eval::Config =
            serde_json::from_value(evaluation.config.json()?)?;
        verify_baseline(&config, &baseline)?;
        config.source = deployment_eval::ModelSource {
            kind: "compact".into(),
            path: archive.clone(),
            sha256: archive_hash.clone(),
            composition: Some(receipt.clone()),
        };
        config.output = directory.join(format!("packed-{}", evaluation.name));
        deployment_eval::run(&config)?;
        let summary = read(&config.output.join("summary.json"))?;
        let ids = |v: &Value| -> Result<BTreeSet<String>> {
            v["per_parent"]
                .as_array()
                .context("parent metrics absent")?
                .iter()
                .map(|r| Ok(r["id"].as_str().context("parent ID absent")?.to_owned()))
                .collect()
        };
        ensure!(
            ids(&summary)? == ids(&baseline)?,
            "candidate and baseline parent sets differ"
        );
        let value = numeric(
            summary
                .pointer(&evaluation.metric_pointer)
                .context("candidate metric absent")?,
        )?;
        let reference = numeric(
            baseline
                .pointer(&evaluation.metric_pointer)
                .context("baseline metric absent")?,
        )?;
        metrics = metrics
            .with(&format!("packed.{}", evaluation.name), value)
            .with(
                &format!("packed.{}.gain", evaluation.name),
                value - reference,
            );
    }
    for admission in &c.admissions {
        metrics = metrics.with(
            &admission.name,
            numeric(
                admission
                    .evidence
                    .json()?
                    .pointer(&admission.pointer)
                    .context("admission metric absent")?,
            )?,
        );
    }
    if let Some(retention) = &c.retention {
        let mut config = retention.config.json()?;
        let reference = verify_retention_reference(&config)?;
        config["source"] = serde_json::to_value(bound(&archive)?)?;
        config["composition"] = serde_json::to_value(bound(&receipt)?)?;
        let path = directory.join("retention-config.json");
        write_new(&path, &config)?;
        let output = directory.join("packed-retention");
        python(
            c,
            &directory,
            "retention",
            &retention.evaluator,
            &[
                "--config".as_ref(),
                path.as_os_str(),
                "--output".as_ref(),
                output.as_os_str(),
            ],
        )?;
        let report = read(&output.join("summary.json"))?;
        verify_raw(&report)?;
        ensure!(
            report["config"] == config
                && report["retention"]["reference_source"] == reference["config"]["source"],
            "retention output identities differ"
        );
        let lower = numeric(&report["retention"]["segmentation_delta_lower95"])?;
        ensure!(
            report["retention"]["paired"]["noninferiority_margin"] == 0.02,
            "retention margin differs"
        );
        metrics = metrics.with("segmentation_delta_lower95", lower).with(
            "packed.segmentation_iou",
            numeric(&report["summary"]["all_target_pixel_iou"])?,
        );
    }
    metrics = metrics.with("trial_seconds", start.elapsed().as_secs_f64());
    write_new(&directory.join("metrics.json"), &metrics)?;
    write_new(
        &directory.join("completed.json"),
        &json!({"state":bound(&state)?,"selected":bound(Path::new(&selected))?,"archive":bound(&archive)?,"metrics":bound(&directory.join("metrics.json"))?}),
    )?;
    Ok(metrics)
}

struct Executor<'a> {
    c: &'a Config,
    root: PathBuf,
}
impl Objective for Executor<'_> {
    fn evaluate(&self, t: &mut TrialRun<'_>) -> Result<MetricSet> {
        execute(
            self.c,
            t.id(),
            t.seed(),
            t.attempt(),
            t.params(),
            &self.root,
        )
    }
}
fn study(c: &Config) -> Result<Study> {
    Study::new(
        c.spec()?,
        Box::new(JsonFileStorage::new(c.output.join("journal"))),
    )
}

// Inspection cannot create metadata, recover a running trial or append rows.
// Keep this guard even if the HPO implementation later writes during report().
struct ReadOnlyJournal(JsonFileStorage);
impl Storage for ReadOnlyJournal {
    fn describe(&self) -> String {
        format!("read-only:{}", self.0.describe())
    }
    fn load(&self, study: &str) -> Result<StudyState> {
        let state = self.0.load(study)?;
        ensure!(
            state.meta.is_some(),
            "experiment journal metadata is missing"
        );
        Ok(state)
    }
    fn save_meta(&mut self, _study: &str, _meta: &StudyMeta) -> Result<()> {
        bail!("inspection cannot write study metadata")
    }
    fn append(&mut self, _study: &str, _record: &TrialRecord) -> Result<()> {
        bail!("inspection cannot append trial rows")
    }
}

fn inspection_identity(recorded: &Value, current: &Value) -> Result<Value> {
    ensure!(
        recorded["source_fingerprint"].as_str().is_some()
            && current["source_fingerprint"].as_str().is_some(),
        "experiment source identity is missing"
    );
    let mut a = recorded.clone();
    let mut b = current.clone();
    for identity in [&mut a, &mut b] {
        let fields = identity
            .as_object_mut()
            .context("invalid experiment identity")?;
        fields.remove("source_fingerprint");
        fields.remove("adapter_sha256");
    }
    ensure!(
        a == b,
        "experiment config/assets differ from recorded identity"
    );
    Ok(json!({
        "recorded_source_fingerprint": recorded["source_fingerprint"],
        "current_source_fingerprint": current["source_fingerprint"],
        "same_source": recorded["source_fingerprint"] == current["source_fingerprint"],
        "recorded_adapter_sha256": recorded["adapter_sha256"],
        "current_adapter_sha256": current["adapter_sha256"],
        "same_adapter": recorded["adapter_sha256"].as_str().is_some()
            && recorded["adapter_sha256"] == current["adapter_sha256"],
        "read_only": true, "trials_executed": false,
        "scope": "historical journal inspection; current source does not reproduce recorded execution; run and reproduce still require exact core and adapter identities",
    }))
}

fn inspect_study(c: &Config, path: &Path) -> Result<Value> {
    let recorded = read(&c.output.join("identity.json"))
        .context("experiment has not started; use validate before execution")?;
    let recorded_path = Path::new(
        recorded["config"]["path"]
            .as_str()
            .context("recorded config path missing")?,
    );
    ensure!(
        fs::canonicalize(recorded_path)? == fs::canonicalize(path)?,
        "inspection config path differs from recorded file"
    );
    // A relative and absolute spelling of the same file are valid for reading.
    // Run/reproduce retain the original exact identity check.
    let inspection = inspection_identity(&recorded, &c.identity(recorded_path)?)?;
    let storage = ReadOnlyJournal(JsonFileStorage::new(c.output.join("journal")));
    let mut study = Study::new(c.spec()?, Box::new(storage))?;
    let mut report = serde_json::to_value(study.report()?)?;
    report["inspection"] = inspection;
    Ok(report)
}

fn enter(c: &Config, path: &Path) -> Result<()> {
    let identity = c.identity(path)?;
    match fs::create_dir(&c.output) {
        Ok(()) => {
            write_new(&c.output.join("identity.json"), &identity)?;
            fs::create_dir(c.output.join("trials"))?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => ensure!(
            read(&c.output.join("identity.json"))? == identity,
            "experiment source/config/assets changed; choose a new identity"
        ),
        Err(e) => return Err(e.into()),
    }
    Ok(())
}
fn save_report(c: &Config, report: &StudyReport) -> Result<PathBuf> {
    for index in 0..1_000_000 {
        let path = c.output.join(format!("report-{index:06}.json"));
        match write_new(&path, report) {
            Ok(()) => return Ok(path),
            Err(e)
                if e.downcast_ref::<std::io::Error>()
                    .is_some_and(|e| e.kind() == std::io::ErrorKind::AlreadyExists) =>
            {
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    bail!("report version limit reached")
}

fn inspect_ownership(
    left: &Path,
    right: &Path,
    output: &Path,
    require_disjoint: bool,
) -> Result<()> {
    let a = supervision::Config::load(left)?;
    let b = supervision::Config::load(right)?;
    ensure!(
        hash(&a.model)? == hash(&b.model)? && hash(&a.archive)? == hash(&b.archive)?,
        "incompatible original sources"
    );
    ensure!(
        a.trainable_columns.is_none() && b.trainable_columns.is_none(),
        "column-restricted ownership requires the documented value-level controls; tensor overlap alone is insufficient"
    );
    let overlaps: Vec<_> = a
        .parameters
        .iter()
        .filter(|a| {
            b.parameters.iter().any(|b| {
                a.name == b.name && (a.layer.is_none() || b.layer.is_none() || a.layer == b.layer)
            })
        })
        .cloned()
        .collect();
    write_new(
        output,
        &json!({"left":bound(left)?,"right":bound(right)?,"left_parameters":a.parameters,"right_parameters":b.parameters,"overlap_count":overlaps.len(),"overlaps":overlaps,"disjoint":overlaps.is_empty(),"merge_executed":false,"scope":"exact tensor/layer ownership; functional retention requires separate evaluation; generic multi-state merge unsupported"}),
    )?;
    ensure!(
        !require_disjoint || overlaps.is_empty(),
        "disjoint ownership requirement failed: {} overlapping selections; no merge performed",
        overlaps.len()
    );
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Action::Validate { config } => {
            let c = Config::load(&config)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&validation_summary(&c, &config)?)?
            );
        }
        Action::PrepareSmoke { config, output } => {
            println!("{}", prepare_smoke(&config, &output)?.display());
        }
        Action::Run { config } => {
            let c = Config::load(&config)?;
            enter(&c, &config)?;
            let report = study(&c)?.run(Executor {
                c: &c,
                root: c.output.join("trials"),
            })?;
            println!("{}", save_report(&c, &report)?.display());
        }
        Action::Inspect { config } => {
            let c = Config::load(&config)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&inspect_study(&c, &config)?)?
            );
        }
        Action::Reproduce {
            config,
            trial,
            output,
        } => {
            let c = Config::load(&config)?;
            ensure!(
                c.output.join("identity.json").exists(),
                "experiment has not started"
            );
            enter(&c, &config)?;
            let study = study(&c)?;
            let record = study
                .trials()
                .find(|r| r.trial_id == trial)
                .context("unknown trial")?
                .clone();
            ensure!(
                record.state == TrialState::Completed,
                "only completed trials can be reproduced"
            );
            fs::create_dir(&output)?;
            write_new(
                &output.join("identity.json"),
                &json!({"experiment":bound(&c.output.join("identity.json"))?,"recorded_trial":record,"scope":"same parameters and training seed; original-source restart; reproduction is not an independent optimization seed"}),
            )?;
            let metrics = execute(&c, trial, record.seed, 1, &record.params, &output)?;
            write_new(
                &output.join("comparison.json"),
                &json!({"reference_metrics":record.metrics,"reproduced_metrics":metrics,"timing_is_not_expected_to_match":true}),
            )?;
        }
        Action::InspectOwnership {
            left,
            right,
            output,
            require_disjoint,
        } => inspect_ownership(&left, &right, &output, require_disjoint)?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspection_allows_source_drift_but_rejects_changed_bound_inputs() -> Result<()> {
        let recorded = json!({"config":{"sha256":"fixed"},"templates":[{"seed":31}],"source_fingerprint":"old"});
        let mut current = recorded.clone();
        current["source_fingerprint"] = json!("new");
        let inspection = inspection_identity(&recorded, &current)?;
        assert_eq!(inspection["same_source"], false);
        assert_eq!(inspection["read_only"], true);
        current["config"]["sha256"] = json!("different");
        assert!(inspection_identity(&recorded, &current).is_err());
        Ok(())
    }

    #[test]
    fn inspection_labels_missing_or_changed_historical_adapter_identity() -> Result<()> {
        let historical = json!({"config":{"sha256":"fixed"},"source_fingerprint":"core"});
        let mut current = historical.clone();
        current["adapter_sha256"] = json!(adapter_sha256());
        assert_ne!(
            historical, current,
            "execution must refuse a missing adapter identity"
        );
        let old = inspection_identity(&historical, &current)?;
        assert_eq!(old["same_adapter"], false);
        assert_eq!(old["recorded_adapter_sha256"], Value::Null);
        let mut different = current.clone();
        different["adapter_sha256"] = json!("old-adapter");
        assert_ne!(different, current, "execution must refuse adapter drift");
        assert_eq!(
            inspection_identity(&different, &current)?["same_adapter"],
            false
        );
        assert_eq!(
            inspection_identity(&current, &current)?["same_adapter"],
            true
        );
        assert_eq!(adapter_sha256().len(), 64);
        Ok(())
    }

    #[test]
    fn inspection_cannot_create_or_modify_journal_files() -> Result<()> {
        let d = scratch("read-only")?;
        let missing = d.join("missing");
        assert!(
            ReadOnlyJournal(JsonFileStorage::new(&missing))
                .load("study")
                .is_err()
        );
        assert!(!missing.exists());
        let spec = StudySpec::new(
            "read-only",
            SearchSpace::new().param(ParamSpec::float("x", 0., 1.)),
            vec![ObjectiveSpec::maximize("score")],
        );
        let mut original = Study::new(spec.clone(), Box::new(JsonFileStorage::new(&d)))?;
        original.run(|_: &mut TrialRun<'_>| Ok(MetricSet::new().with("score", 1.)))?;
        let storage = JsonFileStorage::new(&d);
        let meta = fs::read(storage.meta_path("read-only"))?;
        let journal = fs::read(storage.journal_path("read-only"))?;
        let mut read_only = Study::new(spec, Box::new(ReadOnlyJournal(storage.clone())))?;
        assert!(read_only.report()?.best.is_some());
        assert_eq!(fs::read(storage.meta_path("read-only"))?, meta);
        assert_eq!(fs::read(storage.journal_path("read-only"))?, journal);
        let mut forbidden = ReadOnlyJournal(storage);
        let state = forbidden.load("read-only")?;
        assert!(
            forbidden
                .save_meta("read-only", state.meta.as_ref().context("meta")?)
                .is_err()
        );
        assert!(forbidden.append("read-only", &state.records[0]).is_err());
        fs::remove_dir_all(d)?;
        Ok(())
    }

    fn scratch(name: &str) -> Result<PathBuf> {
        let root = std::env::temp_dir().join("paramend-multitask-example-tests");
        fs::create_dir_all(&root)?;
        let directory = root.join(format!(
            "{}-{}-{}",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&directory)?;
        Ok(directory)
    }

    #[test]
    fn exact_selected_group_rejects_duplicates_wrong_names_and_layers() -> Result<()> {
        let selected = paramend::neck::parameter_shapes()
            .iter()
            .map(|(name, _)| supervision::Selection {
                name: (*name).into(),
                layer: None,
            })
            .collect::<Vec<_>>();
        verify_selections(&selected)?;
        let mut duplicate = selected.clone();
        duplicate[0] = duplicate[1].clone();
        assert!(verify_selections(&duplicate).is_err());
        let mut wrong = selected.clone();
        wrong[0].name = "dense/not-an-original-tensor".into();
        assert!(verify_selections(&wrong).is_err());
        let mut layer = selected;
        layer[0].layer = Some(0);
        assert!(verify_selections(&layer).is_err());
        Ok(())
    }

    #[test]
    fn evidence_hashes_fail_on_tampering_and_reports_never_overwrite() -> Result<()> {
        let d = scratch("bound")?;
        let p = d.join("evidence.json");
        write_new(&p, &json!({"passed":true}))?;
        let identity = bound(&p)?;
        identity.verify()?;
        assert!(write_new(&p, &json!({"passed":false})).is_err());
        fs::write(&p, b"{}")?;
        assert!(identity.verify().is_err());
        assert!(
            BoundFile {
                path: "relative.json".into(),
                sha256: String::new()
            }
            .verify()
            .is_err()
        );
        fs::remove_dir_all(d)?;
        Ok(())
    }

    #[test]
    fn metrics_do_not_turn_unknown_values_into_zero() -> Result<()> {
        assert_eq!(numeric(&json!(true))?, 1.);
        assert_eq!(numeric(&json!(false))?, 0.);
        assert_eq!(numeric(&json!(-0.02))?, -0.02);
        for value in [Value::Null, json!("unknown"), json!({"unsupported":true})] {
            assert!(numeric(&value).is_err());
        }
        Ok(())
    }

    #[test]
    fn raw_retention_identity_checks_archive_rgb_policy_and_parent() -> Result<()> {
        // Artificial records test validation only. They do not measure model quality.
        let d = scratch("raw")?;
        let image = d.join("image.bin");
        fs::write(&image, b"unit-input")?;
        let source = d.join("archive.bin");
        fs::write(&source, b"unit-source")?;
        let manifest = d.join("manifest.json");
        write_new(
            &manifest,
            &json!({"records":[{"id":"parent","image":image,"image_sha256":hash(&image)?,"group":"family","size":[2,2]}]}),
        )?;
        let policy = json!({"confidence":0.5,"text_confidence":0.35,"max_objects":20,"max_text":0});
        let mut options = policy.clone();
        for (key, value) in [
            ("semantics", json!(false)),
            ("masks", json!(true)),
            ("text", json!(false)),
            ("max_tokens", json!(0)),
            ("trace", json!(false)),
        ] {
            options[key] = value;
        }
        let raw = d.join("raw.json");
        let original = json!({"archive_sha256":hash(&source)?,"rgb_sha256":"native-rgb","size":[2,2],"options":options});
        write_new(&raw, &original)?;
        let report = json!({"config":{"source":bound(&source)?,"manifest":bound(&manifest)?,"policy":policy},"per_parent":[{"id":"parent","group":"family","rgb_sha256":"native-rgb"}],"raw_results":[{"id":"parent","path":raw,"sha256":hash(&raw)?,"image_path":image,"image_sha256":hash(&image)?}]});
        verify_raw(&report)?;
        for (key, value) in [
            ("archive_sha256", json!("wrong")),
            ("rgb_sha256", json!("other")),
            ("size", json!([1, 1])),
            ("options", json!({})),
        ] {
            let mut changed = original.clone();
            changed[key] = value;
            fs::write(&raw, serde_json::to_vec(&changed)?)?;
            let mut relabelled = report.clone();
            relabelled["raw_results"][0]["sha256"] = json!(hash(&raw)?);
            assert!(
                verify_raw(&relabelled).is_err(),
                "invalid {key} accepted even after raw rehash"
            );
        }
        fs::write(&raw, serde_json::to_vec(&original)?)?;
        let mut duplicate = report;
        duplicate["raw_results"][0]["sha256"] = json!(hash(&raw)?);
        duplicate["per_parent"]
            .as_array_mut()
            .context("parents")?
            .push(json!({"id":"parent","group":"family","rgb_sha256":"native-rgb"}));
        assert!(verify_raw(&duplicate).is_err());
        fs::remove_dir_all(d)?;
        Ok(())
    }
}
