# Multi-task experiments and constrained selection

Use `multitask_experiment` for a local detection/text search with the existing
supervision trainer. It uses the existing Rust HPO engine. It needs no database,
hosted service or external scheduler.

This example admits the original 18 shared Mirage neck/head tensors. It starts
from the original FP32 model. It exports each trial into the original compact
format and measures actual packed inference. The separate [training
guide](TRAINING.md) describes compact-derived training. This experiment adapter
does not admit compact-derived training templates.

## Configure a real experiment

Write an experiment TOML with absolute paths and actual file hashes. Empty or
missing hash fields are invalid and are refused. Compute hashes with `sha256sum`;
do not copy a hash from an unrelated experiment.

Use one existing supervision JSON training template per optimisation seed.
Templates must have the same configuration except for `seed`, `sample_order`
and `output`. Each template must declare both detection and text objectives,
the original full 18-tensor group and an explicit sample order. The sample order
must contain exactly `steps * accumulation` entries. Each repeated seed keeps
its own independently prepared task draws. Repeated draws are not new parents.

Freeze parent/family splits and task annotation scope before generating the
sample orders. Missing object labels never mean object absence. Text-only data
does not provide object negatives. The original text objective requires its
declared complete word-label scope. The trainer checks its existing annotation
contract. Do not describe a filtered label set as exhaustive scene annotation.

The adapter changes only two values:

- `learning_rate`: sampled uniformly in log space and applied to each existing
  optimiser group. This example uses one common learning rate.
- `proposal_retention_weight`: sampled from the frozen finite choices. Zero
  disables the original-Mirage proposal retention objective.

Task weights, sampling, accumulation, schedule and update budget remain in the
training templates. Loss weights do not measure gradient contribution. Use the
maintained gradient diagnostics before setting retention weight ranges. The
retention objective preserves original model behaviour. Its teacher output is
not an independent label or a claim that the teacher is correct.

The retained target is the immutable original head applied to the original
cached dense features for a training input. The loss is the mean squared error
over all 10 raw proposal channels at valid stride-8 cells. Padding is excluded.
The default weight is zero. This option admits CPU FP32, detection/text and the
shared neck/head group with `freeze_inactive = false`. It does not add trainable
capacity. Utility and numerical admission remain separate checks.

## Define objectives and hard constraints

`objectives` declares metric names and `maximize` or `minimize` directions. The
first objective ranks feasible candidates. The report also shows the feasible
Pareto set: candidates that another feasible candidate does not exceed on all
declared objectives. Random search does not adapt its suggestions to the Pareto
set. No aggregate capability score is computed.

`constraints` declares inclusive `at_least` or `at_most` bounds. Every declared
seed must complete with every objective and constraint metric. Missing,
nonfinite, failed, interrupted and pruned results cannot supply a recommendation.
A high primary score cannot override a failed retention bound. An empty feasible
set produces `best: null`, `best_trial: null` and an empty `pareto` list.

`unconstrained_best` is descriptive. It can use only available successful seeds.
It is not a recommended model. Read `trial_feasibility` and `config_feasibility`
for exact failure reasons. Raw metrics and failed trials remain in the report.
The engine does not relabel a failed execution as a low quality model.

For segmentation noninferiority, constrain `segmentation_delta_lower95` to be
at least `-0.02`. This metric is the lower paired whole-family confidence bound,
not the point difference. The evaluator preserves one-to-one box matching,
missing targets at zero and original-pixel mask IoU. Unknown unmatched proposals
do not establish scene false positives.

Task evaluation entries bind an existing `deployment_eval` JSON request and an
original compact baseline summary. The adapter uses the same manifest, split,
policy and parent IDs for baseline and candidate. Each entry declares a JSON
metric pointer and its scope. Results use `packed.NAME` and `packed.NAME.gain`.
For partial COCO labels, use a labelled-target coverage metric such as
`/proposal_metrics/proposal_recall_at_k/2` (K10). AP or scene precision is not an
exhaustive-scene quality endpoint for these labels. Text localisation AP does
not measure OCR recognition or spotting.

Optional `admissions` read numeric or Boolean results from hash-bound independent
verification evidence. Use them for numerical or ownership admission. These
cannot replace packed task metrics or the adapter's own export checks. The
adapter does not manufacture an admission result when evidence is missing.

## Execute, inspect and reproduce

Build with the pinned repository toolchain and local dependency cache:

```bash
cargo build --release --locked --offline -p paramend \
  --example multitask_experiment
target/release/examples/multitask_experiment validate /data/experiment.toml
target/release/examples/multitask_experiment run /data/experiment.toml
target/release/examples/multitask_experiment inspect /data/experiment.toml
```

`validate` creates no study and runs no training. It checks bound source files,
original assets, the selected group, manifests, active sample schedules, search
configuration and evaluation references. Runtime feature-cache and numerical
checks remain in the maintained training engine.

`run` and `reproduce` also bind `adapter_sha256`, the compiled experiment
example source. A changed or missing adapter identity rejects execution.

`inspect` reads a started study without writing metadata or journal rows. It
never starts or retries a trial. The `inspection` field records both source
fingerprints. A source change is allowed for historical inspection only. Bound
configuration or asset changes still fail. Run and reproduce keep their strict
source-identity checks.

An inspection report's `wall_seconds` measures report construction in the
current process. It is not the historical study duration. Each recorded trial
keeps its own execution duration. Use retained execution receipts when reporting historical timing.

For an economical interface check, prepare a two-update engineering condition:

```bash
target/release/examples/multitask_experiment prepare-smoke \
  /data/experiment.toml /data/new-smoke
target/release/examples/multitask_experiment validate /data/new-smoke/experiment.toml
target/release/examples/multitask_experiment run /data/new-smoke/experiment.toml
```

The output directory must be new. This command writes the same maintained TOML
and supervision JSON schemas. It chooses the first source seed and first
admitted detection and text samples from its sample order. It sets two updates,
one sample per update, both task schedules active, learning rate `1e-4` and
retention weight zero. It preserves the source evaluations, admissions and hard
constraints. `preparation.json` binds the source and generated files. No training
runs during preparation. A two-update smoke does not establish useful learning.

For long runs, invoke the command from a launcher script with explicit working
directory and resource bounds, and preserve child resource receipts alongside
queue state where available.

Run the same command to resume. The adapter binds the experiment configuration,
training template bytes, original model, manifest and compiled source identity.
The HPO journal also binds search space, objectives, constraints, study seed,
training seeds, sampler and pruner. A changed identity requires a new experiment.

An interrupted trial keeps its trial ID. The next attempt starts from the
original model in a new attempt directory. It does not count as an independent
seed. Completed trials do not run again. This is trial-level recovery. The
supervision trainer's separate checkpoint API supports recovery inside training;
this adapter does not infer a safe checkpoint from a partially written directory.

Reproduce one completed trial with its recorded parameters and training seed:

```bash
target/release/examples/multitask_experiment reproduce \
  /data/experiment.toml 0 /data/reproduction-000
```

The destination must be new. The result includes a metric comparison. Compare
selected weight hashes and compact archive hashes for an exact same-source
replay. Timing need not match. A replay in the current tree is not an isolated
clean-source reproduction. For that check, extract a committed source archive,
build it with the pinned toolchain and verified local assets, then use the same
adapter and recorded trial configuration.

## Export and retention evidence

Each attempt keeps the exact training config, sample receipts in its training
state, optimiser state, selected weights, dense composition, original-format
compact archive, export receipt, packed task outputs and raw per-parent results.
`ownership.json` binds selected tensor names, trainable value count, compact
records 736–753 and the frozen surroundings. The original files are never
modified. The exporter uses the immutable original FP32 file as its codec origin.

For segmentation retention, prepare a baseline summary and a candidate evaluation
request with the same manifest, split, parent selection and routing policy. Bind
the baseline summary by SHA-256 in the retention config. The adapter verifies the
original archive identity, every raw result hash, native RGB identity, input file
hash, parent, family, dimensions and routing options, then imports the paired
lower confidence bound from the configured evaluator. The default policy is a
separate condition from a routing intervention. Do not merge the two effects.

If `retention` is absent, `segmentation_delta_lower95` is absent. A constraint
that requires this metric fails. Unknown semantic or automatic OCR retention
stays unmeasured unless separately declared and measured. Supplied-region OCR
does not establish automatic OCR retention.

## Parameter overlap and composition

Inspect two existing supervision configurations before considering composition:

```bash
target/release/examples/multitask_experiment inspect-ownership \
  /data/detection.json /data/text.json /data/ownership-comparison.json \
  --require-disjoint
```

The command writes exact tensor/layer overlap and exits with an error when the
disjoint requirement fails. Two broad neck/head adaptations overlap on all 18
tensors. They cannot form a disjoint union. The example offers no generic
multi-state merge operation. It never overwrites shared tensors to simulate one.

## Engine scope and limits

`paramend::hpo` remains independent of the model, CLI, SQLite and OMP-RQ. It
supports conditional spaces, random/grid/univariate TPE, repeated seeds, a JSON
journal, intermediate primary metrics and optional median pruning. This example
uses random search and no pruning. It does not assume that short-budget quality
predicts full-budget quality.

Primary intermediate reports drive pruning. `report_named` ignores secondary
intermediates in that history. Keep per-task losses and validation measures in
the trainer's history files. The example preserves those files. Reports retain
all declared final capability metrics separately.

One writer may own a study directory. The JSON storage does not implement a
multi-process writer lock. Use the queue or one local process to enforce this
rule. Sampler replay is checked against recorded parameters. Changed or
inconsistent seed rows fail recovery. Search suggestions use replacement;
equal parameter draws have distinct recorded configuration indices and must not
be described as independently sampled dataset parents.
