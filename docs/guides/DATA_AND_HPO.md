# Data-size, parameter-group and learning-rate studies

This is a practical recipe for the questions a developer actually asks before
committing compute: *how much data do I need, which parameters should I train,
and what learning rate?* It uses only the maintained tools. There is no
automatic data-valuation system and no saturation estimator in this release.

The recipe demonstrates the workflow on a small authorized dataset. The numbers
in your run will differ; what transfers is the **structure**: hold evaluation
fixed, change one thing, record the receipt.

## What you can investigate today

| Question | Tool | Where the answer is written |
|---|---|---|
| Data quantity | Nested training subsets + fixed evaluation | Per-run `metrics.json` |
| Label / annotation coverage | Manifest validation | `paramend train --validate-only` |
| Class and group distribution | Manifest inspection (any JSON tool) | Your own summary |
| Split leakage | Manifest validation | Refuses on overlap |
| Selective parameter adaptation | `paramend adaptation`, `strategy`/`adaptation` | Resolved group + counts |
| Learning rate | One config field per run | `history.jsonl` loss curve |
| Learning curves | `history.jsonl` | One line per recorded update |
| Quality vs retention | `evaluate-detection` on two splits | Two `metrics.json` |
| Constrained multi-objective search | `multitask_experiment` | Study journal + `report-*.json` |

## The rule that makes a study interpretable

**Hold evaluation fixed.** Every training subset must be scored on the *same*
validation split, unchanged. If the validation set moves between arms, the
comparison measures the split, not the data. The manifest validator enforces
group-disjointness, so a smaller training subset is a strict subset of the same
`train` split and the `validation` records never move.

## Recipe: nested training subsets, fixed evaluation

This is the "how much data do I need?" experiment, done honestly.

### 1. Prepare one manifest

Follow [TRAINING.md](TRAINING.md#preparing-a-manifest). You need enough `train`
records that a nested subset is meaningful; 40 or more is a reasonable floor for
a smoke, and more is better. Keep at least two `validation` records that you do
**not** touch until the last step.

### 2. Make nested subsets with a script

Write three manifests that are strict subsets of the training split:

```python
import json, pathlib

full = json.loads(pathlib.Path("manifest.json").read_bytes())
train = [r for r in full["records"] if r["split"] == "train"]
held_out = [r for r in full["records"] if r["split"] != "train"]

# Sort deterministically by id, then take prefixes. Prefixes are nested, so the
# 50% arm contains every record the 25% arm used, and a difference is attributable
# to the ADDED records rather than to a different draw.
train.sort(key=lambda r: r["id"])
for name, frac in [("25", 0.25), ("50", 0.50), ("100", 1.0)]:
    keep = train[: max(2, round(len(train) * frac))]
    subset = dict(full)
    subset["records"] = keep + held_out
    subset["dataset_id"] = f"{full['dataset_id']}-train{name}"
    pathlib.Path(f"manifest-train{name}.json").write_bytes(
        json.dumps(subset, indent=1).encode())
    print(f"{name}%: {len(keep)} train, {len(held_out)} evaluation")
```

The subsets must share the same `dataset_root`; only the record list changes.

### 3. One config per arm, differing only in the manifest

Copy the base config and change `manifest`, `output` and nothing else:

```bash
for n in 25 50 100; do
  sed -e "s#manifest = .*#manifest = \"manifest-train$n.json\"#" \
      -e "s#output = .*#output = \"run-train$n\"#" \
      examples/mirage-detection/train.toml > "train-$n.toml"
  ./target/release/paramend train "train-$n.toml" --validate-only
done
```

Because `output` must not exist, a re-run is a new directory and cannot overwrite
an earlier arm.

### 4. Train each arm

```bash
for n in 25 50 100; do ./target/release/paramend train "train-$n.toml"; done
```

Keep `max_steps` identical across arms. If you also change the step budget, you
are measuring two things at once.

### 5. Evaluate each arm the same way

```bash
for n in 25 50 100; do
  ./target/release/paramend evaluate-detection "train-$n.toml" \
    --state "run-train$n/checkpoints/state-step000300.json" \
    --output "eval-train$n.json"
done
```

### 6. Read the result honestly

Put the three evaluation JSONs side by side. What you are looking for is the
shape of the curve: if 25% and 50% are indistinguishable and 100% is better, the
task needed the data. If 50% and 100% are indistinguishable, more data of this
kind is not the binding constraint — the head, the features or the label noise
is, and you should look there before collecting more.

**Do not read a single-seed curve as a result.** With one seed per point you
cannot separate a real slope from initialisation noise. Repeat the smallest and
largest arms with a different `seed` before drawing a conclusion; the project's
own [limitations](../reference/LIMITATIONS.md) document the same rule.

## Recipe: parameter groups and learning rate

The selective-adaptation interface is the second thing worth varying.

**Inspect the groups** without reading images or touching a checkpoint:

```bash
./target/release/paramend adaptation examples/mirage-detection/selective.toml
```

It prints each available group with its parameter count and prefix list, and
refuses an unknown or ambiguous group with the valid options.

**Vary the group** by editing the `adaptation` table in the config:

```toml
strategy = "selective-encoder"
[adaptation]
groups = ["attention_last"]     # or ["body_last"], ["late"], ["attention"]
encoder_learning_rate = 0.0001  # must be below learning_rate
```

**Vary the learning rate** with the one field the run reads. A useful sweep is a
factor of three: `1e-4`, `3e-4`, `1e-3`. Each arm needs its own `output` and its
own validation-only run; nothing else changes.

The [selective-adaptation limit](../reference/LIMITATIONS.md#model-quality) is
real: at 3000 updates the `attention_last` group reached +0.0028 class AP50
against a matched frozen control with more variance. A learning-rate sweep that finds a
better point on *your* data is a legitimate result; it does not overturn the
project's own finding that selective adaptation is not a default win.

## Recipe: constrained multi-objective search

For the case where several metrics matter and some are hard constraints, the
`multitask_experiment` adapter is the maintained tool. It is a research adapter,
not a product API, but it runs and it fails closed.

```bash
cargo build --release --example multitask_experiment
./target/release/examples/multitask_experiment validate /path/to/experiment.toml
./target/release/examples/multitask_experiment run      /path/to/experiment.toml
./target/release/examples/multitask_experiment inspect  /path/to/experiment.toml
```

`inspect` reads the journal without executing trials and prints each trial's
feasible set, Pareto set and rejection reason. An empty feasible set is a valid
result: `best` and `best_trial` are null and `pareto` is empty. Missing or
non-finite metrics never become candidates.

## What is deliberately absent

- An automatic data-valuation or sample-importance score.
- A saturation estimator that predicts how much data is "enough".
- Cross-validation over many folds as a first-class command.
- A hyperparameter search loop beyond the bounded random search in the adapter.

These are ordinary future issues, not v0.1 blockers. The recipes above use
existing functionality to answer the same questions qualitatively.
