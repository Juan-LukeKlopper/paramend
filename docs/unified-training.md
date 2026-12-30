# Unified training lifecycle

## Tasks

| Task | Objective | Training data |
|---|---|---|
| `detection` | original class-agnostic proposal head with explicit negative cells | schema 2 `instances`, `known_negatives` |
| `text` | original text-localization head | schema 2 `texts` with complete scope |
| `mask` | original prototype/coefficient branches | schema 2 per-instance trimaps |
| `semantic` | original decoder under the bounded choice grammar | `answer` plus one `choice` field |
| `reader` | original reader CTC | `texts[].text` transcriptions, supplied crops |
| `count` | original integer-candidate scoring | independent `count` and one COUNT field |
| `text_value` | original form TEXT tokens | independent `text_value` and one TEXT field |
| `box_reference` | original occupied-reference scoring | independent instance ID and one BOX field |

`reader` uses the same 30-tensor reader graph and the same CTC objective as the
standalone `text-recognition` trainer. The crop boundary is supplied geometry
and is not differentiable; only the reader weights are. Infeasible crops (wider
than one 320-pixel window, or too few frames for the transcription) are excluded
and counted, never truncated.

## Sampling

`task_sampling` selects how a microstep's image is chosen.

- `union` (default, historical): draw an image uniformly from the union of
  supervised images; every present label contributes in that microstep.
- `balanced`: draw one positive-weight task uniformly, then an image annotated
  for it. Only that task contributes. In a mixed run, only tasks with remaining
  eligible source quota can be drawn. Requires at least two objectives and no
  fixed `sample_order`.

Both use one AdamW step after `accumulation` microsteps. The accumulation
arithmetic is unchanged: each microstep gradient is divided by `accumulation`
and summed, then clipped once globally and applied once.

## Semantic objective

`semantic_objective` selects the loss family.

- `token` (default, historical): masked teacher-forced cross entropy over the
  answer tokens.
- `candidate_nll`: cross entropy over the declared candidates plus abstention,
  scoring each complete candidate by its summed log probability under the same
  generation mask the deployed form scorer uses.
- `candidate_paired`: the same candidate cross entropy evaluated twice in one
  microstep, once with the declared candidate order and once with that order
  reversed. The image, memory and target value are identical; only the
  serialized prompt changes. Both orders receive label supervision. There is no
  separate consistency penalty between the two predictions. Abstention remains a candidate and is never
  removed. The paired loss is a diagnostic objective, not a capability claim.

### Paired counterfactual evidence margin

`semantic_paired_weight` and `semantic_paired_margin` add an evidence-specific
term on top of whichever family `semantic_objective` selects. Both fields are
absent by default, and absence leaves the historical objective bit-identical and
builds no second graph. A weight without a margin, or a margin with no weight, is
refused rather than half-read. The term requires the semantic objective with
`supplied_semantic_region = true` and the CPU backend.

For a training record `a` and a partner `b` of a **different family** with a
**different** independent label, both memories are built from their own images
through the same selected tensors:

```text
L = relu(margin + s(y_a|m_b) − s(y_a|m_a) + s(y_b|m_a) − s(y_b|m_b))
```

where `s(c | m)` is the **per-token** candidate log probability under memory `m`.
The sign comes from two independent annotations, so the term cannot be reduced by
inflating a margin whose direction is free. Per-token normalisation is required
because the deployed summed score is measurably length-biased: the longest
candidate wins in 10 of 11 measured cases at equal-or-worse per-token quality.

The partner is the eligible record whose id hashes together with the consumed
sample id (`sha256("{sample}|{partner}")`), which is uniform over the eligible set
and independent of both labels. A first implementation selected the
lexicographically first eligible record and silently paired every sample with one
image; the emitted `semantic_paired_margin` observation row names the partner so
that collapse is visible from the history rather than from the config.

This term is a declared training objective, so `admit-comparison` binds both
fields into its `training_objective` identity. It is a diagnostic term, not a
recommended default.

## Parameter ownership

Every selected tensor is an autodiff leaf. Any unselected tensor is the
immutable base constant. The engine rejects:

- a selection outside the union of the declared objectives,
- two selections from the same tensor,
- a selection named in neither the encoder, reader, neck, mask nor semantic map.

The 41 auxiliary `mtp_`/`name_head/` tensors have no original objective and are
never selectable.

## Developer interface

```jsonc
{
  "model": "datasets/mirage/mirage.safetensors",
  "archive": "/path/to/mirage.cact",
  "manifest": "…/joint-manifest.json",
  "cache": "…/joint-cache",
  "output": "…/run",
  "task": "detection",
  "objectives": [
    {"task": "detection", "weight": 1.0},
    {"task": "text",      "weight": 1.0},
    {"task": "mask",      "weight": 1.0},
    {"task": "semantic",  "weight": 1.0},
    {"task": "reader",    "weight": 1.0}
  ],
  "task_sampling": "balanced",
  "semantic_objective": "candidate_nll",
  "parameters": [{"name": "reader/out/kernel", "layer": null}],
  "optimizer_groups": [
    {"name": "head", "prefixes": [""], "learning_rate": 1e-4,
     "weight_decay": 0.0, "clip": {"global_norm": 1.0}}
  ],
  "schedule": "Constant",
  "steps": 1,
  "accumulation": 1,
  "interval": 1,
  "seed": 3502,
  "max_sequence": 128,
  "label_smoothing": 0.0
}
```

Preflight without spending compute:

```sh
target/release/paramend validate-supervision --config run.json --output preflight.json
```

The preflight loads the config and manifest, runs every identity and union
check, and reports resolved ownership. Manifest loading checks image and mask
identities. The preflight does not run model inference or calculate gradients.

Audit the training candidate score against the deployed scorer:

```sh
target/release/paramend audit-semantic-contract \
  --config run.json --sample SAMPLE_ID --output contract.json
```

Train, evaluate and compose:

```sh
target/release/paramend train-supervision --config run.json
target/release/paramend evaluate-supervision --config run.json --state run/state-step000001.json \
  --split validation --output score.json
target/release/paramend compose-supervision --config run.json --state run/state-step000001.json \
  --output composed.safetensors --report composition.json
```

A composed checkpoint can be scored without keeping the (large) state file:

```sh
target/release/paramend evaluate-supervision --config run.json \
  --trained composed.safetensors --split validation --output score.json
```

## Manifests

The `joint` manifest carries detection instances, per-instance trimaps, complete
text boxes with reader transcriptions, one bounded choice answer and
construction-derived negative cells. The `balanced` manifest is the two-state
CHOICE control: exactly balanced primary/secondary images, a fixed field name,
fixed candidates and explicit blank negatives.

Missing labels are never background. `AnnotationState` distinguishes
`Complete`, `Partial`, `Ignored`, `NotAnnotated` and `VerifiedNegative`, and the
manifest validation fails closed if a supervised target is absent.

Reader scoring reports `samples` as feasible crops and `records` as annotated
image records. `excluded_infeasible` counts transcribed boxes rejected by the
window or CTC frame limit. A box without a transcription is missing supervision;
it does not enter that count. Training assignment receipts report the same
exclusion count when at least one feasible crop contributes.

## Structured COUNT, TEXT and BOX objectives

Three further original objectives score the deployed form contract directly. They
read the existing decoder session, so no new model path is introduced.

| Task | Manifest target | Loss | Deployed contract |
|---|---|---|---|
| `count` | `count`, an independent integer | candidate cross-entropy over the declared inclusive range | `forms::fill` `FormField::Count` |
| `text_value` | `text_value`, an independent transcription | teacher-forced value tokens plus field terminator under the no-reference mask | `forms::fill` `FormField::Text` |
| `box_reference` | `box_reference`, an independent instance ID | cross-entropy over occupied region-reference tokens only | `forms::fill` `FormField::Box` |

`box_reference` scores a region **reference**, never a coordinate pair. The
target instance is mapped to its highest-IoU object proposal at IoU ≥ 0.5, and
the loss is over the reference tokens the decoder can emit. There is no bounding
box regression because the original form decoder does not regress boxes.

`count` is the model's own count. It is never a deterministic enumeration of
detected objects.

Multi-field scores use annotated earlier answers. They measure each field under
that condition. They do not measure errors that propagate through a complete
generated form. Use actual form execution for an end-to-end result.

BOX loss normalises only over occupied references, including text-region
references. The independent object annotation supplies the target identity. If
no proposal reaches the assignment IoU, training returns an error. Evaluation
counts that unavailable target as incorrect. Reference accuracy is separate
from restored geometry accuracy. No coordinate regression is added.

Manifest targets must fit the declared grammar. A count outside every declared
range, a text value that fits no declared `max_length`, or a box target that is
not an active instance is rejected before any compute.

## Mixed sources

```jsonc
{
  "sources": [
    { "name": "detection-world", "manifest": "…/detection.json",
      "cache": "…/cache-detection", "weight": 2.0 },
    { "name": "text-world", "manifest": "…/text.json",
      "cache": "…/cache-text", "weight": 1.0 }
  ],
  "cache": "…/fallback-cache",
  "task": "detection",
  "objectives": [{ "task": "detection", "weight": 1.0 },
                 { "task": "text", "weight": 1.0 }],
  "task_sampling": "balanced"
}
```

`sources[].weight` is a **dataset** mixture weight. `objectives[].weight` scales
that task's loss. It does not change the uniform task draw in `balanced` mode.
These are separate controls. Per `steps * accumulation` microsteps the draws
follow the declared weights by largest-remainder apportionment, so the total is
exact. The quota is enforced, not merely reported: a 2:1 config over twelve
microsteps yields exactly eight and four draws, and the count is readable from the
consumed receipts. The quota is rebuilt from those receipts on resume, so a
stop/restart does not restart the mixture.

A source that cannot serve the sampled objective is removed from the drawing set
rather than aborting the run. Independent manifests are allowed to provide
different capabilities; requiring all of them to carry every task would force an
artificial union manifest.

Every source has its own manifest SHA-256. A mixed run binds the ordered set of
`(name, sha256)` pairs, and a resume whose source set or hashes differ is
rejected. Evaluation is per source and never blended: the mixture is a training
control, and each source keeps its own evaluation identity.

Source receipts must name a real training record in the declared manifest and
carry its source hash. Resume rejects unknown names, wrong hashes and draws above
quota. Identical RGB content cannot cross split assignments across sources.
Family IDs are checked within each manifest. Give shared parents a common split
across manifests; different views with different RGB hashes still need an
explicit parent audit. Cross-manifest parent matching is not automatic.

Image, trimap and instance-mask paths inside a manifest resolve relative to that
manifest. Config paths remain relative to the process working directory. Absolute
paths remain valid. `prepare-supervision` prepares one source at a time:

```sh
target/release/paramend prepare-supervision --model mirage.safetensors \
  --manifest data/detection.json --cache runs/cache-detection
target/release/paramend prepare-supervision --model mirage.safetensors \
  --manifest data/reader.json --cache runs/cache-reader
target/release/paramend validate-supervision --config mixture.json --output preflight.json
target/release/paramend train-supervision --config mixture.json --stop-after 3
target/release/paramend train-supervision --config mixture.json --resume run/state-step000003.json
```

Use the same schedule and total `steps` when resuming. Only the output directory
may move without changing config identity. Each source currently requires both
train and validation records. Explicit standalone evaluation remains single-source;
training evaluates the eligible objectives separately per source.

## Compact learning policies

`cq_learning` selects a bounded policy for supported original Cactus-Quant
records. `cq_records` binds each selected tensor to its actual record index,
stored shape and transpose rule. Use the measured inventory; do not infer a
mapping from matching element counts. Whole-tensor CQ selections are required.
The original late-key record 708 also has its existing special mapping.

| `cq_learning` | Selected CQ starting values | Forward weights |
|---|---|---|
| omitted | original FP32 | continuous master values |
| `compact_init` | decoded original compact | continuous master values |
| `exact_forward` | original FP32 | encoded then decoded master values |
| `compact_exact_forward` | decoded original compact | encoded then decoded master values |
| `scale_only` | original log group norms | original fixed codes with trained rounded norms |

The exact-forward modes use the supported record's real codec for weight
quantisation. Their backward path uses an identity straight-through surrogate:
the forward value is the quantised weight, while the declared weight derivative
is one. This is a chosen training rule, not the mathematical derivative of the
discontinuous quantiser. Unselected tensors, activations and the surrounding
graph retain their FP32 training contract. These are experimental record-level
APIs, not complete compact-runtime training or official-runtime admission.

### `scale_only` is record-aware

With `cq_records` declared, `scale_only` applies to every declared record. Each
record contributes one trainable variable per `(row, 128-column group)`: the
natural log of that group's stored FP16 norm. The codes are the archive's
original codes and the encoder asserts they are unchanged on every forward, so a
`scale_only` update cannot move a code.

The backward rule uses the analytic derivative of continuous reconstruction. The codec
decodes a group as `inverse_hadamard(codebook[code]) * norm`, which is exactly
linear in `norm`, so `d(decoded)/d(ln norm_g) = norm_g * unit_direction_g`. The
unit direction is the archive's own decode with every norm set to one. A test
compares the implemented gradient coordinate by coordinate against that
expression. The forward rounds norms to FP16. Passing the continuous derivative
through that rounding is a surrogate. It is not the exact derivative of the
serialized forward.

**Blocker.** Five of the twelve reader records contain exactly-zero group norms
(787, 791, 795, 799, 802; 5,073 of 15,321 norms). A log-scale variable cannot
represent zero. The mechanism does not implement a revive parameterization.
A different norm parameterization could use the existing stored direction;
it would require its own initialization and gradient contract.
`scale_only` therefore fails its initialisation gate for a selection that
includes any of those records, unless a separate revive policy is adopted. That
policy is not implemented.

The trainable variable count is not a weight count. One norm scales 128 decoded
weights, so 15,321 variables affect at most 1,961,088 weights.

**Eligibility is a record property.** Seven of the twelve reader records have no
zero norm at all: 777, 780, 783, 788, 792, 796 and 800. A selection restricted to
those seven runs without a revive policy, and it is the only configuration the
mechanism currently admits as a principal quality arm. Restricting the selection
does not weaken the mechanism; it makes the dead-group boundary explicit.

### Exporting a scale-only selection

`paramend compose-supervision` writes, for each declared record, the *decoded*
matrix the archive will hold — the original codes at the trained norms — not the
raw log-norm selection. That is deliberate: a caller should not have to know the
representation, and a pass-through would write 64 log norms into a 64×32 record.
The branch asserts that the decoded extent equals the selection and that
`scaled_record` left every code unchanged. `declared_scale_only_composes_to_the_decoded_matrix_without_moving_codes`
binds both properties.

This composed matrix is not an exact payload export. The generic
`replace_compact_scale.py --composed --all-selected` path encodes it again.
In the reviewed pure pilot, all seven exported payload hashes differ from the
training-forward payload hashes, although every stored code is preserved.
Learned norms are transformed again. Use a same-selection zero-update control.
Exact payload export exists for legacy record 708; the declared-record receipt
does not yet carry the payload bytes needed for that route. Do not claim exact
training-forward norm preservation through the generic exporter.

The receipt path uses `scale_cq` for the same reason. Its old path called
`to_stored`, which reads a log-norm vector as a master matrix and reports a shape
error.

### The zero-update export control

`paramend compose-supervision --zero-update` composes the runtime's initial
selection instead of a trained state. Use it whenever a compact export is being
compared, because the export path is not value-preserving at the byte level: a
selected CQ record is re-encoded, and re-encoding rounds stored FP16 norms. On
the seven-record scale-only selection the control costs 0.0199 CER with no
training at all and changes exactly the seven selected records, leaving the other
23 reader records byte-identical. Without that control a trained arm's deployed
difference cannot be separated from its exporter's.

`--state` and `--zero-update` are mutually exclusive; the command refuses to
guess.

Decoding and then re-encoding a compact record is not an identity. The decoded
weight's norm can differ from the stored group norm, so re-encoding can change
scales even before a learning update. A compact-derived exact-forward arm thus
needs a separate zero-update measurement. Do not call this weight loss from
learning. Do not re-encode frozen records that the export contract promises to
preserve. For declared CQ records, composition keeps the trained master for
export; replacing it with decoded values would apply a second quantisation.
Record 708 retains its separate legacy composition path.

## Executable comparison contracts

A configured arm is not an executed arm. Two configs can declare the same budget
and still differ in their instantiated initial tensors, optimizer state, data
stream or effective forward. `paramend admit-comparison` materialises every arm
through the real training runtime and rejects the comparison when a declared
equality fails.

```sh
paramend admit-comparison --protocol protocol.json --output admission.json
```

Exit status is `3` on rejection, so a shell runner can stop before spending
compute. The verdict lists every mismatch by arm and factor.

The protocol declares one permitted difference and the factors that must be
identical:

Admission hashes materialised state, not configuration strings:

| Factor | What is hashed |
|---|---|
| `initial_master` | the selected tensors' initial values, by the canonical model-tensor hash |
| `selection` | selected names, initial values, column masks and inactive-update policy |
| `frozen_dependency` | every non-selected model tensor's values and the archive identity |
| `optimizer_config` | kind, groups, learning rates, decay, clipping, schedule and backend |
| `optimizer_state` | the initial optimizer state, including the allocated-slot set |
| `training_source` | the loaded manifests and their hashes |
| `supervision_targets` | the eligible record set, the objectives and the assignment policy |
| `sample_order` | seed, cycle, budgets, source quotas, task sampling, objective activation windows and eligible record IDs |
| `budget` | updates, accumulation, microsteps and interval |
| `evaluation_input` | the split and manifest identity |
| `effective_forward` | the values the graph reads at the first forward |

The `changed` factor must differ. Each intervention also requires a complete
equality set. A protocol cannot omit optimizer or data checks to admit a
confounded effective-forward comparison. Admission output uses exclusive creation.

The supervision identity binds policy inputs. It does not hash instantiated
target arrays. It cannot prove that the training loop applies a declared policy.
The training command also does not require an admission receipt. Run admission
before training and preserve the exact admitted config bytes. Automatic receipt
binding at training launch and external export/evaluation policy admission remain
unsupported. A receipt alone does not establish a valid scientific comparison.
An earlier target identity hashed only the record set. The current identity also
distinguishes radius settings. Target-array verification is a separate check.

A pass proves the declared equalities held and the declared difference existed.
It does not prove the experiment is scientifically valid.

## Dense positive assignment

`positive_radius` changes which cells are asked to predict a box. Zero is the
maintained Paramend centre-cell assignment for the original Mirage head. The
public Mirage source has no assignment function or training loss. A test binds
radius-zero compatibility. A positive value also supervises surrounding cells with the
same geometry and confidence target. The decoder, threshold, NMS and cap do not
change, so this is a supervision intervention rather than a new inference
architecture.

## Remaining contract limits

The `semantic` task (CHOICE) still requires exactly one bounded choice field.
COUNT, TEXT and BOX supervision now exist as separate objectives and each requires
exactly one field of its own type in the request.

A BOX field before a later supervised field is currently unsupported as a
teacher-forced predecessor. Validation rejects it before compute. Structured
standalone selection admits original encoder and semantic groups. Neck-only
structured selection is not admitted. Hard proposal selection is not differentiable.

`freeze_inactive: true` preserves inactive values and their moments. It excludes
them from weight decay and clipping. An active value with a numerically zero
gradient can still move from existing momentum or decay. Unselected tensors stay
frozen. The global Adam step continues during inactivity; there is no private
per-task clock. See the controlled AdamW tests in `optim.rs`.

The 542-tensor update proves execution and ownership. Its optimizer checks use
exported Paramend gradients. They do not establish independent correctness of
every derivative. The historical `cond_v@7` and finite-difference failures remain
open.

The historical structured finite differences were below an estimated f32 noise
floor. That estimate does not prove the cause of the residual. They do not admit
the corrected objectives or every derivative. Higher-precision independent checks
remain necessary. No historical tolerance is widened.

## Mask teacher and evaluation boundary

The optional `mask_teacher_weight` adds supported-pixel reconstructed-logit MSE
to the ordinary per-instance BCE. `mask_teacher_sha256` binds the training-only
receipt index. The maintained loader requires only `dense/coef/kernel` selected.
It freezes prototypes and all shared features. It verifies model, manifest, image,
feature, mask, box, cell and instance identities. The fitted teacher target is
detached. It adds no deployed tensor. The original Mirage training loss is unknown.

The selected kernel has shape `[128,32]`. The exporter preserves unrelated bytes
and reports changed records separately from examined records. The zero-update
archive is canonical byte-for-byte. Exact selected payloads do not make FP32
shared features equal to compact shared features.

`grounded_mask_probe` scores all-target IoU at original pixels. Missed targets
score zero. Its boundary summary is conditional on matched targets. The scorer
excludes ignored pixels from boundary evidence and rejects invalid mask extents
or labels; object predictions are retained for audit. A changed manifest needs
fresh caches.

## Grounded semantic boundary

Four original region-memory tensors are trainable and exportable, and bounded
`candidate_nll` learning on them can change held-out decisions in both directions.
It has not demonstrated a general capability and does not clear a promotion bar.
The paired counterfactual evidence margin above is a diagnostic term.

Training-runtime and archive-loaded numbers are different representations and are
never interchanged. Archive-loaded execution differs in both feature
representation and region geometry, and the CLI exposes supplied geometry for
masks but not for choice semantics, so that confound remains unseparated. Do not
attribute a boundary to quantisation or to geometry until it is measured.
