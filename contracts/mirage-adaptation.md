# Mirage adaptation contract

Freeze this contract for each training condition before model selection.
Use the existing trainer configuration and evidence manifests. This document
adds research requirements. It does not define a second trainer or data format.

Each condition must record:

- The immutable source model path, full hash and composition receipt.
- Its role: generalist, specialist or mechanical control.
- Required capabilities and their independent evaluation protocols.
- Optimised capabilities, task losses, sampling and exposure budgets.
- Ignored capabilities. An ignored capability has no preservation claim.
- Hard retention bounds and the rule for missing measurements.
- Allowed regressions, named by capability and endpoint.
- Selected original parameter names, shapes and ownership groups.
- Optimiser, learning schedule, loss weights and recovery state.
- Data revisions, annotation scope, family splits and evaluation exposure.
- Deployment format, exportable groups and known compatibility limits.
- Numerical admission gates and independent negative controls.

Missing labels omit the corresponding loss. They are not negative labels.
Missing required evaluation excludes a generalist candidate from promotion.
A specialist may permit named regressions. It must still report them.
Training fewer parameters does not imply a smaller model archive.

For structured semantics, retain both candidate orders, opposite-image donors,
blank controls, format validity, exact answer correctness and pair correctness.
Freeze field names and abstention rules. Lower token loss is not useful visual
learning. Pass the declared visual-conditioning gate before a broad sweep.

Keep transfer and retention measurements separate. Future mixture studies must
record per-task draws, gradient and update contributions, sampling probabilities,
replay exposures and functional results. Equal steps and equal data exposure
are different controls. Distillation requires an explicit teacher identity.

Mechanical control runs do not qualify as generalist or specialist candidates
with useful learned quality. A candidate retains only its measured capabilities
and recorded limits. No missing retention endpoint is inferred from unchanged
parameter bytes.

## Unified lifecycle contract

The maintained supervision engine now declares five original objectives
(`detection`, `text`, `mask`, `semantic`, `reader`) over one optimizer,
checkpoint and resume path. Freeze these fields explicitly for every condition:

- `task_sampling`: `union` (historical) or `balanced` (one task per microstep).
  A `balanced` run may not also declare a fixed `sample_order`.
- `semantic_objective`: `token` (historical), `candidate_nll` (deployed
  decision contract), or `candidate_paired` (the same candidate loss under the
  declared and reversed candidate orders in one microstep). Record which one,
  because they optimise different things. `candidate_paired` penalises
  both orders with cross entropy; it has no separate prediction-consistency
  penalty. It retains abstention and makes no capability
  claim.
- Reader supervision requires text boxes that carry a `text` transcription and
  a `text_state` of `complete`. The crop boundary is supplied geometry and is
  never differentiated.

A logical update may combine heterogeneous task microbatches. Clipping, moments
and the step counter must correspond to the declared combined gradients; the
engine averages each microstep by `accumulation` before one global clip and one
AdamW step. An absent task contributes no loss and is not a negative label.

Report separately:

- selected tensors, nonzero-gradient tensors and legitimately inactive branches;
- per-group gradient norms and the global clipping coefficient;
- changed tensors versus bit-identical frozen tensors, including the 41
  auxiliary tensors that must never be selected;
- optimizer moments, scheduler, progress, RNG position and consumed receipts for
  any recovery claim.

A composed original-format checkpoint can be scored directly with
`evaluate-supervision --trained`. A positional compact record may be exported only
through the frozen `positional_records.json` map, and must reproduce the
canonical archive byte-identically at zero update. The map is one-to-one and
per layer; where two layers share an FP16 value, the record the decoder actually
reads at that layer is selected, never the first value match.

Mechanical trainability is not useful learning. A complete 542-tensor update, a
falling token loss, a bit-exact optimizer step and a successful compact export
are four separate claims.

## Specialist contract

A specialist is declared by a machine-readable contract, not by prose. The
canonical example is `contracts/specialists/text-localisation.json`; the schema is
`crate::specialist::Contract`.

Freeze these fields for every specialist:

- `source_archive_sha256`: the exact canonical or adapted original-format archive.
  Keep the canonical baseline identity and the adaptation receipt as separate
  provenance. A source digest alone does not prove how adapted weights were trained.
- `retained`: capabilities the specialist provides and must not lose.
- `optimised`: capabilities this specialist was adapted for. Each must also be
  retained.
- `ignored`: capabilities deliberately omitted. A shared dependency can remain
  when a retained capability needs it. Only unused payload records are removed.
- `evaluation` and `resource_objectives`: the endpoints and budgets that will be
  measured.

Every capability must appear in exactly one of `retained` or `ignored`. Overlap,
omission and an empty retained set are rejected. Retaining `automatic_ocr`
without `supplied_crop_ocr` and `text_localisation` is rejected. Masks require
object localisation. Semantic forms require both proposal kinds so that region
memory keeps its original inputs.

### What reduction actually does

The canonical `.cact` container is kept: 196-byte header, 28-entry codebook,
806-slot 44-byte directory and record count. Records that no retained component
reads are replaced by **zero-byte `RAW` tombstones**, so their payload bytes are
physically absent. `Archive::parse` still accepts the file, and every retained
payload and its metadata must equal the declared source exactly. The deployment
loader also checks retained dimensions. Reduction does not split the shared head,
prune encoder layers or change original tensor widths.

Derivation requires a complete original-format source with all 806 live records.
It rejects a reduced source, a wrong source digest and malformed retained shapes
before writing an artifact. It does not recover omitted weights from another
model.

The result is a **Paramend-derived artifact**. It is not an original Cactus
archive and no original-runtime compatibility is claimed. The container is
deliberately reused rather than inventing a new format family.

### Selective execution

Selective execution happens at load, not at output. A `Mirage` loaded from a
specialist materialises only the components its retained capabilities need. An
omitted component is never allocated and its weight source is never decoded.

A request for an undeclared capability fails with a named error before any
compute. It never returns an empty successful result.

These four are different optimisations and must not be described as one:

1. skipping an output after computing it;
2. skipping the underlying computation;
3. avoiding allocation of the component;
4. removing the weight payload from the artifact.

A specialist claims (4) and (3). It also performs (2) for the omitted pathways,
but a retained pathway still runs in full: the raw head is one `[128,10]` matrix,
so object and text localisation always share those weights.

`Mirage::load_selective_compact_bytes` provides a separate full-weight control.
It loads only declared components but keeps all source archive bytes. It provides
(2) and (3), without (4). The `capability_density` example exposes it with
`--selective`. Measure this control separately from a reduced artifact.

### Two loaders, two purposes

- `Specialist::load(artifact, declared_source, contract)` proves that every
  retained payload and record metadata equal that source and every removed slot is
  a tombstone. Use it when deriving and when auditing.
- `Specialist::open(artifact, contract)` needs **no canonical archive**. It verifies
  the artifact against the `artifact_sha256` its own contract declares, and checks
  the structural invariants that follow from the contract: declared components bind
  to live records, everything else is a tombstone, the directory is well formed.

`open` cannot prove payload identity against the canonical model, and it does not
claim to. That is the honest boundary of deployment: an artifact ships with its
contract. Treat that contract as trusted input. Derivation binds the declared
source and artifact hashes. It does not authenticate an arbitrary contract's origin.

`derive-specialist` writes a new bound `.contract.json` beside the artifact.
It refuses existing artifact, bound-contract and receipt paths. A derivation
receipt reports the actual source hash, including an adapted source.

The reader charset and the semantic tokenizer are **component-conditional**. A
specialist that keeps the reader keeps the charset; a specialist that keeps the
decoder keeps the tokenizer; a specialist with neither drops both, because keeping
them would sell bytes the contract does not need.

### Equivalence rule

Retained outputs preserve the declared function before any new learning. The
frozen rule is: identical proposal count, identical order and reference IDs,
identical pixel and canvas geometry to zero absolute difference, identical masks
when the mask component is retained. A specialist that loads but changes a
retained output is a failure of this contract, not a training result.

### Promotion

A reduced specialist is **mechanically** successful when it is smaller, executes
without the omitted payload, satisfies its declared contract, preserves the
equivalence rule and rejects unsupported requests. Useful learned quality needs
separate prespecified evidence and is never implied by a successful reduction.

### Developer contract fields and enforcement

Reuse the existing interfaces. They have different responsibilities:

| Requirement | Maintained interface |
|---|---|
| Required, optimised and ignored capabilities | `specialist::Contract`; exhaustive declarations and dependency checks |
| Canonical source and adapted source identity | source hashes, training/export receipt and immutable baseline |
| Input and output | RGB8 and half-open original pixel boxes in `perception::Mirage`; supplied-crop OCR uses an explicit box |
| Required execution pathways | `Contract::required_components` and `Partition`; record closure inventory |
| Selected original groups | `supervision::Config.parameters`; one owner per tensor |
| Dataset, loss and sampling budget | `supervision::Config`, source manifests and consumed receipts |
| Permitted transformation | schema 1 payload removal only; retained dimensions and precision stay fixed |
| Representation and runtime | Paramend tombstone container, bound contract and native Rust loader |
| Hard retention or resource bounds | `hpo::MetricConstraint` and the constrained experiment interface |
| Endpoints and resource notes | `evaluation` and `resource_objectives`; these strings do not run a scorer |

A generalist must declare every required endpoint in its constrained evaluation.
Use the existing [experiment workflow](../docs/guides/EXPERIMENTS.md). For example,
`{"name":"segmentation_delta_lower95","direction":"at_least","bound":-0.02}`
requires the measured lower confidence bound to be at least −0.02. That is an
example bound, not a default scientific threshold. Missing or nonfinite metrics
exclude a candidate. Add each required OCR, spotting, classification or semantic
endpoint before claiming generalist retention. The current adapter does not
automatically supply all of them.

A specialist may omit declared capabilities. For each retained capability,
freeze the permitted quality regression, scorer, data identity and exposure in
the condition protocol. An unmeasured required capability has no retention pass.
The artifact contract proves loading scope, not statistical noninferiority.

See [the specialist workflow](../docs/guides/SPECIALISTS.md) for commands that do
not depend on historical scripts.
