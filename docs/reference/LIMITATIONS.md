# Known limitations

## Model quality

**No stable advantage from selective encoder adaptation.** At 3000 updates the `attention_last`
group reached a class AP50 seed mean of 0.59620 (SD 0.03919) against a matched frozen control's
0.59342 (SD 0.01656): +0.0028 with 2.4× the spread. The AP75 seed mean was +0.0490 (selective
0.24685 vs frozen 0.19786), favouring selective in two of three seeds, but a Welch comparison at
three seeds each gives p≈0.25. That is a signal, not a result.

**Large validation-to-test drop.** The selected model scored class AP50 0.63960 on the validation
split it was chosen on and 0.49741 on a fresh 160-image test split from the same publisher. The
drop is domain shift in the subject sample, and it means the validation number must not be quoted
as an expectation.

**Large checkpoint-to-checkpoint variance.** The frozen 3000-step run ranged from 0.475 to 0.600
class AP50 across its own checkpoints. Any single-checkpoint comparison carries a selection
component.

**The region classifier is at its feature ceiling.** A linear probe on the same coarse features
scored 0.806 against the deployed head's 0.781 on 160 images. McNemar over the discordant pairs
(18 vs 22) gives p=0.636, so the difference is not significant, and fine stride-16 features did
not improve validation accuracy (0.5625 alone, 0.80 combined). There is no feature-side headroom
to exploit with the current representation.

**Two classes only.** Every class-aware number was measured on cat and dog. Nothing establishes
behaviour on a larger vocabulary.

**One annotated head per image.** The protocol has one annotated instance per training image.
Crowded scenes are untested.

## Training

**No full GPU training claim.** A bounded dense-head GPU backward route with CPU
features and host Adam passes gradient, update and recovery checks. It is slower
than CPU on the measured 240-update workload. The full backward path is not trusted. For
feature maps of 2×2 or larger the depthwise bias gradient is wrong by 0.32–1.90 of peak,
deterministically. Routing the bias through a real `conv2d` takes 16 of 16 affected gradients to
about 1e-7 and the 512 body_0 update to 1 ulp. The opt-in stable activation path
subsequently removes the norm-wise failure at `body_2/hconv_norm/scale`.
Five elementwise stem tensors still fail the full gate. Exact captured factors
show that the local `stem/dw_2` convolution VJP passes; its two full-gradient
failures mainly inherit upstream drift. The strict GPU flag stays false.

**No full-encoder fine-tuning claim.** The selective groups are the supported subset. Training the
whole encoder is possible in principle and unverified in practice, and on this dataset it was not
better.

**Batch size 1.** The reference path is batch-one and the operators refuse anything else rather
than broadcasting silently. Batching exists as a separate composition module, and at N=8 it
measured 2.3× **slower** per sample on CPU because the per-sample loop dominates.

**General supported training is CPU FP32.** The bounded WGPU head route above
does not support encoder/neck or CQ adaptation. Experimental original CQ learning supports
compact initialization, exact quantized forward with an explicit surrogate
backward, and scale-only updates. It covers one CQ2 group in otherwise FP32
training. It does not establish a useful QAT quality gain or full compact training.

**External Python training is a bounded example, not an API.** `tools/pybind/examples/external_training/`
optimises only the 18 neck/head tensors (186,762 parameters) in PyTorch CPU FP32 using frozen
encoder features produced by the base export package's `encoder.onnx` under ONNX Runtime CPU.
It verifies hashes, forward parity and gradients and writes 18-tensor weights, a composed
checkpoint and an explicit external-training receipt, not a Rust `TrainingState`. There is no
Paramend Python training API, no PyTorch reconstruction of the full Mirage encoder, no arbitrary
PyTorch checkpoint conversion and no cross-framework optimizer recovery. It covers class-agnostic
localization with PNG inputs only and makes no task-quality claim.

**The historical sigmoid saturates.** `top_11/attn_gate` has a pretrained value of 65.61, so
`sigmoid(65.61)` is exactly 1.0 in f32 and its derivative is exactly 0.0. It is reported as
saturated. In the larger `attention` group, `top_10/attn_gate` behaves the same way, so 193 of 195
tensors move and those two do not under that historical arithmetic. This is
numerical saturation, not a structurally disconnected parameter. The opt-in
stable sigmoid preserves derivative tails.

## Deployment

**One verified host platform.** Linux x86-64 CPU. Detection and OCR have independent
FP32 ONNX execution. Complete semantic perception is native FP32 on a512 canvas.
Windows and macOS have compile evidence only; ARM64 is unverified. A green cross-compile is not
evidence that the code runs.

**OCR crop policy differs from the pinned Pipeline.** Native FP32 and compact
use the rounded resize extent per axis. The pinned Pipeline uses an ideal uniform
ratio. Two of21 compact reader strings differ with those crop policies. They
agree21/21 when an independent reference uses the declared native axis mapping.
This bounds same-weight checks; it does not establish literal Pipeline parity.

**Package digest is not reproducible.** `manifest.json` records input paths, and
`_neck_export_raw/neck_head.onnx.manifest.json` records `generated_at_unix` and its source path,
so two exports of identical inputs can differ. Graph and composed-checkpoint artifact hashes are
reproducible and are the correct comparison.

**ONNX full-split evaluation is bounded.** `tools/onnx-export/evaluate.py` evaluates a verified
package over a declared `train` or `validation` PNG split using ONNX Runtime CPU FP32, aligned
`valid-object` decoding and the maintained metrics. It refuses `test` splits, does not cover OCR,
text or segmentation, and is not an official Cactus runtime comparison. ONNX Runtime CPU FP32 is
numerically close to, not bit-identical with, the native Burn/NdArray forward pass. A single-image
`verify.py --negative-control` run is a separate parity control, not a split evaluation.

**F16 storage is load-only, not FP16 compute.** The native encoder and neck/head safetensors
loaders accept IEEE binary16 stored weights and widen them to F32 at load; arithmetic stays FP32.
`BF16`, `F64`, other dtypes and non-finite values are refused. This path is not exported to ONNX,
is not a compact archive and is not full perception; other loaders, exporters and training-state
formats remain F32-only. F16 storage halves the stored size of the converted tensors relative to
F32, excluding container overhead, but is not smaller than the original compact archive.

**WASI execution is bounded to its documented configuration.** Complete original and adapted
compact archive execution is recorded for the tested Wasmtime host pattern in the compact guide.
Adapted archives require the composition receipt and canonical origin archive, with the receipt
path resolving under the guest preopen. Node experiments crashed on some inputs and no Node
wrapper or browser support is promoted; other hosts and runtimes are unverified. WASM is not an
ONNX model-format export.

**The two graphs are a fixed pair.** The encoder and the neck/head are emitted as separate graphs
so the expensive part can be cached. A consumer wanting a single fused graph would have to
combine them.

## Other heads

Pretrained inference and training readiness are different. OCR retains its quality limits:

| Capability | State | Limit |
|---|---|---|
| Segmentation | Complete predicted-region pretrained inference; component backward fixtures | Real-data original-head trainer; only single-foreground held-out pilot |
| OCR | Automatic CPU/native and FP32 ONNX workflows; comparative scene pilot | Corrected scene F1 0.302 versus RapidOCR0.606; weak GUI transfer |
| Text localization | Positive real-data supervision and valid-cell decoding | 32 proposals/image; collisions and small text remain limits |
| Semantic decoding | Connected original eight-block pretrained execution | Vectorized native trainer for original choice fields; slow generation; other field losses absent |
| Grounding, relations | Actual generated entity/region references and predicates | No broad annotated grounding/relation accuracy benchmark |
| Decisions/forms | Real ordered candidate scoring and bounded field execution | Uncalibrated; abstention and poor short text remain |
| Multi-task retention | Shared components plus eight-image canaries | Not a retention proof |

Deep adaptation measurably degrades the inherited mask pathway: the `attention` group drifts the
encoder output by 29% and drops inherited mask IoU from 0.963 to 0.759. That is a real
specialist/generalist trade, not a defect, but it means "train one capability" and "keep the
others" are in tension at that adaptation depth.

## Engineering

**Some tests require artifacts this repository does not ship.** The CTC parity test needs a 7.2 MB
torch fixture and the OCR integration tests need a 216 MB checkpoint, neither of which is
redistributable here. Both report themselves as SKIPPED by name and print what to set;
`PARAMEND_REQUIRE_PRETRAINED=1` turns a skip back into a failure for any environment that claims
to have them.

**Cross-platform durability has one documented gap.** `atomic_json` fsyncs the file on every
platform and fsyncs the directory on Unix. On Windows the directory entry is not fsynced, because
opening a directory there requires `FILE_FLAG_BACKUP_SEMANTICS` and the workspace forbids unsafe
code. The rename is still atomic and the contents are durable; the new *name* is not guaranteed to
survive a power loss immediately after the write. This cannot be closed in safe Rust.

**No external adoption.** No project outside this repository uses Paramend. Every claim here is
first-party evidence.

## OCR-specific limits

Reader training adapts the output projection by default. Two bounded groups can
include the final normalization or original final sequence block. Training still
uses feasible single-window strips. It does not provide full-reader or long-line
training. Wider group mechanics do not establish useful quality. The current
adapter excludes ignored, illegible and unsupported-script images. Mixed partial
annotations are unsupported. Legacy object tasks retain their historical joint
background loss. Use task-only localization modes for new single-task data.

The older three-image scene and two-image GUI fixtures remain regression inputs.
The later comparative corpus has the qualifications below. No business-pilot readiness or superiority over another OCR system
is established. Individual image attribution is not packaged for redistribution.
Recognition scores are not calibrated. Reading order is geometric. Full native
and independent output parity must be checked on the deployment workload.
Exact parity requires identical decoded RGB. Direct JPEG decoders changed six
of 88 test strings; equal-RGB PNGs gave 88/88 equal strings.

## Comparative OCR and screenshot limits

The fresh24-image/753-word scene test gives strict spotting F1 0.302 with the
retained crop option, versus RapidOCR 0.606. On54 held-out web screenshots, original
Mirage recovers195/655 partial component labels; the scene specialist recovers73.
RapidOCR recovers387. These DOM labels are incomplete and can be wrong; they do
not support OCR precision or full CER. A30-screen visual audit found hidden,
clipped, duplicated and icon-only annotation values. No independent second
annotator, mobile/game slice or general GUI representativeness is established.

The Rust inspection application passes31/57 visible-label assertions and11/30 full
tasks. No false pass appeared in60 absent controls, which is not a safety guarantee.
Single-region matching penalizes fragmented multiword outputs. Confidence scores
are uncalibrated and have different meanings across engines. No unattended QA
or customer pilot readiness is claimed.

An explicit inference option zeros960,768 subnormal reader weights. It preserves
all measured boxes, strings and confidence values on75 web screenshots per model,
and reduces native median latency to about3.3seconds. This does not guarantee
parity for arbitrary reader adaptations. The encoder now dominates that corrected OCR path.
The default path retains the original values; training and files are unchanged.
An independent crop-padding option improves scene spotting but does not resolve
misses, false detections or the32-proposal representation limits.

Rust/Pillow JPEG pixels still differ. Use identical decoded RGB for component
parity. Ordinary JPEG remains accepted with decoder-specific results. Individual
source-image attribution and screenshot redistribution rights remain unresolved.
The source alpha remains unpublished. Windows/macOS/ARM performance, external
adoption, customer demand and power consumption remain unmeasured.

## Complete perception limits

Eight inputs establish bounded reconstruction evidence, not general semantic
quality. The independent FP32 source is Oasis, not official Cactus kernels.
The official4.1.4 binary exposes final JSON only. Its compressed behavior differs;
internal official logits and activation parity remain unavailable.

The seven-real-image native median is49.44s versus3.36s for official compressed
execution on this host. Precision and runtime differ. Decoder generation dominates
native cost. Repeated full-stage calls plateau in the measured bounded run, but
whole-model training activation memory and lifetime leak behavior are unmeasured.

The settings image reaches256 tokens before EOS in both FP32 implementations.
A blank image produces a false ungrounded rectangular-object description.
Portrait masks are actual predictions, not segmentation truth. Cell-edge outlines
are distinct from Cactus probability-field polygons. Complete-image OCR geometry
retains explicit original-pixel cropping, while the reference public pipeline can
round through0–1000 coordinates. No new file-decoder equality claim is added.

All 56 decoder parameter arrays now have independent loss-gradient checks,
including repeated histories and 1536 positions. Region projections, tied reference
embeddings and E/D inputs also pass. These are bounded derivative tests, not an
exhaustive Jacobian proof. Exact retained activation bytes remain unmeasured.

Real original-mask and choice training use existing AdamW and exact resume. The
24/8/8 Pet pilot has one seed and one foreground mask per image. Supplied mask
IoU improves by0.00634 on eight held-out images. The fixed-order choice gain is
fragile: reversing choices changes7/8 answers. Alternating order in a separate
matched-budget follow-up does not exceed50% across orders on new test breeds.
Lower token loss does not establish robust visual understanding.

## Current compact and data limits

The original compact graph now has an archive-only CPU reference path. Encoder
weights decode per operator; perception heads and reader retain decoded subsystem
weights. Semantic projections remain packed. The incremental session retains FP32
self K/V, raw convolution history, Engram history and prepared image cross K/V.
It matches prefix recomputation on tested contexts through1536 tokens. State
updates retain a bounded undo payload instead of copying all K/V. Attention cost still grows with context.
Official KV8 and query/intermediate activation precision remain unverified.
Original-format composition covers non-stacked visual/reader/memory records and
the tied embedding. Trained CQ2 record708 and float specialists execute. Controlled stacked CQ and shared mHC slice conversions preserve unrelated bytes. General stacked float export and broad specialist quality remain incomplete. Complete original/adapted WASI execution is measured on one host. Bounded same-
weight parity does not establish task quality or official internal equality.

COCO image licenses and annotation licenses are separate. The bounded subset uses
publisher CC BY 2.0 image metadata and CC BY 4.0 annotations. Creator names are not
present in the downloaded metadata. Images and illustrated reports are not cleared
for redistribution. The scoped original detector objective supports explicit positives and known
negative cells. Unlabelled cells stay unknown. Larger transfer claims still need
adequate independent labels, exposure controls, retention and uncertainty.

## GPU numerical reference scope

The B580 full-encoder backward gate remains untrusted. The opt-in stable GELU
and attention sigmoid pass all 417 norm-wise gradient checks on the retained
workload. Five elementwise stem tensors still fail. On exact `stem/dw_2` factors,
independent extended-precision convolution derivatives pass the same elementwise
criterion. A bilinear decomposition localizes its two full-gradient failures
mainly to the upstream factor. Error concentration in stem tensors does not prove
a local convolution fault. CPU32 failures do not prove a criterion unattainable.

Burn0.20.1 scalar-division backward explicitly converts its divisor to FP32. The
CPU64 HConv derivative therefore has a small deterministic bias from two Walsh
reciprocals. Separately, the default Burn sigmoid casts inputs to FP32 even on
FP64 backends. These are distinct issues. Independent Torch F64 and
extended-precision sums remain necessary.
A CPU64 backend result is not automatically an exact higher-precision reference.
No dependency was patched or upgraded to hide this finding. No full GPU training
path is promoted.
