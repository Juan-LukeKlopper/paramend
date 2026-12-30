# Developer API

`crates/paramend` is a Rust library and a `paramend` CLI built on the same
modules. The crate Rustdoc is the authoritative reference for every public
signature. This page maps the public surface and its main contracts.

## Public modules

The library exposes these modules from `crates/paramend/src/lib.rs`:

| Area | Modules |
|---|---|
| Model graph | `encoder`, `neck`, `stem`/`body`/`hconvglu` through root re-exports, `pipeline`, `perception` |
| Detection and masks | `detection`, `detection_metrics`, `mask`, `mask_geometry`, `segment` |
| OCR and text | `reader`, `ocr_pipeline`, `forms` |
| Compact archive | `compact`, `specialist` |
| Semantic models | `semantic`, `semantic_decoder` |
| Training and optimisation | `training`, `training_state`, `resume`, `optim`, `batch`, `supervision` |
| Export and deployment | `export`, `deployment_eval`, `inference_profile` |
| Experiment support | `hpo`, `ctc`, `aux_sequence`, `region_classifier`, `depthwise_wgrad`, `clock` |

Common types are re-exported at the crate root, including `Encoder`,
`TrainableGroups`, `spatial_mask`, `NeckParams`, `Detector`, `InferConfig`,
`Config`, `Mirage`, `DescribeOptions`, `PerceptionResult`, `OcrPipeline`,
`AutomaticOcr` and the threshold and recovery types. The Rustdoc lists the exact
re-export set.

## Feature flags

- `default = ["cpu", "study"]`.
- `cpu` names the always-compiled `burn-ndarray` backend.
- `study` enables the SQLite-backed experiment lifecycle and adds the
  `rusqlite` / `libsqlite3-sys` dependency and its C toolchain requirement.
- `gpu-wgpu` is off by default and enables the optional `burn-wgpu` backend.

A model-layer consumer can depend on `paramend` with
`default-features = false` and avoid SQLite and the C toolchain. See
[the dependency review](DEPENDENCIES.md) for the verified feature matrix.

## Core workflows

- **Training from configs:** `paramend::training::Config::load`,
  `validate_dataset`, `train`, `evaluate_checkpoint`, `select_operating_point`
  and `score_external`. See [the training guide](../guides/TRAINING.md).
- **Inference:** `paramend::Detector::infer` runs letterbox → encoder → neck →
  raw head → decode over already-decoded RGB bytes.
  `paramend::perception::Mirage::describe` runs the complete native perception
  path. See [complete perception](../guides/COMPLETE_PERCEPTION.md).
- **OCR:** `paramend::ocr_pipeline::{OcrPipeline, AutomaticOcr}` and the
  `package_native_ocr` helpers. See [the OCR guide](../guides/OCR.md).
- **Supervision:** `paramend::supervision` provides task objectives, ownership
  checks, manifests, training, evaluation and recovery. See
  [unified training](../unified-training.md).
- **Compact archive:** `paramend::compact::{Archive, Session, Vocabulary}` and
  `paramend::specialist` cover original-format compact execution and
  capability-declared reduced artifacts. See [compact Mirage](../guides/COMPACT.md)
  and [specialists](../guides/SPECIALISTS.md).
- **Export:** `paramend::export::{ExportConfig, export_neck_head}` emits the
  native neck/head ONNX graph; the separate `tools/onnx-export` workspace emits
  full deployment packages. See [deployment](../guides/DEPLOYMENT.md).

## Invariants and error handling

The library fails closed on identity, shape and finiteness checks. Important
invariants include:

- Encoder inputs are `[1, 3, H, H]` with `H >= 32` and `H % 32 == 0`.
- Checkpoints must contain the exact expected tensor names and shapes, with
  finite values.
- A trainable prefix that matches no tensor is refused.
- Saves never silently overwrite an existing checkpoint or run directory.
- Resume checks the configuration, dataset and weight identities; a mismatched
  state is rejected.
- Model inference rejects autodiff backends so a forward call cannot retain a
  graph.

`paramend::NeckError`, `DetectionError`, `OcrError` and other module errors are
typed. Some older encoder paths return `anyhow::Error`; inspect the message
context. Use the module Rustdoc for the exact error surface.

## External consumers and examples

- `tools/external-consumer` is a separate Cargo workspace that depends on
  `paramend` with `default-features = false` and exercises the public API
  without SQLite or the CLI.
- `examples/consumer` is a separate workspace consumer of the reader and
  comparison APIs.
- `crates/paramend/examples` contains research drivers and diagnostics. Each
  takes explicit input paths and documents its required external assets.
- `tools/pybind` provides PyO3 inspection bindings; see
  [Python interoperability](../guides/PYTHON_INTEROP.md).
- `tools/dev-preview/wasm` is a C-ABI browser bridge over the compact runtime.
