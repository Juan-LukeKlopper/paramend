# Paramend 0.1.0

Paramend is a Rust toolkit for working with compact neural networks. It supports
Mirage checkpoint inspection, CPU inference, evaluation and bounded adaptation.
This alpha targets Linux x86-64 with FP32 CPU execution.

## Start without weights

From the extracted crate directory, use Rust 1.97.1 and a C compiler for the
default bundled SQLite dependency. With the locked dependencies available, run

```sh
cargo check --locked --lib
cargo run --locked --bin paramend -- --help
cargo doc --locked --no-deps --open
```

For a local project, add the extracted directory as a path dependency.

```toml
[dependencies]
paramend = { path = "../paramend-0.1.0" }
```

The default features are `cpu` and `study`. Disable default features to omit
the SQLite study layer. The `gpu-wgpu` feature is experimental. Full encoder
backward execution on the Intel B580 has an unresolved discrepancy.

## Inputs and scope

Real model workflows require a separately acquired and verified checkpoint or
compact archive. No weights, data or numerical fixtures ship here. The full
source distribution contains the acquisition scripts, developer guides,
verification profiles and separate ONNX exporter. Its two detection graphs
do not include OCR or segmentation. Do not infer quality from numerical parity.

See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
Model rights, image rights and annotation rights require separate review.
