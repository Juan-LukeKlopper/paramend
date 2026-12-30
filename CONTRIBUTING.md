# Contributing to Paramend

Paramend is a Rust-first toolkit. Contributions should keep the supported workflow
truthful: a feature is documented as supported only when an observed check covers the
named configuration and inputs.

## Toolchain and checks

The repository pins Rust 1.97.1 in `rust-toolchain.toml`. The verified runtime
paths use CPU FP32 on x86-64 Linux and Apple Silicon macOS.
See [tested systems](docs/release/TESTED_ON.md) for revision details.

For the ordinary profile, fetch each workspace before the offline checks.

```bash
for manifest in Cargo.toml tools/dev-preview/wasm/Cargo.toml tools/onnx-export/Cargo.toml; do
  cargo fetch --locked --manifest-path "$manifest"
done
```

This step needs registry access or a populated local
mirror. It uses the committed lockfile. For a separate workspace, add
`--manifest-path` and the path to its Cargo.toml. Keep these locks intact.
A fresh resolution can fail on withdrawn versions. See the
[known issues](docs/release/KNOWN_ISSUES.md).

```bash
cargo fmt --all -- --check
cargo clippy --locked --offline --release --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --offline --no-deps --lib
cargo test --locked --offline --lib -- --test-threads=1
cargo test --locked --offline --tests -- --test-threads=1
cargo test --locked --offline --doc -- --test-threads=1
cargo check --locked --offline --no-default-features --lib
```

The default feature set is `cpu` + `study`. The `study` feature pulls
`rusqlite` and therefore a C toolchain; `--no-default-features` keeps the complete
CPU model layer without that dependency. Verify any feature-matrix change with the
configurations declared in [the dependency review](docs/reference/DEPENDENCIES.md).

Separate tool and example workspaces have their own `[workspace]` and lockfile. Build
them with their manifest path, for example:

```bash
cargo build --release --manifest-path tools/onnx-export/Cargo.toml
cargo build --release --manifest-path tools/external-consumer/Cargo.toml
```

The Python bindings and the compact WASM bridge are in `tools/pybind` and
`tools/dev-preview/wasm`; their build products are not part of the main workspace.

## Repository boundaries

- `crates/paramend/src` is the library; `src/main.rs` owns the `paramend` CLI.
- `crates/paramend/examples` contains reusable research drivers and diagnostics. They
  take explicit input paths and do not rely on bundled private data.
- `examples/` and `configs/` contain portable configuration templates. Replace the
  placeholder paths and hashes before running them.
- `contracts/` holds the adaptation contract and specialist contract JSON schemas.
- `scripts/` contains only explicit, user-invoked helpers. No script runs automatically
  and no script downloads data during training.

Do not add private machine paths, private research records, internal chronology or
generated evidence to product source. Tests that need external assets must state which
asset they need and report themselves as skipped when it is missing; setting
`PARAMEND_REQUIRE_PRETRAINED=1` turns a missing asset into a failure.

## Data and boxes

- Boxes are half-open in original-image pixels: `[xmin, ymin, xmax, ymax]`.
- `group` prevents leakage: no group may appear on both sides of a split.
- The manifest records a file SHA-256. Re-encoding an image changes the hash; regenerate
  the manifest rather than editing the hash.
- Missing annotations are unknown, not negative labels. Do not infer negatives from
  unlabelled cells.

## Scientific and persistence contracts

Protected persisted identifiers include tensor/parameter keys, digest domain strings,
archive/checkpoint formats, specialist/ONNX JSON kinds and the compact WASM `paramend_*`
ABI symbols. Do not rename them or add silent aliases. Changes to serialized schemas need a
versioned successor with paired writer/reader tests and explicit rejection of
unsupported versions.

Training and evaluation must keep the declarations they were measured under: tolerances,
reduction conventions, own-weight layouts and checkpoint identity checks. Do not widen
a tolerance to make a result pass. Do not promote a capability from a load or
integration check alone.

## Provenance and attribution

Mirage is Cactus Compute's architecture and remains credited as such. Upstream names,
notice text and licence obligations must be preserved. See `LICENSE`,
`THIRD_PARTY_NOTICES.md`, `docs/reference/PROVENANCE.md` and `LICENSES/` for the
licence terms, retained attribution and file-level provenance; substantive edits
belong to the provenance review.

## Commits

Use short conventional commit subjects describing the change. Keep generated artifacts,
model weights, datasets, scratch output and private evidence out of commits.
