# tools/external-consumer — the external-consumer acceptance test

This crate is the external-consumer acceptance test: **can an outside Rust application use
`paramend` as a library, without dragging in SQLite or a C toolchain, using only public APIs?**

It is not an example inside the library and it is not a probe that reaches into `crates/`. It is a
separate Cargo workspace that depends on the library the way a different application would.

## What makes it a real consumer, and not a copy of the library

| Requirement | How it is satisfied | How it is verified |
|---|---|---|
| Its own workspace | `Cargo.toml` contains a bare `[workspace]` | Not a member of the Paramend workspace; `cargo metadata` shows it as its own root |
| Path dependency, not a source include | `paramend = { path = "../../crates/paramend", default-features = false }` | `run.sh` greps `src/` for `#[path]`, `include!`, `include_str!`, `include_bytes!` and fails on any hit |
| No C toolchain | `default-features = false` takes the model layer without `study` | `cargo tree -i libsqlite3-sys` errors, **and** no `-sys` crate appears anywhere in the graph |
| Public APIs only | every `paramend::…` path is a re-export or a `pub mod` item | It compiles; nothing private is nameable |

## Run it

```bash
cd tools/external-consumer
./run.sh                # assert the graph, build, run
./run.sh --check        # assert the graph, build, do not run
./run.sh --evidence     # also copy the run output to ./consumer-run.txt
```

`run.sh` pins the toolchain (`1.97.1`, with `PATH` prepended so `clipty-driver` matches), sets
`CARGO_PROFILE_DEV_DEBUG=0`, and runs everything `--offline`. It exits non-zero if any assertion
fails, so it is usable as a gate.

The run takes about 100 s in a debug build on the CPU-only `NdArray` backend, almost all of it in
the 216 MB checkpoint read/write and the full encoder forwards.

## What one run does, and what it proves

The driver verifies the checkpoint hash, loads the frozen encoder and the neck/raw head through the
public API, builds its own synthetic image and annotations, runs the forward and loss paths,
checks gradients for selected and frozen tensors, performs one optimizer step, saves and reloads
the model bit-exactly, evaluates detection metrics with a truth-versus-truth positive control, and
asserts that no SQLite file or CLI entry point was used.

The important properties are:

* **The frozen assertion is two-sided.** Every selected tensor has a gradient, and a tensor outside
  the selection has none.
* **The reload check is bit-exact.** `max |difference| == 0.0` over all 417 tensors.
* **The metric path has a positive control.** Scoring annotations against themselves gives
  precision, recall and F1 of exactly 1.0.

## Dependencies of this crate

| Crate | Why |
|---|---|
| `paramend` (`default-features = false`) | the library under test |
| `burn =0.20.1`, `ndarray` + `autodiff` | the consumer chooses its own backend; the API is generic over `Backend` |
| `anyhow` | this consumer's own error handling |
| `sha2` | this consumer's own provenance check on the checkpoint |

No `rusqlite`, no `safetensors` (the library re-exports everything needed), no `clap`, no
`tracing-subscriber`.
