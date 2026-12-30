# Dependency and portability review (v0.1)

The security section records the corrected private build. The earlier build
and feature measurements below retain their original scope.

## Toolchain

| Item | Value |
|---|---|
| Pinned Rust | **1.97.1** (`rust-toolchain.toml`, components `rustfmt`, `clippy`, profile `minimal`) |
| Edition | 2024 |
| Workspace members | 1 (`crates/paramend`) |
| Separate workspaces | `tools/*`, `examples/*` (each has its own `[workspace]` and lockfile) |
| `unsafe_code` | `forbid` workspace-wide |
| Denied lints | `unwrap_used`, `expect_used`, `dbg_macro`, `todo`, `unimplemented` |

## Feature matrix

| Feature | Default | What it adds | Consequence of turning it off |
|---|---|---|---|
| `cpu` | on | Names the always-compiled NdArray backend | No effect: the model layer names `NdArray` in non-test code, so `--no-default-features` still gives the complete CPU model layer |
| `study` | on | `rusqlite` + bundled SQLite, the experiment lifecycle and `experiments.sqlite` | Removes the only `-sys` crate and the only C-toolchain requirement |
| `gpu-wgpu` | **off** | `burn-wgpu` (WGPU 26) | Off by default so no consumer's graph grows a vendor GPU stack |

Verified: `cargo check --no-default-features --lib` exits 0 and the default graph
contains no `wgpu`/`cubecl`/`burn-wgpu` crate.

## Key versions

| Crate | Version | Notes |
|---|---|---|
| `burn` | **=0.20.1** (exact pin) | `ndarray`, `autodiff`; the public API is generic over its `Backend` |
| `burn-wgpu` | =0.20.1 | Optional, behind `gpu-wgpu` |
| `cubecl` | 0.9.0 | Transitively via the optional GPU backend |
| `wgpu` | 26.0.1 | Via `burn-wgpu` only |
| `rusqlite` | **0.41.1** | **0.42+ is a separate migration** |
| `libsqlite3-sys` | **0.39.1** | Bundles SQLite 3.54.1 |
| `serde_json` | **1.0.157** | Pinned version |
| `image` | =0.25.10 | `png`, `jpeg` only |
| `safetensors` | 0.5 | Checkpoint I/O |
| `clap` | 4.6.7 | Binary only |
| `anyhow` | 1.0 | |

## Security review

On 29 December 2026, cargo audit found no known vulnerabilities in the six
lockfiles against RustSec snapshot `68db7fdd`. It flagged `bincode` and `paste`
as unmaintained across the set. This offline scan excludes registry withdrawal
checks. Repeat the audit before distribution and after feature changes.

Burn stays at 0.20.1. Paramend enables `std` directly on burn-core,
burn-autodiff, burn-ndarray, burn-optim and burn-nn. This keeps the optional
Candle path and its vulnerable zip 7 dependency out of all six lockfiles.
Use `pin-project-lite` 0.2.19 in offline mirrors. A mirror with only withdrawn
0.2.17 cannot reproduce the locked build.

## Platform support

| Platform | Build | Run | Evidence |
|---|---|---|---|
| Linux x86-64 | Verified | Verified | Local clean-consumer check |
| Linux aarch64 | `cargo check` in CI | Not executed | Type-check only |
| macOS arm64 | Verified | Verified | Apple M5 at `151f9eb` |
| macOS x86-64 | Unverified here | Not executed | No runtime claim |
| Windows x86-64 (MSVC / GNU) | `cargo check` in CI | Not executed | Type-check only |
| WASI / browser | Bounded | Wasmtime 38.0.4 full-scope compact-archive PASS (original + adapted, 10/10 negative controls) on Linux x86-64; prior Node 22.23.1 WASI SIGSEGV failure preserved | Single runtime/host/input/options; no browser, mobile, Windows, ARM64 or ONNX claim |

`unsafe_code = "forbid"` means no intrinsics; SIMD lives in dependencies
(`matrixmultiply`, `macerator`) with scalar fallbacks. That is an unaudited risk
for non-x86 targets and is recorded as such.

## Migrations deliberately not attempted

No further dependency migration is attempted in this revision. A Burn major
upgrade is future research, not a v0.1 change.

## Commands used

```bash
cargo tree --locked -p paramend -e normal
cargo check --locked --no-default-features --lib
cargo audit --json
cargo update --dry-run -p serde_json
cargo update -p rusqlite
cargo build --release --bin paramend
cargo test --release --lib
```
