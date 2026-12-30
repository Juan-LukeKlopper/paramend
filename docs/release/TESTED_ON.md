# Tested on, experimental and not tested — Paramend v0.1.0 source alpha

The tables record historical results. The native source runs below used Rust 1.97.1.
C3 rows refer to commit `4ef4aa3d` and candidate `8e6e83cf`. The package
manifest and the host matrix dated 24 December 2026 bind those results.
Use the external verification packet for the exact revision you receive.
A pass on an earlier revision does not certify a later artifact.

At `151f9eb`, native source builds passed 12 CPU workflows per host on Fedora
Linux 44, Pop!_OS 22.04 LTS and NixOS 23.11 (x86-64), and macOS 26.5.1
(Apple M5, arm64). Each run included 174 checks and 27 negative controls.
These results cover that source revision with an offline dependency mirror
and external assets. They do not certify later revisions or prebuilt binaries.
The old Linux executable failed on Pop!_OS (glibc) and NixOS (loader).
Build locally from source. Check the receipt for your exact revision.

## Tested on

| Receipt ID | Workflow / scope | Exact artifact / source identity | Environment | Result |
|---|---|---|---|---|
| `C3-SRC-01` | Deterministic source archive built twice, manifest and extraction check, curated public surface | Final candidate `paramend-v0.1.0-src.tar.gz` (two byte-identical builds; manifest separate) | Fedora Linux 44 x86-64, Python 3.14.7 | PASS — exact candidate receipt bound in candidate manifest |
| `C3-CRATE-01` | Actual `cargo package --locked --offline -p paramend` `.crate` inventory, licence/readme/features, unpacked checks | Final candidate `paramend-0.1.0.crate` | Fedora Linux 44 x86-64, rustc/cargo 1.97.1 | PASS — exact candidate receipt bound in candidate manifest |
| `C3-CONSUMER-01` | Isolated local-registry downstream consumer of the actual `.crate`: default, no-default-features, cpu, study, gpu-wgpu, all-features; missing and corrupt crate refusal | Final candidate `paramend-0.1.0.crate` | Fedora Linux 44 x86-64, offline locked toolchain | PASS — exact candidate receipt bound in candidate manifest |
| `C3-BUNDLE-01` | Extracted prebuilt Linux x86-64 bundle startup/version/help, separate `paramend` and `onnx-export`, discovery outside build tree, CWD decoy and invalid-override controls | Final candidate Linux x86-64 tool bundle (`paramend`, `onnx-export`, helpers, contracts, notices) | Fedora Linux 44 x86-64, rustc/cargo 1.97.1 | PASS — exact candidate receipt bound in candidate manifest |
| `C3-DOCS-01` | Generated docs site link/terminology/safety and agent-doc presence on extracted artifact | Final candidate docs site manifest and hashes | Fedora Linux 44 x86-64 | PASS — exact candidate receipt bound in candidate manifest |
| `C3-HOST-01` | 14 required Fedora workflows | C3 candidate `8e6e83cf` | Fedora 44 x86-64 | Passed. Use the inventory digest for manifest files. The old exporter printed a digest of compact JSON. |
| `C3-HOST-02` | 14 required workflows including the crate follow-up | C3 candidate `8e6e83cf` | Network-disabled Fedora container on the same kernel | Passed. This covers a separate userland only. |
| `C2-GATES-01` | 19 product gate commands (build, fmt, clippy, rustdoc, no-default, doctest, serial lib/integration tests, terminology, safety, snapshots, links, release rules, helper tests) | Source `8b2c4988bc0f52d37aedacd4b497731c5e1107a8`; gate summary SHA-256 `c3cb94c1ee0d5ebb76b1e1803d01a67c4079feb90d160806538a8e38de8c958c` | Fedora Linux 44 x86-64 | PASS, 19/19 exit 0; lib 601 passed/25 ignored, integration 632 passed/37 ignored, 9 doctests |
| `C2-RUST-01` | Rust frozen-encoder adaptation, 60 updates, exact 30+30 stop/resume versus uninterrupted, fresh-process evaluation, sealed-test controls | Source `8b2c4988...`; final weights SHA-256 `e3ba25e0965066705516fd3ef716062066a841b61411eb2ca0f7c3f7a60186c6`; receipt SHA-256 `3dd98766ffdd31e0034dc2e2b73af1ae68e47cbfbcf6af0abf9eebc79233872c` | Fedora Linux 44 x86-64 | PASS, 40/40 checks; validation proposal AP50 0.1307 -> 0.4472 |
| `C2-PY-01` | Genuine external PyTorch CPU training of 18 neck/head tensors, frozen encoder reuse, interchange, controls | Source `8b2c4988...`; weights `f898c59e...`; composed checkpoint `018d766b...`; receipt `1e26980d...` | Fedora Linux 44 x86-64; Python 3.14.7, torch 2.13.0+cu130 CPU, ORT 1.32.0, numpy 2.5.3, onnx 1.23.2 | PASS; 18/18 tensors changed, 565 inherited bitwise unchanged; original failed `3e-5` forward-parity attempt preserved |
| `C2-DEPLOY-01` | Native dense FP32, independent ONNX Runtime FP32 full-split evaluation, compact composition/reload/packed evaluation and controls | Source `8b2c4988...`; base package digest `90b52a58...`; adapted package digest `3d34d190...`; compact candidate SHA-256 `f128c32c93f4cd51808270c29991a631e6d55e0506e89b2df9c63ac8840962e9` | Fedora Linux 44 x86-64, ONNX Runtime CPU FP32 | PASS, 19 commands; adapted validation proposal AP50 native/ONNX 0.4736, compact 0.3985 |
| `C2-FP16-01` | F16 stored-weight native detection attempt: conversion, reload, inference, dense validation, malformed-file controls | Source `8b2c4988...`; baseline F16 `8611f72e...`; adapted F16 `1649365d...`; summary `dd3157c0...` | Fedora Linux 44 x86-64, CPU FP32 arithmetic | PASS, 12/12 gates; 32/32 raw hashes changed; storage-only limits apply |
| `C2-WASM-01` | Compact archive execution under Wasmtime 38.0.4, original and adapted, full default scope, 10/10 negative controls | Source `8b2c4988...`; module SHA-256 `3fe8e413...`; adapted archive `f128c32c...`; verdict `daf66216...` | Fedora Linux 44 x86-64, Wasmtime 38.0.4 | PASS full scope; score/box/mask agreement within declared tolerances |
| `C2-WASM-02` | Preserved failed Node 22.23.1 built-in WASI preview1 attempt | Source `8b2c4988...`; adapted archive `f128c32c...` | Fedora Linux 44 x86-64, Node 22.23.1 | FAIL preserved: adapted archive SIGSEGV exit 139 in full and reduced scopes |
| `C2-CLEAN-01` | Clean Linux container reproduction of the Campaign 2 full workflow: Rust lifecycle, external Python 60-update training, native/ONNX/compact deployment, controls; source archive verified to `8b2c4988` tree | Source `8b2c4988...`; source archive `4f4eb15a...`; container summary `71bd65f9...`; host summary rev2 `be1dcef0...` | Fedora 44 userland container (`--network none`, 1 CPU/12 GiB/2048 pids), same host kernel `7.2.8-200.fc44.x86_64` | PASS, 40/40 commands, 37/37 controls; not a second physical host and not final candidate bytes |

## Experimental

| Scope | Artifact / identity | Status and limits |
|---|---|---|
| F16 stored-weight path | `C2-FP16-01` | Bounded native detection loading path only; widens to FP32 at load; not ONNX, compact, full perception or training-state resume; not smaller than the compact archive |
| WASM/WASI compact execution | `C2-WASM-01` | One runtime/version/host/input/options; requires documented stack and preopen handling; no browser/mobile/Windows/ARM64/ONNX claim; Node WASI failure preserved |
| `gpu-wgpu` Cargo feature | Source `8b2c4988...` compile checks | Compiles as an advertised API feature; no GPU execution or training claim; full-encoder backward discrepancy remains unresolved |
| Original-format compact adapted deployment | `C2-DEPLOY-01` | Requires canonical origin archive plus composition receipt; changed records use original stored precision; compact quality reported separately and lower than continuous dense/ONNX on the fixed example |

## Limits of the historical verification

| Scope | Status | Reason / next step |
|---|---|---|

| Windows | **Not tested (deferred)** | Owner deferred Windows for v0.1 |
| GPU execution/training | **Not claimed** | Bounded dense-head GPU route was slower than CPU; full-encoder backward discrepancy unresolved |
| Official Cactus runtime equivalence | **Not tested** | Independent ONNX Runtime and native paths are reported separately; no official-runtime parity claim |
| Whole-model ONNX or OCR/text/segmentation ONNX full-split evaluation | **Not tested** | ONNX evaluator is bounded to declared `train`/`validation` class-agnostic localization PNG splits and refuses `test` |
| Browser/mobile/Windows/ARM64 WASM | **Not tested** | Only the named Wasmtime Linux x86-64 compact configuration is recorded |
| Prebuilt cross-platform releases | **Excluded** | The alpha distributes source only |

## How to read this table

- A completed receipt requires the exact artifact hashes, commands, environment
  and outputs recorded in the candidate evidence packet; the row IDs above
  resolve to those records in the candidate claim matrix.
- Prior Campaign 2 rows certify source `8b2c4988...` and their recorded receipts.
  They do not certify later candidate bytes; final candidate receipts are recorded
  separately for each new build.
- A failed or unexecuted required cell is never silently converted to a pass or
  skipped row. Failed controls are preserved alongside their successful reruns.
