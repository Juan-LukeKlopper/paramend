# Third-party notices

Original Paramend source is licensed under the MIT License (see LICENSE).
Portions of this distribution are translated or adapted from third-party
works and remain under their own licences; this file records the applicable
works, the licence texts in `LICENSES/`, and the changes made. This is an
engineering notice record, not a legal clearance.

## Included or adapted third-party source

### Oasis reference implementation (Apache-2.0)

Source: <https://huggingface.co/phanerozoic/oasis> at revision
`3d7967510c10fcdbca48a6ab325287ce3307d9fb`.

| Upstream file | SHA-256 | Bytes |
|---|---|---:|
| `reference.py` | `ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62` | 118812 |
| `oasis.cpp` | `23c41188f4d24133a196c8b97dcae66d07365dd11f11b42bf0a76932e5318e6f` | 192073 |

The upstream project declares Apache-2.0 in its model card and ships an
Apache-2.0 `LICENSE` whose SHA-256 is
`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`,
byte-identical to [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). No
`NOTICE` file exists in the pinned upstream snapshot.

These files translate or adapt operations from `reference.py` (`Mirage`,
`Decoder`, `decoder_forward`, `Reader`, `Archive`, `Vocab`, `cq_plan`, and
their helpers) and `oasis.cpp` (`fill_form` and its helpers):

- `crates/paramend/src/semantic_decoder.rs`
- `crates/paramend/src/semantic_decoder/sequence.rs`
- `crates/paramend/src/semantic.rs`
- `crates/paramend/src/stem.rs`
- `crates/paramend/src/body.rs`
- `crates/paramend/src/hconvglu.rs`
- `crates/paramend/src/encoder.rs`
- `crates/paramend/src/neck.rs`
- `crates/paramend/src/mask.rs`
- `crates/paramend/src/reader.rs`
- `crates/paramend/src/detection.rs` (reference decoding, limits and mask
  rules only; the supervised loss is original work)
- `crates/paramend/src/ctc.rs` (reference collapse/blank convention only;
  the objective and backward recursion are original work)
- `crates/paramend/src/pipeline.rs` (letterbox geometry and decode rules)
- `crates/paramend/src/preprocess.rs` (letterbox geometry; the resampler is
  separately covered under Pillow below)
- `crates/paramend/src/forms.rs` (`oasis.cpp` form protocol)
- `crates/paramend/src/perception.rs` (compact record grammar and describe
  orchestration)
- `crates/paramend/src/compact.rs` and `crates/paramend/src/compact/*.rs`
- `crates/paramend/src/ocr_pipeline.rs` (reader character set and pipeline
  contract)
- `scripts/reference_*.py` and `scripts/verify/reference_routed_decoder.py`
  (where they execute or restate the pinned reference functions)
- `tools/onnx-export/src/encoder_graph.rs` and
  `tools/onnx-export/src/ops.rs` (ONNX encoder/operator emitters transcribing
  the Oasis-adapted Rust encoder and operators)
- `tools/onnx-export/evaluate.py` (independent ONNX Runtime evaluator
  restating the Oasis-derived letterbox geometry, valid-object decoding,
  filtering, original-pixel restoration and detection metrics)
- `tools/pybind/examples/external_training/neck_model.py` (PyTorch neck/head
  module and target/mask/letterbox geometry restating the Oasis-adapted
  `neck.rs`, `pipeline.rs` and `detection.rs` conventions for the bounded
  external-training example; the supervised loss objective itself is original
  Paramend work from `detection.rs`/`training.rs`)

They are new Rust/Python implementations rather than copies of upstream
source files. Changes include translation to Rust/Burn or Python, explicit
shape/bounds/identity checks, typed errors, bounded caches, public APIs and
integration code. The arithmetic is preserved where parity is claimed.
The adapted Rust/Python files listed above and the Python reference recipes
that execute or restate upstream functions carry a modification notice naming
the upstream file/revision and their changes. `scripts/replace_compact_scale.py`
is an original composition driver; it loads the pinned reference module only
when CQ records are selected and records the reference hash in its output
receipt. The original Paramend orchestration/test files
`tools/pybind/examples/external_training/train.py`,
`tools/pybind/examples/external_training/test_neck_model.py` and
`tools/onnx-export/test_evaluate.py` note their use of the derived modules
above and do not claim to be upstream copies.
Retained attribution from the `reference.py` opening docstring:

> The forward pass follows the equations Cactus Compute published for
> Mirage, and its decoder follows the Needle 3 reference in cactus-compute
> (Apache-2.0).

Neither Cactus Compute nor the Oasis/Needle authors endorse this
distribution. The full Apache-2.0 text is in
[LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

### Pillow / PIL (MIT-CMU)

Source: Pillow 12.3.0, <https://github.com/python-pillow/Pillow/tree/12.3.0>,
`src/libImaging/Resample.c` SHA-256
`808c212d03289b9ab70fad67168da1b14ed8dd74f1607c7a7278c50cbc1ae0ab`
(32578 bytes). The Pillow 12.3.0 `LICENSE` is reproduced in
[LICENSES/Pillow-MIT-CMU.txt](LICENSES/Pillow-MIT-CMU.txt) (SHA-256
`15181e7363dca9aed78b79bebebc7fde7f1814b8bd311ea3b87ae8ccadfc185b`).

The following files contain a port or restatement of Pillow's 8-bit
BILINEAR fixed-point resampler (`bilinear_filter`, `precompute_coeffs`,
`normalize_coeffs_8bpc`, `clip8`, the horizontal/vertical 8bpc passes and
`resize_rgb`):

- `crates/paramend/src/preprocess.rs`
- `tools/onnx-export/verify.py` (independent NumPy port; this file is also
  embedded in ONNX packages emitted by the exporter)

Changes: rewritten in Rust/Python with checked lengths, typed errors and
project-owned buffers; the fixed-point arithmetic follows Pillow. The
copyright notice and permission notice appear in the licence file above and
must travel with copies of these files and with emitted ONNX packages that
embed `verify.py`. The exporter writes the complete product notice set
(`LICENSE`, `THIRD_PARTY_NOTICES.md`, and `LICENSES/*` including the Pillow
MIT-CMU and Apache-2.0 texts) into each emitted ONNX package so the
`verify.py` references resolve inside the package. The names Secret Labs AB
and the authors are not used in advertising or to endorse this distribution.
Pillow is also invoked as an external runtime by scripts and optional
OCR/inference tools; its own installation is not redistributed here.

### zlib `puff.c` (Zlib)

`crates/paramend/src/main.rs` (PNG/DEFLATE decoder), and the corresponding
example decoders `crates/paramend/examples/inference.rs` and
`crates/paramend/examples/segment_infer.rs`, credit zlib's `contrib/puff/puff.c`
single-bit Huffman walk and follow its canonical decoding structure. The
reference is zlib 1.3.1 `puff.c` version 2.3 (21 Jan 2013), SHA-256
`5b9d75aeb5baf3575415bc6ade3f2a02e50b6b971b3f8b4fda2b03543bc6e52f`,
Copyright (C) 2002-2013 Mark Adler; the zlib license text is in
[LICENSES/Zlib.txt](LICENSES/Zlib.txt). Changes: rewritten in Rust with
checked bounds and typed errors. This attribution is retained
conservatively pending confirmation that no zlib code was adapted; if the
code is confirmed independent, this entry may be reduced.

## Required to run the supported workflow (not redistributed)

### Cactus Compute Mirage

| | |
|---|---|
| What | The pretrained checkpoint the whole workflow starts from: both `mirage.safetensors` (FP32, 583 tensors) and `mirage.cact` (compact archive, 806 records) |
| Licence | Apache-2.0, as declared by its model card for both named assets |
| Source | <https://huggingface.co/Cactus-Compute/mirage> at revision `3d03cee88c0acbe4e71b94b567ab14e6e55f40c9` |
| `mirage.safetensors` SHA-256 | `6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd` (216,370,504 bytes) |
| `mirage.cact` SHA-256 | `4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237` (21,611,043 bytes) |
| Redistributed here | **No** |

You download both assets yourself; `scripts/fetch_mirage.py` verifies the
pinned hashes. Read the model card before use: the licence is the model
author's declaration, not this project's, and if the model card and this file
disagree, the model card wins. The official Cactus runtime is not included or
redistributed; an independently acquired runtime has its own terms. Derived
checkpoints, compact archives, ONNX packages and outputs remain subject to
the model author's terms and to separate data rights; this notice does not
clear redistribution of any weight or derived artifact.

### Oxford-IIIT Pet

| | |
|---|---|
| What | The example dataset used for published measurements |
| Licence | CC BY-SA 4.0 |
| Source | <https://www.robots.ox.ac.uk/~vgg/data/pets/> |
| Redistributed here | **No** |

CC BY-SA 4.0 requires attribution and share-alike on adapted material.
Images are downloaded by the user and are never part of a source release.
Reports generated locally embed dataset images, so a report you share is a
derived work and carries the attribution and the share-alike condition.
`scripts/prepare_pets.py` records attribution in its output manifest.

## Rust dependencies

The root Cargo.lock has 357 package entries including optional dependencies.
The source archive does not vendor these crates. Each retains its own licence.
Inspect `cargo metadata --locked --all-features` for package licence expressions
and `cargo tree --locked` for the selected build. See docs/reference/DEPENDENCIES.md.
The optional study feature uses libsqlite3-sys with bundled SQLite.

## Optional external PNG encoder

Dataset preparation can compile [zlib-ng 2.3.3](https://github.com/zlib-ng/zlib-ng/tree/2.3.3)
from an external source archive. See its LICENSE.md and individual file notices.
The source distribution includes neither that archive nor the compiled helper.

## Documentation and visual assets

The current `docs/site/` uses original static HTML, CSS and JavaScript.
It does not embed Archify-generated
pages, Archify runtime code or JetBrains Mono font subsets.

Earlier generated architecture pages used Archify 3.1.0 (MIT: Copyright
(c) 2026 tt-a1i (Archify); Copyright (c) 2025 Cocoon AI; text in
[LICENSES/Archify-3.1.0-MIT.txt](LICENSES/Archify-3.1.0-MIT.txt)) and embedded
JetBrains Mono WOFF2 subsets (Copyright 2020 The JetBrains Mono Project
Authors, <https://github.com/JetBrains/JetBrainsMono>, SIL Open Font License
1.1; text in
[LICENSES/JetBrainsMono-OFL-1.1.txt](LICENSES/JetBrainsMono-OFL-1.1.txt)).
Those legacy pages are excluded from this public candidate and are not
redistributed; the licence texts are retained in `LICENSES/` for the
historical record only. If either asset is reintroduced, re-check its
version, licence and notice before publication.

## External tools and Python packages

These are not redistributed; install them yourself and observe their terms:

| Tool / package | Licence | Use |
|---|---|---|
| ONNX Runtime (`onnxruntime`) | MIT | Independent verification/inference in `tools/onnx-export/verify.py`, `infer.py`, `infer_ocr.py`, `verify_ocr.py` |
| `onnx` | Apache-2.0 | Package/verification scripts and `export_reader.py` |
| Pillow | MIT-CMU | External image I/O and reference preprocessing, plus the included port noted above |
| NumPy | BSD-3-Clause and bundled component licences | Numeric reference scripts |
| PyTorch (`torch`) | BSD-style and component licences | External reference execution |
| SentencePiece | Apache-2.0 | Tokenizer controls in reference recipes |
| Tesseract 5.5.3 | Apache-2.0 | Optional OCR benchmark engine |
| RapidOCR 3.10.0 | Apache-2.0 | Optional OCR benchmark engine |
| `tools/onnx-export/requirements-ocr.txt` pins | See each package's own notice | Optional OCR benchmark environment |

The optional OCR engines use separately supplied model files whose
`MODEL_LICENSES.md`, source URLs and exact weight hashes are recorded with
local evidence; no engine binaries or model files are committed or made
mandatory for the Rust crate.

## OCR comparison metadata and local data

Local research data (dataset-derived annotation metadata, screen labels,
COCO-derived annotations, fixtures and reports) are not part of the public
source package. ScreenParse labels retain CC BY 4.0 attribution; HierText
labels retain CC BY-SA 4.0; COCO annotations are CC BY 4.0 (COCO Consortium).
Publisher image licences and website/photograph rights remain separate and
are not transferred by this project's licence. No image or dataset is
cleared for redistribution by its presence in local storage.

## What this file does not cover

This file does not provide a legal opinion or a completed distribution
clearance. Model weights, datasets, images, annotations, numerical fixtures,
derived artifacts and generated documentation assets remain subject to
separate rights review. Private historical records and research handoffs
are not distributed here and keep their own terms.
