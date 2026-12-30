# Provenance and publication boundary

This register maps the admitted product files to their source families,
methods, retained notices and required review. It is an engineering
provenance record, not a legal clearance or a new licence.

Original Paramend source is MIT-licensed (see `LICENSE`). Portions translated
or adapted from third-party works remain under their own licences:

| Source family | Licence | Included licence file |
|---|---|---|
| Original Paramend source | MIT | `LICENSE` |
| Oasis `reference.py` and `oasis.cpp`, revision `3d7967510c10fcdbca48a6ab325287ce3307d9fb` | Apache-2.0 | `LICENSES/Apache-2.0.txt` |
| Pillow 12.3.0 `src/libImaging/Resample.c` port | MIT-CMU | `LICENSES/Pillow-MIT-CMU.txt` |
| zlib `puff.c` v2.3 (zlib 1.3.1) adaptation | Zlib | `LICENSES/Zlib.txt` |
| Archify 3.1.0 (legacy generated documentation viewer; excluded pages) | MIT | `LICENSES/Archify-3.1.0-MIT.txt` |
| JetBrains Mono WOFF2 subsets (legacy generated pages; excluded) | OFL-1.1 | `LICENSES/JetBrainsMono-OFL-1.1.txt` |

The product-level source mapping is summarised below. Detailed per-file
provenance review records are kept privately and are not pointed to from the
product.

## Original Paramend source and modifications

The non-derived source, tests, tools, examples, build files and documentation
are original work confirmed by the owner, with no business material used.
The owner approved the project name Paramend and the copyright credit
`Paramend contributors` in `LICENSE`. The applied package licence metadata (`MIT AND Apache-2.0 AND MIT-CMU
AND Zlib` for the root workspace, `MIT AND Apache-2.0 AND MIT-CMU` for
`tools/onnx-export`, `MIT AND Apache-2.0` for `tools/pybind` including the
Oasis-derived example, and MIT for the remaining tool workspaces)
still requires review.
The root MIT licence does not erase the obligations of included third-party
code.

## Oasis-translated portions (Apache-2.0)

Pinned upstream: <https://huggingface.co/phanerozoic/oasis> at revision
`3d7967510c10fcdbca48a6ab325287ce3307d9fb`.

- `reference.py` SHA-256
  `ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62`
  (118,812 bytes).
- `oasis.cpp` SHA-256
  `23c41188f4d24133a196c8b97dcae66d07365dd11f11b42bf0a76932e5318e6f`
  (192,073 bytes).
- Upstream `LICENSE` SHA-256
  `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`,
  byte-identical to `LICENSES/Apache-2.0.txt`. No upstream `NOTICE` exists.
- Retained upstream attribution (from `reference.py`): the forward pass
  follows the equations Cactus Compute published for Mirage, and its decoder
  follows the Needle 3 reference in cactus-compute (Apache-2.0). Cactus
  Compute, Oasis and Needle 3 authors do not endorse this distribution.

| Product files / family | Source and method | Required notices |
|---|---|---|
| `crates/paramend/src/semantic_decoder.rs`, `semantic_decoder/sequence.rs` | Adapted from `reference.py` `Decoder` (806-919), `decoder_forward` (927-1022), `hmlp`/`engram_rows`/`cross_kv`/`shift` (927-967) and helpers; Rust/Burn rewrite with bounded caches and checked inputs | Apache-2.0 copy, modification notice naming upstream lines/revision, retained Oasis/Needle credit |
| `crates/paramend/src/semantic.rs` | Adapted from `reference.py` `Mirage.memory` (778-803), `fourier`, `sincos_2d`, `zc_norm`, `ref_id`; original fixture/inventory analysis | Apache-2.0, modification notice |
| `crates/paramend/src/stem.rs`, `body.rs`, `hconvglu.rs`, `encoder.rs`, `neck.rs`, `mask.rs` | Adapted from `reference.py` `Mirage.encode`, `body_block`, `hconvglu`, `top_block`, `neck`, `head`, `masks`, `res_block` and shared helpers; Rust/Burn rewrite with original verification harnesses | Apache-2.0, modification notice |
| `crates/paramend/src/reader.rs`, `ocr_pipeline.rs` | Adapted from `reference.py` `Reader`, `Mirage.read`, `reader_frames`, `reader_windows`, `ctc_text`, archive header/charset handling; reader character set from the pinned archive | Apache-2.0, modification notice; reader charset identity retained |
| `crates/paramend/src/pipeline.rs`, `detection.rs`, `ctc.rs` | Reference-derived geometry, decode/mask rules and collapse/blank convention; the rest is original supervision/loss work | Apache-2.0, modification notice; mark reference-derived ranges |
| `crates/paramend/src/preprocess.rs` | Letterbox geometry from `reference.py` `Mirage.letterbox` (537-546); the resampler is separately Pillow-derived (below) | Apache-2.0 and Pillow notices |
| `crates/paramend/src/forms.rs` | Adapted from `oasis.cpp` `fill_form` (3318-3446) and helpers; Rust rewrite with bounded fields, candidate scoring and abstention | Apache-2.0, modification notice naming `oasis.cpp` and lines |
| `crates/paramend/src/perception.rs` | Adapted from `reference.py` `parse_decoded` (1113-1163), `assemble` (1166-1198), `Pipeline.describe` (1238-1275) and helpers; plus original orchestration and bounds | Apache-2.0, modification notice |
| `crates/paramend/src/compact.rs`, `compact/{decoder,routed,session,incremental,weights}.rs` | Adapted from `reference.py` `Archive`, `Vocab`, `cq_plan`, quantisation/dequantisation and decoder operations; new packed FP32-activation implementations with original validation | Apache-2.0, modification notice; Cactus Compute format attribution retained |
| `compact/cq_records.json` | Generated from `reference.py` `cq_plan()`; verified entry-for-entry equal (163 entries) | Treated as Apache-2.0-derived table; names, shapes, transforms and indices only |
| `semantic_permutations.json` | Exact `numpy.random.RandomState(11/13).permutation(512)` values used by the pinned reference; verified equal | Treated as Apache-2.0-derived data; permutation indices only |
| `semantic_shapes.json` | Tensor names and shapes verified against the pinned Mirage checkpoint (56 names/shapes); no weights | Schema/identity data derived from the model; model card attribution retained |
| `compact/visual_records.json`, `compact/positional_records.json` | Binding/identity tables derived from the pinned Mirage archive (`4249a0f7...`) and checkpoint (`6ba97c5c...`); names, shapes, record indices and collision notes only | Data derived from the Apache-2.0-declared model; no weights; `positional_records.json` omits the original host path |
| `scripts/reference_*.py`, `scripts/verify/reference_routed_decoder.py` | Mixed: the recipes that execute or restate the pinned reference execute or wrap reference methods with `inspect.getsource`/`exec`; independent harnesses are separate below | Apache-2.0 attribution/modification notice in each adapted recipe; execute and hash the pinned reference file rather than vendoring it |
| `tools/onnx-export/src/encoder_graph.rs`, `ops.rs` | ONNX encoder/operator emitters transcribing the Oasis-adapted Rust encoder and operators; rewritten as graph builders with explicit node names and checks | Apache-2.0, modification notice |
| `tools/onnx-export/evaluate.py` | Independent Python/ONNX Runtime evaluation driver restating Oasis-derived geometry, valid-object decoding, filtering, restoration and metrics | Apache-2.0, modification notice |
| `tools/pybind/examples/external_training/neck_model.py` | Independent PyTorch CPU neck/raw-head module and target/mask/letterbox geometry restating Oasis-adapted `neck.rs`/`pipeline.rs`/`detection.rs` conventions; supervised loss objective original Paramend work | Apache-2.0, modification notice; original loss scope noted |

`scripts/verify/reference_ctc_fixture.py`, `scripts/reference_codec.py` and
`scripts/reference_aux_sequence.py` are independent original harnesses
using external frameworks; no upstream source is copied.
`scripts/replace_compact_scale.py` is an original composition driver: it
loads the pinned reference module only when CQ records are selected and
records the reference hash in its output receipt (no source-level Apache
adaptation notice is required; it is not vendored upstream code).
`tools/pybind/examples/external_training/train.py`,
`tools/pybind/examples/external_training/test_neck_model.py` and
`tools/onnx-export/test_evaluate.py` are original orchestration/test files
that exercise the derived modules above and carry provenance notes pointing
to their notices; they do not claim to be upstream copies.

## Pillow / PIL resampler port (MIT-CMU)

The following files contain a port/restatement of Pillow 12.3.0
`src/libImaging/Resample.c`:

- `crates/paramend/src/preprocess.rs` (`bilinear_filter`, fixed-point
  coefficient tables, `clip8`, horizontal/vertical 8bpc passes and
  `resize_rgb`).
- `tools/onnx-export/verify.py` (independent NumPy port; embedded in emitted
  ONNX packages as `verify.py`).

Required: retain the Pillow/PIL copyright and permission notice
(`LICENSES/Pillow-MIT-CMU.txt`, SHA-256
`15181e7363dca9aed78b79bebebc7fde7f1814b8bd311ea3b87ae8ccadfc185b`), add a
modification notice in each adapted file, and carry the notice with any
emitted ONNX package that embeds `verify.py`. The exporter writes
`LICENSE`, `THIRD_PARTY_NOTICES.md` and the full `LICENSES/` set into each
emitted package so the verifier's notice references resolve there. Pillow is
also invoked as an external runtime by scripts/tools, but its installation is
not redistributed.

## zlib `puff.c` adaptation (Zlib)

`crates/paramend/src/main.rs` and the example decoders
`crates/paramend/examples/inference.rs` and `segment_infer.rs` credit the
single-bit Huffman walk from zlib's `puff.c` and match its canonical decoding
structure. The referenced version is puff.c 2.3 (zlib 1.3.1), SHA-256
`5b9d75aeb5baf3575415bc6ade3f2a02e50b6b971b3f8b4fda2b03543bc6e52f`.
Retain the zlib notice (`LICENSES/Zlib.txt`) and add a modification notice;
confirm or reduce this attribution if an independent RFC 1951 implementation
is established. The source tree and the packaged crate both include the two
example decoders. Both distributions include the zlib notice.

## Model, format and computed references (separate from source code)

- **Cactus Compute Mirage**: pinned at revision
  `3d03cee88c0acbe4e71b94b567ab14e6e55f40c9`; the model card declares
  Apache-2.0 for both `mirage.safetensors` (`6ba97c5c...`) and `mirage.cact`
  (`4249a0f7...`). Neither file is redistributed. The compact archive format
  implementation follows the independent Oasis reconstruction and published
  format description; no official Cactus runtime source is vendored.
- **Official Cactus runtime**: not included; observational comparisons use a
  separately acquired runtime whose identity/terms are separate. No runtime
  source or notice was inspected for this register.
- **Needle 3**: credited indirectly by Oasis `reference.py` as the decoder's
  Apache-2.0 reference; no direct Needle 3 source file, revision or NOTICE
  was located. Direct incorporation is not established; the Oasis
  attribution is retained. Acquire and compare a pinned Needle 3 source
  before claiming direct incorporation.
- **Datasets, images, annotations, fixtures and computed outputs**: not part
  of the public source product. No weights, images or standalone numerical
  fixtures are cleared for redistribution by presence in local storage.
  Private fixture datasets include COCO-derived annotations (CC BY 4.0),
  Oxford-IIIT Pet images (CC BY-SA 4.0), ScreenParse labels (CC BY 4.0) and
  HierText retention data (CC BY-SA 4.0); per-image creator terms require
  separate review. Computed CTC/reference fixtures and model hashes are
  derived references, not source copies.

## Generated documentation and embedded assets

The current `docs/site/` uses original static HTML, CSS and JavaScript.
It does not embed Archify-generated pages or
JetBrains Mono subsets. The Archify 3.1.0 and JetBrains Mono licence texts in
`LICENSES/` are retained for excluded legacy generated pages that are not
redistributed.

## Evidence exclusions

Historical reports, standalone fixtures, models and datasets are excluded.

## Known open rights questions

Open items include review of package licence expressions, Pillow source snapshot
acceptance; Needle 3 direct-source proof; Cactus derived-weight
redistribution; zlib attribution confirmation; and any reintroduced generated
documentation/asset clearance. No item here is a definitive legal clearance.
