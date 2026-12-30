# Original compact Mirage

The canonical archive has 21,611,043 bytes. It mixes CQ2, CQ4, FP16 and FP32.
The complete CPU reference executes images, proposals, masks, OCR, region memory
and all eight semantic layers from this archive. It requires no FP32 checkpoint.
Encoder weights decode per operator. Small perception subsystems retain decoded
weights. Semantic projections read packed records. Activations and caches are FP32.

`compact::Session` uses an incremental cache. It retains original causal attention,
convolution taps, Engram token history and prepared cross projections. The tied
CQ4 table serves both input embeddings and output projection. EOS stops generation.
A budget limit does not establish complete grammar. Prefix comparison and state
controls have executed through the original1536-token limit.

Cache updates retain a bounded undo payload. Late failures restore the previous
state. This avoids copying all self-attention K/V. It does not make attention cost
constant. The rollback payload excludes allocator overhead and activations.
Official KV8 and intermediate activation rules remain unverified.

```sh
cargo build --offline --release --no-default-features --bin paramend
./target/release/paramend describe --compact --archive /path/mirage.cact \
  --image /path/image.png --output /new/result.json
cargo build --offline --release --no-default-features --example packed_decoder_probe
python3 scripts/verify/reference_routed_decoder.py --help
python3 scripts/verify/map_compact_records.py --help
```

## Precision diagnostics and specialist export

`VisualWeights::restored` and `paramend describe --precision-policy POLICY.json`
apply checked original FP32 record overrides to otherwise compact execution.
The policy sets `schema_version:1`, `kind:"restore_fp32"`, an original checkpoint
`origin` path and a `tensors` list. The loader verifies the canonical origin hash. The returned receipt records tensor/record
identities and retained dense bytes. This experimental policy is diagnostic. It
is not a new archive format. Use recorded measurements before making quality claims.

`scripts/replace_compact_scale.py --all-selected` extends the single
float-record exporter. It supports mapped float records, genuine CQ2/CQ4, stacked
CQ records and declared row slices in shared mHC records. CQ conversion requires
`--reference` with the pinned Oasis file. `--verify-codec` is a separate independent
codec check; it does not export. Use `--help` for the required asset/output flags.
Stacked float export remains unsupported.

For an adapted 18-tensor neck/head selection from either compact-source training or
the external Python example, the original-format export is:

```sh
python3 scripts/replace_compact_scale.py \
  --archive /path/to/mirage.cact \
  --origin /path/to/mirage.safetensors \
  --selected /path/to/weights-step000060.safetensors \
  --all-selected \
  --output /path/to/candidate.cact \
  --report /path/to/composition.json
```

`--archive` is the canonical compact base; `--origin` is the immutable original FP32
checkpoint used as the codec origin, never the compact file. `--all-selected` is
required for a full 18-tensor selection; `--reference` is only needed when selected
tensors include CQ records. The exporter keeps record order, precision, codebooks and
metadata, writes float records at their original stored precision (FP16 records are
rounded to binary16, FP32 records to FP32), and re-encodes selected CQ records with
the pinned quantizer. An unchanged selected tensor retains its original payload bytes;
`--requantize-selected` explicitly forces re-quantization of unchanged CQ slices and
can move stored FP16 norms without learning. CQ re-encoding rounds stored FP16 norms,
so use a zero-update export control when separating learning from codec rounding.

The composition receipt records `origin_archive` (resolved path), `origin_archive_sha256`,
`adapted_archive_sha256`, `changed_records`, per-tensor replacement methods and hashes,
`untouched_bytes_verified` and scope. The script asserts that every undeclared byte
is unchanged and that logical record/slice ownership does not overlap. Inspect the
archive's actual changed records with:

```sh
paramend model-info --archive /path/to/candidate.cact \
  --original /path/to/mirage.cact --output /path/to/model-info.json
```

Native adapted loading requires the composition receipt and the canonical origin
archive named by `origin_archive` in the receipt. The candidate archive, origin
archive and receipt are three required files; this is not a single-file deployment
package. The loader verifies that the origin archive is the canonical archive (and
`deployment_eval` also checks `origin_archive_sha256` against the receipt), archive
directory equality, the changed-record declaration against actual payload differences,
metadata/codebook and padding bytes, and rejects undeclared changes or unsupported
records.

## Evaluating an adapted compact archive

`paramend evaluate-detection` with a compact-source config evaluates the dense FP32
neck/head master from the training state against the canonical packed encoder from
the immutable original archive. It does not evaluate the adapted candidate archive.
For actual packed candidate quality, evaluate the candidate archive with the
`deployment_eval` example and a compact source plus its composition receipt:

```sh
cargo build --release --example deployment_eval
./target/release/examples/deployment_eval /path/to/eval-compact.json
```

```json
{
  "schema_version": 1,
  "source": {
    "kind": "compact",
    "path": "/path/to/candidate.cact",
    "sha256": "<candidate-sha256>",
    "composition": "/path/to/composition.json"
  },
  "dataset_root": "/path/to/data",
  "manifest": "/path/to/data/manifest.json",
  "manifest_sha256": "<manifest-sha256>",
  "split": "validation",
  "policy": {
    "canvas": 64,
    "task": "object",
    "decoder": "valid",
    "confidence": 0.0,
    "nms_iou": 0.5,
    "max_predictions": null,
    "retain_arrays": false
  },
  "output": "/path/to/new-evaluation-directory"
}
```

The output directory must be new; the command writes per-image results, `config.json`
and `summary.json` with metrics, provenance and hashes. A canonical baseline archive
uses `"kind": "compact"` with its own SHA-256 and no composition receipt (or
`"composition": null`). A dense composed or F16-stored checkpoint uses
`"kind": "dense"` and must not name a composition receipt.

Keep these results as separate rows: continuous FP32 dense weights, dense master with
canonical packed encoder (`evaluate-detection` compact source), ONNX FP32, and the
actual packed compact archive with its receipt. Packed arithmetic is not FP32 dense
arithmetic, and compact rounding of stored records is part of the archive result, not
a quality gain claim.

## Actual WASI execution

The same CLI builds for WASIp1. Wasmtime 38.0.4 executed the complete original and
adapted archives on Linux x86-64. No Python or FP32 weights are runtime inputs.
The following is the tested host pattern. Asset paths must exist under the preopen.

```sh
cargo build --offline --release --no-default-features --target wasm32-wasip1 --bin paramend
ulimit -s 65536
wasmtime run -W max-wasm-stack=67108864 --dir "$PWD::/repo" \
  target/wasm32-wasip1/release/paramend.wasm describe --compact \
  --archive /repo/path/mirage.cact \
  --image /repo/path/image.png --output /repo/new-result.json
```

For an adapted archive, pass the composition receipt and make both archives visible
under the preopen:

```sh
wasmtime run -W max-wasm-stack=67108864 --dir "$PWD::/repo" \
  target/wasm32-wasip1/release/paramend.wasm describe --compact \
  --archive /repo/adapted.cact \
  --composition /repo/composition.json \
  --image /repo/image.png --output /repo/new-result.json
```

Place `adapted.cact`, `composition.json`, the canonical origin archive and the input
image under the mapped directory. The receipt's `origin_archive` path is resolved
inside the guest, so it must name the canonical archive at a path visible under the
preopen (for example `/repo/mirage.cact`), not an inaccessible host path. If the
receipt was generated on the host, update `origin_archive` to that guest-visible
path while keeping `origin_archive_sha256` unchanged, or arrange the guest layout so
the recorded path resolves to the canonical archive. Keep the origin archive and
receipt alongside the candidate; none of the three is optional.

Install the Rust target and the declared Wasmtime host separately. The runtime
module and model archive have separate sizes/hashes. Host RSS differs from WASM
linear memory. Node experiments crashed on some inputs, even with larger V8 stack
settings. No Node wrapper or browser support is promoted.

Always keep three comparisons separate:

- Packed arithmetic against independently dequantized identical compact weights.
- Compact weights against original FP32 weights under matched inputs.
- Native outputs against official Cactus under matched runtime options.

Same-weight agreement is not task quality. Official loading is not internal parity.

## CQ training diagnostics

`Archive::inspect_cq`, `quantize_cq` and `scale_cq` share the original checked CQ
record decoder. They return packed bytes, decoded values, code indices and FP16
scales. Inputs use stored output-input matrix order. The encoder uses original
H128 groups, codebooks, lower-code midpoint ties and LSB-first packing. Unsupported
records, wrong shapes, nonfinite values, negative scales and FP16 overflow fail.

Requantizing decoded compact values need not reproduce the original bytes.
Quantized code vectors need not have unit norm. For record 708, zero-update
decode/requantize changes stored scales while preserving every code.
The independent relation `new_scale = FP16(old_scale * norm(code_vector))`
predicts the scale changes. Use a separate initial-requantization control when
comparing compact-initialized training. Original-FP32 same-key requantization
identity does not establish decoded-compact round-trip identity.

The existing `compact_probe` accepts `ARCHIVE INPUT_JSON NEW_OUTPUT --quantize`.
The input contains `record` and a flat `values` array in stored matrix order.
The output binds the archive and source hashes. It includes the original and
encoded record. The probe refuses an existing output file.
