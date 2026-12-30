# Mirage specialists

A specialist declares the capabilities it must keep. Its artifact contains only
the payloads that those capabilities read. It still uses the original Mirage
components. It is a Paramend artifact. Original Cactus compatibility is not
claimed.

Use [the adaptation contract](../../contracts/mirage-adaptation.md) to set the
required endpoints and retention bounds before training. A smaller training
selection does not reduce the deployed model by itself.

## Derive and load a text specialist

Run these commands from the repository root. Acquire the canonical Mirage archive
separately. The repository does not distribute model weights.

```sh
cargo build --release --bin paramend --example capability_density
mkdir -p runs/text-specialist-001
paramend=target/release/paramend
"$paramend" derive-specialist \
  --source /path/to/mirage.cact \
  --contract contracts/specialists/text-localisation.json \
  --output runs/text-specialist-001/text.cact \
  --report runs/text-specialist-001/derivation.json
"$paramend" specialist-info \
  --artifact runs/text-specialist-001/text.cact \
  --contract runs/text-specialist-001/text.contract.json \
  --output runs/text-specialist-001/info.json
```

Derivation also writes `text.contract.json`. It binds the new artifact hash. It
leaves the input contract unchanged. Artifact, bound contract and derivation report
must all have new paths. The command refuses to overwrite them.

`specialist-info` above uses no canonical model. Add `--source SOURCE.cact` for an
audit that compares all retained payloads and metadata against the declared
source. Deployment needs only the specialist, its bound contract and the runtime.

Create `runs/text-specialist-001/boxes.json`:

```json
{
  "semantics": false,
  "masks": false,
  "text": false,
  "language": "en",
  "confidence": 0.5,
  "text_confidence": 0.35,
  "max_objects": 20,
  "max_text": 20,
  "max_tokens": 512,
  "form": [],
  "trace": false
}
```

Here `text: false` disables OCR reading. Text boxes still execute. The supplied
contract keeps both object and text localisation because they share the dense
head. Other capability requests return an error.

```sh
target/release/paramend describe --compact \
  --specialist runs/text-specialist-001/text.cact \
  --contract runs/text-specialist-001/text.contract.json \
  --image input.png --options runs/text-specialist-001/boxes.json \
  --output runs/text-specialist-001/result.json
```

## Measure the deployment

```sh
target/release/examples/capability_density \
  --artifact runs/text-specialist-001/text.cact \
  --contract runs/text-specialist-001/text.contract.json \
  --options runs/text-specialist-001/boxes.json \
  --image input.png --warm-runs 5 \
  --output runs/text-specialist-001/benchmark.json
```

The model loads once. Warm calls reuse it in the same process. The report separates
model loading, first inference and warm inference. It also records executable,
contract and model bytes. Linux peak process memory includes loading and all
calls. Filesystem cache state is uncontrolled. No p95 claim follows from five
runs.

Repeat `--image` to add fixtures. Use `--warm-runs 0` for evaluation without timing
repeats. For complete text annotations, score saved outputs independently and keep
partial, crowd and ignored text scopes separate from precision and CER denominators.

To measure the full canonical model, omit `--contract` and use its archive as
`--artifact`. To measure full-weight selective execution, use that same archive
with the contract and `--selective`. This retains all source bytes but loads only
the required components. Compare identical options and inputs.

For an adapted full archive, pass its composition receipt with `--composition`
and the canonical archive with `--source`. The loader checks the changed records.
A reduction of adapted weights must name the adapted source hash in its input
contract. Reduction is a representation change. It needs no new training when
the retained parameters already have the desired values.

## Supplied-crop OCR

Use `contracts/specialists/supplied-crop-ocr.json` to derive a reader-only artifact.
Then execute it without the visual encoder:

```sh
target/release/paramend read-region \
  --specialist runs/reader-specialist-001/reader.cact \
  --contract runs/reader-specialist-001/reader.contract.json \
  --image input.png --box-xyxy 24,20,124,36 \
  --output runs/reader-specialist-001/read.json
```

The box uses original half-open pixel coordinates. Automatic OCR also needs text
localisation and the `automatic_ocr` declaration. Supplied-crop support alone does
not authorise automatic spotting.

## Training and evidence limits

Use [the unified training guide](../unified-training.md) for original selections,
independent manifests, loss weights, accumulation and recovery. The Rust library
and CLI need no Python, queue service or hosted tracker. An independent scorer should use its own measurement identity.

Keep selected trainable values, adaptation package size, active computation,
stored tensor elements, model bytes, runtime bytes, memory, latency and quality
as separate measurements. Stored compact tensor elements do not equal original
FP32 selected parameter counts.

Build the existing CLI for WASI and map only the deployment directory:

```sh
cargo build --release --no-default-features --target wasm32-wasip1 --bin paramend
wasmtime run -W max-wasm-stack=67108864 \
  --dir runs/text-specialist-001::/app \
  target/wasm32-wasip1/release/paramend.wasm describe --compact \
  --specialist /app/text.cact --contract /app/text.contract.json \
  --image /app/input.png --options /app/boxes.json --output /app/wasi-result.json
```

Place the input image in that directory first. Wasmtime 38.0.4 was used in the tested host pattern. Reduced browser execution remains untested. The existing browser bridge
already loads full models. A specialist loader is the missing bridge operation.
