# Run complete pretrained Mirage

The Rust library and `paramend describe` execute the original FP32 Mirage spatial,
semantic, mask and reader components. No Cactus service or Python runtime is
called by native inference. Linux x86-64 CPU is the measured platform.

## Copy-and-run example

Run from the repository root. Keep downloaded assets in a local working directory such as `work/` (ignored by Git).
The image is NASA's public-domain portrait of Eileen Collins, distributed by
scikit-image. The code and model licenses remain separate.

```bash
mkdir -p work/models work/perception-demo
python3 scripts/fetch_mirage.py work/models/mirage.safetensors
curl -L --fail 'https://huggingface.co/Cactus-Compute/mirage/resolve/3d03cee88c0acbe4e71b94b567ab14e6e55f40c9/mirage.cact' \
  -o work/models/mirage.cact
printf '4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237  work/models/mirage.cact\n' | sha256sum -c -
curl -L --fail 'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png' \
  -o work/perception-demo/astronaut.png
printf '{"max_tokens":384,"masks":true,"text":true}\n' \
  > work/perception-demo/options.json
cargo build --release --locked --bin paramend
target/release/paramend describe \
  --model work/models/mirage.safetensors \
  --archive work/models/mirage.cact \
  --image work/perception-demo/astronaut.png \
  --options work/perception-demo/options.json \
  --output work/perception-demo/result.json
```

The semantic decoder dominates runtime. This is not the publisher's optimized
compact runtime. The example generates names, attributes, relations, boxes,
masks and text. It also makes errors: names or descriptions can be wrong or
incomplete. No semantic correctness guarantee follows from agreement between
implementations. The required assets are the checkpoint, archive and image
paths supplied by the caller.

## Rust API

```rust,no_run
use paramend::{Mirage, DescribeOptions};
use std::path::Path;

# fn main() -> anyhow::Result<()> {
let model = Mirage::load(
    Path::new("mirage.safetensors"),
    Path::new("mirage.cact"),
)?;
let image = image::open("image.png")?.into_rgb8();
let result = model.describe(
    image.as_raw(),
    [image.width() as usize, image.height() as usize],
    &DescribeOptions::default(),
)?;
for entity in &result.record.entities {
    for reference in &entity.references {
        if let Some(region) = result.regions.iter().find(|r| r.reference == *reference) {
            println!("{}: {:?}", entity.name, region.box_pixels);
        }
    }
}
# Ok(())
```

Load once and reuse the model. It has no retained per-image decoder session.
The Rust input is interleaved RGB8, `[width,height]`, with no EXIF operation.
The CLI retains stored raster orientation. For cross-runtime numerical checks,
use identical decoded RGB bytes or lossless canonical images. Independent JPEG
decoders can change pixels and downstream results.

## Sections and bounds

`DescribeOptions` is strict JSON: unknown fields fail. Omitted fields use defaults.

| Field | Default | Meaning |
|---|---|---|
| `semantics` | true | Run semantic memory and greedy decoding |
| `masks` | true | Generate actual instance masks and cell-edge outlines |
| `text` | true | Recognize detected text with the original reader |
| `language` | en | One of en/de/fr/es/it/nl/pl; only English tested here |
| `confidence` | 0.5 | Object threshold, uncalibrated |
| `text_confidence` | 0.35 | Text threshold, uncalibrated |
| `max_objects` | 20 | At most 64 object slots |
| `max_text` | 20 | At most 32 text slots |
| `max_tokens` | 512 | New-token budget; at most 1534 with two prefix tokens |
| `form` | [] | Ordered bounded fields; replaces free semantic generation |
| `trace` | false | Retain encoder, memory and coarse mask arrays for diagnosis |

For object boxes only, set `semantics`, `masks` and `text` to false. This avoids
the decoder, region memory, mask heads and reader. The original detector APIs
remain available when a smaller loaded inference object is preferable.

Inputs are limited to 16,384 pixels per side and 64 million pixels overall.
Large original-size masks can still be expensive. Defaults limit the proposal
count; increasing it changes memory and recognition work. The decoder context
limit is 1536, including a form prefix and earlier answers.

## Result contract

The complete result has schema version 1. It includes RGB, model and archive
hashes, architecture identity, options, original dimensions, stable regions,
generated tokens, exact decoded grammar, parsed fields, integrity errors,
termination state and stage times. Free generation also reports logical live
cache payloads. These payloads exclude allocator overhead and are not RSS.

- Region `reference` is the original token ID. Sorting a display must not renumber it.
- `box_pixels` is half-open original-image geometry. `box_canvas` is separate
  normalized letterbox-canvas geometry. Neither is silently treated as 0–1000.
- Entity IDs and region references are different namespaces. Relations use entity IDs.
- Detector scores and reader confidence have different meanings. No combined
  calibrated score is invented for a named object and its mask.
- `terminated=false` means the token budget ended first. Partial records remain
  inspectable. An empty or partial result is not a successful semantic assertion.
- An entity can be ungrounded. It has no reference and no invented box.
- A mask's RLE `size` is `[height,width]`; counts traverse columns and begin
  with background. Decode with `MaskRle::decode` to obtain row-major pixels.
- `mask_outlines` follows coarse binary cell edges, including hole rings.
  It is distinct from an interpolated probability contour or Cactus polygon.

No standalone calibrated image-classification head is claimed. Open-vocabulary
naming comes from the semantic decoder. The checkpoint's auxiliary `name_head`
is not used by the published compatible forward path.

## Bounded forms

Write the following as `form-options.json`. The field array fixes answer order.

```json
{
  "semantics": false,
  "masks": false,
  "text": false,
  "form": [
    {"type":"choice","name":"person","choices":["yes","no"]},
    {"type":"choice","name":"garment","choices":["orange jacket","blue shirt","black suit"]},
    {"type":"count","name":"people","minimum":0,"maximum":3},
    {"type":"text","name":"item","max_length":16},
    {"type":"box","name":"where","of":"garment"}
  ]
}
```

Use the same `paramend describe` command with `--options form-options.json`.
The API equivalent supplies `Vec<FormField>` in `DescribeOptions.form`.

Each enum includes abstention. Every candidate includes the correct newline or
final EOS in its score. Counts enumerate the inclusive range. Earlier selected
answers condition later fields. Box selection uses occupied region references;
the `of` field names earlier context, not an independent geometric rule.

Inspect `fields[].candidates` for raw sequence log probabilities and exact token
IDs. Conditional probabilities apply only to that field's supplied candidates.
They are not real-world correctness probabilities. A null choice is abstention.
An empty proposal set gives a null box. Text `-` is an actual generated string,
not a successful extraction hidden behind formatting.

FP32 and compressed official-model behavior can differ; inspect both when
comparing results. Answer candidates include abstention and are not calibrated
correctness probabilities.

## Original compact CPU reference

Use the genuine pinned archive without the FP32 checkpoint:

```sh
paramend describe --compact --archive /path/to/mirage.cact \
  --image /path/to/input.png --output /path/to/new-result.json
```

The archive hash must match the original Mirage release. This path reuses the
same preprocessing, geometry, proposal order, masks, crops, reader and result
assembly. Encoder tensors decode into operator scratch. Heads and the reader
retain decoded subsystem weights. The semantic decoder uses the packed CQ2/CQ4
records with an incremental FP32 cache. It does not implement official KV8.

Use PNG when exact decoded RGB identity matters across image libraries. The
native JPEG decoder and Pillow can differ by a few channel levels. Preserve the
original JPEG and record which decoder produced any canonical PNG.

Native FP32 and compact paths restore boxes with the rounded resize extent on
each axis. The pinned Oasis Pipeline uses its ideal uniform resize ratio for OCR
box restoration. This is a real postprocessing difference; preserve it when
comparing the reference, native results and recorded metrics.

`compact::Session::reset` clears token, self-K/V, convolution and Engram state.
Changed image memory requires a new session. `cache_bytes` measures logical
retained activation payload; it excludes weights, allocator overhead and scratch.
Prefix recomputation remains available as `Archive::semantic_logits` for checks.

For an adapted archive, supply its composition receipt:

```sh
paramend describe --compact --archive /path/to/adapted.cact \
  --composition /path/to/composition.json \
  --image /path/to/input.png --output /path/to/new-result.json
```

`scripts/replace_compact_scale.py --all-selected` extends the existing exporter.
It preserves original record order, precision, codebooks and untouched bytes.
CQ changes require `--reference` with the pinned Oasis executable. The bounded conversion surface covers visual/reader/memory records, the tied
embedding, stacked CQ layer records and declared row slices in shared mHC CQ
records. Stacked float decoder parameters remain unsupported. A receipt is mandatory for adapted
archive loading. It binds the original base, adapted hash and exact changed set.
This is a research conversion path. It is not broad adapted-model validation.

The adapted loader reads the canonical original compact archive named by
`origin_archive` in the receipt. It checks every undeclared byte against that
base. The two compact archives are declared runtime assets for this integrity
path. It does not load the original FP32 checkpoint. Do not describe this proof
path as a single-file deployment package. See the [compact guide](COMPACT.md)
for actual WASI execution and precision diagnostics.
