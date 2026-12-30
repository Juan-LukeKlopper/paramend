# Inspect visible screenshot text

The `inspect_screenshot` Rust example loads one reusable native Paramend model.
It detects regions and reads their original-resolution crops. An optional JSON
array supplies expected visible labels. The example writes `result.json`,
`report.html` and `screenshot.png` into a new output directory.

This is a local integration example. OCR misses and incorrect strings remain
possible. Its scores are not calibrated probabilities. Use the report for review.
Start with the original model for screenshot inspection; a scene-specialized
detector may behave differently.

## Run

Acquire the pinned model with the commands in [Quickstart](QUICKSTART.md).
Check SHA-256 `6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd`.
The model revision is `3d03cee88c0acbe4e71b94b567ab14e6e55f40c9`.
Keep the model's license notices. No historical experiment directory is needed.

Use your own screenshot. If you use a third-party screenshot, check its licence;
for example a GNOME Settings screenshot is GPL-2.0-or-later and is not covered by
the code's MIT license. No screenshot is shipped with the example.

```bash
curl -L --fail 'https://commons.wikimedia.org/wiki/Special:FilePath/GNOME_Settings_3.32_screenshot.png' -o screenshot.png
cargo build --release --locked --example inspect_screenshot
printf '["Details", "Users", "Reset password"]\n' > expected.json
target/release/examples/inspect_screenshot \
  --model datasets/mirage/mirage.safetensors \
  --image screenshot.png --expected expected.json --output inspection
```

Use `--offline` as well when Cargo dependencies are already cached.
Open `inspection/report.html` locally. Inspect `inspection/result.json` in code.
Omit `--expected` for extraction only. Use `--package /models/ocr-native` in place
of `--model` for a hash-checked trained native OCR package. `paramend package-ocr`
creates that package. See [OCR](OCR.md). The package must contain its own model,
vocabulary and manifest; no training dataset is required at inference.

## Assertion contract

Default matching is exact and case-sensitive against a single recognized region.
A line split into several regions does not pass a single line-label assertion.
This limit is explicit; no semantic GUI understanding is claimed.

- `exact`: one identical string above the recognition score floor. Pass.
- `normalized`: allowed only with `--mode normalized` or `--mode fuzzy`.
  Whitespace is collapsed and Unicode lowercase is applied. Pass.
- `fuzzy`: allowed only with `--mode fuzzy`. At most one Unicode scalar edit,
  with an expected label of at least five characters. Requires review; no pass.
- `uncertain`: a matching string has recognition score below the configured
  floor (default 0.8). Requires review.
- `ambiguous`: more than one matching region exists. Requires review.
- `not_found`: other text was read but this label was not found. This does not
  prove that the label is absent from the screenshot.
- `unable_to_determine`: there are no nonempty OCR strings. No assertion passes.

`all_passed` is false when no assertions were requested. The `assessment` field
then says `not_requested`. Exit zero means the report was produced successfully;
read `assessment` for the assertion result. Invalid input or model identity exits
with an error. The output directory must not already exist.

Boxes are half-open source raster pixels `[left, top, right, bottom]`. Results
include the source file hash, composed model hash, base and specialization hashes,
thresholds, uncalibrated detection/recognition scores, stage times and reader
window counts. No EXIF rotation is applied. Coordinates refer to stored pixels.
Decoding, loading and inference times are separate. HTML escapes OCR/label text.
The report directory is portable. Check screenshot rights before sharing it.

## Limits

The application is a prototype for screenshot QA and offline text inspection.
It does not identify controls, infer UI states, or prove that a page is correct.
It has no hosted service, mandatory external OCR engine or new core dependency.

## CPU inference options

Add `--flush-reader-subnormals` to zero only nonzero subnormal reader weights in
memory. The source model stays unchanged and the JSON preprocessing identity
records the option. Keep an unchanged reference when applying it to a new
adaptation; do not assume output parity for every model or input.

`--crop-padding 0.1` is a separate recognition option. It is not the default for
this screenshot application and does not establish a universal crop rule for
interfaces.
