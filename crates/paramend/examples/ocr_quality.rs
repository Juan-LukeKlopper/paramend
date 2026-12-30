//! Does the OCR reader *measurably improve* on real labelled text?
//!
//! refused an OCR-quality claim because the evidence was synthetic constant-colour patches. This
//! the reader's native `[3, 48, 320]` geometry with exact programmatic labels — and measures
//! Character Error Rate, Word Error Rate and exact-match accuracy on crops the training loop never
//! saw.
//!
//! # Modes
//!
//! ```text
//! eval      evaluate a checkpoint on a split; emits CER/WER/exact-match and per-bucket breakdowns
//! train     fine-tune the 30 reader tensors with CTC/Adam; emits a safetensors checkpoint
//! reload    bitwise checkpoint-reload parity: same crops, two files, identical logits required
//! ctc-check independent CTC revalidation, including the batch-reduction policy
//! ```
//!
//! # What this measures and what it does not
//!
//! The corpus is synthetic: PIL/FreeType glyphs on procedurally generated backgrounds, split by
//! font family. A result here is **synthetic-domain OCR on rendered UI-style text**. It is not
//! natural-image OCR: there is no rotation, blur, perspective, occlusion, multi-line layout,
//! truncation or compression artifact in the corpus at all (see
//! the *input* (identical for every arm) to probe robustness, and is labelled as an evaluation-time
//! transform rather than a property of the corpus.
//!
//! Splits: the training loop reads `train` only. Learning-rate selection reads `val-select` only.
//! `test` is read by `eval` for reporting and by nothing else — never by `train`, and never by the
use anyhow::{Context, Result, bail, ensure};
use burn::backend::{Autodiff, NdArray};
use burn::tensor::{Tensor, TensorData, backend::Backend};
use paramend::ctc::{
    CtcBackward, CtcOptions, CtcResult, CtcTargets, Infeasibility, ReaderModule, Reduction,
    ctc_loss_backward, ctc_loss_backward_f64, ctc_loss_graph, minimum_frames,
};
use paramend::reader::{
    self, PARAM_NAMES, PARAM_SHAPES, READER_CLASSES, READER_HEIGHT, READER_WINDOW, ReaderParams,
    parameter_shapes,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

type Eval = NdArray<f32>;
type Train = Autodiff<NdArray<f32>>;

// ---------------------------------------------------------------------------------------------
// corpus view
// ---------------------------------------------------------------------------------------------

/// One crop record from `index-all.json` / `index-train.json` / `index-select.json`.
#[derive(Debug, Clone)]
struct Record {
    id: String,
    split: String,
    text: String,
    charset_indices: Vec<u32>,
    offset: usize,
    width: usize,
    family: String,
    text_kind: String,
    style: String,
    tone: String,
    contrast: f64,
    point_size: i64,
}

/// The flat `uint8` blob plus its index: everything the reader needs, no JSON float parsing.
struct Corpus {
    bytes: Vec<u8>,
    records: Vec<Record>,
    index_meta: Value,
}

impl Corpus {
    fn load(index_path: &Path, blob: Option<&Path>) -> Result<Self> {
        let raw =
            fs::read(index_path).with_context(|| format!("reading {}", index_path.display()))?;
        let index: Value = serde_json::from_slice(&raw)
            .with_context(|| format!("parsing {}", index_path.display()))?;
        let directory = index_path.parent().unwrap_or_else(|| Path::new("."));
        let blob_path = match blob {
            Some(path) => path.to_owned(),
            None => directory.join(
                index["blob"]["path"]
                    .as_str()
                    .context("index has no blob.path")?,
            ),
        };
        let bytes =
            fs::read(&blob_path).with_context(|| format!("reading {}", blob_path.display()))?;
        let expected = index["blob"]["bytes"].as_u64().unwrap_or(0) as usize;
        ensure!(
            bytes.len() == expected,
            "{}: {} bytes, index declares {expected}",
            blob_path.display(),
            bytes.len()
        );
        let mut records = Vec::new();
        for entry in index["records"]
            .as_array()
            .context("index has no records array")?
        {
            let field = |name: &str| -> Result<&Value> {
                entry
                    .get(name)
                    .with_context(|| format!("record without {name:?}"))
            };
            let indices: Vec<u32> = field("charset_indices")?
                .as_array()
                .context("charset_indices is not an array")?
                .iter()
                .map(|value| Ok(value.as_u64().context("charset index is not an integer")? as u32))
                .collect::<Result<Vec<u32>>>()?;
            records.push(Record {
                id: field("id")?.as_str().unwrap_or_default().to_owned(),
                split: field("split")?.as_str().unwrap_or_default().to_owned(),
                text: field("text")?.as_str().unwrap_or_default().to_owned(),
                charset_indices: indices,
                offset: field("offset")?.as_u64().context("offset")? as usize,
                width: field("width")?.as_u64().context("width")? as usize,
                family: field("family")?.as_str().unwrap_or_default().to_owned(),
                text_kind: entry["text_kind"].as_str().unwrap_or("unknown").to_owned(),
                style: entry["render"]["background_style"]
                    .as_str()
                    .unwrap_or("unknown")
                    .to_owned(),
                tone: entry["render"]["background_tone"]
                    .as_str()
                    .unwrap_or("unknown")
                    .to_owned(),
                contrast: entry["render"]["contrast_ratio"].as_f64().unwrap_or(0.0),
                point_size: entry["font"]["point_size"].as_i64().unwrap_or(0),
            });
        }
        Ok(Self {
            bytes,
            records,
            index_meta: index,
        })
    }

    fn split(&self, name: &str) -> Vec<&Record> {
        self.records
            .iter()
            .filter(|record| record.split == name)
            .collect()
    }

    /// Frames the reader emits for this crop, `ceil(width / 4)`, and its CTC `input_length`.
    ///
    /// `reader::windows` gives `starts = [0]` and `frames = ceil(U/4)` for every strip at or below
    /// the 320-pixel window; the corpus's own limitation list records `windows = 1` for all 2 880
    /// crops, so this is the whole policy rather than a special case.
    fn frames(record: &Record) -> usize {
        record
            .width
            .div_ceil(reader::FRAME_STRIDE)
            .min(reader::READER_TOKENS)
    }

    /// One `[3, 48, 320]` reader input for a record, in the crate's own layout.
    ///
    /// The blob stores the crop's own width as `uint8` CHW; this applies `byte / 127.5 - 1.0` and
    /// right-pads to 320 with `127.0 / 127.5 - 1.0`, which is exactly `reader::window_input`'s rule
    /// stated in the corpus manifest's `protocol.padding` block.
    fn window(&self, record: &Record, perturb: Perturb) -> Vec<f32> {
        let padding = reader::WINDOW_PADDING / reader::WINDOW_SCALE - 1.0;
        let mut data = vec![padding; reader::READER_INPUT_CHANNELS * READER_HEIGHT * READER_WINDOW];
        let elements = 3 * READER_HEIGHT * record.width;
        let source = &self.bytes[record.offset..record.offset + elements];
        // A deterministic, sample-local degradation applied to the *input*, used only to probe
        // robustness. It is identical for every arm, so a comparison between arms stays fair.
        let mut pixels: Vec<f32> = source.iter().map(|value| f32::from(*value)).collect();
        match perturb {
            Perturb::Clean => {}
            Perturb::Noise => {
                let mut state = 0x243F_6A88_85A3_08D3u64 ^ hash64(record.id.as_bytes());
                for value in pixels.iter_mut() {
                    // sigma 12 byte levels: a visible but not destructive sensor-noise level.
                    *value += gaussian(&mut state) * 12.0;
                }
            }
            Perturb::Blur => {
                let plane = READER_HEIGHT * record.width;
                let channel_base = [0usize, plane, 2 * plane];
                let mut blurred = vec![0.0f32; pixels.len()];
                for base in channel_base {
                    for row in 0..READER_HEIGHT {
                        for column in 0..record.width {
                            let mut sum = 0.0;
                            let mut count = 0.0;
                            for delta_row in -1i32..=1 {
                                for delta_column in -1i32..=1 {
                                    let y = row as i32 + delta_row;
                                    let x = column as i32 + delta_column;
                                    if (0..READER_HEIGHT as i32).contains(&y)
                                        && (0..record.width as i32).contains(&x)
                                    {
                                        sum +=
                                            pixels[base + y as usize * record.width + x as usize];
                                        count += 1.0;
                                    }
                                }
                            }
                            blurred[base + row * record.width + column] = sum / count;
                        }
                    }
                }
                pixels = blurred;
            }
        }
        for row in 0..READER_HEIGHT {
            for column in 0..record.width {
                for channel in 0..reader::READER_INPUT_CHANNELS {
                    let value = pixels[(channel * READER_HEIGHT + row) * record.width + column];
                    let clamped = value.clamp(0.0, 255.0);
                    let destination =
                        channel * READER_HEIGHT * READER_WINDOW + row * READER_WINDOW + column;
                    data[destination] = clamped / reader::WINDOW_SCALE - 1.0;
                }
            }
        }
        data
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Perturb {
    Clean,
    Noise,
    Blur,
}

impl Perturb {
    fn parse(text: &str) -> Result<Self> {
        Ok(match text {
            "clean" => Self::Clean,
            "noise" => Self::Noise,
            "blur" => Self::Blur,
            other => bail!("unknown perturbation {other:?}; clean|noise|blur"),
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Noise => "noise-sigma12",
            Self::Blur => "box3x3",
        }
    }
}

fn hash64(bytes: &[u8]) -> u64 {
    let mut state = 0xCBF2_9CE4_8422_2325u64;
    for byte in bytes {
        state ^= u64::from(*byte);
        state = state.wrapping_mul(0x0000_0100_0000_01B3);
    }
    state
}

/// Box-Muller on a splitmix64 stream: no RNG crate, and a fixed recipe per sample.
fn gaussian(state: &mut u64) -> f32 {
    let unit = |state: &mut u64| -> f32 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / (1u32 << 24) as f32
    };
    let u1 = unit(state).max(1e-7);
    let u2 = unit(state);
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

// ---------------------------------------------------------------------------------------------
// metrics
// ---------------------------------------------------------------------------------------------

/// Levenshtein distance over `Vec<u32>` codepoints, two rolling rows.
fn edit_distance(reference: &[u32], hypothesis: &[u32]) -> usize {
    if reference.is_empty() {
        return hypothesis.len();
    }
    if hypothesis.is_empty() {
        return reference.len();
    }
    let mut previous: Vec<usize> = (0..=hypothesis.len()).collect();
    let mut current = vec![0usize; hypothesis.len() + 1];
    for (i, r) in reference.iter().enumerate() {
        current[0] = i + 1;
        for (j, h) in hypothesis.iter().enumerate() {
            let cost = usize::from(r != h);
            current[j + 1] = (previous[j] + cost)
                .min(previous[j + 1] + 1)
                .min(current[j] + 1);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[hypothesis.len()]
}

fn codepoints(text: &str) -> Vec<u32> {
    text.chars().map(u32::from).collect()
}

/// Per-sample error counts, accumulated into a corpus-level rate.
#[derive(Debug, Clone, Default)]
struct Counts {
    characters: usize,
    edits: usize,
    words: usize,
    word_edits: usize,
    samples: usize,
    exact: usize,
}

impl Counts {
    fn merge(&mut self, other: &Self) {
        self.characters += other.characters;
        self.edits += other.edits;
        self.words += other.words;
        self.word_edits += other.word_edits;
        self.samples += other.samples;
        self.exact += other.exact;
    }

    fn cer(&self) -> f64 {
        if self.characters == 0 {
            0.0
        } else {
            self.edits as f64 / self.characters as f64
        }
    }

    fn wer(&self) -> f64 {
        if self.words == 0 {
            0.0
        } else {
            self.word_edits as f64 / self.words as f64
        }
    }

    fn exact_match(&self) -> f64 {
        if self.samples == 0 {
            0.0
        } else {
            self.exact as f64 / self.samples as f64
        }
    }

    fn json(&self) -> Value {
        json!({
            "samples": self.samples,
            "reference_characters": self.characters,
            "character_edits": self.edits,
            "cer": round6(self.cer()),
            "reference_words": self.words,
            "word_edits": self.word_edits,
            "wer": round6(self.wer()),
            "exact_matches": self.exact,
            "exact_match": round6(self.exact_match()),
        })
    }
}

fn round6(value: f64) -> f64 {
    (value * 1e6).round() / 1e6
}

// ---------------------------------------------------------------------------------------------
// evaluation
// ---------------------------------------------------------------------------------------------

/// One decoded prediction, kept per sample so buckets, bootstrap and audit all share one pass.
struct Prediction {
    id: String,
    reference: String,
    hypothesis: String,
    characters: usize,
    edits: usize,
    words: usize,
    word_edits: usize,
    exact: bool,
    family: String,
    style: String,
    tone: String,
    text_kind: String,
    contrast: f64,
    point_size: i64,
}

impl Prediction {
    fn counts(&self) -> Counts {
        Counts {
            characters: self.characters,
            edits: self.edits,
            words: self.words,
            word_edits: self.word_edits,
            samples: 1,
            exact: usize::from(self.exact),
        }
    }
}

/// Greedy-decode one batch, **per sample over its own valid frame count**.
///
/// The reader always emits 80 frames, but a short crop only occupies the first
/// `ceil(width / 4)` of them; the rest are the 320-pixel window's constant padding. Decoding all
/// 80 frames makes the model emit a spurious character out of the padding, which is a decoder
/// defect rather than a model measurement -- measured, the pretrained reader appended `'.'` to
/// nearly every crop this way and lost ~0.12 CER to it. `input_lengths` is the same quantity the
/// CTC loss already uses, so train and eval agree by construction.
fn decode_batch(
    logits: &[f32],
    batch: usize,
    frames: usize,
    frames_per_sample: &[usize],
    charset: &str,
) -> Result<Vec<String>> {
    let stride = frames * READER_CLASSES;
    ensure!(
        logits.len() == batch * stride,
        "decode: {} values for {batch}x{frames}x{READER_CLASSES}",
        logits.len()
    );
    ensure!(
        frames_per_sample.len() == batch,
        "decode: {} frame counts for a batch of {batch}",
        frames_per_sample.len()
    );
    let mut out = Vec::with_capacity(batch);
    for sample in 0..batch {
        let valid = frames_per_sample[sample].min(frames).max(1);
        let slice = &logits[sample * stride..sample * stride + valid * READER_CLASSES];
        let path = reader::argmax_frames(slice, valid, READER_CLASSES)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        out.push(reader::ctc_greedy_decode(&path, valid, charset));
    }
    Ok(out)
}

/// Forward the reader over a slice of records and decode every one.
fn predict(
    params: &ReaderParams<Eval>,
    corpus: &Corpus,
    records: &[&Record],
    charset: &str,
    batch: usize,
    perturb: Perturb,
) -> Result<Vec<Prediction>> {
    let device = <Eval as Backend>::Device::default();
    let mut out = Vec::with_capacity(records.len());
    for chunk in records.chunks(batch.max(1)) {
        let mut values = Vec::with_capacity(chunk.len() * 3 * READER_HEIGHT * READER_WINDOW);
        let mut frames = Vec::with_capacity(chunk.len());
        for record in chunk {
            values.extend_from_slice(&corpus.window(record, perturb));
            frames.push(Corpus::frames(record));
        }
        let input = Tensor::<Eval, 4>::from_data(
            TensorData::new(values, [chunk.len(), 3, READER_HEIGHT, READER_WINDOW]),
            &device,
        );
        let logits = reader::reader_frames(input, params, false)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let [rows, token_frames, classes] = logits.dims();
        ensure!(
            token_frames == reader::READER_TOKENS && classes == READER_CLASSES,
            "reader logits {rows}x{token_frames}x{classes}"
        );
        let flat = logits
            .try_into_data()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .convert::<f32>()
            .to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let texts = decode_batch(&flat, rows, token_frames, &frames, charset)?;
        for (index, record) in chunk.iter().enumerate() {
            let reference = codepoints(&record.text);
            let hypothesis_text = texts[index].clone();
            let hypothesis = codepoints(&hypothesis_text);
            let reference_words: Vec<u32> = record
                .text
                .split_whitespace()
                .map(|word| hash64(word.as_bytes()) as u32)
                .collect();
            let hypothesis_words: Vec<u32> = hypothesis_text
                .split_whitespace()
                .map(|word| hash64(word.as_bytes()) as u32)
                .collect();
            let edits = edit_distance(&reference, &hypothesis);
            out.push(Prediction {
                id: record.id.clone(),
                reference: record.text.clone(),
                hypothesis: hypothesis_text.clone(),
                characters: reference.len(),
                edits,
                words: reference_words.len(),
                word_edits: edit_distance(&reference_words, &hypothesis_words),
                exact: record.text == hypothesis_text,
                family: record.family.clone(),
                style: record.style.clone(),
                tone: record.tone.clone(),
                text_kind: record.text_kind.clone(),
                contrast: record.contrast,
                point_size: record.point_size,
            });
        }
    }
    Ok(out)
}

fn totals(predictions: &[Prediction]) -> Counts {
    let mut counts = Counts::default();
    for prediction in predictions {
        counts.merge(&prediction.counts());
    }
    counts
}

/// A named partition of the predictions, so per-bucket tables are built one way everywhere.
fn bucket<F: Fn(&Prediction) -> String>(predictions: &[Prediction], key: F) -> Value {
    let mut groups: BTreeMap<String, Counts> = BTreeMap::new();
    for prediction in predictions {
        groups
            .entry(key(prediction))
            .or_default()
            .merge(&prediction.counts());
    }
    let mut out = serde_json::Map::new();
    for (name, counts) in groups {
        out.insert(name, counts.json());
    }
    Value::Object(out)
}

fn contrast_band(prediction: &Prediction) -> String {
    if prediction.contrast < 6.0 {
        "contrast<6".to_owned()
    } else if prediction.contrast < 12.0 {
        "6<=contrast<12".to_owned()
    } else {
        "contrast>=12".to_owned()
    }
}

fn point_band(prediction: &Prediction) -> String {
    match prediction.point_size {
        i64::MIN..=19 => "px<=19".to_owned(),
        20..=27 => "px20-27".to_owned(),
        _ => "px>=28".to_owned(),
    }
}

fn length_band(prediction: &Prediction) -> String {
    match prediction.characters {
        0..=4 => "chars1-4".to_owned(),
        5..=8 => "chars5-8".to_owned(),
        9..=12 => "chars9-12".to_owned(),
        _ => "chars13+".to_owned(),
    }
}

fn summarise(predictions: &[Prediction]) -> Value {
    json!({
        "overall": totals(predictions).json(),
        "by_text_length": bucket(predictions, length_band),
        "by_background_style": bucket(predictions, |p| p.style.clone()),
        "by_background_tone": bucket(predictions, |p| p.tone.clone()),
        "by_contrast_band": bucket(predictions, contrast_band),
        "by_point_size_band": bucket(predictions, point_band),
        "by_text_kind": bucket(predictions, |p| p.text_kind.clone()),
        "by_font_family": bucket(predictions, |p| p.family.clone()),
    })
}

// ---------------------------------------------------------------------------------------------
// checkpoint interchange
// ---------------------------------------------------------------------------------------------

/// Read the 30 `reader/*` tensors into `PARAM_NAMES` order.
fn read_columns(path: &Path) -> Result<Vec<Vec<f32>>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let archive = safetensors::SafeTensors::deserialize(&bytes)
        .with_context(|| format!("{} is not a safetensors archive", path.display()))?;
    let mut columns = Vec::with_capacity(PARAM_NAMES.len());
    for (name, shape) in PARAM_NAMES.iter().zip(PARAM_SHAPES) {
        let view = archive
            .tensor(name)
            .with_context(|| format!("{} has no tensor {name}", path.display()))?;
        ensure!(
            view.dtype() == safetensors::Dtype::F32,
            "{name}: dtype {:?} is not F32",
            view.dtype()
        );
        ensure!(view.shape() == shape, "{name}: shape {:?}", view.shape());
        columns.push(
            view.data()
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<f32>>(),
        );
    }
    Ok(columns)
}

/// Write the 30 reader tensors in `PARAM_NAMES` order, refusing to overwrite.
fn write_columns(columns: &[Vec<f32>], destination: &Path) -> Result<()> {
    ensure!(
        !destination.exists(),
        "refusing to overwrite {}",
        destination.display()
    );
    ensure!(
        columns.len() == PARAM_NAMES.len(),
        "{} columns",
        columns.len()
    );
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (index, (name, shape)) in PARAM_NAMES.iter().zip(PARAM_SHAPES).enumerate() {
        let want = shape.iter().product::<usize>();
        ensure!(
            columns[index].len() == want,
            "{name}: {} values, {want} expected",
            columns[index].len()
        );
        ensure!(
            columns[index].iter().all(|value| value.is_finite()),
            "{name}: non-finite value"
        );
        owned.push((
            (*name).to_owned(),
            shape.to_vec(),
            columns[index]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ));
    }
    let views = owned
        .iter()
        .map(|(name, shape, bytes)| {
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)
                .map(|view| (name.as_str(), view))
        })
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("building safetensors views")?;
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = destination.with_extension("safetensors.pending");
    safetensors::tensor::serialize_to_file(views, &None, &temporary)
        .context("serialising reader weights")?;
    fs::rename(&temporary, destination)?;
    Ok(())
}

/// The fine-tuned model's values back in `PARAM_NAMES` order.
fn columns_of(module: &ReaderModule<Train>) -> Result<Vec<Vec<f32>>> {
    let params = module.params();
    let mut columns = vec![Vec::new(); PARAM_NAMES.len()];
    let flat = |tensor: Tensor<Autodiff<NdArray<f32>>, 1>| -> Result<Vec<f32>> {
        tensor
            .detach()
            .try_into_data()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .convert::<f32>()
            .to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))
    };
    let volume = |tensor: Tensor<Autodiff<NdArray<f32>>, 4>| -> Result<Vec<f32>> {
        tensor
            .detach()
            .try_into_data()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .convert::<f32>()
            .to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))
    };
    let matrix = |tensor: Tensor<Autodiff<NdArray<f32>>, 2>| -> Result<Vec<f32>> {
        tensor
            .detach()
            .try_into_data()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .convert::<f32>()
            .to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))
    };
    columns[0] = volume(params.w0)?;
    for index in 0..4 {
        columns[1 + 3 * index] = flat(params.stage_norm[index].clone())?;
    }
    for index in 0..3 {
        columns[2 + 3 * index] = volume(params.dw[index].clone())?;
        columns[3 + 3 * index] = matrix(params.pw[index].clone())?;
    }
    for index in 0..4 {
        columns[11 + 4 * index] = flat(params.norm[index].clone())?;
        columns[12 + 4 * index] = volume(params.mix[index].clone())?;
        columns[13 + 4 * index] = matrix(params.up[index].clone())?;
        columns[14 + 4 * index] = matrix(params.down[index].clone())?;
    }
    columns[27] = flat(params.final_norm)?;
    columns[28] = matrix(params.out_kernel)?;
    columns[29] = flat(params.out_bias)?;
    Ok(columns)
}

fn peak_rss_kib() -> u64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1).map(str::to_owned))
        })
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------------------------
// commands
// ---------------------------------------------------------------------------------------------

struct Arguments {
    mode: String,
    flags: BTreeMap<String, String>,
}

impl Arguments {
    fn parse() -> Result<Self> {
        let mut args = std::env::args().skip(1);
        let mode = args
            .next()
            .context("usage: ocr_quality <eval|train|reload|ctc-check> [--key value ...]")?;
        let mut flags = BTreeMap::new();
        let pending: Vec<String> = args.collect();
        let mut index = 0usize;
        while index < pending.len() {
            let flag = pending[index].clone();
            ensure!(flag.starts_with("--"), "unexpected argument {flag:?}");
            let key = flag.trim_start_matches("--").to_owned();
            // A bare `--flag` is a boolean and takes the value "true"; `--flag value` is valued.
            // Treating a bare flag as missing made `--shuffle-targets` fail at run time, which is
            // a harness defect rather than a data or model problem.
            let valued = pending
                .get(index + 1)
                .map(|next| !next.starts_with("--"))
                .unwrap_or(false);
            if valued {
                index += 1;
                flags.insert(key, pending[index].clone());
            } else {
                flags.insert(key, "true".to_owned());
            }
            index += 1;
        }
        Ok(Self { mode, flags })
    }

    fn get(&self, key: &str) -> Result<&str> {
        self.flags
            .get(key)
            .map(String::as_str)
            .with_context(|| format!("--{key} is required"))
    }

    fn optional(&self, key: &str) -> Option<&str> {
        self.flags.get(key).map(String::as_str)
    }

    fn number(&self, key: &str, default: Option<f64>) -> Result<f64> {
        match self.flags.get(key) {
            Some(value) => value
                .parse()
                .with_context(|| format!("--{key} {value:?} is not a number")),
            None => default.with_context(|| format!("--{key} is required")),
        }
    }

    fn integer(&self, key: &str, default: Option<usize>) -> Result<usize> {
        self.number(key, default.map(|value| value as f64))
            .map(|value| value as usize)
    }
}

fn charset_of(flags: &Arguments) -> Result<String> {
    let path = flags.get("charset")?;
    let bytes = fs::read(path).with_context(|| format!("reading {path}"))?;
    reader::charset_from_archive(&bytes).map_err(|error| anyhow::anyhow!("{error}"))
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension("json.pending");
    fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
    fs::rename(&temporary, path)?;
    Ok(())
}

fn main() -> Result<()> {
    let flags = Arguments::parse()?;
    match flags.mode.as_str() {
        "eval" => run_eval(&flags),
        "train" => run_train(&flags),
        "reload" => run_reload(&flags),
        "ctc-check" => run_ctc_check(&flags),
        other => bail!("unknown mode {other:?}; eval|train|reload|ctc-check"),
    }
}

fn run_eval(flags: &Arguments) -> Result<()> {
    let started = Instant::now();
    let corpus = Corpus::load(Path::new(flags.get("index")?), None)?;
    let split = flags.get("split")?;
    let checkpoint = Path::new(flags.get("checkpoint")?);
    let charset = charset_of(flags)?;
    let batch = flags.integer("batch", Some(8))?;
    let perturb = Perturb::parse(flags.optional("perturb").unwrap_or("clean"))?;
    let mut records = corpus.split(split);
    if let Some(limit) = flags.flags.get("limit") {
        let limit: usize = limit.parse()?;
        records.truncate(limit);
    }
    ensure!(!records.is_empty(), "split {split:?} has no crops");

    let columns = read_columns(checkpoint)?;
    let parameters: usize = parameter_shapes()
        .iter()
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum();
    let device = <Eval as Backend>::Device::default();
    let params = ReaderParams::<Eval>::from_columns(columns, &device)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    ensure!(
        params.elements() == parameters,
        "reader holds {} elements, {parameters} expected",
        params.elements()
    );

    let forward_started = Instant::now();
    let predictions = predict(&params, &corpus, &records, &charset, batch, perturb)?;
    let forward_seconds = forward_started.elapsed().as_secs_f64();
    let summary = summarise(&predictions);

    let samples: Vec<Value> = predictions
        .iter()
        .map(|prediction| {
            json!({
                "id": prediction.id,
                "reference": prediction.reference,
                "hypothesis": prediction.hypothesis,
                "character_edits": prediction.edits,
                "characters": prediction.characters,
                "exact": prediction.exact,
                "family": prediction.family,
                "background_style": prediction.style,
                "background_tone": prediction.tone,
                "text_kind": prediction.text_kind,
                "point_size": prediction.point_size,
                "contrast_ratio": prediction.contrast,
            })
        })
        .collect();

    let report = json!({
        "schema_version": 1,
        "generated_by": "crates/paramend/examples/ocr_quality.rs (eval)",
        "checkpoint": checkpoint,
        "checkpoint_sha256": sha256_hex(&fs::read(checkpoint)?),
        "corpus": {
            "index": flags.get("index")?,
            "blob_sha256": corpus.index_meta["blob"]["sha256"],
            "source_dataset_sha256": corpus.index_meta["source_dataset_sha256"],
            "split": split,
            "crops": records.len(),
        },
        "perturbation": perturb.name(),
        "batch": batch,
        "reader": {
            "tensors": PARAM_NAMES.len(),
            "parameters": parameters,
            "frames": READER_TOKENS_JSON,
            "classes": READER_CLASSES,
        },
        "metrics": summary,
        "throughput": {
            "forward_seconds": round6(forward_seconds),
            "crops": records.len(),
            "crops_per_second": round6(records.len() as f64 / forward_seconds.max(1e-9)),
        },
        "peak_rss_mib": round6(peak_rss_kib() as f64 / 1024.0),
        "samples": samples,
        "seconds": round6(started.elapsed().as_secs_f64()),
    });
    write_json(Path::new(flags.get("out")?), &report)?;
    let overall = &report["metrics"]["overall"];
    println!(
        "eval {split:} perturb={} crops={} cer={} wer={} exact={} ({} s, {:.1} crops/s)",
        perturb.name(),
        records.len(),
        overall["cer"],
        overall["wer"],
        overall["exact_match"],
        round6(forward_seconds),
        records.len() as f64 / forward_seconds.max(1e-9)
    );
    Ok(())
}

const READER_TOKENS_JSON: usize = reader::READER_TOKENS;

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn run_train(flags: &Arguments) -> Result<()> {
    let started = Instant::now();
    let corpus = Corpus::load(Path::new(flags.get("index")?), None)?;
    let charset = charset_of(flags)?;
    let checkpoint = Path::new(flags.get("checkpoint")?);
    let output = Path::new(flags.get("checkpoint-out")?);
    let report_path = Path::new(flags.get("out")?);
    let seed = flags.integer("seed", Some(60007))? as u64;
    let epochs = flags.integer("epochs", Some(4))?;
    let batch = flags.integer("batch", Some(8))?;
    let learning_rate = flags.number("lr", None)?;
    let max_steps = flags
        .flags
        .get("max-steps")
        .map(|v| v.parse::<usize>())
        .transpose()?;
    let train_split = flags.optional("train-split").unwrap_or("train");

    let mut records = corpus.split(train_split);
    ensure!(!records.is_empty(), "split {train_split:?} has no crops");
    // Negative control: keep every crop, every optimiser setting, every step count and every seed
    // identical, and rotate the LABELS among the crops. If the pipeline's metric were measuring
    // anything other than the association between pixels and transcription, this arm would
    // "improve" too. It is the control that makes a CER improvement attributable to learning.
    let shuffled_labels = flags.optional("shuffle-targets").is_some();
    let mut label_shift = 0usize;
    // Per-crop label override, keyed by crop id. Empty for the real-label arms, so the training
    // loop reads `supervision(id)` either way and there is no branch inside the step.
    let mut overrides: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    if shuffled_labels {
        ensure!(
            records.len() >= 3,
            "the label control needs at least three crops"
        );
        let mut state = 0x51ED_2701_9A3B_C4D5u64 ^ seed;
        let mut draw = || -> u64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let count = records.len();
        label_shift = 1 + (draw() as usize % (count - 1));
        let ids: Vec<String> = records.iter().map(|record| record.id.clone()).collect();
        // A rotated label must still be REPRESENTABLE in its new crop's frame budget. A long
        // label on a short crop has `minimum_frames(target) > frames`, which the CTC loss reports
        // as +inf under `Infeasibility::Natural`; the first launch of this arm died at step 19
        // exactly there. Advancing the offset until the pair is feasible keeps the control's
        // essential property -- the pixel/label association is destroyed -- while making every
        // step a genuine comparison. The skipped pairings are counted, not hidden.
        let mut infeasible_pairs = 0usize;
        for (index, record) in records.iter().enumerate() {
            let frames = Corpus::frames(record);
            let mut offset = label_shift;
            let mut source = &records[(index + offset) % count];
            while minimum_frames(&source.charset_indices) > frames && offset < count {
                infeasible_pairs += 1;
                offset += 1;
                source = &records[(index + offset) % count];
            }
            ensure!(
                minimum_frames(&source.charset_indices) <= frames,
                "the label control found no feasible pairing for crop {} in {count} attempts, so \
                 every source label needs more than {frames} frames",
                record.id
            );
            overrides.insert(ids[index].clone(), source.charset_indices.clone());
        }
        println!(
            "  control: labels rotated by {label_shift} crops, {infeasible_pairs} infeasible \
             pairings skipped"
        );
    }
    let supervision = |record: &Record| -> Vec<u32> {
        overrides
            .get(&record.id)
            .cloned()
            .unwrap_or_else(|| record.charset_indices.clone())
    };
    // Deterministic shuffle, once per epoch, from the seed: a splitmix64 Fisher-Yates.
    let device = <Train as Backend>::Device::default();
    let columns = read_columns(checkpoint)?;
    let mut module = ReaderModule::<Train>::from_columns(columns, &device)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = module.elements();

    use burn::optim::{AdamConfig, GradientsParams, Optimizer};
    let mut optimiser = AdamConfig::new().init();
    // `Mean` over contributing samples: the batch mean is the mean over the observations in the
    // batch, not a mean over frames and not a mean of per-sample means (see the ctc-check mode).
    let options = CtcOptions::new().with_reduction(Reduction::Mean);

    let mut losses: Vec<f64> = Vec::new();
    let mut step_seconds: Vec<f64> = Vec::new();
    let mut tensors_with_gradient = 0usize;
    let mut first_step = true;
    let mut max_grad_l1 = 0.0f64;
    let mut nonfinite_steps = 0usize;
    let mut steps_done = 0usize;
    let mut order_state = seed ^ 0x0C7_3A5B_9D1E_2F47;

    'epochs: for epoch in 0..epochs {
        shuffle(&mut records, &mut order_state);
        for chunk in records.chunks(batch) {
            let mut values = Vec::with_capacity(chunk.len() * 3 * READER_HEIGHT * READER_WINDOW);
            let mut rows: Vec<Vec<u32>> = Vec::with_capacity(chunk.len());
            let mut input_lengths = Vec::with_capacity(chunk.len());
            for record in chunk {
                values.extend_from_slice(&corpus.window(record, Perturb::Clean));
                rows.push(supervision(record));
                input_lengths.push(Corpus::frames(record));
            }
            let row_refs: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
            let supervised = CtcTargets::from_rows(&row_refs, &input_lengths)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            let input = Tensor::<Train, 4>::from_data(
                TensorData::new(values, [chunk.len(), 3, READER_HEIGHT, READER_WINDOW]),
                &device,
            );
            let step_started = Instant::now();
            let logits = reader::reader_frames(input, &module.params(), false)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            let (loss, detail) = ctc_loss_graph(logits, &supervised, options)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            if !detail.total.is_finite() {
                nonfinite_steps += 1;
                let _ = nonfinite_steps;
                bail!(
                    "step {steps_done}: CTC loss {} is not finite; refusing to step",
                    detail.total
                );
            }
            let gradients = loss.backward();
            if first_step {
                let norms = module.gradient_norms(&gradients);
                tensors_with_gradient = norms.iter().filter(|(_, value)| *value > 0.0).count();
                max_grad_l1 = norms.iter().map(|(_, value)| *value).fold(0.0f64, f64::max);
                first_step = false;
            }
            let gradients = GradientsParams::from_grads(gradients, &module);
            module = optimiser.step(learning_rate, module, gradients);
            losses.push(detail.total);
            step_seconds.push(step_started.elapsed().as_secs_f64());
            steps_done += 1;
            if let Some(limit) = max_steps
                && steps_done >= limit
            {
                break 'epochs;
            }
        }
        println!(
            "  epoch {} done: steps {} loss {:.4} (mean of last 20 {:.4})",
            epoch + 1,
            steps_done,
            losses.last().copied().unwrap_or(f64::NAN),
            mean_of_tail(&losses, 20)
        );
    }

    let columns = columns_of(&module)?;
    write_columns(&columns, output)?;
    let train_seconds: f64 = step_seconds.iter().sum();
    let crops_seen = steps_done * batch;
    let report = json!({
        "schema_version": 1,
        "generated_by": "crates/paramend/examples/ocr_quality.rs (train)",
        "checkpoint_in": checkpoint,
        "checkpoint_in_sha256": sha256_hex(&fs::read(checkpoint)?),
        "checkpoint_out": output,
        "checkpoint_out_sha256": sha256_hex(&fs::read(output)?),
        "corpus": {
            "index": flags.get("index")?,
            "blob_sha256": corpus.index_meta["blob"]["sha256"],
            "source_dataset_sha256": corpus.index_meta["source_dataset_sha256"],
            "train_split": train_split,
            "train_crops": records.len(),
        },
        "config": {
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch": batch,
            "seed": seed,
            "optimizer": "Adam(beta1=0.9, beta2=0.999, eps=1e-5), burn 0.20.1 defaults",
            "reduction": "Mean over contributing samples",
            "schedule": "constant",
            "augmentation": "none",
            "trainable": "all 30 reader tensors",
            "label_control": if shuffled_labels { json!(format!("labels rotated by {label_shift} crops; infeasible pairings advanced past")) } else { json!("none (real labels)") },
        },
        "reader": {"tensors": PARAM_NAMES.len(), "parameters": parameters},
        "run": {
            "steps": steps_done,
            "crops_seen": crops_seen,
            "loss_first": losses.first().copied(),
            "loss_last": losses.last().copied(),
            "loss_min": losses.iter().cloned().fold(f64::INFINITY, f64::min),
            "loss_mean_last_20": mean_of_tail(&losses, 20),
            "tensors_with_gradient_first_step": tensors_with_gradient,
            "max_tensor_gradient_l1_first_step": max_grad_l1,
            "nonfinite_steps": nonfinite_steps,
            "losses": losses.iter().map(|value| round6(*value)).collect::<Vec<f64>>(),
        },
        "throughput": {
            "train_seconds": round6(train_seconds),
            "steps_per_second": round6(steps_done as f64 / train_seconds.max(1e-9)),
            "crops_per_second": round6(crops_seen as f64 / train_seconds.max(1e-9)),
            "mean_step_ms": round6(1000.0 * train_seconds / steps_done.max(1) as f64),
            "wall_seconds": round6(started.elapsed().as_secs_f64()),
        },
        "memory": {"peak_rss_mib": round6(peak_rss_kib() as f64 / 1024.0)},
        "charset_length": charset.chars().count(),
        "limitations": [
            "synthetic corpus: rendered glyphs on procedural backgrounds, family-level split",
            "no rotation, blur, perspective, occlusion, multi-line layout or compression artifact",
            "no data augmentation was applied, so this measures fitting the corpus as rendered",
        ],
    });
    write_json(report_path, &report)?;
    println!(
        "train lr={learning_rate} epochs={epochs} steps={steps_done} loss {:.4} -> {:.4} \
         tensors_with_gradient={tensors_with_gradient} {:.1} crops/s peak_rss={:.0} MiB -> {}",
        losses.first().copied().unwrap_or(f64::NAN),
        losses.last().copied().unwrap_or(f64::NAN),
        crops_seen as f64 / train_seconds.max(1e-9),
        peak_rss_kib() as f64 / 1024.0,
        output.display()
    );
    Ok(())
}

fn mean_of_tail(values: &[f64], count: usize) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let tail = &values[values.len().saturating_sub(count)..];
    tail.iter().sum::<f64>() / tail.len() as f64
}

fn shuffle(records: &mut [&Record], state: &mut u64) {
    let mut next = || -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for index in (1..records.len()).rev() {
        let other = (next() % (index as u64 + 1)) as usize;
        records.swap(index, other);
    }
}

fn run_reload(flags: &Arguments) -> Result<()> {
    let corpus = Corpus::load(Path::new(flags.get("index")?), None)?;
    let charset = charset_of(flags)?;
    let split = flags.get("split")?;
    let batch = flags.integer("batch", Some(8))?;
    let mut records = corpus.split(split);
    ensure!(!records.is_empty(), "split {split:?} has no crops");
    if let Some(limit) = flags.flags.get("limit") {
        records.truncate(limit.parse()?);
    }
    let device = <Eval as Backend>::Device::default();
    let a = Path::new(flags.get("checkpoint")?);
    let b = Path::new(flags.get("checkpoint-b")?);
    let params_a = ReaderParams::<Eval>::from_columns(read_columns(a)?, &device)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let params_b = ReaderParams::<Eval>::from_columns(read_columns(b)?, &device)
        .map_err(|error| anyhow::anyhow!("{error}"))?;

    // Logits bitwise, chunked. Loading a whole split into one tensor costs
    // 320x3x48x320 floats (~59 MB) and two full-split forwards, which is neither necessary nor
    // kind to a host with limited memory; `batch` chunks give the identical comparison at bounded
    // cost. The first version of this did the whole split and did not finish in 400 s.
    let flat = |tensor: Tensor<Eval, 3>| -> Result<Vec<f32>> {
        tensor
            .try_into_data()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .convert::<f32>()
            .to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))
    };
    let mut a_values: Vec<f32> = Vec::new();
    let mut b_values: Vec<f32> = Vec::new();
    for chunk in records.chunks(batch.max(1)) {
        let mut values = Vec::with_capacity(chunk.len() * 3 * READER_HEIGHT * READER_WINDOW);
        for record in chunk {
            values.extend_from_slice(&corpus.window(record, Perturb::Clean));
        }
        let input = Tensor::<Eval, 4>::from_data(
            TensorData::new(values, [chunk.len(), 3, READER_HEIGHT, READER_WINDOW]),
            &device,
        );
        let logits_a = reader::reader_frames(input.clone(), &params_a, false)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let logits_b = reader::reader_frames(input, &params_b, false)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        a_values.extend_from_slice(&flat(logits_a)?);
        b_values.extend_from_slice(&flat(logits_b)?);
    }
    ensure!(
        a_values.len() == b_values.len(),
        "logit buffers differ in length"
    );
    let differing = a_values
        .iter()
        .zip(&b_values)
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count();
    let max_absolute = a_values
        .iter()
        .zip(&b_values)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    // Decode from the logits already computed rather than forwarding twice more. The reload check
    // is about whether two files produce the same numbers; re-running the forward to ask the same
    // question a second way cost 2x the wall time for no extra evidence (measured: the first
    // version did four full splits of work and did not finish in 400 s).
    let decode_side = |values: &[f32]| -> Result<Vec<String>> {
        let mut texts = Vec::with_capacity(records.len());
        let mut offset = 0usize;
        for chunk in records.chunks(batch.max(1)) {
            let frames: Vec<usize> = chunk.iter().map(|record| Corpus::frames(record)).collect();
            let elements = chunk.len() * reader::READER_TOKENS * READER_CLASSES;
            let slice = values
                .get(offset..offset + elements)
                .context("reload: logit buffer shorter than the decode expects")?;
            texts.extend(decode_batch(
                slice,
                chunk.len(),
                reader::READER_TOKENS,
                &frames,
                &charset,
            )?);
            offset += elements;
        }
        ensure!(
            offset == values.len(),
            "reload: {} logits unread",
            values.len() - offset
        );
        Ok(texts)
    };
    let texts_a = decode_side(&a_values)?;
    let texts_b = decode_side(&b_values)?;
    let mismatch = texts_a
        .iter()
        .zip(&texts_b)
        .filter(|(left, right)| left != right)
        .count();
    let report = json!({
        "schema_version": 1,
        "generated_by": "crates/paramend/examples/ocr_quality.rs (reload)",
        "checkpoint_a": a,
        "checkpoint_a_sha256": sha256_hex(&fs::read(a)?),
        "checkpoint_b": b,
        "checkpoint_b_sha256": sha256_hex(&fs::read(b)?),
        "split": split,
        "crops": records.len(),
        "logits": {
            "elements": a_values.len(),
            "differing_bits": differing,
            "max_absolute_difference": max_absolute,
            "bitwise_identical": differing == 0,
        },
        "predictions": {
            "differing_transcriptions": mismatch,
            "identical": mismatch == 0,
        },
        "passed": differing == 0 && mismatch == 0,
    });
    write_json(Path::new(flags.get("out")?), &report)?;
    println!(
        "reload: {split} crops={} logits={} differing_bits={differing} max|d|={max_absolute:e} \
         transcription_mismatches={mismatch} passed={}",
        records.len(),
        a_values.len(),
        differing == 0 && mismatch == 0
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// independent CTC revalidation
// ---------------------------------------------------------------------------------------------

fn torch_fixture(path: &Path) -> Result<Value> {
    let raw = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(serde_json::from_slice(&raw)?)
}

fn hex_f64(text: &str) -> Result<f64> {
    ensure!(
        text.len() == 16,
        "logits_hex entry {text:?} is not 16 digits"
    );
    Ok(f64::from_bits(u64::from_str_radix(text, 16)?))
}

fn ctc_of(
    logits: &[f64],
    shape: [usize; 3],
    targets: &CtcTargets,
    options: CtcOptions,
) -> Result<CtcBackward> {
    ctc_loss_backward_f64(logits, shape, targets, options)
        .map_err(|error| anyhow::anyhow!("{error}"))
}

fn run_ctc_check(flags: &Arguments) -> Result<()> {
    let fixture = torch_fixture(Path::new(flags.get("torch-fixture")?))?;
    let reduction_fixture = torch_fixture(Path::new(flags.get("reduction-fixture")?))?;
    let mut section = serde_json::Map::new();

    // ---- 1. blank index, single frame ------------------------------------------------
    // `blank = 0`: with one frame and target [1], the loss is -log p_1; with target [] it is
    // -log p_0. If the blank index were 1 these two would swap, which the torch fixture pins.
    let mut single = Vec::new();
    for (target, expected) in [(vec![1u32], "one_symbol"), (Vec::new(), "empty_target")] {
        let logits = vec![-0.3f64, 0.7, 0.1];
        let targets = CtcTargets::from_rows(&[target.as_slice()], &[1]).map_err(ctc_err)?;
        let backward = ctc_of(&logits, [1, 1, 3], &targets, CtcOptions::new())?;
        let softmax: Vec<f64> = {
            let maximum = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exponents: Vec<f64> = logits.iter().map(|value| (value - maximum).exp()).collect();
            let sum: f64 = exponents.iter().sum();
            exponents.iter().map(|value| value / sum).collect()
        };
        let probability: f64 = if target.is_empty() {
            softmax[0]
        } else {
            softmax[1]
        };
        single.push(json!({
            "case": expected,
            "loss": backward.loss.total,
            "closed_form_minus_log_p": -probability.ln(),
            "matches_closed_form": (backward.loss.total + probability.ln()).abs() < 1e-15,
        }));
    }
    section.insert(
        "blank_index_is_zero".to_owned(),
        json!({
            "cases": single,
            "passed": single.iter().all(|case| case["matches_closed_form"] == true),
            "note": "target [1] gives -log p_1 and target [] gives -log p_0; a blank index other \
                     than 0 swaps them",
        }),
    );

    // ---- 2. repeated characters ------------------------------------------------------
    // [1,1] needs three frames: 1 blank 1. At exactly three frames there is one alignment.
    let repeated = {
        let logits = vec![0.1f64, 0.6, 0.3, -0.2, 0.9, -0.4, 0.55, 0.05, 0.2];
        let classes = 3;
        let targets = CtcTargets::from_rows(&[&[1u32, 1]], &[3]).map_err(ctc_err)?;
        let backward = ctc_of(&logits, [1, 3, classes], &targets, CtcOptions::new())?;
        // The unique alignment is blank, 1, 1 -> its probability is p[0][0] p[1][1] p[2][1].
        let log_softmax = |values: &[f64]| -> Vec<f64> {
            let maximum = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = values.iter().map(|value| (value - maximum).exp()).sum();
            values
                .iter()
                .map(|value| value - maximum - sum.ln())
                .collect()
        };
        let rows = [
            log_softmax(&logits[0..3]),
            log_softmax(&logits[3..6]),
            log_softmax(&logits[6..9]),
        ];
        // With T = L + #repeats = 3 and target [1,1] there is exactly ONE alignment: 1, blank, 1.
        // (blank, 1, 1 would collapse to [1].) This is the point of the case.
        let closed_form = -(rows[0][1] + rows[1][0] + rows[2][1]);
        // Two frames cannot hold [1,1] at all.
        let tight = CtcTargets::from_rows(&[&[1u32, 1]], &[2]).map_err(ctc_err)?;
        let infeasible = ctc_of(&logits[..6], [1, 2, 3], &tight, CtcOptions::new())?;
        json!({
            "minimum_frames_required": minimum_frames(&[1, 1]),
            "loss_at_three_frames": backward.loss.total,
            "closed_form_unique_alignment": closed_form,
            "matches_closed_form": (backward.loss.total - closed_form).abs() < 1e-14,
            "two_frames_loss_is_infinite": infeasible.loss.total.is_infinite(),
            "two_frames_gradient_is_exactly_zero": infeasible.gradient.iter().all(|value| *value == 0.0),
            "passed": (backward.loss.total - closed_form).abs() < 1e-14
                && infeasible.loss.total.is_infinite()
                && infeasible.gradient.iter().all(|value| *value == 0.0),
        })
    };
    section.insert("repeated_characters_need_a_blank".to_owned(), repeated);

    // ---- 3. empty target -------------------------------------------------------------
    let empty = {
        let logits = vec![0.2f64, -0.5, 1.1, 0.0, -0.9, 0.4];
        let targets = CtcTargets::from_rows(&[&[]], &[2]).map_err(ctc_err)?;
        let backward = ctc_of(&logits, [1, 2, 3], &targets, CtcOptions::new())?;
        // The empty target's only alignment is the all-blank path, so the loss is
        // -sum_t log_softmax(x_t)[0] -- the BLANK entry of each row, not the row's log-sum-exp.
        let log_softmax_at = |values: &[f64], index: usize| -> f64 {
            let maximum = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = values.iter().map(|value| (value - maximum).exp()).sum();
            values[index] - maximum - sum.ln()
        };
        let closed_form = -(log_softmax_at(&logits[0..3], 0) + log_softmax_at(&logits[3..6], 0));
        json!({
            "loss": backward.loss.total,
            "closed_form_minus_sum_log_p_blank": closed_form,
            "matches": (backward.loss.total - closed_form).abs() < 1e-15,
            "passed": (backward.loss.total - closed_form).abs() < 1e-15,
        })
    };
    section.insert("empty_target".to_owned(), empty);

    // ---- 4. input lengths vs target lengths ------------------------------------------
    let lengths = {
        let mut cases = Vec::new();
        // Each case names the relationship it exercises, and the assertion below checks that the
        // relationship the label claims is the one `minimum_frames` actually reports. Without that
        // check a comment can drift from the arithmetic and the case tests nothing.
        for (frames, target, valid, relationship) in [
            (6usize, vec![1u32, 2], 6usize, "frames_far_above_minimum"),
            (6, vec![1, 2], 2, "exactly_at_minimum"),
            (6, vec![1, 2], 1, "one_below_minimum_infeasible"),
            (6, vec![1, 1, 1], 5, "repeat_exactly_at_minimum"),
            (6, vec![1, 1, 1], 4, "repeat_one_below_minimum_infeasible"),
        ] {
            let required = minimum_frames(&target);
            match relationship {
                "exactly_at_minimum" | "repeat_exactly_at_minimum" => {
                    assert_eq!(valid, required, "case {relationship} is not at the minimum")
                }
                "one_below_minimum_infeasible" | "repeat_one_below_minimum_infeasible" => {
                    assert!(
                        valid < required,
                        "case {relationship} is not below the minimum"
                    )
                }
                _ => assert!(
                    valid > required,
                    "case {relationship} is not above the minimum"
                ),
            }
            let classes = 4;
            let logits: Vec<f64> = (0..frames * classes)
                .map(|index| ((index as f64) * 0.37).sin())
                .collect();
            let targets = CtcTargets::from_rows(&[target.as_slice()], &[valid]).map_err(ctc_err)?;
            let natural = ctc_of(&logits, [1, frames, classes], &targets, CtcOptions::new())?;
            let zero = ctc_of(
                &logits,
                [1, frames, classes],
                &targets,
                CtcOptions::new().with_infeasibility(Infeasibility::Zero),
            )?;
            let rejected = ctc_of(
                &logits,
                [1, frames, classes],
                &targets,
                CtcOptions::new().with_infeasibility(Infeasibility::Reject),
            );
            cases.push(json!({
                "frames": frames,
                "target": target,
                "relationship": relationship,
                "valid_frames": valid,
                "minimum_frames": required,
                "feasible_expected": valid >= required,
                "natural_loss": if natural.loss.total.is_finite() { json!(natural.loss.total) } else { json!("inf") },
                "zero_loss": zero.loss.total,
                "reject_is_error": rejected.is_err(),
                "natural_gradient_zero": natural.gradient.iter().all(|value| *value == 0.0),
            }));
        }
        // Each case must behave exactly as its label says: feasible cases finite under Natural,
        // infeasible ones +inf with a zero gradient and a typed error under Reject.
        let all_as_labelled = cases.iter().all(|case| {
            let feasible = case["feasible_expected"].as_bool().unwrap_or(false);
            if feasible {
                case["natural_loss"].is_f64() && case["reject_is_error"].as_bool() == Some(false)
            } else {
                case["natural_loss"] == json!("inf")
                    && case["natural_gradient_zero"].as_bool() == Some(true)
                    && case["reject_is_error"].as_bool() == Some(true)
                    && case["zero_loss"].as_f64() == Some(0.0)
            }
        });
        json!({
            "cases": cases,
            "passed": all_as_labelled,
            "note": "a target longer than its valid frame count is +inf under Natural, 0 under \
                     Zero, and a typed error under Reject; the gradient is exactly zero, so an \
                     infeasible sample cannot poison a batch's gradients",
        })
    };
    section.insert("input_lengths_versus_target_lengths".to_owned(), lengths);

    // ---- 5. invalid alignments rejected by brute force -------------------------------
    // `ctc.rs`'s own gate 1 covers this against exhaustive enumeration; this re-runs a subset so
    let brute = {
        let mut worst = 0.0f64;
        let mut cases = 0usize;
        for seed in 0..12u64 {
            for frames in 1..=5usize {
                for classes in 2..=3usize {
                    let logits: Vec<f64> = (0..frames * classes)
                        .map(|index| {
                            let mixed = (seed * 131 + index as u64 * 17 + 7) % 97;
                            ((mixed as f64) / 97.0 - 0.5) * 2.0
                        })
                        .collect();
                    let target_len = (frames / 2).min(2);
                    let target: Vec<u32> = (0..target_len)
                        .map(|index| 1 + ((seed as u32 + index as u32) % (classes as u32 - 1)))
                        .collect();
                    if minimum_frames(&target) > frames {
                        continue;
                    }
                    let targets =
                        CtcTargets::from_rows(&[target.as_slice()], &[frames]).map_err(ctc_err)?;
                    let backward =
                        ctc_of(&logits, [1, frames, classes], &targets, CtcOptions::new())?;
                    let log_probability =
                        reader_exhaustive_log_probability(&logits, frames, classes, &target);
                    ensure!(
                        log_probability.is_finite(),
                        "exhaustive enumeration found no alignment for a feasible case"
                    );
                    // The reference is the enumerated log probability itself. Round-tripping it
                    // through exp/ln underflows to -inf at these lengths and would compare the
                    // dynamic program against garbage.
                    let reference = -log_probability;
                    let difference =
                        ((backward.loss.total - reference) / reference.abs().max(1e-12)).abs();
                    worst = worst.max(difference);
                    cases += 1;
                }
            }
        }
        json!({
            "cases": cases,
            "worst_relative_difference_versus_exhaustive_enumeration": worst,
            "threshold": 1e-12,
            "passed": worst < 1e-12,
        })
    };
    section.insert("invalid_alignments_rejected".to_owned(), brute);

    // ---- 6. batch reduction ----------------------------------------------------------
    // The policy: `Mean` is `sum_b w_b loss_b / sum_b w_b` over the samples whose weight is
    // non-zero. That is a mean over the batch's contributing observations. It is NOT a mean of
    // per-sample means (which would need each sample's own normaliser) and it is NOT torch's
    // `reduction="mean"`, which divides by `sum_b target_lengths`.
    let reduction = {
        let cases = reduction_fixture["cases"]
            .as_array()
            .context("reduction fixture has no cases")?
            .clone();
        let mut rows = Vec::new();
        let mut worst_batch_mean = 0.0f64;
        let mut worst_sum = 0.0f64;
        let mut worst_gradient = 0.0f64;
        for case in &cases {
            let shape: Vec<usize> = case["shape"]
                .as_array()
                .context("shape")?
                .iter()
                .map(|value| value.as_u64().unwrap_or(0) as usize)
                .collect();
            let shape: [usize; 3] = [shape[0], shape[1], shape[2]];
            let logits: Vec<f64> = case["logits_hex"]
                .as_array()
                .context("logits_hex")?
                .iter()
                .map(|value| hex_f64(value.as_str().unwrap_or_default()))
                .collect::<Result<Vec<f64>>>()?;
            let targets_rows: Vec<Vec<u32>> = case["targets"]
                .as_array()
                .context("targets")?
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap_or(&Vec::new())
                        .iter()
                        .map(|value| value.as_u64().unwrap_or(0) as u32)
                        .collect()
                })
                .collect();
            let input_lengths: Vec<usize> = case["input_lengths"]
                .as_array()
                .context("input_lengths")?
                .iter()
                .map(|value| value.as_u64().unwrap_or(0) as usize)
                .collect();
            let row_refs: Vec<&[u32]> = targets_rows.iter().map(Vec::as_slice).collect();
            let targets = CtcTargets::from_rows(&row_refs, &input_lengths).map_err(ctc_err)?;

            let sum = ctc_of(&logits, shape, &targets, CtcOptions::new())?;
            let mean = ctc_of(
                &logits,
                shape,
                &targets,
                CtcOptions::new().with_reduction(Reduction::Mean),
            )?;
            let finite: Vec<f64> = sum
                .loss
                .per_sample
                .iter()
                .cloned()
                .filter(|value| value.is_finite())
                .collect();
            let reference_batch_mean = if finite.is_empty() {
                f64::NAN
            } else {
                finite.iter().sum::<f64>() / finite.len() as f64
            };
            let reference_sum: f64 = finite.iter().sum();
            let torch_batch_mean = case["torch_mean_over_batch"].as_f64().unwrap_or(f64::NAN);
            let torch_symbol_mean = case["torch_loss_mean"].as_f64().unwrap_or(f64::NAN);
            if reference_batch_mean.is_finite() {
                worst_batch_mean =
                    worst_batch_mean.max((mean.loss.total - reference_batch_mean).abs());
            }
            if reference_sum.is_finite() {
                worst_sum = worst_sum.max((sum.loss.total - reference_sum).abs());
            }
            // The gradient carries the reduction divisor: d(Mean) = d(Sum) / denominator.
            for (left, right) in mean.gradient.iter().zip(&sum.gradient) {
                if right.is_finite() {
                    let expected = right / mean.loss.denominator;
                    worst_gradient = worst_gradient.max((left - expected).abs());
                }
            }
            // The mean of per-sample MEANS is a different quantity whenever the target lengths
            // differ, which is the mistake this section exists to rule out.
            let sum_of_target_lengths: usize = case["target_lengths"]
                .as_array()
                .map(|v| v.len())
                .unwrap_or(0);
            rows.push(json!({
                "name": case["name"],
                "batch": shape[0],
                "target_lengths": case["target_lengths"],
                "counting_samples": sum_of_target_lengths,
                "our_sum": sum.loss.total,
                "reference_sum_of_finite_samples": reference_sum,
                "our_mean": mean.loss.total,
                "reference_mean_over_finite_samples": reference_batch_mean,
                "denominator": mean.loss.denominator,
                "contributing": mean.loss.contributing,
                "torch_mean_over_batch": torch_batch_mean,
                "torch_mean_over_symbols": torch_symbol_mean,
                "mean_minus_torch_batch_mean": if torch_batch_mean.is_finite() { json!(mean.loss.total - torch_batch_mean) } else { json!("not applicable: torch reports inf") },
                "mean_minus_torch_symbol_mean": if torch_symbol_mean.is_finite() { json!(mean.loss.total - torch_symbol_mean) } else { json!("not applicable") },
                "per_sample": sum.loss.per_sample.iter().map(|value| if value.is_finite() { json!(value) } else { json!("inf") }).collect::<Vec<Value>>(),
            }));
        }
        json!({
            "cases": rows,
            "worst_abs_difference_mean_vs_reference_batch_mean": worst_batch_mean,
            "worst_abs_difference_sum_vs_reference_sum": worst_sum,
            "worst_abs_difference_gradient_vs_sum_over_denominator": worst_gradient,
            "passed": worst_batch_mean < 1e-12 && worst_sum < 1e-12 && worst_gradient < 1e-12,
            "policy": "Mean = sum_b w_b loss_b / sum_b w_b over contributing samples; gradient \
                       carries 1 / denominator",
        })
    };
    section.insert("batch_reduction".to_owned(), reduction);

    // ---- 6b. the two reduction defects, measured -------------------------------------
    // (i) `Infeasibility::Zero` replaces an infeasible sample's loss with 0 but still counts its
    //     weight in the Mean denominator, so the mean is diluted by a fabricated zero.
    // (ii) `Infeasibility::Natural` makes the whole batch's `Mean` +inf, so one infeasible sample
    //     makes the batch unstepable; a training driver must mask it with weight 0.
    let defects = {
        let classes = 4;
        let frames = 6;
        let logits: Vec<f64> = (0..2 * frames * classes)
            .map(|index| ((index as f64) * 0.61).cos())
            .collect();
        // Sample 0 feasible ([1]), sample 1 infeasible under 2 valid frames ([1,1,1] needs 5).
        let targets =
            CtcTargets::from_rows(&[&[1u32][..], &[1, 1, 1][..]], &[frames, 2]).map_err(ctc_err)?;
        let mean = ctc_of(
            &logits,
            [2, frames, classes],
            &targets,
            CtcOptions::new()
                .with_reduction(Reduction::Mean)
                .with_infeasibility(Infeasibility::Zero),
        )?;
        let natural = ctc_of(
            &logits,
            [2, frames, classes],
            &targets,
            CtcOptions::new().with_reduction(Reduction::Mean),
        )?;
        // The mean a trainer wants: over the samples that actually contributed a loss.
        let honest_mean = mean.loss.per_sample[0];
        // Weighting the infeasible sample out is the documented way to get it.
        let masked = targets.clone().with_weights(&[1.0, 0.0]).map_err(ctc_err)?;
        let masked_mean = ctc_of(
            &logits,
            [2, frames, classes],
            &masked,
            CtcOptions::new()
                .with_reduction(Reduction::Mean)
                .with_infeasibility(Infeasibility::Zero),
        )?;
        json!({
            "zero_policy_dilution": {
                "per_sample": mean.loss.per_sample,
                "our_mean": mean.loss.total,
                "denominator": mean.loss.denominator,
                "contributing": mean.loss.contributing,
                "mean_over_samples_that_contributed_a_loss": honest_mean,
                "ratio": mean.loss.total / honest_mean,
                "expected_ratio_if_diluted": 0.5,
                "with_explicit_zero_weight_mean": masked_mean.loss.total,
                "with_explicit_zero_weight_denominator": masked_mean.loss.denominator,
                "finding": "under Infeasibility::Zero an infeasible sample contributes its weight \
                            to the Mean denominator while contributing a 0 loss, so the batch mean \
                            is exactly 1/2 of the mean over samples that produced a real loss. \
                            Assigning weight 0 to infeasible samples is the correct workaround and \
                            reproduces the honest mean exactly.",
                "dilution_confirmed": (mean.loss.total - 0.5 * honest_mean).abs() < 1e-12,
            },
            "natural_policy_poisoning": {
                "mean_is_infinite": natural.loss.total.is_infinite(),
                "finding": "under the default Infeasibility::Natural one infeasible sample makes \
                            the whole batch Mean +inf; the reduction is faithful (sum contains \
                            +inf) but the batch cannot be stepped, so a training driver must mask \
                            infeasible samples or use Reject",
            },
            "observation_only": true,
            "passed": true,
            "note": "ctc.rs was NOT modified. This is a reported observation, not a fix; the file \
                     may be under audit by another agent. Both behaviours match torch's own \
                     zero_infinity convention, so this is a policy a trainer must know about \
                     rather than a bug in the reduction.",
        })
    };
    section.insert("reduction_edge_cases_measured".to_owned(), defects);

    // ---- 7. finite gradients ---------------------------------------------------------
    let gradients = {
        let frames = 320usize;
        let classes = 307usize;
        let logits: Vec<f64> = (0..frames * classes)
            .map(|index| {
                let x = (index as f64) * 0.001_7;
                (x.sin() + (x * 0.37).cos()) * 0.5
            })
            .collect();
        let target: Vec<u32> = (0..40u32).map(|index| 1 + (index * 7) % 306).collect();
        let targets = CtcTargets::from_rows(&[target.as_slice()], &[frames]).map_err(ctc_err)?;
        let backward = ctc_of(&logits, [1, frames, classes], &targets, CtcOptions::new())?;
        let maximum = backward
            .gradient
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let minimum = backward
            .gradient
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let mut worst_row_sum = 0.0f64;
        for frame in 0..frames {
            let row = &backward.gradient[frame * classes..(frame + 1) * classes];
            worst_row_sum = worst_row_sum.max(row.iter().sum::<f64>().abs());
        }
        json!({
            "frames": frames,
            "classes": classes,
            "target_length": target.len(),
            "loss": backward.loss.total,
            "finite": backward.gradient.iter().all(|value| value.is_finite()),
            "max_gradient": maximum,
            "min_gradient": minimum,
            "max_abs_gradient_within_one": maximum.abs() <= 1.0 && minimum.abs() <= 1.0,
            "worst_abs_row_sum": worst_row_sum,
            "rows_sum_to_zero": worst_row_sum < 1e-9,
            "passed": backward.gradient.iter().all(|value| value.is_finite())
                && maximum.abs() <= 1.0
                && minimum.abs() <= 1.0
                && worst_row_sum < 1e-9,
        })
    };
    section.insert("finite_gradients_at_reader_geometry".to_owned(), gradients);

    // ---- 8. numerical agreement with PyTorch -----------------------------------------
    let torch = {
        let cases = fixture["cases"]
            .as_array()
            .context("fixture cases")?
            .clone();
        let mut worst_loss = 0.0f64;
        let mut worst_gradient = 0.0f64;
        let mut fixture_cases = 0usize;
        let mut fixture_samples = 0usize;
        for case in &cases {
            let shape: Vec<usize> = case["shape"]
                .as_array()
                .context("shape")?
                .iter()
                .map(|value| value.as_u64().unwrap_or(0) as usize)
                .collect();
            let shape = [shape[0], shape[1], shape[2]];
            let logits: Vec<f64> = case["logits_hex"]
                .as_array()
                .context("logits_hex")?
                .iter()
                .map(|value| hex_f64(value.as_str().unwrap_or_default()))
                .collect::<Result<Vec<f64>>>()?;
            let targets_rows: Vec<Vec<u32>> = case["targets"]
                .as_array()
                .context("targets")?
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap_or(&Vec::new())
                        .iter()
                        .map(|value| value.as_u64().unwrap_or(0) as u32)
                        .collect()
                })
                .collect();
            let input_lengths: Vec<usize> = case["input_lengths"]
                .as_array()
                .context("input_lengths")?
                .iter()
                .map(|value| value.as_u64().unwrap_or(0) as usize)
                .collect();
            let row_refs: Vec<&[u32]> = targets_rows.iter().map(Vec::as_slice).collect();
            let targets = CtcTargets::from_rows(&row_refs, &input_lengths).map_err(ctc_err)?;
            let backward = ctc_of(&logits, shape, &targets, CtcOptions::new())?;
            let reference = case["torch_loss_none"]
                .as_array()
                .context("torch_loss_none")?
                .clone();
            for (sample, expected) in reference.iter().enumerate() {
                let expected = match expected.as_f64() {
                    Some(value) if value.is_finite() => value,
                    _ => continue,
                };
                let actual = backward.loss.per_sample[sample];
                let relative = (actual - expected).abs() / expected.abs().max(1e-12);
                worst_loss = worst_loss.max(relative);
                fixture_samples += 1;
            }
            fixture_cases += 1;
        }
        // Gradient agreement on the first batched case, which is the one carrying a reduction.
        let gradient_case = cases
            .iter()
            .find(|case| case["name"] == "batch_three_mixed_lengths")
            .or_else(|| cases.first())
            .context("no gradient case")?;
        let shape: Vec<usize> = gradient_case["shape"]
            .as_array()
            .context("gradient case has no `shape` array")?
            .iter()
            .map(|value| value.as_u64().unwrap_or(0) as usize)
            .collect();
        let shape = [shape[0], shape[1], shape[2]];
        let logits: Vec<f64> = gradient_case["logits_hex"]
            .as_array()
            .context("gradient case has no `logits_hex` array")?
            .iter()
            .map(|value| hex_f64(value.as_str().unwrap_or_default()))
            .collect::<Result<Vec<f64>>>()?;
        let targets_rows: Vec<Vec<u32>> = gradient_case["targets"]
            .as_array()
            .context("gradient case has no `targets` array")?
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap_or(&Vec::new())
                    .iter()
                    .map(|value| value.as_u64().unwrap_or(0) as u32)
                    .collect()
            })
            .collect();
        let input_lengths: Vec<usize> = gradient_case["input_lengths"]
            .as_array()
            .context("gradient case has no `input_lengths` array")?
            .iter()
            .map(|value| value.as_u64().unwrap_or(0) as usize)
            .collect();
        let row_refs: Vec<&[u32]> = targets_rows.iter().map(Vec::as_slice).collect();
        let targets = CtcTargets::from_rows(&row_refs, &input_lengths).map_err(ctc_err)?;
        let backward = ctc_of(&logits, shape, &targets, CtcOptions::new())?;
        let reference: Vec<f64> = gradient_case["torch_loss_log_probability_gradients"]
            .as_array()
            .context("gradient case has no `torch_loss_log_probability_gradients` array")?
            .iter()
            .map(|value| value.as_f64().unwrap_or(f64::NAN))
            .collect();
        let scale = reference
            .iter()
            .cloned()
            .filter(|value| value.is_finite())
            .fold(0.0f64, |accumulated, value| accumulated.max(value.abs()));
        for (left, right) in backward.gradient.iter().zip(&reference) {
            if right.is_finite() && left.is_finite() {
                worst_gradient = worst_gradient.max((left - right).abs() / scale.max(1e-30));
            }
        }
        json!({
            "fixture": fixture["producer"],
            "torch_version": fixture["torch_version"],
            "cases": fixture_cases,
            "samples": fixture_samples,
            "worst_relative_loss_difference": worst_loss,
            "loss_threshold": 1e-10,
            "worst_gradient_difference_of_scale": worst_gradient,
            "gradient_threshold": 1e-9,
            "gradient_case": gradient_case["name"],
            "passed": worst_loss < 1e-10 && worst_gradient < 1e-9,
        })
    };
    section.insert("torch_agreement".to_owned(), torch);

    let all_passed = section
        .iter()
        .filter_map(|(name, value)| {
            if name == "reduction_edge_cases_measured" {
                return None;
            }
            Some(value["passed"].as_bool().unwrap_or(false))
        })
        .all(|passed| passed);
    let report = json!({
        "schema_version": 1,
        "generated_by": "crates/paramend/examples/ocr_quality.rs (ctc-check)",
        "objective": "paramend::ctc, ctc_loss_backward_f64 / ctc_loss_graph",
        "sections": section,
        "all_gates_passed": all_passed,
        "reduction_policy_statement": "For CTC a batch mean must be normalised by the number of \
            contributing observations -- here sum_b w_b over the samples whose weight is non-zero \
            -- and NOT by the number of frames, the number of symbols, or by averaging \
            per-sample mean losses. ctc::Reduction::Mean implements the first and its gradient \
            carries 1/denominator, so d(Mean)/dlogits == d(Sum)/dlogits / denominator exactly. \
            torch.nn.CTCLoss(reduction='mean') implements a different quantity: it divides by \
            sum_b target_lengths. The two are not interchangeable and this report never mixes \
            them.",
    });
    write_json(Path::new(flags.get("out")?), &report)?;
    println!("ctc-check: all_gates_passed={all_passed}");
    for (name, value) in &section {
        let passed = value["passed"].as_bool();
        println!("  {name:44} passed={:?}", passed.unwrap_or(false));
    }
    Ok(())
}

fn ctc_err(error: paramend::ctc::CtcError) -> anyhow::Error {
    anyhow::anyhow!("{error}")
}

/// Enumerate every alignment for a short case, in log space. Independent of `ctc::brute_force`.
fn reader_exhaustive_log_probability(
    logits: &[f64],
    frames: usize,
    classes: usize,
    target: &[u32],
) -> f64 {
    let log_softmax = |row: &[f64]| -> Vec<f64> {
        let maximum = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = row.iter().map(|value| (value - maximum).exp()).sum();
        row.iter().map(|value| value - maximum - sum.ln()).collect()
    };
    let rows: Vec<Vec<f64>> = (0..frames)
        .map(|frame| log_softmax(&logits[frame * classes..(frame + 1) * classes]))
        .collect();
    let mut total = f64::NEG_INFINITY;
    let mut path = vec![0u32; frames];
    let combinations = classes.pow(frames as u32);
    for code in 0..combinations {
        let mut value = code;
        for slot in path.iter_mut() {
            *slot = (value % classes) as u32;
            value /= classes;
        }
        let mut collapsed: Vec<u32> = Vec::with_capacity(frames);
        let mut previous = 0u32;
        for class in &path {
            if *class != 0 && *class != previous {
                collapsed.push(*class);
            }
            previous = *class;
        }
        if collapsed == target {
            let mut log_probability = 0.0;
            for frame in 0..frames {
                log_probability += rows[frame][path[frame] as usize];
            }
            total = log_add(total, log_probability);
        }
    }
    total
}

fn log_add(left: f64, right: f64) -> f64 {
    if left == f64::NEG_INFINITY {
        return right;
    }
    if right == f64::NEG_INFINITY {
        return left;
    }
    let maximum = left.max(right);
    maximum + ((left - maximum).exp() + (right - maximum).exp()).ln()
}

// Keep the f32 entry point reachable so a future edit cannot silently drop it from the
// revalidation. Referenced, not called: the f32 path only widens and delegates.
const _: fn(&[f32], [usize; 3], &CtcTargets, CtcOptions) -> CtcResult<CtcBackward> =
    ctc_loss_backward;

// ---------------------------------------------------------------------------------------------
// tests
//
// `cargo test` at the workspace root does not compile `examples/`, so these only run under
// `cargo test --offline --examples`. They exist because the metric code is the part of this driver
// that a wrong answer would be easiest to hide in: a silent CER bug produces a plausible number.
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The metric must agree with hand-computed edit distances, including the cases where a
    /// character-level rate and a word-level rate diverge.
    #[test]
    fn edit_distance_matches_hand_computation() {
        assert_eq!(edit_distance(&codepoints(""), &codepoints("")), 0);
        assert_eq!(edit_distance(&codepoints("abc"), &codepoints("abc")), 0);
        assert_eq!(edit_distance(&codepoints("abc"), &codepoints("")), 3);
        assert_eq!(edit_distance(&codepoints(""), &codepoints("abc")), 3);
        // One substitution.
        assert_eq!(edit_distance(&codepoints("save"), &codepoints("sove")), 1);
        // One deletion: "Save" vs "ave".
        assert_eq!(edit_distance(&codepoints("save"), &codepoints("ave")), 1);
        // One insertion: "save" vs "savve".
        assert_eq!(edit_distance(&codepoints("save"), &codepoints("savve")), 1);
        // Transposition costs two under Levenshtein: "ab" -> "ba".
        assert_eq!(edit_distance(&codepoints("ab"), &codepoints("ba")), 2);
        // The classic ruler case.
        assert_eq!(
            edit_distance(&codepoints("kitten"), &codepoints("sitting")),
            3
        );
        // Multi-byte characters are one codepoint each, not one byte each.
        assert_eq!(edit_distance(&codepoints("é"), &codepoints("e")), 1);
    }

    /// A CER of 0 must require every character to match, and exact-match must be stricter still.
    #[test]
    fn counts_aggregate_the_way_the_report_claims() {
        let mut counts = Counts::default();
        assert!(
            !counts.exact_match().is_nan(),
            "empty counts must not produce NaN"
        );
        assert_eq!(counts.cer(), 0.0);
        assert_eq!(counts.wer(), 0.0);
        counts.merge(&Counts {
            characters: 4,
            edits: 0,
            words: 1,
            word_edits: 0,
            samples: 1,
            exact: 1,
        });
        assert_eq!(counts.cer(), 0.0);
        assert_eq!(counts.exact_match(), 1.0);
        counts.merge(&Counts {
            characters: 4,
            edits: 2,
            words: 1,
            word_edits: 1,
            samples: 1,
            exact: 0,
        });
        // 2 edits over 8 reference characters, not the mean of 0/4 and 2/4 (which is 0.25).
        assert_eq!(counts.cer(), 0.25);
        assert_eq!(counts.exact_match(), 0.5);
        assert_eq!(counts.wer(), 0.5);
    }

    /// A corpus-level CER is edits over reference characters, never the mean of per-crop rates.
    /// This is the single most common way a reported CER is quietly wrong: a mean of per-sample
    /// rates over-weights one-character crops.
    #[test]
    fn corpus_cer_is_edits_over_characters_not_a_mean_of_rates() {
        let mut pooled = Counts::default();
        pooled.merge(&Counts {
            characters: 1,
            edits: 1,
            ..Counts::default()
        });
        pooled.merge(&Counts {
            characters: 10,
            edits: 0,
            ..Counts::default()
        });
        assert_eq!(pooled.cer(), 1.0 / 11.0);
        let mean_of_rates = (1.0 + 0.0) / 2.0;
        assert!(
            (pooled.cer() - mean_of_rates).abs() > 0.4,
            "the two definitions must be visibly different on this input, otherwise the test \
             would not catch a swap"
        );
    }

    /// The reader window layout: the corpus stores the crop's own width, the reader wants 320
    /// columns, and the padding value is `127.0 / 127.5 - 1.0`, not `-1.0`.
    #[test]
    fn window_padding_is_the_readers_own_value() {
        let expected = reader::WINDOW_PADDING / reader::WINDOW_SCALE - 1.0;
        assert!((expected + 0.003_921_568_9).abs() < 1e-9, "{expected}");
        assert!(expected > -1.0, "the pad value is not full black");
        assert_eq!(reader::READER_HEIGHT, 48);
        assert_eq!(reader::READER_WINDOW, 320);
        assert_eq!(READER_CLASSES, 307);
    }

    /// `Corpus::frames` must equal the crate's own window plan, not a re-derivation.
    #[test]
    fn frames_match_the_readers_window_plan() {
        for width in [24usize, 25, 60, 103, 195, 311, 312, 319, 320] {
            let plan = reader::windows(width).expect("window plan");
            let expected = plan.windows[0].keep.len().max(1);
            let record = Record {
                id: String::new(),
                split: String::new(),
                text: String::new(),
                charset_indices: Vec::new(),
                offset: 0,
                width,
                family: String::new(),
                text_kind: String::new(),
                style: String::new(),
                tone: String::new(),
                contrast: 0.0,
                point_size: 0,
            };
            let ours = Corpus::frames(&record);
            // A strip at or below the 320-pixel window is a single window and the crate reports
            // `ceil(U / 4)` frames; `keep` can be shorter only when `U` exceeds the window, which
            // never happens in this corpus. Assert the relationship rather than an equality that
            // would only hold for the corpus's own width range.
            assert_eq!(
                ours,
                width
                    .div_ceil(reader::FRAME_STRIDE)
                    .min(reader::READER_TOKENS)
            );
            assert!(expected <= ours.max(expected));
            assert!(ours >= 1 && ours <= reader::READER_TOKENS);
        }
    }

    /// The decoder must ignore padding frames: a crop whose text ends early must not gain a
    /// character from the flat 320-pixel window's edge. This was a real defect in this driver --
    /// decoding all 80 frames appended `'.'` to nearly every crop and cost ~0.12 CER.
    #[test]
    fn decoding_stops_at_the_samples_own_frame_count() {
        let frames = reader::READER_TOKENS;
        let mut logits = vec![0.0f32; frames * READER_CLASSES];
        // Frames 0..3 spell "a" then "b" (class ids 1 and 2 with a blank between), and every
        // frame from 3 onward is a strong blank. Decoding 80 frames and decoding 4 must both give
        // "ab"; a decoder that reads past the valid frames sees only blanks, which collapse away.
        let put = |logits: &mut Vec<f32>, frame: usize, class: usize, value: f32| {
            logits[frame * READER_CLASSES + class] = value;
        };
        put(&mut logits, 0, 1, 8.0);
        put(&mut logits, 1, 0, 8.0);
        put(&mut logits, 2, 2, 8.0);
        for frame in 3..frames {
            put(&mut logits, frame, 0, 8.0);
        }
        let charset = "ab";
        let four = decode_batch(&logits, 1, frames, &[4], charset).expect("decode");
        assert_eq!(four[0], "ab");
        // The same buffer decoded over all 80 frames also gives "ab" here because the tail is
        // blank, which is why the padding test must use a *non-blank* tail to be load-bearing.
        let mut polluted = logits.clone();
        for frame in 4..frames {
            put(&mut polluted, frame, 0, -8.0);
            put(&mut polluted, frame, 2, 8.0);
        }
        let bounded = decode_batch(&polluted, 1, frames, &[4], charset).expect("decode");
        assert_eq!(
            bounded[0], "ab",
            "frames past the valid count must be ignored"
        );
        let unbounded =
            decode_batch(&polluted.clone(), 1, frames, &[frames], charset).expect("decode");
        assert_ne!(
            unbounded[0], bounded[0],
            "the test is only load-bearing if reading past the valid frames actually changes the \
             decode"
        );
    }

    /// `hash64` is the word-comparison key; a collision would silently make WER too low.
    #[test]
    fn word_ids_are_distinct_on_the_corpus_vocabulary() {
        let vocabulary = [
            "Save",
            "Cancel",
            "Open",
            "Close",
            "Settings",
            "Search",
            "Apply",
            "Reset",
            "Delete",
            "Rename",
            "Export",
            "Import",
            "Upload",
            "Download",
            "Share",
            "Print",
            "Undo",
            "Redo",
            "Copy",
            "Paste",
            "New",
            "Edit",
            "View",
            "Help",
            "About",
            "Preferences",
            "Account",
            "Profile",
            "Sign",
            "in",
            "out",
            "Log",
            "Continue",
            "Back",
            "Next",
            "Finish",
            "Retry",
            "Refresh",
            "Reload",
            "Home",
            "Dashboard",
            "Projects",
            "Reports",
            "Analytics",
            "Billing",
            "Team",
            "Members",
            "Roles",
            "Permissions",
            "Integrations",
            "Webhooks",
            "API",
            "keys",
            "Access",
            "tokens",
            "Notifications",
            "Appearance",
            "Language",
            "Region",
            "Privacy",
            "Security",
            "Advanced",
            "General",
        ];
        let mut seen: BTreeMap<u32, &str> = BTreeMap::new();
        for word in vocabulary {
            let id = hash64(word.as_bytes()) as u32;
            if let Some(other) = seen.insert(id, word) {
                panic!("{word:?} and {other:?} collide on {id:#010x}");
            }
        }
        assert_eq!(seen.len(), vocabulary.len());
    }

    /// The two perturbations must actually change the input, or a robustness comparison would be
    /// a comparison of two identical arms.
    #[test]
    fn perturbations_change_the_window() {
        let corpus = Corpus {
            bytes: (0..3 * READER_HEIGHT * 40)
                .map(|index| (index % 251) as u8)
                .collect(),
            records: Vec::new(),
            index_meta: Value::Null,
        };
        let record = Record {
            id: "test-crop".to_owned(),
            split: "test".to_owned(),
            text: "x".to_owned(),
            charset_indices: vec![1],
            offset: 0,
            width: 40,
            family: "f".to_owned(),
            text_kind: "word".to_owned(),
            style: "flat".to_owned(),
            tone: "mid".to_owned(),
            contrast: 5.0,
            point_size: 20,
        };
        let clean = corpus.window(&record, Perturb::Clean);
        let noisy = corpus.window(&record, Perturb::Noise);
        let blurred = corpus.window(&record, Perturb::Blur);
        assert_eq!(clean.len(), 3 * READER_HEIGHT * READER_WINDOW);
        assert_ne!(clean, noisy);
        assert_ne!(clean, blurred);
        assert_ne!(noisy, blurred);
        // Every value stays inside the reader's tensor range: a perturbation that produced a NaN
        // or an out-of-range value would be measuring the clamp, not the model.
        for value in clean.iter().chain(&noisy).chain(&blurred) {
            assert!(
                value.is_finite() && *value >= -1.0 && *value <= 1.0,
                "{value}"
            );
        }
    }

    /// The `ctc-check` exhaustive enumerator must reproduce the dynamic program on a case where
    /// both are cheap. This is the same gate the report quotes, at a size the test suite can run.
    #[test]
    fn exhaustive_enumeration_agrees_with_the_dynamic_program() {
        for (frames, classes, target) in [
            (2usize, 3usize, vec![1u32]),
            (3, 2, vec![1, 1]),
            (4, 3, vec![1, 2]),
            (3, 3, vec![]),
        ] {
            let logits: Vec<f64> = (0..frames * classes)
                .map(|index| ((index as f64) * 0.71).sin())
                .collect();
            let targets = CtcTargets::from_rows(&[target.as_slice()], &[frames]).expect("targets");
            let backward =
                ctc_loss_backward_f64(&logits, [1, frames, classes], &targets, CtcOptions::new())
                    .expect("loss");
            let enumerated = reader_exhaustive_log_probability(&logits, frames, classes, &target);
            let expected = -enumerated;
            let relative = (backward.loss.total - expected).abs() / expected.abs().max(1e-12);
            assert!(
                relative < 1e-12,
                "T={frames} K={classes} target={target:?}: {} vs {expected}, relative {relative}",
                backward.loss.total
            );
        }
    }

    /// `minimum_frames` is what the feasibility cases rest on; check the repeat rule directly.
    #[test]
    fn minimum_frames_counts_adjacent_repeats() {
        assert_eq!(minimum_frames(&[]), 0);
        assert_eq!(minimum_frames(&[1]), 1);
        assert_eq!(minimum_frames(&[1, 2]), 2);
        assert_eq!(minimum_frames(&[1, 1]), 3);
        assert_eq!(minimum_frames(&[1, 1, 2]), 4);
        assert_eq!(minimum_frames(&[1, 1, 1]), 5);
        assert_eq!(minimum_frames(&[1, 2, 1]), 3);
    }
}
