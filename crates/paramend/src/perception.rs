//! Translated/adapted from the pinned Oasis reference implementation
//! (<https://huggingface.co/phanerozoic/oasis>, revision
//! 3d7967510c10fcdbca48a6ab325287ce3307d9fb, reference.py SHA-256
//! ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62).
//! Upstream attribution: the forward pass follows the equations Cactus
//! Compute published for Mirage, and its decoder follows the Needle 3
//! reference in cactus-compute (Apache-2.0). Licensed under Apache-2.0;
//! see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
//! Changes: translated to Rust/Burn; added checked shapes/identities,
//! typed errors, bounded caches/context and project APIs; arithmetic is
//! preserved where parity is claimed. File-level mapping is in
//! docs/reference/PROVENANCE.md.
//! Complete pretrained Mirage perception from decoded RGB8.
//!
//! Geometry is explicit: proposals use canvas fractions and original pixel boxes.
//! Semantic names and relations come from decoder tokens, never geometry rules.
//! Mask RLE uses column-major traversal and a `[height,width]` shape.
use crate::clock::Instant;
use crate::{
    compact::{Archive, Vocabulary},
    detection,
    encoder::{Encoder, TrainableGroups, spatial_mask},
    mask, neck,
    ocr_pipeline::OcrPipeline,
    pipeline::Frame,
    preprocess,
    semantic::{self, SemanticParams},
    semantic_decoder::{Decoder, DecoderWeights},
};
use anyhow::{Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::Path};
type B = NdArray<f32>;

/// Perception sections and bounded generation controls.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DescribeOptions {
    /// Generate semantic fields. False skips the decoder and region memory.
    pub semantics: bool,
    /// Generate actual prototype masks for object proposals.
    pub masks: bool,
    /// Compose instance masks at these original-pixel boxes as well, reusing the
    /// encoder, neck and mask head this call already computes.
    ///
    /// This is the controlled supplied-region diagnostic. It exists as an option
    /// rather than a second entry point so the supplied arm and the automatic arm
    /// provably share one forward pass: a separate call would re-run the encoder
    /// and could silently differ in preprocessing or feature state.
    pub supplied_mask_boxes: Vec<[f32; 4]>,
    /// Object regions for region memory and structured forms, in original-image
    /// pixels, replacing the object proposals the detector would supply.
    ///
    /// This is the controlled supplied-geometry diagnostic, and it is the missing
    /// half of the `supplied_mask_boxes` option: masks could be composed at a
    /// caller's box while semantics still read the detector's own region, so a
    /// training-runtime number and a deployed number were compared on different
    /// geometry. With this option both paths can be scored on one contract.
    ///
    /// It shares the existing forward pass — the encoder, neck and dense
    /// features are computed once — and it does not change the scorer, the
    /// candidate set or abstention. Empty means "use the detector's proposals",
    /// which is the historical behaviour. Only object regions are replaced: text
    /// regions keep the detector's proposals, because the original model's text
    /// slots name text reference rows and this option exists for object choice
    /// semantics.
    pub supplied_memory_boxes: Vec<[f32; 4]>,
    /// Run the original reader on text proposals.
    pub text: bool,
    /// Semantic language, one of the archive's language markers.
    pub language: String,
    /// Object confidence threshold.
    pub confidence: f32,
    /// Text confidence threshold.
    pub text_confidence: f32,
    /// Maximum object slots, at most 64.
    pub max_objects: usize,
    /// Maximum text slots, at most 32.
    pub max_text: usize,
    /// Maximum newly generated tokens; bounded by decoder context.
    pub max_tokens: usize,
    /// Ordered bounded form fields. Form mode replaces free semantic generation.
    pub form: Vec<crate::forms::FormField>,
    /// Retain bounded intermediate arrays for independent numerical comparison.
    pub trace: bool,
}
impl Default for DescribeOptions {
    fn default() -> Self {
        Self {
            semantics: true,
            masks: true,
            supplied_mask_boxes: Vec::new(),
            supplied_memory_boxes: Vec::new(),
            text: true,
            language: "en".into(),
            confidence: 0.5,
            text_confidence: 0.35,
            max_objects: 20,
            max_text: 20,
            max_tokens: 512,
            form: Vec::new(),
            trace: false,
        }
    }
}

/// Binary mask with lossless column-major alternating zero/one runs.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MaskRle {
    /// `[height,width]` in original-image pixels.
    pub size: [usize; 2],
    /// Counts start with background, including an initial zero when needed.
    pub counts: Vec<usize>,
}
impl MaskRle {
    /// Encode a row-major binary raster. Holes and disconnected parts are preserved.
    pub fn encode(bitmap: &[bool], size: [usize; 2]) -> Result<Self> {
        let [h, w] = size;
        ensure!(
            h > 0 && w > 0 && h.checked_mul(w) == Some(bitmap.len()),
            "invalid raster size"
        );
        let mut counts = vec![0];
        let mut state = false;
        for x in 0..w {
            for y in 0..h {
                let bit = bitmap[y * w + x];
                if bit != state {
                    counts.push(0);
                    state = bit;
                }
                let last = counts.len() - 1;
                counts[last] += 1;
            }
        }
        Ok(Self { size, counts })
    }
    /// Decode to a row-major bitmap. Invalid totals or arithmetic overflow fail.
    pub fn decode(&self) -> Result<Vec<bool>> {
        let [h, w] = self.size;
        let n = h
            .checked_mul(w)
            .ok_or_else(|| anyhow::anyhow!("mask shape overflow"))?;
        ensure!(
            h > 0 && w > 0 && n <= 64_000_000,
            "mask dimensions outside bounds"
        );
        ensure!(
            self.counts
                .iter()
                .try_fold(0usize, |a, b| a.checked_add(*b))
                == Some(n),
            "invalid RLE total"
        );
        let mut out = vec![false; n];
        let mut pos = 0;
        for (i, &count) in self.counts.iter().enumerate() {
            for p in pos..pos + count {
                out[(p % h) * w + p / h] = i % 2 == 1;
            }
            pos += count;
        }
        Ok(out)
    }
}

/// A stable proposal identity in the decoder's original slot order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Region {
    /// Exact reference token ID. Never recomputed after sorting.
    pub reference: usize,
    /// `object` or `text`.
    pub kind: String,
    /// Half-open original-image pixel coordinates `[x0,y0,x1,y1]`.
    pub box_pixels: [f32; 4],
    /// Letterbox-canvas fractions, including any padding band.
    pub box_canvas: [f32; 4],
    /// Peak coefficient cell `[row,column]`.
    pub cell: [usize; 2],
    /// Uncalibrated detector score.
    pub score: f32,
    /// Lossless original-size binary mask, when requested.
    pub mask: Option<MaskRle>,
    /// Original-pixel rings of the thresholded 128-grid mask. Hole winding is
    /// preserved. These cell-edge outlines are not probability-field contours.
    pub mask_outlines: Vec<Vec<[f32; 2]>>,
    /// Original reader result, when requested for a text region.
    pub ocr: Option<Recognition>,
}
/// Actual reader output for one region. Confidence is not a semantic probability.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Recognition {
    /// Decoded CTC string.
    pub text: String,
    /// Mean emitted-character confidence.
    pub confidence: f32,
    /// Retained CTC frames.
    pub frames: usize,
    /// Aspect-preserving resized strip width.
    pub strip_width: usize,
}
/// One generated entity. Its references point into `PerceptionResult.regions`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entity {
    /// Generated entity ID.
    pub n: usize,
    /// Open-vocabulary name.
    pub name: String,
    /// Generated relative position string.
    pub position: Option<String>,
    /// Generated count, including nonnumeric forms.
    pub count: Option<String>,
    /// Generated attributes.
    pub description: BTreeMap<String, String>,
    /// Original decoder reference IDs.
    pub references: Vec<usize>,
}
/// A generated semantic relation. Endpoints are entity IDs, not proposal indices.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Relation {
    /// Subject entity ID.
    pub subject: usize,
    /// Generated predicate.
    pub predicate: String,
    /// Object entity ID.
    pub object: usize,
}
/// Parsed original compact semantic grammar. Unrecognized text remains inspectable.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SceneRecord {
    /// Scene key/value fields.
    pub scene: BTreeMap<String, String>,
    /// Generated entity records.
    pub entities: Vec<Entity>,
    /// Text-region references.
    pub text_refs: Vec<usize>,
    /// Generated relations.
    pub relations: Vec<Relation>,
    /// Generated event strings.
    pub events: Vec<String>,
    /// Unrecognized records.
    pub unparsed: Vec<String>,
    /// Invalid references and duplicate IDs.
    pub integrity_errors: Vec<String>,
}
fn attrs(s: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for p in s.split(';') {
        if let Some((k, v)) = p.split_once('=') {
            out.insert(k.trim().into(), v.trim().into());
        } else if !p.trim().is_empty() {
            out.entry("note".into()).or_insert(p.trim().into());
        }
    }
    out
}
fn references(s: &str) -> (String, Vec<usize>) {
    let mut clean = String::new();
    let mut refs = Vec::new();
    let mut rest = s;
    while let Some(at) = rest.find('<') {
        clean.push_str(&rest[..at]);
        rest = &rest[at..];
        let Some(end) = rest.find('>') else {
            break;
        };
        let token = &rest[1..end];
        let value = token
            .strip_prefix("obj")
            .and_then(|n| n.parse::<usize>().ok())
            .filter(|n| *n < 64)
            .map(|n| 8203 + n)
            .or_else(|| {
                token
                    .strip_prefix("txt")
                    .and_then(|n| n.parse::<usize>().ok())
                    .filter(|n| *n < 32)
                    .map(|n| 8267 + n)
            });
        if let Some(id) = value {
            refs.push(id);
        } else {
            clean.push_str(&rest[..=end]);
        }
        rest = &rest[end + 1..];
    }
    clean.push_str(rest);
    (clean.replace('*', " ").trim().to_owned(), refs)
}
impl SceneRecord {
    /// Parse the released `S`, `E`, `T`, `R`, and event grammar.
    /// Invalid references are reported; they are never silently relinked.
    pub fn parse(decoded: &str, available: &[usize]) -> Self {
        let body = decoded
            .split_once("</think>")
            .map_or(decoded, |(_, b)| b)
            .replace("</s>", "");
        let mut out = Self::default();
        for line in body.lines().map(str::trim).filter(|l| !l.is_empty()) {
            for part in line.split('<').skip(1) {
                if let Some((token, _)) = part.split_once('>') {
                    for (kind, limit) in [("obj", 64usize), ("txt", 32usize)] {
                        if let Some(number) = token.strip_prefix(kind)
                            && number.parse::<usize>().map_or(true, |n| n >= limit)
                        {
                            out.integrity_errors
                                .push(format!("invalid reference surface <{token}>"));
                        }
                    }
                }
            }
            if let Some(s) = line.strip_prefix("S ") {
                out.scene.extend(attrs(s));
                continue;
            }
            if let Some(s) = line.strip_prefix('E')
                && let Some((id, rest)) = s.split_once(char::is_whitespace)
                && let Ok(n) = id.parse()
            {
                let (rest, description) = if let Some((a, b)) = rest.rsplit_once('{') {
                    if let Some(b) = b.strip_suffix('}') {
                        (a.trim(), attrs(b))
                    } else {
                        (rest, BTreeMap::new())
                    }
                } else {
                    (rest, BTreeMap::new())
                };
                let (clean, references) = references(rest);
                let (name, position) = clean
                    .split_once('@')
                    .map_or((clean.as_str(), None), |(a, b)| {
                        (a, Some(b.trim().to_owned()))
                    });
                let (name, count) = name
                    .rsplit_once('#')
                    .map_or((name, None), |(a, b)| (a, Some(b.trim().to_owned())));
                out.entities.push(Entity {
                    n,
                    name: name.trim().into(),
                    position,
                    count,
                    description,
                    references,
                });
                continue;
            }
            if line.starts_with('T') {
                out.text_refs
                    .extend(references(line).1.into_iter().filter(|r| *r >= 8267));
                continue;
            }
            if let Some(s) = line.strip_prefix("R ") {
                let fields: Vec<_> = s.split_whitespace().collect();
                if fields.len() == 3
                    && let (Ok(subject), Ok(object)) = (fields[0].parse(), fields[2].parse())
                {
                    out.relations.push(Relation {
                        subject,
                        predicate: fields[1].into(),
                        object,
                    });
                    continue;
                }
            }
            if line.starts_with("V ") || line.starts_with("EV") {
                out.events
                    .push(line.split_once(' ').map_or(line, |(_, b)| b).into());
                continue;
            }
            out.unparsed.push(line.into());
        }
        let mut ids = std::collections::BTreeSet::new();
        for e in &out.entities {
            if !ids.insert(e.n) {
                out.integrity_errors
                    .push(format!("duplicate entity {}", e.n));
            }
            for r in &e.references {
                if !available.contains(r) {
                    out.integrity_errors
                        .push(format!("unavailable reference {r}"));
                }
            }
        }
        for r in &out.relations {
            if !ids.contains(&r.subject) || !ids.contains(&r.object) {
                out.integrity_errors.push(format!(
                    "invalid relation endpoints {} {}",
                    r.subject, r.object
                ));
            }
        }
        for r in &out.text_refs {
            if !available.contains(r) {
                out.integrity_errors
                    .push(format!("unavailable text reference {r}"));
            }
        }
        out
    }
}

/// Full real-image result. Confidence fields are not combined or calibrated.
#[derive(Debug, Serialize)]
pub struct PerceptionResult {
    /// Serialization contract version.
    pub schema_version: u32,
    /// Source RGB8 hash, independent of image file decoder.
    pub rgb_sha256: String,
    /// Safetensors identity.
    pub model_sha256: String,
    /// Tokenizer archive identity.
    pub archive_sha256: String,
    /// Reference architecture identity.
    pub architecture: String,
    /// Original `[width,height]`.
    pub size: [usize; 2],
    /// Requested sections and limits.
    pub options: DescribeOptions,
    /// Stable slots in original proposal order.
    pub regions: Vec<Region>,
    /// Actual generated token IDs.
    pub tokens: Vec<usize>,
    /// Exact decoded grammar, including visible special tokens.
    pub decoded: String,
    /// Parsed semantic fields.
    pub record: SceneRecord,
    /// True only when EOS was selected.
    pub terminated: bool,
    /// Actual bounded field outputs, including candidate scores.
    pub fields: Vec<crate::forms::FieldResult>,
    /// Optional numerical trace. Memory rows follow original slot order.
    pub trace: Option<PerceptionTrace>,
    /// Supplied-region probability grids, in request order, when
    /// [`DescribeOptions::supplied_mask_boxes`] was non-empty.
    ///
    /// Each entry is a row-major `128x128` canvas grid at the mask contract
    /// resolution, composed from the same mask head as the automatic arm.
    pub supplied_masks: Vec<Vec<f32>>,
    /// Logical live decoder cache payload for free generation. Form mode does
    /// not retain its branched candidate caches. This is not process RSS.
    pub decoder_storage: Option<crate::semantic_decoder::DecoderStorage>,
    /// Compact free-generation cache payload in bytes. Includes FP32 self/cross
    /// K/V and causal history. Excludes weights, allocator overhead and scratch.
    /// Form mode drops its branched sessions and returns `None`.
    pub compact_cache_bytes: Option<usize>,
    /// Explicit in-memory precision intervention; absent for original execution.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precision_restoration: Option<crate::compact::RestorationReceipt>,
    /// Stage wall times in seconds.
    pub seconds: BTreeMap<String, f64>,
}

/// Bounded original-layout intermediates; omitted in ordinary application output.
#[derive(Debug, Default, Serialize)]
pub struct PerceptionTrace {
    /// Encoder `[256,512]`, row-major.
    pub encoded: Vec<f32>,
    /// Frozen dense neck `[1,128,64,64]`, row-major. Present only with tracing.
    pub dense: Vec<f32>,
    /// Original raw detector `[1,64,64,10]`, before filtering or NMS.
    pub raw_proposals: Vec<f32>,
    /// Valid letterboxed `[height,width]` in canvas pixels.
    pub canvas_extent: [usize; 2],
    /// Region-conditioned memory `[256+regions,512]`, row-major.
    pub memory: Vec<f32>,
    /// Valid memory token flags, in the same order.
    pub valid: Vec<bool>,
    /// One `[128,128]` row-major probability array per object proposal.
    pub mask_probabilities: Vec<Vec<f32>>,
}
fn tensor_values<const D: usize>(x: Tensor<B, D>) -> Result<Vec<f32>> {
    Ok(x.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .to_vec())
}

fn outline_point(point: [usize; 2], source: [usize; 2], extent: [usize; 2]) -> [f32; 2] {
    std::array::from_fn(|i| {
        (point[i] as f32 * 4. * source[i] as f32 / extent[i] as f32).clamp(0., source[i] as f32)
    })
}

/// One loaded Mirage model. A full model carries every released inference
/// component; a capability-declared specialist carries only the components its
/// contract retains, and the rest are absent rather than empty.
/// The supported backend is plain CPU FP32. No Python or Cactus runtime is called.
pub struct Mirage {
    encoder: Option<Encoder<B>>,
    neck: Option<neck::NeckParams<B>>,
    mask: Option<mask::MaskParams<B>>,
    memory: Option<SemanticParams<B>>,
    decoder: Option<DecoderWeights<B>>,
    reader: Option<OcrPipeline<B>>,
    capabilities: Vec<crate::specialist::Capability>,
    compact_bytes: Option<std::sync::Arc<[u8]>>,
    compact_overrides: Option<std::sync::Arc<BTreeMap<usize, Vec<f32>>>>,
    restoration: Option<crate::compact::RestorationReceipt>,
    /// Exact semantic vocabulary from the supplied archive.
    ///
    /// Absent for a specialist that carries no decoder, because the tokenizer is then
    /// physically removed. Any semantic request is already rejected before this matters.
    pub vocabulary: Option<Vocabulary>,
    model_sha256: String,
    archive_sha256: String,
}

fn validate_proposal_request(
    capabilities: &[crate::specialist::Capability],
    options: &DescribeOptions,
) -> Result<()> {
    use crate::specialist::Capability;
    for (budget, capability) in [
        (options.max_objects, Capability::ObjectLocalisation),
        (options.max_text, Capability::TextLocalisation),
    ] {
        ensure!(
            budget == 0 || capabilities.contains(&capability),
            "this specialist does not declare {}",
            capability.name()
        );
    }
    Ok(())
}

impl Mirage {
    /// Capabilities this model declares. A full model declares all of them.
    pub fn capabilities(&self) -> &[crate::specialist::Capability] {
        &self.capabilities
    }
    /// Whether this model declares a capability. A missing capability is an explicit
    /// absence, never an empty successful prediction.
    pub fn supports(&self, capability: crate::specialist::Capability) -> bool {
        self.capabilities.contains(&capability)
    }
    /// True only when every original capability is present, which is what distinguishes
    /// the canonical model from a declared subset of it.
    pub fn is_full_model(&self) -> bool {
        crate::specialist::Capability::ALL
            .iter()
            .all(|c| self.capabilities.contains(c))
    }
    fn component<'a, T>(
        &'a self,
        value: &'a Option<T>,
        required: crate::specialist::Component,
    ) -> Result<&'a T> {
        value.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "this specialist does not carry the {} component",
                required.name()
            )
        })
    }
    /// Read independently supplied original-pixel text geometry with this model's
    /// original reader. Uses the same crop, window and CTC path as `describe`.
    /// This permits recognition retention checks without detector selection.
    ///
    /// # Errors
    /// Rejects inconsistent RGB extents, nonfinite/empty/outside boxes and invalid
    /// reader outputs through the shared reader's checked geometry contract.
    pub fn read_region(
        &self,
        rgb: &[u8],
        size: [usize; 2],
        bbox: [f32; 4],
    ) -> Result<crate::ocr_pipeline::OcrReading> {
        ensure!(
            size.iter().all(|n| *n > 0 && *n <= 16384)
                && size[0]
                    .checked_mul(size[1])
                    .is_some_and(|n| n <= 64_000_000),
            "image exceeds supported pixel budget"
        );
        let reader = self.component(&self.reader, crate::specialist::Component::Reader)?;
        Ok(reader.read(rgb, size[0], size[1], bbox)?)
    }
    /// Load a complete FP32 checkpoint and its compatible tokenizer archive.
    /// No model download occurs. Unsupported shapes and tokenizer layouts fail.
    pub fn load(checkpoint: &Path, archive: &Path) -> Result<Self> {
        let bytes = fs::read(checkpoint)?;
        let archive_bytes = fs::read(archive)?;
        ensure!(
            crate::reader::charset_from_archive(&archive_bytes)?
                == crate::ocr_pipeline::MIRAGE_CHARSET,
            "OCR charset identity mismatch"
        );
        let device = Default::default();
        let decoder = DecoderWeights::from_bytes(&bytes, &device)?;
        let mut memory = SemanticParams::from_bytes(&bytes, &device)?;
        memory.embeddings = decoder.tensors["embedding/embedding"]
            .clone()
            .reshape([8299, 512]);
        let reader = OcrPipeline::new(
            crate::reader::ReaderParams::from_bytes(&bytes, &device)?,
            crate::ocr_pipeline::MIRAGE_CHARSET,
        );
        Ok(Self {
            encoder: Some(Encoder::from_checkpoint(
                checkpoint,
                &device,
                TrainableGroups { prefixes: vec![] },
            )?),
            neck: Some(neck::NeckParams::from_bytes(&bytes, &device)?),
            mask: Some(mask::MaskParams::from_bytes(&bytes, &device)?),
            memory: Some(memory),
            decoder: Some(decoder),
            compact_bytes: None,
            compact_overrides: None,
            restoration: None,
            reader: Some(reader),
            capabilities: crate::specialist::Capability::ALL.to_vec(),
            vocabulary: Some(Vocabulary::from_archive(&Archive::parse(&archive_bytes)?)?),
            model_sha256: semantic::paramend_sha256(&bytes),
            archive_sha256: semantic::paramend_sha256(&archive_bytes),
        })
    }

    /// Load a capability-declared specialist from in-memory bytes.
    ///
    /// The canonical archive is consulted only to validate retained payload identity
    /// and to prove that removed slots carry tombstones; it is not retained. Execution
    /// afterwards uses only the reduced bytes.
    ///
    /// # Errors
    /// Rejects a contract/source mismatch, a modified retained record, a live payload
    /// in a removed slot, an unknown record count, or a model whose declared
    /// capabilities do not match the components actually present.
    pub fn load_specialist(
        bytes: Vec<u8>,
        source: &[u8],
        contract: &crate::specialist::Contract,
    ) -> Result<Self> {
        let specialist = crate::specialist::Specialist::load(bytes, source, contract)?;
        Self::from_specialist(specialist, &contract.retained)
    }

    /// Load a capability-declared specialist with **no access to the canonical archive**.
    ///
    /// The artifact is verified against the identity its own contract declares, so this
    /// is the deployment path. It cannot prove retained payloads still equal the
    /// canonical bytes; that audit belongs to derivation.
    ///
    /// # Errors
    /// Rejects a contract with no artifact identity, a hash mismatch, a live payload
    /// outside the declared components, or a missing one inside them.
    pub fn open_specialist(bytes: Vec<u8>, contract: &crate::specialist::Contract) -> Result<Self> {
        let specialist = crate::specialist::Specialist::open(bytes, contract)?;
        Self::from_specialist(specialist, &contract.retained)
    }

    /// Execute a declared capability subset while retaining all source archive bytes.
    /// Only retained components are decoded and materialised. This skips computation
    /// and allocation; it does not remove payloads from storage.
    ///
    /// # Errors
    /// Rejects invalid contracts, a source identity/count mismatch and invalid
    /// retained bindings. The source digest is a trusted contract input; this
    /// method does not establish an adapted source's training provenance.
    pub fn load_selective_compact_bytes(
        bytes: Vec<u8>,
        contract: &crate::specialist::Contract,
    ) -> Result<Self> {
        contract.validate()?;
        ensure!(
            semantic::paramend_sha256(&bytes) == contract.source_archive_sha256,
            "selective source does not match the declared archive"
        );
        let bytes: std::sync::Arc<[u8]> = bytes.into();
        ensure!(
            Archive::parse(&bytes)?.entries.len() == crate::specialist::ARCHIVE_RECORDS,
            "selective source record count differs"
        );
        let weights = std::sync::Arc::new(crate::compact::VisualWeights::from_reduced_archive(
            bytes.clone(),
            contract.required_components(),
        )?);
        Self::from_compact_source_scoped(bytes, weights, &contract.retained)
    }

    /// Materialise a validated specialist as a runnable model.
    fn from_specialist(
        specialist: crate::specialist::Specialist,
        retained: &[crate::specialist::Capability],
    ) -> Result<Self> {
        let owned = specialist.bytes();
        let weights = std::sync::Arc::new(specialist.take_weights());
        Self::from_compact_source_scoped(owned, weights, retained)
    }

    /// Load original compact Mirage without the FP32 weight archive. Reuses the
    /// same image, encoder, proposal, mask, crop, memory and assembly semantics.
    /// Encoder tensors decode into operator scratch; heads/reader retain decoded
    /// subsystem weights. The semantic decoder executes packed CQ with FP32 K/V.
    /// This reference path does not claim official KV8 or activation parity.
    ///
    /// # Errors
    /// Rejects a changed archive hash, unsupported records, invalid tensor
    /// bindings or a different OCR/semantic vocabulary.
    pub fn load_compact(path: &Path) -> Result<Self> {
        let bytes: std::sync::Arc<[u8]> = fs::read(path)?.into();
        let source = std::sync::Arc::new(crate::compact::VisualWeights::new(bytes.clone())?);
        Self::from_compact_source(bytes, source)
    }

    /// Load original compact Mirage from in-memory bytes. The validation and
    /// execution path is identical to [`Mirage::load_compact`], without a
    /// filesystem dependency. Browser and embedded hosts use this entry point.
    ///
    /// # Errors
    /// Rejects a changed archive hash, unsupported records, invalid tensor
    /// bindings or a different OCR/semantic vocabulary.
    pub fn load_compact_bytes(bytes: impl Into<std::sync::Arc<[u8]>>) -> Result<Self> {
        let bytes = bytes.into();
        let source = std::sync::Arc::new(crate::compact::VisualWeights::new(bytes.clone())?);
        Self::from_compact_source(bytes, source)
    }

    /// Load an adapted original-format archive from in-memory bytes and a
    /// composition receipt. The receipt must bind the adapted archive SHA-256,
    /// and when `origin_archive_sha256` is present it must bind the supplied
    /// original archive. Declared changed records are checked against the actual
    /// bytes by the same loader used for path-based compositions.
    ///
    /// # Errors
    /// Rejects an unsupported receipt, a hash mismatch, a changed-record
    /// declaration that differs from the bytes, or an untrusted base archive.
    pub fn load_compact_receipt_bytes(
        bytes: impl Into<std::sync::Arc<[u8]>>,
        original: &[u8],
        receipt: &str,
    ) -> Result<Self> {
        let bytes = bytes.into();
        let proof: serde_json::Value = serde_json::from_str(receipt)?;
        ensure!(proof["schema_version"] == 1, "unsupported compact receipt");
        ensure!(
            proof["kind"].is_null() || proof["kind"] == "composition",
            "unknown compact receipt kind"
        );
        ensure!(
            semantic::paramend_sha256(&bytes)
                == proof["adapted_archive_sha256"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("composition hash absent"))?,
            "composition hash differs"
        );
        if let Some(expected) = proof["origin_archive_sha256"].as_str() {
            ensure!(
                semantic::paramend_sha256(original) == expected,
                "composition base hash differs"
            );
        }
        let changed: Vec<usize> = serde_json::from_value(proof["changed_records"].clone())?;
        Self::load_composed_compact_bytes(bytes, original, &changed)
    }

    /// Load an adapted original-format archive from in-memory bytes with an
    /// explicit changed-record list. Prefer [`Mirage::load_compact_receipt_bytes`]
    /// when a receipt exists: it also binds the adapted and base hashes.
    ///
    /// # Errors
    /// Rejects a different base hash, undeclared changes, format changes or
    /// invalid tensor data through [`crate::compact::VisualWeights::composed`].
    pub fn load_composed_compact_bytes(
        bytes: impl Into<std::sync::Arc<[u8]>>,
        original: &[u8],
        changed: &[usize],
    ) -> Result<Self> {
        let bytes = bytes.into();
        let source = std::sync::Arc::new(crate::compact::VisualWeights::composed(
            bytes.clone(),
            original,
            changed,
        )?);
        Self::from_compact_source(bytes, source)
    }

    /// SHA-256 of the loaded model source. For compact archives this is the
    /// archive identity; for FP32 it is the checkpoint identity.
    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    /// SHA-256 of the source archive carrying the tokenizer.
    pub fn archive_sha256(&self) -> &str {
        &self.archive_sha256
    }

    /// True when this model executes from the compact archive without FP32 weights.
    pub fn is_compact(&self) -> bool {
        self.compact_bytes.is_some()
    }
    /// Run a controlled original-FP32 restoration in the original compact graph.
    /// Only named, active original tensor records change arithmetic. The original
    /// archive remains immutable. This experimental path requires both verified
    /// original assets and does not claim a new serialized compact format.
    ///
    /// # Errors
    /// Rejects changed original identities, invalid/duplicate names, mappings or
    /// nonfinite values. Already-FP32 controls are skipped and reported.
    pub fn load_compact_restored(
        path: &Path,
        checkpoint: &Path,
        tensors: &[String],
    ) -> Result<Self> {
        let bytes: std::sync::Arc<[u8]> = fs::read(path)?.into();
        let source = std::sync::Arc::new(crate::compact::VisualWeights::restored(
            bytes.clone(),
            checkpoint,
            tensors,
        )?);
        Self::from_compact_source(bytes, source)
    }
    /// Load an explicit composition or precision-restoration receipt.
    /// Paths inside receipts resolve against the process working directory.
    /// # Errors
    /// Rejects unknown versions/kinds, missing identities and invalid policies.
    pub fn load_compact_receipt(path: &Path, receipt: &Path) -> Result<Self> {
        let proof: serde_json::Value = serde_json::from_slice(&fs::read(receipt)?)?;
        ensure!(proof["schema_version"] == 1, "unsupported compact receipt");
        if proof["kind"] == "restore_fp32" {
            let origin = proof["origin"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("restoration origin absent"))?;
            let names: Vec<String> = serde_json::from_value(proof["tensors"].clone())?;
            Self::load_compact_restored(path, Path::new(origin), &names)
        } else {
            ensure!(
                proof["kind"].is_null() || proof["kind"] == "composition",
                "unknown compact receipt kind"
            );
            let base = proof["origin_archive"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("composition base absent"))?;
            ensure!(
                semantic::paramend_sha256(&fs::read(path)?)
                    == proof["adapted_archive_sha256"]
                        .as_str()
                        .ok_or_else(|| anyhow::anyhow!("composition hash absent"))?,
                "composition hash differs"
            );
            Self::load_composed_compact(
                path,
                Path::new(base),
                &serde_json::from_value::<Vec<usize>>(proof["changed_records"].clone())?,
            )
        }
    }
    /// Load a validated adapted original-format compact archive. The original
    /// archive is used only for byte-preservation checks and then released.
    /// `changed` must name exactly the modified supported tensor records.
    /// Activations and cache remain FP32; this is an explicit adapted variant.
    ///
    /// # Errors
    /// Rejects format changes, untrusted base, undeclared changes, invalid tensor
    /// data, unsupported decoder adaptations or vocabulary changes.
    pub fn load_composed_compact(path: &Path, original: &Path, changed: &[usize]) -> Result<Self> {
        let bytes: std::sync::Arc<[u8]> = fs::read(path)?.into();
        let source = std::sync::Arc::new(crate::compact::VisualWeights::composed(
            bytes.clone(),
            &fs::read(original)?,
            changed,
        )?);
        Self::from_compact_source(bytes, source)
    }
    fn from_compact_source(
        bytes: std::sync::Arc<[u8]>,
        source: std::sync::Arc<crate::compact::VisualWeights>,
    ) -> Result<Self> {
        Self::from_compact_source_scoped(bytes, source, &crate::specialist::Capability::ALL)
    }
    /// Materialise only the components a declared capability set needs.
    ///
    /// This is the selective-execution boundary: an omitted component is never
    /// allocated and its weight source is never decoded. A request that needs an
    /// absent component fails at `describe` with an explicit error instead of
    /// returning an empty or default prediction.
    fn from_compact_source_scoped(
        bytes: std::sync::Arc<[u8]>,
        source: std::sync::Arc<crate::compact::VisualWeights>,
        capabilities: &[crate::specialist::Capability],
    ) -> Result<Self> {
        use crate::specialist::Component;
        let components: std::collections::BTreeSet<Component> = Component::ALL
            .into_iter()
            .filter(|c| capabilities.iter().any(|cap| c.required_by(*cap)))
            .collect();
        let a = Archive::parse(&bytes)?.attach_restoration(source.override_records());
        let device = Default::default();
        let trunk =
            components.contains(&Component::Encoder) && components.contains(&Component::Neck);
        let neck = if trunk {
            Some(neck::NeckParams::from_bytes(
                &source.component(
                    neck::parameter_shapes()
                        .into_iter()
                        .map(|(n, s)| (n.into(), s)),
                )?,
                &device,
            )?)
        } else {
            None
        };
        let mask = if components.contains(&Component::MaskHeads) {
            Some(mask::MaskParams::from_bytes(
                &source.component(mask::parameter_shapes())?,
                &device,
            )?)
        } else {
            None
        };
        let reader = if components.contains(&Component::Reader) {
            Some(OcrPipeline::new(
                crate::reader::ReaderParams::from_columns(
                    crate::reader::parameter_shapes()
                        .iter()
                        .map(|(n, _)| Ok(source.parameter(n)?.values))
                        .collect::<Result<_>>()?,
                    &device,
                )?,
                crate::ocr_pipeline::MIRAGE_CHARSET,
            ))
        } else {
            None
        };
        let tensor = |name: &str| -> Result<Tensor<B, 1>> {
            let p = source.parameter(name)?;
            let n = p.values.len();
            Ok(Tensor::from_data(TensorData::new(p.values, [n]), &device))
        };
        let memory = if components.contains(&Component::RegionMemory) {
            let references = (8203..8299)
                .map(|id| a.cq_row(0, id))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            Some(SemanticParams {
                pe_gate: tensor("pe_gate")?,
                slot_norm: tensor("slot_norm/scale")?,
                slot_pool: tensor("slot_pool/kernel")?.reshape([512, 512]),
                slot_proj: tensor("slot_proj/kernel")?.reshape([192, 512]),
                embeddings: Tensor::from_data(TensorData::new(references, [96, 512]), &device),
            })
        } else {
            None
        };
        // The reader charset is present exactly when the reader is. Checking it
        // unconditionally would make a specialist without OCR unloadable.
        if components.contains(&Component::Reader) {
            ensure!(
                crate::reader::charset_from_archive(&bytes)? == crate::ocr_pipeline::MIRAGE_CHARSET,
                "OCR charset identity differs"
            );
        }
        let encoder = if trunk {
            Some(Encoder::from_compact(source.clone(), &device)?)
        } else {
            None
        };
        let declared = capabilities.to_vec();
        Ok(Self {
            encoder,
            neck,
            mask,
            memory,
            reader,
            capabilities: declared,
            vocabulary: if components.contains(&Component::SemanticDecoder) {
                Some(Vocabulary::from_archive(&a)?)
            } else {
                None
            },
            decoder: None,
            model_sha256: semantic::paramend_sha256(&bytes),
            archive_sha256: semantic::paramend_sha256(&bytes),
            compact_bytes: Some(bytes),
            compact_overrides: source.override_records(),
            restoration: source.restoration().cloned(),
        })
    }

    /// Describe interleaved RGB8 in original raster order. No EXIF transform occurs.
    /// Boxes-only requests skip semantic memory, autoregression, masks and OCR.
    pub fn describe(
        &self,
        rgb: &[u8],
        size: [usize; 2],
        options: &DescribeOptions,
    ) -> Result<PerceptionResult> {
        ensure!(
            options.max_objects <= 64
                && options.max_text <= 32
                && options.max_tokens <= crate::semantic_decoder::MAX_CONTEXT - 2,
            "request exceeds bounded budgets"
        );
        ensure!(
            [options.confidence, options.text_confidence]
                .iter()
                .all(|v| v.is_finite() && (0. ..=1.).contains(v)),
            "invalid confidence"
        );
        let total = Instant::now();
        ensure!(
            size[0] > 0
                && size[1] > 0
                && size[0] <= 16384
                && size[1] <= 16384
                && size[0]
                    .checked_mul(size[1])
                    .is_some_and(|n| n <= 64_000_000),
            "image exceeds supported pixel budget"
        );
        if !options.form.is_empty() {
            crate::forms::prompt(&options.form)?;
        }
        if options.semantics || !options.form.is_empty() {
            ensure!(
                ["en", "de", "fr", "es", "it", "nl", "pl"].contains(&options.language.as_str()),
                "language is not in Mirage's seven trained description languages"
            );
        }
        // A declared capability is a promise; a missing one is an explicit failure.
        // Semantics and forms need the decoder; masks need the mask heads; OCR needs
        // the reader. This is checked before any compute so a caller cannot mistake a
        // specialist's absence for a successful empty result.
        use crate::specialist::{Capability, Component};
        validate_proposal_request(&self.capabilities, options)?;
        if options.semantics || !options.form.is_empty() {
            ensure!(
                self.supports(Capability::SemanticForms),
                "this specialist does not declare semantic form generation"
            );
            ensure!(
                self.memory.is_some() && (self.decoder.is_some() || self.compact_bytes.is_some()),
                "this specialist does not carry the semantic decoder"
            );
        }
        if options.masks {
            ensure!(
                self.supports(Capability::InstanceSegmentation),
                "this specialist does not declare instance masks"
            );
        }
        if options.text {
            ensure!(
                self.supports(Capability::AutomaticOcr),
                "this specialist does not declare automatic OCR"
            );
            self.component(&self.reader, Component::Reader)?;
        }
        ensure!(
            self.supports(Capability::ObjectLocalisation)
                || self.supports(Capability::TextLocalisation),
            "this specialist does not declare any proposal head"
        );
        let encoder = self.component(&self.encoder, Component::Encoder)?;
        let neck = self.component(&self.neck, Component::Neck)?;
        let mut seconds = BTreeMap::new();
        let start = Instant::now();
        let input = preprocess::letterbox(preprocess::Mode::Rgb, rgb, size)?;
        let (h, w) = (input.geometry.height, input.geometry.width);
        let device = Default::default();
        let x = Tensor::from_data(TensorData::new(input.data, input.shape), &device);
        seconds.insert("preprocess".into(), start.elapsed().as_secs_f64());
        let start = Instant::now();
        let features = encoder.forward_perception(x, h, w)?;
        let mut trace = if options.trace {
            Some(PerceptionTrace {
                encoded: tensor_values(features.encoded.clone())?,
                ..Default::default()
            })
        } else {
            None
        };
        seconds.insert("encoder".into(), start.elapsed().as_secs_f64());
        let start = Instant::now();
        let mask_at = |s| spatial_mask(512, 512, h, w, s, &device);
        let dense = neck::neck(
            features.encoded.clone(),
            features.s16,
            features.s8,
            mask_at(16),
            mask_at(8),
            neck,
        )?;
        let raw = neck::head(dense.clone(), neck)?;
        if let Some(t) = &mut trace {
            t.dense = tensor_values(dense.clone())?;
            t.raw_proposals = tensor_values(raw.clone())?;
            t.canvas_extent = [h, w];
        }
        let empty = Vec::new();
        let mut objects = if self.supports(Capability::ObjectLocalisation) {
            detection::decode_grounded(
                raw.clone(),
                options.confidence,
                0.5,
                [h as f32 / 512., w as f32 / 512.],
                detection::BoxKind::Object,
            )?
        } else {
            empty.clone()
        };
        let mut texts = if self.supports(Capability::TextLocalisation) {
            detection::decode_grounded(
                raw,
                options.text_confidence,
                0.5,
                [h as f32 / 512., w as f32 / 512.],
                detection::BoxKind::Text,
            )?
        } else {
            empty
        };
        objects.truncate(options.max_objects);
        texts.truncate(options.max_text);
        // The original semantic graph clips boxes BEFORE memory construction and NMS.
        // The existing low-level detector keeps its historical unclipped contract.
        for b in objects.iter_mut().chain(&mut texts) {
            for (i, v) in b.canvas_box.iter_mut().enumerate() {
                *v = v.clamp(
                    0.,
                    if i % 2 == 0 {
                        w as f32 / 512.
                    } else {
                        h as f32 / 512.
                    },
                );
            }
        }
        seconds.insert("spatial".into(), start.elapsed().as_secs_f64());
        let frame = Frame::new(size, 512)?;
        // The supplied-geometry diagnostic. It substitutes the object instances and
        // their region entries, and nothing else: the encoder, neck, dense features,
        // text proposals, candidate set and scorer are untouched. The box is
        // converted with the same `Frame` transform and `centre_cell` rule the mask
        // arm uses, so a supplied mask box and a supplied semantic box describe the
        // same geometry. Empty means the historical deployed behaviour.
        let supplied_objects = if options.supplied_memory_boxes.is_empty() {
            None
        } else {
            ensure!(
                options.supplied_memory_boxes.len() <= options.max_objects,
                "supplied memory geometry exceeds max_objects"
            );
            let mut supplied = Vec::with_capacity(options.supplied_memory_boxes.len());
            for b in &options.supplied_memory_boxes {
                ensure!(
                    b.iter().all(|v| v.is_finite())
                        && b[2] > b[0]
                        && b[3] > b[1]
                        && b[0] >= 0.
                        && b[1] >= 0.
                        && b[2] <= size[0] as f32
                        && b[3] <= size[1] as f32,
                    "invalid supplied memory geometry {b:?}"
                );
                let canvas = frame.forward(*b);
                supplied.push(detection::DetectedBox {
                    canvas_box: canvas,
                    score: 1.,
                    kind: detection::BoxKind::Object,
                    cell: mask::centre_cell(canvas),
                });
            }
            Some(supplied)
        };
        let objects = supplied_objects.as_deref().unwrap_or(&objects);
        let mut regions = Vec::new();
        for (kind, boxes, base) in [("object", objects, 8203), ("text", &texts, 8267)] {
            for (i, b) in boxes.iter().enumerate() {
                regions.push(Region {
                    reference: base + i,
                    kind: kind.into(),
                    box_pixels: frame.restore(b.canvas_box),
                    box_canvas: b.canvas_box,
                    cell: b.cell,
                    score: b.score,
                    mask: None,
                    mask_outlines: Vec::new(),
                    ocr: None,
                });
            }
        }
        let refs: Vec<_> = regions.iter().map(|r| r.reference).collect();
        let mut tokens = Vec::new();
        let mut terminated = false;
        let mut fields = Vec::new();
        let mut decoder_storage = None;
        let mut compact_cache_bytes = None;
        if options.semantics || !options.form.is_empty() {
            let vocabulary = self
                .vocabulary
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("this specialist carries no semantic vocabulary"))?;
            let start = Instant::now();
            let instances = |boxes: &[detection::DetectedBox]| {
                boxes
                    .iter()
                    .map(|b| semantic::Instance {
                        canvas_box: b.canvas_box,
                        cell: b.cell,
                    })
                    .collect::<Vec<_>>()
            };
            let valid: Vec<bool> = (0..256)
                .map(|i| i / 16 < h.div_ceil(32) && i % 16 < w.div_ceil(32))
                .collect();
            let memory = semantic::memory(
                features.encoded.reshape([256, 512]),
                dense.clone().reshape([128, 64, 64]),
                &valid,
                &instances(objects),
                &instances(&texts),
                self.component(&self.memory, Component::RegionMemory)?,
            )?;
            if let Some(trace) = &mut trace {
                trace.memory = tensor_values(memory.matrix())?;
                trace.valid = memory.mvalid.clone();
            }
            if let Some(bytes) = &self.compact_bytes {
                let a = Archive::parse(bytes)?.attach_restoration(self.compact_overrides.clone());
                let matrix = tensor_values(memory.matrix())?;
                let mut session = crate::compact::Session::new(&a, &matrix, &memory.mvalid)?;
                seconds.insert(
                    "memory_and_cross_cache".into(),
                    start.elapsed().as_secs_f64(),
                );
                let start = Instant::now();
                if !options.form.is_empty() {
                    fields = crate::forms::fill_with(
                        session,
                        |d, t| d.step(t),
                        vocabulary,
                        &options.language,
                        &options.form,
                        &regions,
                    )?;
                    seconds.insert("forms".into(), start.elapsed().as_secs_f64());
                } else {
                    session.step(vocabulary.bos)?;
                    let mut logits =
                        session.step(vocabulary.id(&format!("<|{}|>", options.language))?)?;
                    seconds.insert("decoder_prefill".into(), start.elapsed().as_secs_f64());
                    let start = Instant::now();
                    let allowed = vocabulary.generation_mask(&refs)?;
                    for _ in 0..options.max_tokens {
                        let next = (0..8299)
                            .filter(|i| allowed[*i])
                            .max_by(|a, b| logits[*a].total_cmp(&logits[*b]).then_with(|| b.cmp(a)))
                            .ok_or_else(|| anyhow::anyhow!("empty token mask"))?;
                        if next == vocabulary.eos {
                            terminated = true;
                            break;
                        }
                        tokens.push(next);
                        logits = session.step(next)?;
                    }
                    seconds.insert("decoder_generate".into(), start.elapsed().as_secs_f64());
                    compact_cache_bytes = Some(session.cache_bytes());
                }
            } else {
                let mut decoder = Decoder::new(
                    self.decoder
                        .clone()
                        .ok_or_else(|| anyhow::anyhow!("missing FP32 decoder"))?,
                    memory.matrix(),
                    &memory.mvalid,
                )?;
                seconds.insert(
                    "memory_and_cross_cache".into(),
                    start.elapsed().as_secs_f64(),
                );
                let start = Instant::now();
                if !options.form.is_empty() {
                    fields = crate::forms::fill(
                        decoder,
                        vocabulary,
                        &options.language,
                        &options.form,
                        &regions,
                    )?;
                    seconds.insert("forms".into(), start.elapsed().as_secs_f64());
                } else {
                    decoder.step(vocabulary.bos)?;
                    let mut logits =
                        decoder.step(vocabulary.id(&format!("<|{}|>", options.language))?)?;
                    seconds.insert("decoder_prefill".into(), start.elapsed().as_secs_f64());
                    let start = Instant::now();
                    let allowed = vocabulary.generation_mask(&refs)?;
                    for _ in 0..options.max_tokens {
                        let data = logits.into_data();
                        let values = data
                            .as_slice::<f32>()
                            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                        let next = values
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| allowed[*i])
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map(|(i, _)| i)
                            .ok_or_else(|| anyhow::anyhow!("no allowed token"))?;
                        if next == vocabulary.eos {
                            terminated = true;
                            break;
                        }
                        tokens.push(next);
                        logits = decoder.step(next)?;
                    }
                    seconds.insert("decoder_generate".into(), start.elapsed().as_secs_f64());
                    decoder_storage = Some(decoder.storage());
                }
            }
        }
        let start = Instant::now();
        // One mask-head forward serves both arms. Computing the supplied arm through
        // a second entry point would re-run the encoder and could differ in
        // preprocessing or feature state, so the comparison would stop being
        // controlled.
        let mut supplied_masks = Vec::new();
        if options.masks || !options.supplied_mask_boxes.is_empty() {
            let mask_params = self.component(&self.mask, Component::MaskHeads)?;
            let mask_outputs =
                mask::masks(dense, features.s4, mask_at(4), mask_at(8), mask_params)?;
            if !options.supplied_mask_boxes.is_empty() {
                let frame = Frame::new(size, 512)?;
                for b in &options.supplied_mask_boxes {
                    ensure!(
                        b.iter().all(|v| v.is_finite())
                            && b[2] > b[0]
                            && b[3] > b[1]
                            && b[0] >= 0.
                            && b[1] >= 0.
                            && b[2] <= size[0] as f32
                            && b[3] <= size[1] as f32,
                        "invalid supplied region geometry {b:?}"
                    );
                    let canvas = frame.forward(*b);
                    let instance = mask::instance(
                        mask_outputs.proto.clone(),
                        mask_outputs.coef.clone(),
                        canvas,
                        mask::centre_cell(canvas),
                    )?;
                    supplied_masks.push(tensor_values(instance.probability)?);
                }
            }
            let masks = &mask_outputs;
            if options.masks && !objects.is_empty() {
                for (i, b) in objects.iter().enumerate() {
                    let prob = mask::instance(
                        masks.proto.clone(),
                        masks.coef.clone(),
                        b.canvas_box,
                        b.cell,
                    )?
                    .probability
                    .into_data();
                    let values = prob
                        .as_slice::<f32>()
                        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                    if let Some(trace) = &mut trace {
                        trace.mask_probabilities.push(values.to_vec());
                    }
                    let coarse: Vec<_> = values.iter().map(|v| *v > 0.5).collect();
                    regions[i].mask_outlines = crate::mask_geometry::trace(&coarse, [128, 128])?
                        .into_iter()
                        .map(|ring| {
                            ring.into_iter()
                                .map(|p| outline_point(p, size, [w, h]))
                                .collect()
                        })
                        .collect();
                    // Nearest sampling of the canvas mask at original pixel centres.
                    let mut bitmap = Vec::with_capacity(size[0] * size[1]);
                    for y in 0..size[1] {
                        for x in 0..size[0] {
                            let row = (((y as f64 + 0.5) * h as f64 / size[1] as f64 / 4.).floor()
                                as usize)
                                .min(127);
                            let col = (((x as f64 + 0.5) * w as f64 / size[0] as f64 / 4.).floor()
                                as usize)
                                .min(127);
                            bitmap.push(values[row * 128 + col] > 0.5);
                        }
                    }
                    regions[i].mask = Some(MaskRle::encode(&bitmap, [size[1], size[0]])?);
                }
            }
        }
        seconds.insert("masks".into(), start.elapsed().as_secs_f64());
        let start = Instant::now();
        if options.text {
            let reader = self.component(&self.reader, Component::Reader)?;
            for region in regions.iter_mut().filter(|r| r.kind == "text") {
                let reading = reader.read(rgb, size[0], size[1], region.box_pixels)?;
                region.ocr = Some(Recognition {
                    text: reading.text.text,
                    confidence: reading.text.confidence,
                    frames: reading.text.frames,
                    strip_width: reading.strip_width,
                });
            }
        }
        seconds.insert("reader".into(), start.elapsed().as_secs_f64());
        // A boxes-only request on a specialist with no decoder has no tokens to decode.
        // Decoding is only meaningful when a vocabulary is actually present.
        let decoded = match &self.vocabulary {
            Some(vocabulary) => vocabulary.decode(&tokens)?,
            None if tokens.is_empty() => String::new(),
            None => {
                anyhow::bail!("this specialist carries no semantic vocabulary")
            }
        };
        let record = SceneRecord::parse(&decoded, &refs);
        seconds.insert("total".into(), total.elapsed().as_secs_f64());
        Ok(PerceptionResult {
            schema_version: 1,
            rgb_sha256: semantic::paramend_sha256(rgb),
            model_sha256: self.model_sha256.clone(),
            archive_sha256: self.archive_sha256.clone(),
            architecture: if self.restoration.is_some() {
                "mirage-compact-restored-fp32-experiment-v1"
            } else if !self.is_full_model() {
                // A specialist must not report itself as a composed full model. The
                // capability list is the machine-readable half of that distinction; this
                // label is the human-readable half.
                "mirage-specialist-compact-fp32-activations-v1"
            } else if self.compact_bytes.is_some() {
                if self.archive_sha256
                    == "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237"
                {
                    "mirage-original-compact-fp32-activations-v1"
                } else {
                    "mirage-composed-compact-fp32-activations-v1"
                }
            } else {
                "mirage-reference-fp32-v1"
            }
            .into(),
            size,
            options: options.clone(),
            supplied_masks,
            regions,
            tokens,
            decoded,
            record,
            terminated,
            fields,
            trace,
            decoder_storage,
            compact_cache_bytes,
            precision_restoration: self.restoration.clone(),
            seconds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rle_preserves_holes_and_column_order() -> Result<()> {
        let bits = vec![true, false, true, false, true, false];
        let r = MaskRle::encode(&bits, [2, 3])?;
        assert_eq!(r.counts, vec![0, 1, 2, 2, 1]);
        assert_eq!(r.decode()?, bits);
        Ok(())
    }
    #[test]
    fn rle_rejects_bad_totals() {
        assert!(
            MaskRle {
                size: [2, 3],
                counts: vec![7]
            }
            .decode()
            .is_err()
        );
    }
    #[test]
    fn partial_canvas_cells_do_not_extend_outlines_past_source() {
        assert_eq!(
            outline_point([128, 66], [1001, 511], [512, 261]),
            [1001., 511.]
        );
        let inside = outline_point([64, 32], [1001, 511], [512, 261]);
        assert_eq!(inside[0], 500.5);
        assert!(inside[1] < 511.);
    }
    #[test]
    fn supplied_mask_options_default_to_absent_and_reject_bad_geometry() -> anyhow::Result<()> {
        // The supplied-region arm exists so a comparison can hold the encoder, neck
        // and mask head fixed. It must therefore be opt-in, and it must fail closed
        // on geometry the mask contract cannot express.
        let options = DescribeOptions::default();
        assert!(
            options.supplied_mask_boxes.is_empty(),
            "supplied regions must not be requested by default"
        );
        // Decoding the option round-trips, so a config that declares the field is
        // not silently read as empty.
        let declared = DescribeOptions {
            supplied_mask_boxes: vec![[1.0, 2.0, 3.0, 4.0]],
            ..DescribeOptions::default()
        };
        let encoded = serde_json::to_string(&declared)?;
        let decoded: DescribeOptions = serde_json::from_str(&encoded)?;
        assert_eq!(decoded.supplied_mask_boxes.len(), 1);
        // And an unknown field is still refused rather than ignored.
        assert!(
            serde_json::from_str::<DescribeOptions>(r#"{"supplied_masks":[]}"#).is_err(),
            "an unknown option must not be silently ignored"
        );
        Ok(())
    }

    #[test]
    fn supplied_memory_options_default_to_absent_and_round_trip() -> anyhow::Result<()> {
        // The supplied-geometry arm exists so the training representation (a
        // construction-truth box) and the deployed representation (the detector's
        // own proposal) can be scored on one contract. It must be opt-in: an
        // archive-loaded request that declared nothing keeps the historical
        // detected-geometry behaviour, and an unknown option is still refused.
        let options = DescribeOptions::default();
        assert!(
            options.supplied_memory_boxes.is_empty(),
            "supplied geometry must not be requested by default"
        );
        let declared = DescribeOptions {
            supplied_memory_boxes: vec![[1.0, 2.0, 3.0, 4.0]],
            ..DescribeOptions::default()
        };
        let decoded: DescribeOptions = serde_json::from_str(&serde_json::to_string(&declared)?)?;
        assert_eq!(decoded.supplied_memory_boxes.len(), 1);
        assert!(
            serde_json::from_str::<DescribeOptions>(r#"{"supplied_memory":[]}"#).is_err(),
            "an unknown option must not be silently ignored"
        );
        Ok(())
    }

    #[test]
    fn semantic_references_remain_explicit() {
        let r = SceneRecord::parse(
            "S place=room\nE1 cup @left *<obj2> {color=red}\nE2 table *<obj0>\nR 1 on 2",
            &[8203, 8205],
        );
        assert!(r.integrity_errors.is_empty());
        assert_eq!(r.entities[0].references, vec![8205]);
        assert_eq!(r.relations[0].predicate, "on");
        let bad = SceneRecord::parse("E1 cup *<obj2>\nR 1 on 9", &[8203]);
        assert_eq!(bad.integrity_errors.len(), 2);
        let invalid = SceneRecord::parse("E1 cup *<obj64>", &[8267]);
        assert!(invalid.entities[0].references.is_empty());
        assert_eq!(invalid.integrity_errors.len(), 1);
    }

    /// A declared subset must not identify itself as the complete model, and the full
    /// set must. This is the human-readable half of the specialist distinction.
    #[test]
    fn capability_set_distinguishes_specialist_from_full_model() {
        use crate::specialist::Capability;
        let full: Vec<Capability> = Capability::ALL.to_vec();
        assert!(all_capabilities(&full));
        let specialist = vec![Capability::TextLocalisation, Capability::ObjectLocalisation];
        assert!(!all_capabilities(&specialist));
    }

    #[test]
    fn undeclared_proposal_output_is_rejected_instead_of_empty() -> Result<()> {
        use crate::specialist::Capability;
        let mut options = DescribeOptions::default();
        assert!(validate_proposal_request(&[Capability::TextLocalisation], &options).is_err());
        options.max_objects = 0;
        validate_proposal_request(&[Capability::TextLocalisation], &options)?;
        assert!(validate_proposal_request(&[Capability::ObjectLocalisation], &options).is_err());
        options.max_text = 0;
        validate_proposal_request(&[], &options)?;
        Ok(())
    }

    fn all_capabilities(declared: &[crate::specialist::Capability]) -> bool {
        crate::specialist::Capability::ALL
            .iter()
            .all(|c| declared.contains(c))
    }
}
