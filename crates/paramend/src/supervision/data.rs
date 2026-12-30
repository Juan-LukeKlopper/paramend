//! Image, annotation and frozen-feature identity for bounded supervised tasks.
use super::*;
use crate::{
    detection,
    encoder::{Encoder, TrainableGroups, spatial_mask},
    neck, preprocess,
};
use serde::{Deserialize, Serialize};

/// Supervision state for one declared objective, not for all scene capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationState {
    /// The declared field or supplied mask is annotated.
    Complete,
    /// The declared target is annotated; other entities or fields may be absent.
    Partial,
    /// Retain identity but exclude this target from loss and metrics.
    Ignored,
    /// No target is supplied. This never means background or abstention.
    NotAnnotated,
    /// Explicit independent negative: background trimap or choice abstention.
    VerifiedNegative,
}
impl AnnotationState {
    fn supervised(self) -> bool {
        matches!(
            self,
            Self::Complete | Self::Partial | Self::VerifiedNegative
        )
    }
}
/// Independent publisher instance. Boxes use original half-open pixel units.
/// Masks are optional PNGs (1 foreground,2 background of this instance,3 ignored).
/// Crowd/ignored instances contribute no detector or mask loss. Other unlabelled
/// objects remain unknown. Box and mask always share this same publisher ID.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InstanceAnnotation {
    /// Unique publisher annotation ID within the image.
    pub id: String,
    /// Original pixel box, checked against the image dimensions.
    pub bbox: [f32; 4],
    /// Optional independently rasterized instance trimap (1/2/3).
    pub mask: Option<PathBuf>,
    /// Required hash when a mask is supplied.
    pub mask_sha256: Option<String>,
    /// Publisher crowd flag. Never converted to individual positives.
    #[serde(default)]
    pub crowd: bool,
    /// Explicit annotation exclusion retained in the manifest.
    #[serde(default)]
    pub ignored: bool,
    /// Independent transcription for a text box. Only reader supervision uses
    /// it. Object instances must not carry one. Missing text is not negative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}
/// One independent single-foreground and/or bounded-choice annotation.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Record {
    /// Unique sample ID.
    pub id: String,
    /// Family identifier; all records in a family must share one split.
    pub group: String,
    /// `train`, `validation`, or `test`.
    pub split: String,
    /// Original image path.
    pub image: PathBuf,
    /// Original file SHA-256.
    pub image_sha256: String,
    /// Decoded RGB8 SHA-256.
    pub rgb_sha256: String,
    /// Optional publisher trimap: 1 foreground, 2 background, 3 ignored.
    pub trimap: Option<PathBuf>,
    /// Required when a trimap is present.
    pub trimap_sha256: Option<String>,
    /// Original `[width,height]`.
    pub size: [usize; 2],
    /// Foreground extent in original half-open pixels. Not the publisher head ROI.
    pub foreground_box: Option<[usize; 4]>,
    /// Independently annotated choice answer. None means no semantic supervision.
    pub answer: Option<String>,
    /// Optional explicit mask state. Defaults to partial when a trimap exists,
    /// otherwise not annotated. Background pixels remain explicit label 2.
    #[serde(default)]
    pub mask_state: Option<AnnotationState>,
    /// Optional explicit choice state. Defaults to partial when an answer exists.
    #[serde(default)]
    pub semantic_state: Option<AnnotationState>,
    /// Multi-instance annotations; requires manifest schema2.
    #[serde(default)]
    pub instances: Vec<InstanceAnnotation>,
    /// Explicit localization annotation state. No state means no detector task.
    #[serde(default)]
    pub detection_state: Option<AnnotationState>,
    /// Explicit word-label scope. Complete allows the historical text objective
    /// to use all grid cells, including padding, in its historical heatmap loss. Missing never means negative.
    #[serde(default)]
    pub text_state: Option<AnnotationState>,
    /// Original-pixel word boxes with independent publisher instance IDs.
    /// Text-localization does not consume mask or transcription fields.
    #[serde(default)]
    pub texts: Vec<InstanceAnnotation>,
    /// Independently known negative centre cells at the original64x64 grid.
    /// Object list then text list. Category completeness never fills these.
    #[serde(default)]
    pub known_negatives: [Vec<usize>; 2],
    /// Declared category/region completeness; never inferred as exhaustive scene.
    #[serde(default)]
    pub annotation_scope: Option<String>,
    /// Structured COUNT target for the first count field of the request. It is an
    /// independent integer annotation, never a derived object enumeration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<i32>,
    /// Explicit count supervision state. Defaults to partial when a value exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count_state: Option<AnnotationState>,
    /// Structured TEXT target for the first text field of the request. It is an
    /// independent transcription, never the reader's own output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_value: Option<String>,
    /// Explicit text-field supervision state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_value_state: Option<AnnotationState>,
    /// Structured BOX target: the independent instance ID whose region a box field
    /// should select. The objective scores the region reference the decoder emits,
    /// not a regressed coordinate pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub box_reference: Option<String>,
    /// Explicit box-field supervision state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub box_state: Option<AnnotationState>,
}
impl Record {
    fn state(explicit: Option<AnnotationState>, present: bool) -> AnnotationState {
        explicit.unwrap_or(if present {
            AnnotationState::Partial
        } else {
            AnnotationState::NotAnnotated
        })
    }
    /// Whether an independently annotated mask contributes to this task.
    pub fn mask_supervised(&self) -> bool {
        Self::state(self.mask_state, self.trimap.is_some()).supervised()
            || self
                .instances
                .iter()
                .any(|i| !i.crowd && !i.ignored && i.mask.is_some())
    }
    /// Whether an independently annotated choice contributes to this task.
    pub fn semantic_supervised(&self) -> bool {
        Self::state(self.semantic_state, self.answer.is_some()).supervised()
    }
    /// Whether explicit detector targets or verified negative cells are present.
    pub fn detection_supervised(&self) -> bool {
        self.detection_state
            .is_some_and(AnnotationState::supervised)
            && (self.instances.iter().any(|i| !i.crowd && !i.ignored)
                || self.known_negatives.iter().any(|v| !v.is_empty()))
    }
    /// Whether complete independently labelled text contributes to the task.
    pub fn text_supervised(&self) -> bool {
        self.text_state.is_some_and(AnnotationState::supervised)
    }
    /// Whether at least one independently transcribed text box contributes to
    /// the reader objective. Missing transcriptions are not negative labels.
    pub fn reader_supervised(&self) -> bool {
        self.text_supervised() && self.texts.iter().any(|t| t.text.is_some())
    }
    /// Whether an independent integer count target is declared.
    pub fn count_supervised(&self) -> bool {
        Self::state(self.count_state, self.count.is_some()).supervised()
    }
    /// Whether an independent structured text value is declared.
    pub fn text_value_supervised(&self) -> bool {
        Self::state(self.text_value_state, self.text_value.is_some()).supervised()
    }
    /// Whether an independent box region reference is declared.
    pub fn box_supervised(&self) -> bool {
        Self::state(self.box_state, self.box_reference.is_some()).supervised()
    }
    fn validate_states(&self) -> Result<()> {
        ensure!(
            !self.text_supervised()
                || matches!(
                    self.text_state,
                    Some(AnnotationState::Complete | AnnotationState::VerifiedNegative)
                ),
            "original text objective requires complete annotation scope"
        );
        ensure!(
            self.text_state != Some(AnnotationState::NotAnnotated) || self.texts.is_empty(),
            "unannotated text has targets"
        );
        ensure!(
            self.text_state != Some(AnnotationState::VerifiedNegative) || self.texts.is_empty(),
            "negative text has targets"
        );
        let mut text_ids = std::collections::BTreeSet::new();
        for text in &self.texts {
            ensure!(
                !text.id.is_empty()
                    && text_ids.insert(&text.id)
                    && text.bbox.iter().all(|v| v.is_finite() && *v >= 0.)
                    && text.bbox[0] < text.bbox[2]
                    && text.bbox[1] < text.bbox[3]
                    && text.bbox[2] <= self.size[0] as f32
                    && text.bbox[3] <= self.size[1] as f32
                    && text.mask.is_none()
                    && text.mask_sha256.is_none()
                    && !text.crowd
                    && !text.ignored,
                "invalid or incomplete text annotation"
            );
            if let Some(truth) = &text.text {
                ensure!(
                    !truth.is_empty()
                        && truth
                            .chars()
                            .all(|c| crate::ocr_pipeline::MIRAGE_CHARSET.contains(c)),
                    "invalid reader transcription"
                );
            }
        }
        ensure!(
            !self.reader_supervised()
                || matches!(
                    self.text_state,
                    Some(AnnotationState::Complete | AnnotationState::VerifiedNegative)
                ),
            "reader objective requires complete text scope"
        );
        for (state, present) in [
            (self.mask_state, self.trimap.is_some()),
            (self.semantic_state, self.answer.is_some()),
            (self.count_state, self.count.is_some()),
            (self.text_value_state, self.text_value.is_some()),
            (self.box_state, self.box_reference.is_some()),
        ] {
            let state = Self::state(state, present);
            ensure!(
                !state.supervised() || present,
                "supervised annotation is absent"
            );
            ensure!(
                state != AnnotationState::NotAnnotated || !present,
                "not_annotated conflicts with supplied target"
            );
        }
        if let Some(count) = self.count
            && self.count_supervised()
        {
            ensure!(count >= 0, "supervised count cannot be negative");
            if self.count_state == Some(AnnotationState::VerifiedNegative) {
                ensure!(count == 0, "verified negative count must be zero");
            }
        }
        if let Some(text) = &self.text_value
            && self.text_value_supervised()
        {
            ensure!(
                !text.contains('\n') && !text.contains('\r'),
                "structured text target contains a line break"
            );
            if self.text_value_state == Some(AnnotationState::VerifiedNegative) {
                ensure!(text.is_empty(), "verified negative text must be empty");
            }
        }
        if self.box_supervised() {
            ensure!(
                self.box_reference.as_deref().is_some_and(|r| !r.is_empty()),
                "supervised box target names no instance"
            );
        }
        if self.semantic_state == Some(AnnotationState::VerifiedNegative) {
            ensure!(
                self.answer.as_deref() == Some("-"),
                "verified negative choice must explicitly abstain"
            );
        }
        Ok(())
    }
}
fn validate_fields(fields: &[crate::forms::FormField], supervised: bool) -> Result<()> {
    if !fields.is_empty() {
        crate::forms::prompt(fields)?;
    }
    if supervised {
        ensure!(
            fields.len() == 1 && matches!(fields[0], crate::forms::FormField::Choice { .. }),
            "semantic supervision requires one bounded choice field"
        );
    }
    Ok(())
}

/// Constrain structured targets to the request grammar they are scored against.
///
/// A COUNT target must lie inside the declared range, a TEXT target must fit the
/// declared length, and a BOX target must name a field that follows a declared
/// earlier field, exactly as `forms::prompt` requires. A target that the deployed
/// scorer could never emit is rejected before any training step.
fn validate_structured_fields(
    fields: &[crate::forms::FormField],
    records: &[Record],
) -> Result<()> {
    for record in records {
        if record.count_supervised() {
            let count = record
                .count
                .ok_or_else(|| anyhow::anyhow!("supervised count absent"))?;
            let ranges: Vec<(i32, i32)> = fields
                .iter()
                .filter_map(|f| match f {
                    crate::forms::FormField::Count {
                        minimum, maximum, ..
                    } => Some((*minimum, *maximum)),
                    _ => None,
                })
                .collect();
            ensure!(
                ranges.len() == 1
                    && ranges
                        .iter()
                        .any(|(minimum, maximum)| count >= *minimum && count <= *maximum),
                "count target {} is outside every declared count range in {}",
                count,
                record.id
            );
        }
        if record.text_value_supervised() {
            let value = record.text_value.as_deref().unwrap_or_default();
            let limits: Vec<usize> = fields
                .iter()
                .filter_map(|f| match f {
                    crate::forms::FormField::Text { max_length, .. } => Some(*max_length),
                    _ => None,
                })
                .collect();
            ensure!(
                limits.len() == 1 && limits.iter().any(|limit| value.chars().count() <= *limit),
                "structured text target exceeds every declared text field in {}",
                record.id
            );
        }
        if record.box_supervised() {
            let reference = record
                .box_reference
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("supervised box target absent"))?;
            let boxes: Vec<&crate::forms::FormField> = fields
                .iter()
                .filter(|f| matches!(f, crate::forms::FormField::Box { .. }))
                .collect();
            ensure!(
                boxes.len() == 1,
                "box supervision requires a declared box field in {}",
                record.id
            );
            for field in boxes {
                let crate::forms::FormField::Box { of, .. } = field else {
                    unreachable!()
                };
                // `prompt` already rejects a box whose conditioning field is not earlier.
                ensure!(
                    fields.iter().any(|f| f.name() == of.as_str()),
                    "box field {} names an absent conditioning field in {}",
                    field.name(),
                    record.id
                );
            }
            // The target names an independently annotated instance, never an index.
            ensure!(
                record
                    .instances
                    .iter()
                    .any(|i| i.id == reference && !i.crowd && !i.ignored),
                "box target {} is not an active instance in {}",
                reference,
                record.id
            );
        }
        for (index, field) in fields.iter().enumerate() {
            let supervised = match field {
                crate::forms::FormField::Count { .. } => record.count_supervised(),
                crate::forms::FormField::Text { .. } => record.text_value_supervised(),
                crate::forms::FormField::Box { .. } => record.box_supervised(),
                _ => false,
            };
            if !supervised {
                continue;
            }
            for earlier in &fields[..index] {
                let annotated = match earlier {
                    crate::forms::FormField::Choice { .. } => record.semantic_supervised(),
                    crate::forms::FormField::Count { .. } => record.count_supervised(),
                    crate::forms::FormField::Text { .. } => record.text_value_supervised(),
                    crate::forms::FormField::Box { .. } => false,
                };
                ensure!(
                    annotated,
                    "structured field {} has an unsupported or unannotated predecessor {} in {}",
                    field.name(),
                    earlier.name(),
                    record.id
                );
            }
        }
    }
    Ok(())
}
/// A frozen split manifest. Unused metadata is retained in the hashed source file.
#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    /// Schema1: legacy single foreground. Schema2: scoped multiple instances.
    pub schema_version: u32,
    /// Original bounded form request. May be absent for mask-only supervision.
    #[serde(default)]
    pub fields: Vec<crate::forms::FormField>,
    /// Independently annotated examples.
    pub records: Vec<Record>,
}
impl Manifest {
    /// Validate split/family isolation, RGB identities, and annotation presence.
    ///
    /// Test assets remain sealed in both schemas. Their metadata is checked,
    /// but image and mask bytes are read only for training and validation records.
    pub fn load(path: &Path) -> Result<Self> {
        let mut m: Self = serde_json::from_slice(&fs::read(path)?)?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let resolve = |p: &mut PathBuf| {
            if p.is_relative() {
                *p = parent.join(&*p);
            }
        };
        for record in &mut m.records {
            resolve(&mut record.image);
            if let Some(path) = &mut record.trimap {
                resolve(path);
            }
            for instance in record.instances.iter_mut().chain(&mut record.texts) {
                if let Some(path) = &mut instance.mask {
                    resolve(path);
                }
            }
        }
        ensure!(
            [1, 2].contains(&m.schema_version) && !m.records.is_empty(),
            "invalid supervision manifest"
        );
        // Reject split and parent conflicts before any image or mask access.
        validate_fields(&m.fields, m.records.iter().any(Record::semantic_supervised))?;
        validate_structured_fields(&m.fields, &m.records)?;
        let mut groups = BTreeMap::new();
        let mut ids = std::collections::BTreeSet::new();
        let mut rgb = std::collections::BTreeSet::new();
        for r in &m.records {
            ensure!(
                ["train", "validation", "test"].contains(&r.split.as_str()),
                "invalid split"
            );
            ensure!(
                !r.id.is_empty()
                    && !r.group.trim().is_empty()
                    && r.id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
                "unsafe sample or missing parent ID"
            );
            ensure!(
                ids.insert(&r.id) && rgb.insert(&r.rgb_sha256),
                "duplicate sample or RGB"
            );
            if let Some(split) = groups.insert(&r.group, &r.split) {
                ensure!(split == &r.split, "family leaks across splits");
            }
            if r.split == "test" {
                ensure!(
                    r.size.iter().all(|v| *v > 0)
                        && [&r.image_sha256, &r.rgb_sha256]
                            .iter()
                            .all(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())),
                    "sealed image metadata invalid"
                );
            }
        }
        ensure!(
            ["train", "validation"]
                .iter()
                .all(|s| m.records.iter().any(|r| r.split == *s)),
            "train and validation splits required"
        );
        for r in &m.records {
            r.validate_states()?;
            if m.schema_version == 1 {
                ensure!(
                    r.instances.is_empty()
                        && r.text_state.is_none()
                        && r.texts.is_empty()
                        && r.detection_state.is_none()
                        && r.annotation_scope.is_none()
                        && r.count.is_none()
                        && r.text_value.is_none()
                        && r.box_reference.is_none()
                        && r.known_negatives.iter().all(Vec::is_empty),
                    "multi-instance annotations require schema2"
                );
            } else {
                ensure!(
                    r.annotation_scope.as_ref().is_some_and(|s| !s.is_empty()),
                    "multi-instance scope missing"
                );
                ensure!(
                    r.trimap.is_none() && r.mask_state.is_none(),
                    "schema2 uses per-instance masks"
                );
                let mut ids = std::collections::BTreeSet::new();
                for i in &r.instances {
                    ensure!(
                        !i.id.is_empty() && ids.insert(&i.id),
                        "duplicate/empty instance ID"
                    );
                    ensure!(
                        i.text.is_none(),
                        "object instance carries a reader transcription"
                    );
                    ensure!(
                        i.bbox.iter().all(|v| v.is_finite())
                            && i.bbox[0] >= 0.
                            && i.bbox[1] >= 0.
                            && i.bbox[2] > i.bbox[0]
                            && i.bbox[3] > i.bbox[1]
                            && i.bbox[2] <= r.size[0] as f32
                            && i.bbox[3] <= r.size[1] as f32,
                        "invalid instance geometry"
                    );
                    if let Some(mask) = &i.mask {
                        if r.split == "test" {
                            ensure!(
                                i.mask_sha256
                                    .as_ref()
                                    .is_some_and(|s| s.len() == 64
                                        && s.bytes().all(|b| b.is_ascii_hexdigit())),
                                "sealed instance mask identity missing"
                            );
                            continue;
                        }
                        ensure!(
                            i.mask_sha256.as_deref()
                                == Some(crate::data::file_hash(mask)?.as_str()),
                            "instance mask hash differs"
                        );
                        let im = image::open(mask)?.to_luma8();
                        ensure!(
                            [im.width() as usize, im.height() as usize] == r.size
                                && im.as_raw().iter().all(|v| (1..=3).contains(v)),
                            "invalid instance trimap"
                        );
                    } else {
                        ensure!(i.mask_sha256.is_none(), "hash without instance mask");
                    }
                }
                for cells in &r.known_negatives {
                    for &cell in cells {
                        ensure!(cell < 64 * 64, "negative cell outside original grid");
                        let geometry = preprocess::geometry(r.size)?;
                        let point = [(cell % 64) as f32 * 8. + 4., (cell / 64) as f32 * 8. + 4.];
                        ensure!(
                            point[0] < geometry.width as f32 && point[1] < geometry.height as f32,
                            "negative cell in padding"
                        );
                        let point = [
                            point[0] * r.size[0] as f32 / geometry.width as f32,
                            point[1] * r.size[1] as f32 / geometry.height as f32,
                        ];
                        ensure!(
                            !r.instances.iter().any(|i| (i.crowd || i.ignored)
                                && point[0] >= i.bbox[0]
                                && point[0] < i.bbox[2]
                                && point[1] >= i.bbox[1]
                                && point[1] < i.bbox[3]),
                            "negative cell intersects ignored/crowd region"
                        );
                    }
                }
                ensure!(
                    r.detection_state != Some(AnnotationState::NotAnnotated)
                        || (r.instances.is_empty() && r.known_negatives.iter().all(Vec::is_empty)),
                    "unannotated detector has targets"
                );
            }
        }
        for r in &m.records {
            if r.split == "test" {
                continue;
            }
            ensure!(
                crate::data::file_hash(&r.image)? == r.image_sha256,
                "image hash differs: {}",
                r.id
            );
            let image = image::open(&r.image)?.to_rgb8();
            ensure!(
                [image.width() as usize, image.height() as usize] == r.size
                    && hash(image.as_raw()) == r.rgb_sha256,
                "RGB identity differs"
            );
            if let Some(path) = &r.trimap {
                ensure!(
                    r.trimap_sha256.as_deref() == Some(crate::data::file_hash(path)?.as_str()),
                    "trimap hash differs"
                );
                let trimap = image::open(path)?.to_luma8();
                ensure!(
                    [trimap.width() as usize, trimap.height() as usize] == r.size,
                    "trimap dimensions differ"
                );
                ensure!(
                    trimap.as_raw().iter().all(|v| (1..=3).contains(v)),
                    "invalid trimap label"
                );
                if r.mask_supervised() {
                    ensure!(
                        r.foreground_box.is_some(),
                        "mask needs supplied region geometry"
                    );
                }
                if r.mask_state == Some(AnnotationState::VerifiedNegative) {
                    ensure!(
                        !trimap.as_raw().contains(&1) && trimap.as_raw().contains(&2),
                        "verified negative mask needs explicit background and no foreground"
                    );
                }
            } else {
                ensure!(
                    r.foreground_box.is_none()
                        || r.mask_state == Some(AnnotationState::Ignored)
                        || m.schema_version == 2,
                    "box without a mask or explicit supplied-region declaration"
                );
            }
            if let Some(b) = r.foreground_box {
                ensure!(
                    b[0] < b[2] && b[1] < b[3] && b[2] <= r.size[0] && b[3] <= r.size[1],
                    "invalid supplied foreground extent"
                );
            }
            if r.semantic_supervised() {
                let answer = r
                    .answer
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing answer"))?;
                let crate::forms::FormField::Choice { choices, .. } = &m.fields[0] else {
                    unreachable!()
                };
                ensure!(
                    choices.contains(answer) || answer == "-",
                    "answer outside candidate set"
                );
            }
        }
        Ok(m)
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Proposal {
    pub bbox: [f32; 4],
    pub cell: [usize; 2],
    pub score: f32,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Cached {
    pub model_sha256: String,
    pub manifest_sha256: String,
    pub image_sha256: String,
    pub features_sha256: String,
    pub h: usize,
    pub w: usize,
    pub objects: Vec<Proposal>,
    pub texts: Vec<Proposal>,
    pub box_canvas: Option<[f32; 4]>,
    pub seconds: f64,
}
impl Cached {
    /// Metadata for a microstep whose active objectives read no visual feature.
    ///
    /// A reader-only microstep uses the record's own image through the reader
    /// crop path and never consults `E`, `D`, `S4`, `S16` or `S8`. This value
    /// carries no proposals, so any visual consumer would fail on an empty
    /// proposal list rather than silently train on nothing, and the associated
    /// parameter map is empty for the same reason.
    pub fn empty(record: &Record) -> Self {
        Self {
            model_sha256: String::new(),
            manifest_sha256: String::new(),
            image_sha256: record.image_sha256.clone(),
            features_sha256: String::new(),
            h: 0,
            w: 0,
            objects: Vec::new(),
            texts: Vec::new(),
            box_canvas: None,
            seconds: 0.,
        }
    }

    pub fn load(
        cache: &Path,
        record: &Record,
        model_sha: &str,
        manifest_sha: &str,
    ) -> Result<(Self, ParamMap)> {
        let meta: Self =
            serde_json::from_slice(&fs::read(cache.join(format!("{}.json", record.id)))?)?;
        ensure!(
            meta.model_sha256 == model_sha
                && meta.manifest_sha256 == manifest_sha
                && meta.image_sha256 == record.image_sha256,
            "stale feature cache for {}: cache binds model {} manifest {} image {}; requested model {} manifest {} image {}",
            record.id,
            &meta.model_sha256[..12.min(meta.model_sha256.len())],
            &meta.manifest_sha256[..12.min(meta.manifest_sha256.len())],
            &meta.image_sha256[..12.min(meta.image_sha256.len())],
            &model_sha[..12.min(model_sha.len())],
            &manifest_sha[..12.min(manifest_sha.len())],
            &record.image_sha256[..12.min(record.image_sha256.len())],
        );
        let path = cache.join(format!("{}.safetensors", record.id));
        ensure!(
            crate::data::file_hash(&path)? == meta.features_sha256,
            "feature hash differs"
        );
        Ok((meta, crate::resume::load_model_weights(&path)?))
    }
}
/// Whether an existing cache entry already satisfies the requested identities.
///
/// The check is exactly the one `Cached::load` enforces at training time, so a
/// record is skipped only when the trainer would accept it. Anything else is
/// recomputed.
fn cached_entry_is_current(
    cache: &Path,
    record: &Record,
    model_sha: &str,
    manifest_sha: &str,
) -> bool {
    let meta_path = cache.join(format!("{}.json", record.id));
    let feature_path = cache.join(format!("{}.safetensors", record.id));
    if !(meta_path.exists() && feature_path.exists()) {
        return false;
    }
    let Ok(bytes) = fs::read(&meta_path) else {
        return false;
    };
    let Ok(meta) = serde_json::from_slice::<Cached>(&bytes) else {
        return false;
    };
    meta.model_sha256 == model_sha
        && meta.manifest_sha256 == manifest_sha
        && meta.image_sha256 == record.image_sha256
        && crate::data::file_hash(&feature_path).is_ok_and(|h| h == meta.features_sha256)
}

/// Cache pretrained E, D, and S4 once per image for explicitly frozen visual training.
///
/// Writes `[256,512]` E, `[1,128,64,64]` D and `[1,64,128,128]` S4.
/// This cache is valid only while encoder and neck are frozen. Region projections
/// and decoder weights are applied during training, not cached or detached.
/// All object/text proposals retain the original discrete selection policy.
///
/// A record whose cache entry already carries the requested model, manifest, image
/// and feature identities is skipped rather than rewritten, so an interrupted run
/// resumes instead of failing on the first existing file. An entry that exists but
/// does not match is recomputed: the loader would reject it anyway, and silently
/// keeping it would hide a stale cache.
pub fn prepare(checkpoint: &Path, manifest: &Path, cache: &Path) -> Result<()> {
    let m = Manifest::load(manifest)?;
    fs::create_dir_all(cache)?;
    let model_sha = crate::data::file_hash(checkpoint)?;
    let manifest_sha = crate::data::file_hash(manifest)?;
    let bytes = fs::read(checkpoint)?;
    let device = Default::default();
    let encoder =
        Encoder::<B>::from_checkpoint(checkpoint, &device, TrainableGroups { prefixes: vec![] })?;
    let neck = neck::NeckParams::<B>::from_bytes(&bytes, &device)?;
    for r in &m.records {
        if r.split == "test" {
            continue;
        }
        if cached_entry_is_current(cache, r, &model_sha, &manifest_sha) {
            eprintln!("cached {} (existing entry reused)", r.id);
            continue;
        }
        let start = Instant::now();
        let image = image::open(&r.image)?.to_rgb8();
        let input = preprocess::letterbox(preprocess::Mode::Rgb, image.as_raw(), r.size)?;
        let (h, w) = (input.geometry.height, input.geometry.width);
        let features = encoder.forward_perception(
            Tensor::from_data(TensorData::new(input.data, input.shape), &device),
            h,
            w,
        )?;
        let dense = neck::neck(
            features.encoded.clone(),
            features.s16.clone(),
            features.s8.clone(),
            spatial_mask(512, 512, h, w, 16, &device),
            spatial_mask(512, 512, h, w, 8, &device),
            &neck,
        )?;
        let raw = neck::head(dense.clone(), &neck)?;
        let proposals = |kind, threshold| -> Result<Vec<Proposal>> {
            let mut b = detection::decode_grounded(
                raw.clone(),
                threshold,
                0.5,
                [h as f32 / 512., w as f32 / 512.],
                kind,
            )?;
            b.truncate(20);
            Ok(b.into_iter()
                .map(|b| Proposal {
                    bbox: b.canvas_box,
                    cell: b.cell,
                    score: b.score,
                })
                .collect())
        };
        let objects = proposals(detection::BoxKind::Object, 0.5)?;
        let texts = proposals(detection::BoxKind::Text, 0.35)?;
        let mut arrays = ParamMap::new();
        arrays.insert(
            "E".into(),
            FlatTensor::new(vec![256, 512], values(features.encoded)?)?,
        );
        arrays.insert(
            "D".into(),
            FlatTensor::new(vec![1, 128, 64, 64], values(dense)?)?,
        );
        arrays.insert(
            "S4".into(),
            FlatTensor::new(vec![1, 64, 128, 128], values(features.s4)?)?,
        );
        arrays.insert(
            "S16".into(),
            FlatTensor::new(vec![1, 256, 32, 32], values(features.s16)?)?,
        );
        arrays.insert(
            "S8".into(),
            FlatTensor::new(vec![1, 128, 64, 64], values(features.s8)?)?,
        );
        let path = cache.join(format!("{}.safetensors", r.id));
        // A stale entry is removed first: `save_model_weights` refuses to overwrite,
        // and the record only reaches this point because the existing entry did not
        // match the requested identities.
        if path.exists() {
            fs::remove_file(&path)?;
        }
        crate::resume::save_model_weights(&arrays, &path)?;
        let box_canvas = r.foreground_box.map(|b| {
            [
                b[0] as f32 * w as f32 / r.size[0] as f32 / 512.,
                b[1] as f32 * h as f32 / r.size[1] as f32 / 512.,
                b[2] as f32 * w as f32 / r.size[0] as f32 / 512.,
                b[3] as f32 * h as f32 / r.size[1] as f32 / 512.,
            ]
        });
        let meta = Cached {
            model_sha256: model_sha.clone(),
            manifest_sha256: manifest_sha.clone(),
            image_sha256: r.image_sha256.clone(),
            features_sha256: crate::data::file_hash(&path)?,
            h,
            w,
            objects,
            texts,
            box_canvas,
            seconds: start.elapsed().as_secs_f64(),
        };
        crate::data::atomic_json(
            &cache.join(format!("{}.json", r.id)),
            &serde_json::to_value(meta)?,
        )?;
        eprintln!("cached {} {:.3}s", r.id, start.elapsed().as_secs_f64());
    }
    Ok(())
}

pub(super) fn tensor<C: Backend, const D: usize>(
    data: &ParamMap,
    name: &str,
) -> Result<Tensor<C, D>> {
    let p = data
        .get(name)
        .ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
    let shape: [usize; D] = p
        .shape
        .clone()
        .try_into()
        .map_err(|_| anyhow::anyhow!("shape {name}"))?;
    Ok(Tensor::from_data(
        TensorData::new(p.values.clone(), shape),
        &Default::default(),
    ))
}

pub(super) fn gold(r: &Record, meta: &Cached) -> Result<(Vec<f32>, Vec<f32>)> {
    let path = r
        .trimap
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("mask not annotated"))?;
    let image = image::open(path)?.to_luma8();
    ensure!(
        [image.width() as usize, image.height() as usize] == r.size,
        "trimap size mismatch"
    );
    ensure!(
        image.as_raw().iter().all(|v| (1..=3).contains(v)),
        "invalid trimap labels"
    );
    sample_gold(&image, r.size, meta)
}

pub(super) fn instance_gold(
    i: &InstanceAnnotation,
    size: [usize; 2],
    meta: &Cached,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let im = image::open(
        i.mask
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("instance mask absent"))?,
    )?
    .to_luma8();
    sample_gold(&im, size, meta)
}
fn sample_gold(
    image: &image::GrayImage,
    size: [usize; 2],
    meta: &Cached,
) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(
        [image.width() as usize, image.height() as usize] == size,
        "mask dimensions differ"
    );
    let mut target = vec![0.; 128 * 128];
    let mut valid = vec![0.; 128 * 128];
    for y in 0..128 {
        for x in 0..128 {
            let cx = x as f64 * 4. + 2.;
            let cy = y as f64 * 4. + 2.;
            if cx >= meta.w as f64 || cy >= meta.h as f64 {
                continue;
            }
            let px = (cx * size[0] as f64 / meta.w as f64).floor() as u32;
            let py = (cy * size[1] as f64 / meta.h as f64).floor() as u32;
            let v = image
                .get_pixel(px.min(image.width() - 1), py.min(image.height() - 1))
                .0[0];
            target[y * 128 + x] = f32::from(v == 1);
            valid[y * 128 + x] = f32::from(v != 3);
        }
    }
    Ok((target, valid))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record() -> Record {
        Record {
            id: "fixture".into(),
            group: "family".into(),
            split: "train".into(),
            image: "unused.png".into(),
            image_sha256: String::new(),
            rgb_sha256: String::new(),
            trimap: None,
            trimap_sha256: None,
            size: [4, 4],
            foreground_box: None,
            answer: None,
            mask_state: None,
            semantic_state: None,
            instances: vec![],
            detection_state: None,
            text_state: None,
            texts: Vec::new(),
            known_negatives: [vec![], vec![]],
            annotation_scope: None,
            count: None,
            count_state: None,
            text_value: None,
            text_value_state: None,
            box_reference: None,
            box_state: None,
        }
    }
    #[test]
    fn cache_resume_accepts_only_an_entry_the_trainer_would_accept() -> Result<()> {
        use crate::optim::FlatTensor;
        let directory =
            std::env::temp_dir().join(format!("paramend-cache-resume-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory)?;
        let mut r = record();
        r.image_sha256 = "image".into();
        let model = "model";
        let manifest = "manifest";
        // No entry at all: the record must be prepared.
        assert!(!cached_entry_is_current(&directory, &r, model, manifest));
        // A current entry: skipped.
        let mut arrays = ParamMap::new();
        arrays.insert("D".into(), FlatTensor::new(vec![1, 1], vec![0.0f32])?);
        let feature_path = directory.join(format!("{}.safetensors", r.id));
        crate::resume::save_model_weights(&arrays, &feature_path)?;
        let meta = Cached {
            model_sha256: model.into(),
            manifest_sha256: manifest.into(),
            image_sha256: r.image_sha256.clone(),
            features_sha256: crate::data::file_hash(&feature_path)?,
            h: 4,
            w: 4,
            objects: Vec::new(),
            texts: Vec::new(),
            box_canvas: None,
            seconds: 0.0,
        };
        let meta_path = directory.join(format!("{}.json", r.id));
        crate::data::atomic_json(&meta_path, &serde_json::to_value(&meta)?)?;
        assert!(cached_entry_is_current(&directory, &r, model, manifest));
        // Every identity mismatch forces recomputation. A stale entry kept in place
        // is exactly what the trainer refuses, so this check must not accept it.
        for (label, mutate) in [
            (
                "model",
                (|m: &mut Cached| m.model_sha256 = "other".into()) as fn(&mut Cached),
            ),
            ("manifest", |m: &mut Cached| {
                m.manifest_sha256 = "other".into()
            }),
            ("image", |m: &mut Cached| m.image_sha256 = "other".into()),
        ] {
            let mut stale = meta.clone();
            mutate(&mut stale);
            crate::data::atomic_json(&meta_path, &serde_json::to_value(&stale)?)?;
            assert!(
                !cached_entry_is_current(&directory, &r, model, manifest),
                "a stale {label} identity must force recomputation"
            );
        }
        // A payload whose bytes changed no longer matches its recorded hash.
        crate::data::atomic_json(&meta_path, &serde_json::to_value(&meta)?)?;
        fs::remove_file(&feature_path)?;
        let mut other = ParamMap::new();
        other.insert("D".into(), FlatTensor::new(vec![1, 1], vec![1.0f32])?);
        crate::resume::save_model_weights(&other, &feature_path)?;
        assert!(!cached_entry_is_current(&directory, &r, model, manifest));
        fs::remove_dir_all(&directory).ok();
        Ok(())
    }

    #[test]
    fn mask_only_data_needs_no_semantic_fields() -> Result<()> {
        validate_fields(&[], false)?;
        assert!(validate_fields(&[], true).is_err());
        let mut r = record();
        r.trimap = Some("mask.png".into());
        r.mask_state = Some(AnnotationState::Partial);
        r.validate_states()?;
        assert!(r.mask_supervised());
        assert!(!r.semantic_supervised());
        Ok(())
    }
    #[test]
    fn ignored_and_missing_targets_never_become_negative() -> Result<()> {
        let mut r = record();
        r.validate_states()?;
        assert!(!r.mask_supervised() && !r.semantic_supervised());
        r.answer = Some("cat".into());
        r.semantic_state = Some(AnnotationState::Ignored);
        r.validate_states()?;
        assert!(!r.semantic_supervised());
        r.semantic_state = Some(AnnotationState::NotAnnotated);
        assert!(r.validate_states().is_err());
        Ok(())
    }
    #[test]
    fn explicit_negative_requires_an_independent_target() -> Result<()> {
        let mut r = record();
        r.semantic_state = Some(AnnotationState::VerifiedNegative);
        assert!(r.validate_states().is_err());
        r.answer = Some("cat".into());
        assert!(r.validate_states().is_err());
        r.answer = Some("-".into());
        r.validate_states()?;
        assert!(r.semantic_supervised());
        r.count_state = Some(AnnotationState::VerifiedNegative);
        r.count = Some(1);
        assert!(r.validate_states().is_err());
        r.count = Some(0);
        r.validate_states()?;
        Ok(())
    }

    #[test]
    fn reader_transcriptions_are_typed_and_scoped() -> Result<()> {
        let mut r = record();
        r.size = [64, 16];
        r.text_state = Some(AnnotationState::Complete);
        r.texts = vec![InstanceAnnotation {
            id: "title".into(),
            bbox: [0., 0., 64., 16.],
            mask: None,
            mask_sha256: None,
            crowd: false,
            ignored: false,
            text: Some("START".into()),
        }];
        r.validate_states()?;
        assert!(r.text_supervised() && r.reader_supervised());
        r.texts[0].text = Some("\u{2603}".into());
        assert!(r.validate_states().is_err());
        r.texts[0].text = Some(String::new());
        assert!(r.validate_states().is_err());
        r.texts[0].text = None;
        r.validate_states()?;
        assert!(r.text_supervised() && !r.reader_supervised());
        r.text_state = Some(AnnotationState::Partial);
        assert!(r.validate_states().is_err());
        Ok(())
    }

    #[test]
    fn inference_partition_matches_the_maintained_inventory() {
        assert_eq!(crate::encoder::parameter_shapes().len(), 417);
        assert_eq!(crate::reader::PARAM_NAMES.len(), 30);
        assert!(super::engine::encoder_tensor("enc_norm/scale"));
        assert!(super::engine::reader_tensor("reader/out/kernel"));
        assert!(!super::engine::encoder_tensor("mtp_block/attn_gate"));
        assert!(!super::engine::reader_tensor("mtp_block/attn_gate"));
        assert!(!super::engine::encoder_tensor("name_head/kernel"));
    }

    #[test]
    fn validation_keeps_test_asset_bytes_sealed() -> Result<()> {
        let scratch = crate::test_support::scratch_root("split-tests")?;
        let directory = scratch.join("sealed");
        fs::create_dir(&directory)?;
        let image_path = directory.join("allowed.png");
        image::RgbImage::new(4, 4).save(&image_path)?;
        let mut train = record();
        train.image = image_path.clone();
        train.image_sha256 = crate::data::file_hash(&image_path)?;
        train.rgb_sha256 = hash(image::open(&image_path)?.to_rgb8().as_raw());
        train.annotation_scope = Some("metadata-only isolation control".into());
        let mut validation = train.clone();
        validation.id = "validation".into();
        validation.group = "validation_parent".into();
        validation.split = "validation".into();
        // Distinct bytes keep the normal RGB-duplicate check meaningful.
        validation.image = directory.join("validation.png");
        image::RgbImage::from_pixel(4, 4, image::Rgb([1, 2, 3])).save(&validation.image)?;
        validation.image_sha256 = crate::data::file_hash(&validation.image)?;
        validation.rgb_sha256 = hash(image::open(&validation.image)?.to_rgb8().as_raw());
        let mut test = train.clone();
        test.id = "sealed".into();
        test.group = "sealed_parent".into();
        test.split = "test".into();
        test.image = directory.join("sealed_bytes_do_not_exist.png");
        test.image_sha256 = "a".repeat(64);
        test.rgb_sha256 = "b".repeat(64);
        let manifest = Manifest {
            schema_version: 2,
            fields: vec![],
            records: vec![train, validation, test],
        };
        let path = directory.join("manifest.json");
        let save = |m: &Manifest| -> Result<()> {
            fs::write(
                &path,
                serde_json::to_vec(&serde_json::json!({
                    "schema_version": m.schema_version,
                    "fields": m.fields,
                    "records": m.records
                }))?,
            )?;
            Ok(())
        };
        save(&manifest)?;
        assert_eq!(Manifest::load(&path)?.records.len(), 3);
        let mut relative = Manifest {
            records: manifest.records.clone(),
            ..manifest.clone()
        };
        for record in &mut relative.records {
            record.image = record
                .image
                .file_name()
                .ok_or_else(|| anyhow::anyhow!("missing fixture filename"))?
                .into();
        }
        save(&relative)?;
        let loaded = Manifest::load(&path)?;
        assert_eq!(loaded.records[0].image, image_path);
        assert_eq!(
            loaded.records[2].image,
            directory.join("sealed_bytes_do_not_exist.png")
        );
        let mut legacy = Manifest {
            schema_version: 1,
            fields: vec![],
            records: manifest.records.clone(),
        };
        for record in &mut legacy.records {
            record.annotation_scope = None;
        }
        save(&legacy)?;
        assert_eq!(Manifest::load(&path)?.records.len(), 3);
        legacy.records.pop();
        save(&legacy)?;
        assert_eq!(Manifest::load(&path)?.records.len(), 2);
        legacy.records[1].split = "unknown".into();
        save(&legacy)?;
        assert!(Manifest::load(&path).is_err());
        legacy.records[1] = legacy.records[0].clone();
        legacy.records[1].id = "duplicate_rgb".into();
        legacy.records[1].split = "validation".into();
        legacy.records[1].group = "validation_parent".into();
        save(&legacy)?;
        assert!(Manifest::load(&path).is_err());
        let missing_mask = InstanceAnnotation {
            id: "metadata_control".into(),
            bbox: [0., 0., 4., 4.],
            mask: Some(directory.join("mask_must_not_be_opened.png")),
            mask_sha256: Some("a".repeat(64)),
            crowd: false,
            ignored: false,
            text: None,
        };
        let mut invalid = manifest.clone();
        invalid.records[0].instances.push(missing_mask.clone());
        invalid.records[1].split = "unknown".into();
        save(&invalid)?;
        assert!(
            Manifest::load(&path)
                .err()
                .ok_or_else(|| anyhow::anyhow!("unknown split accepted"))?
                .to_string()
                .contains("invalid split")
        );
        invalid.records[1].split = "validation".into();
        invalid.records[1].group = invalid.records[0].group.clone();
        save(&invalid)?;
        assert!(
            Manifest::load(&path)
                .err()
                .ok_or_else(|| anyhow::anyhow!("parent conflict accepted"))?
                .to_string()
                .contains("family leaks")
        );
        invalid.records[1].group.clear();
        save(&invalid)?;
        assert!(
            Manifest::load(&path)
                .err()
                .ok_or_else(|| anyhow::anyhow!("missing parent accepted"))?
                .to_string()
                .contains("missing parent")
        );
        let mut bad_hash = manifest.clone();
        bad_hash.records[2].instances.push(missing_mask);
        bad_hash.records[2].instances[0].mask_sha256 = Some("z".repeat(64));
        save(&bad_hash)?;
        assert!(
            Manifest::load(&path)
                .err()
                .ok_or_else(|| anyhow::anyhow!("bad sealed hash accepted"))?
                .to_string()
                .contains("sealed instance mask identity")
        );
        let mut leaked = manifest;
        leaked.records[2].group = leaked.records[0].group.clone();
        save(&leaked)?;
        assert!(Manifest::load(&path).is_err());
        leaked.records[2].group = "sealed_parent".into();
        leaked.records[2].split = "train".into();
        save(&leaked)?;
        assert!(Manifest::load(&path).is_err());
        fs::remove_dir_all(directory)?;
        Ok(())
    }
}
