//! Capability-declared specialist artifacts derived from the canonical Mirage archive.
//!
//! A specialist is the canonical `.cact` container with the payload records that no
//! retained capability consumes replaced by zero-byte `RAW` tombstones. The directory
//! keeps its 806 slots, so the original parser, codebook and record identities are
//! unchanged; only dead payload bytes disappear. A specialist therefore executes
//! without any access to the omitted original payloads.
//!
//! The container is deliberately *not* claimed to be an original Cactus archive. Its
//! capability declaration and removed-record list are recorded in a separate receipt
//! bound to the source hash and to the produced bytes.
use crate::compact::{Archive, VisualWeights};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Header size of the released archive: 49 little-endian `u32` fields.
pub const ARCHIVE_HEADER: usize = 196;
/// Bytes per directory record.
pub const ARCHIVE_ENTRY: usize = 44;
/// Canonical original compact archive identity.
pub const CANONICAL_ARCHIVE_SHA256: &str =
    "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237";
/// Canonical original FP32 checkpoint identity.
pub const CANONICAL_FP32_SHA256: &str =
    "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd";
/// Reader charset record. It is an FP32 code-point array, not a tensor.
pub const READER_CHARSET_RECORD: usize = 804;
/// Semantic tokenizer record. It is a RAW byte blob, not a tensor.
pub const SEMANTIC_TOKENIZER_RECORD: usize = 805;
/// Original directory length. Reduced artifacts keep every positional slot.
pub const ARCHIVE_RECORDS: usize = 806;

/// One original capability a model may retain, optimise or omit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Class-agnostic object proposal head (raw channels 0, 2, 3, 6, 7).
    ObjectLocalisation,
    /// Text-localisation proposal head (raw channels 1, 4, 5, 8, 9).
    TextLocalisation,
    /// Original reader CTC over supplied crops. Needs no encoder and no neck.
    SuppliedCropOcr,
    /// Automatic spotting: detect then read. Needs the encoder and the reader.
    AutomaticOcr,
    /// Original prototype/coefficient instance masks.
    InstanceSegmentation,
    /// Region memory plus the eight-layer decoder under the bounded form grammar.
    SemanticForms,
}
impl Capability {
    /// Every capability, for exhaustive checks.
    pub const ALL: [Capability; 6] = [
        Capability::ObjectLocalisation,
        Capability::TextLocalisation,
        Capability::SuppliedCropOcr,
        Capability::AutomaticOcr,
        Capability::InstanceSegmentation,
        Capability::SemanticForms,
    ];
    /// Stable receipt name.
    pub fn name(self) -> &'static str {
        match self {
            Self::ObjectLocalisation => "object_localisation",
            Self::TextLocalisation => "text_localisation",
            Self::SuppliedCropOcr => "supplied_crop_ocr",
            Self::AutomaticOcr => "automatic_ocr",
            Self::InstanceSegmentation => "instance_segmentation",
            Self::SemanticForms => "semantic_forms",
        }
    }
    /// Whether executing this capability reads the shared visual trunk.
    pub fn needs_trunk(self) -> bool {
        !matches!(self, Self::SuppliedCropOcr)
    }
    /// Whether executing this capability reads the 30-tensor reader graph.
    pub fn needs_reader(self) -> bool {
        matches!(self, Self::SuppliedCropOcr | Self::AutomaticOcr)
    }
    /// Whether executing this capability reads the mask heads.
    pub fn needs_mask(self) -> bool {
        self == Self::InstanceSegmentation
    }
    /// Whether executing this capability reads region memory and the decoder.
    pub fn needs_semantic(self) -> bool {
        self == Self::SemanticForms
    }
}

/// Named component of the deployed graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Component {
    /// Original encoder, 417 tensors.
    Encoder,
    /// Dense neck and raw ten-channel head, 18 tensors.
    Neck,
    /// Prototype, coefficient and edge heads, 17 tensors.
    MaskHeads,
    /// Region memory, 4 tensors.
    RegionMemory,
    /// Semantic decoder, 56 arrays.
    SemanticDecoder,
    /// Original reader, 30 tensors.
    Reader,
}
impl Component {
    /// Every component, for exhaustive checks.
    pub const ALL: [Component; 6] = [
        Component::Encoder,
        Component::Neck,
        Component::MaskHeads,
        Component::RegionMemory,
        Component::SemanticDecoder,
        Component::Reader,
    ];
    /// Stable receipt name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::Neck => "neck",
            Self::MaskHeads => "mask_heads",
            Self::RegionMemory => "region_memory",
            Self::SemanticDecoder => "semantic_decoder",
            Self::Reader => "reader",
        }
    }
    /// Whether a capability needs this component.
    pub fn required_by(self, capability: Capability) -> bool {
        match self {
            Self::Encoder | Self::Neck => capability.needs_trunk(),
            Self::MaskHeads => capability.needs_mask(),
            Self::RegionMemory | Self::SemanticDecoder => capability.needs_semantic(),
            Self::Reader => capability.needs_reader(),
        }
    }
}

/// Stored contract kind discriminator. Report kinds have their own suffix; this exact
/// value is the only one `Contract::validate` accepts.
pub const CONTRACT_KIND: &str = "paramend-specialist";

/// Declared adaptation contract for one specialist. This is the machine-readable
/// half of `contracts/mirage-adaptation.md`; a developer edits the JSON, not prose.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    /// Contract schema version.
    pub schema_version: u32,
    /// Receipt kind discriminator.
    pub kind: String,
    /// Stable specialist name.
    pub name: String,
    /// Canonical source archive identity this specialist was derived from.
    pub source_archive_sha256: String,
    /// Capabilities the specialist provides and must not lose.
    pub retained: Vec<Capability>,
    /// Capabilities this specialist was adapted for.
    pub optimised: Vec<Capability>,
    /// Capabilities deliberately omitted. Their components are physically removed.
    pub ignored: Vec<Capability>,
    /// SHA-256 of the derived artifact this contract describes, once derived.
    ///
    /// This is what lets a deployment verify a specialist with no access to the
    /// canonical archive: the artifact is checked against the contract that ships with
    /// it, and the contract is checked against the canonical source only at derivation
    /// time. An untrusted artifact can therefore execute nothing it does not declare.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_sha256: Option<String>,
    /// Required-task endpoints and their identity, free-form for provenance.
    pub evaluation: Vec<String>,
    /// Additional resource objective notes, free-form for provenance.
    #[serde(default)]
    pub resource_objectives: Vec<String>,
}
impl Contract {
    /// Check the schema, identities and transitive capability declarations.
    ///
    /// # Errors
    /// Rejects invalid names/digests, duplicate or missing declarations, and
    /// capabilities whose required proposal or reader capability is omitted.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema_version == 1 && self.kind == CONTRACT_KIND,
            "unsupported specialist contract kind or version"
        );
        ensure!(
            !self.name.is_empty()
                && self
                    .name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'),
            "invalid specialist name"
        );
        // The source may be the canonical archive or an adapted original-format archive
        // derived from it. It must at least be a real digest, and a canonical source is
        // recorded explicitly so a receipt can distinguish the two.
        ensure!(
            self.source_archive_sha256.len() == 64
                && self
                    .source_archive_sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit()),
            "specialist source is not a SHA-256"
        );
        if let Some(digest) = &self.artifact_sha256 {
            ensure!(
                digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
                "specialist artifact identity is not a SHA-256"
            );
        }
        ensure!(
            !self.retained.is_empty(),
            "specialist retains no capability"
        );
        let sets = [&self.retained, &self.optimised, &self.ignored];
        for (i, set) in sets.iter().enumerate() {
            let unique: BTreeSet<_> = set.iter().collect();
            ensure!(unique.len() == set.len(), "duplicate capability in set {i}");
        }
        ensure!(
            self.optimised.iter().all(|c| self.retained.contains(c)),
            "optimised capability is not retained"
        );
        ensure!(
            self.ignored.iter().all(|c| !self.retained.contains(c)),
            "capability is both retained and ignored"
        );
        ensure!(
            self.retained
                .iter()
                .chain(&self.ignored)
                .collect::<BTreeSet<_>>()
                .len()
                == self.retained.len() + self.ignored.len()
                && Capability::ALL
                    .iter()
                    .all(|c| { self.retained.contains(c) || self.ignored.contains(c) }),
            "every capability must be either retained or explicitly ignored"
        );
        // A retained capability must not silently depend on an omitted one. Automatic
        // spotting is detect-then-read, so it performs supplied-crop reading and cannot
        // be claimed without it.
        if self.retained.contains(&Capability::AutomaticOcr) {
            ensure!(
                self.retained.contains(&Capability::SuppliedCropOcr)
                    && self.retained.contains(&Capability::TextLocalisation),
                "automatic OCR requires supplied-crop reading and text localisation"
            );
        }
        if self.retained.contains(&Capability::InstanceSegmentation) {
            ensure!(
                self.retained.contains(&Capability::ObjectLocalisation),
                "instance segmentation requires object localisation"
            );
        }
        if self.retained.contains(&Capability::SemanticForms) {
            ensure!(
                self.retained.contains(&Capability::ObjectLocalisation)
                    && self.retained.contains(&Capability::TextLocalisation),
                "semantic forms require both proposal kinds for region memory"
            );
        }
        Ok(())
    }
    /// True when this specialist was derived directly from the canonical baseline.
    /// A specialist derived from an adapted archive reports false, and must not be
    /// described as a baseline-derived reduction.
    pub fn from_canonical_baseline(&self) -> bool {
        self.source_archive_sha256 == CANONICAL_ARCHIVE_SHA256
    }
    /// Components that must be materialised to serve the retained capabilities.
    pub fn required_components(&self) -> BTreeSet<Component> {
        Component::ALL
            .into_iter()
            .filter(|c| self.retained.iter().any(|cap| c.required_by(*cap)))
            .collect()
    }
}

/// Per-capability record closure of the canonical archive.
///
/// The sets are derived from the compiled binding tables, so they cannot drift from
/// what the execution graph actually reads.
#[derive(Clone, Debug, Serialize)]
pub struct RecordClosure {
    /// Archive record index.
    pub record: usize,
    /// Owning logical tensor or archive role.
    pub owner: String,
    /// Stored payload bytes in the canonical archive.
    pub bytes: usize,
}

/// The complete canonical record partition: which records each component owns.
pub struct Partition {
    encoder: BTreeSet<usize>,
    neck: BTreeSet<usize>,
    mask: BTreeSet<usize>,
    region_memory: BTreeSet<usize>,
    semantic: BTreeSet<usize>,
    reader: BTreeSet<usize>,
}
impl Partition {
    /// Derive the partition from the compiled binding tables.
    pub fn canonical() -> Result<Self> {
        let visual: BTreeMap<String, VisualBinding> =
            serde_json::from_str(include_str!("compact/visual_records.json"))?;
        let cq: Vec<CqBinding> = serde_json::from_str(include_str!("compact/cq_records.json"))?;
        let positional: serde_json::Value =
            serde_json::from_str(include_str!("compact/positional_records.json"))?;
        let (mut encoder, mut neck, mut mask, mut region_memory, mut semantic, mut reader) = (
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::new(),
        );
        for (name, binding) in &visual {
            if name.starts_with("reader/") {
                reader.insert(binding.record);
            } else if name.starts_with("slot_") || name == "pe_gate" {
                region_memory.insert(binding.record);
            } else if name.starts_with("dense/proto")
                || name.starts_with("dense/coef")
                || name.starts_with("dense/edge")
            {
                mask.insert(binding.record);
            } else if name.starts_with("dense/") {
                neck.insert(binding.record);
            } else {
                encoder.insert(binding.record);
            }
        }
        for binding in &cq {
            if let Some(existing) = visual.get(&binding.name) {
                ensure!(
                    existing.record == binding.entry,
                    "CQ and visual record binding disagree"
                );
            } else {
                semantic.insert(binding.entry);
            }
        }
        let families = positional["families"]
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("positional map has no families"))?;
        for values in families.values() {
            for value in values
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("positional family is not a list"))?
            {
                semantic.insert(
                    value
                        .as_u64()
                        .ok_or_else(|| anyhow::anyhow!("positional record is not an integer"))?
                        as usize,
                );
            }
        }
        // These controls are read directly by routed.rs, incremental.rs and
        // session.rs. They are absent from the CQ and per-layer binding tables.
        semantic.extend(217..=222);
        semantic.extend([226, 227, 231, 235, 236]);
        let sets = [&encoder, &neck, &mask, &region_memory, &semantic, &reader];
        let mut claimed = BTreeSet::new();
        for set in sets {
            for record in set {
                ensure!(
                    claimed.insert(*record),
                    "duplicate specialist record ownership: {record}"
                );
            }
        }
        // Record 0 is the tied embedding / reference table. It is read by the semantic
        // decoder only, and it is listed with the semantic CQ plan already.
        Ok(Self {
            encoder,
            neck,
            mask,
            region_memory,
            semantic,
            reader,
        })
    }
    fn set(&self, component: Component) -> &BTreeSet<usize> {
        match component {
            Component::Encoder => &self.encoder,
            Component::Neck => &self.neck,
            Component::MaskHeads => &self.mask,
            Component::RegionMemory => &self.region_memory,
            Component::SemanticDecoder => &self.semantic,
            Component::Reader => &self.reader,
        }
    }
    /// Records required to serve a contract's retained capabilities.
    pub fn required(&self, contract: &Contract) -> BTreeSet<usize> {
        let components = contract.required_components();
        let mut out = BTreeSet::new();
        for component in &components {
            out.extend(self.set(*component).iter().copied());
        }
        // The reader charset is an archive-level record that identifies the OCR contract,
        // so it is kept exactly when the reader is. The semantic tokenizer is kept exactly
        // when the decoder is: an OCR-only specialist has no use for 8203 token pieces and
        // keeping them would defeat the reduction this contract exists to express.
        if components.contains(&Component::Reader) {
            out.insert(READER_CHARSET_RECORD);
        }
        if components.contains(&Component::SemanticDecoder) {
            out.insert(SEMANTIC_TOKENIZER_RECORD);
        }
        out
    }
    /// Records a contract drops, given the archive's record count.
    ///
    /// This is the complement of [`Partition::required`] over the whole directory, so
    /// it cannot omit an archive-level record the component sets do not name. Records
    /// The unresolved record 237 has no execution read in the maintained
    /// compact decoder. It remains outside the declared closure.
    pub fn removed(&self, contract: &Contract, count: usize) -> BTreeSet<usize> {
        let required = self.required(contract);
        (0..count).filter(|r| !required.contains(r)).collect()
    }
    /// Component or archive role that owns one record. A record in no component
    /// set is an archive-level fixed record.
    pub fn owner(&self, record: usize) -> &'static str {
        for (set, name) in [
            (&self.encoder, "encoder"),
            (&self.neck, "neck"),
            (&self.mask, "mask_heads"),
            (&self.region_memory, "region_memory"),
            (&self.semantic, "semantic_decoder"),
            (&self.reader, "reader"),
        ] {
            if set.contains(&record) {
                return name;
            }
        }
        if record == READER_CHARSET_RECORD {
            "reader_charset"
        } else if record == SEMANTIC_TOKENIZER_RECORD {
            "semantic_tokenizer"
        } else {
            "archive_fixed"
        }
    }
}
#[derive(Debug, Deserialize)]
struct VisualBinding {
    record: usize,
}
#[derive(Debug, Deserialize)]
struct CqBinding {
    entry: usize,
    name: String,
    shape: Vec<usize>,
    bits: usize,
}

fn u32le(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize
}
fn u64le(bytes: &[u8], at: usize) -> usize {
    usize::try_from(u64::from_le_bytes(
        bytes[at..at + 8].try_into().unwrap_or([0; 8]),
    ))
    .unwrap_or(0)
}

/// One record as written into a reduced archive.
fn directory(bytes: &[u8], record: usize, table: usize) -> [u8; ARCHIVE_ENTRY] {
    let at = table + ARCHIVE_ENTRY * record;
    let mut out = [0u8; ARCHIVE_ENTRY];
    out.copy_from_slice(&bytes[at..at + ARCHIVE_ENTRY]);
    out
}

/// Result of deriving a reduced archive.
#[derive(Clone, Debug, Serialize)]
pub struct Reduction {
    /// Produced archive bytes.
    #[serde(skip)]
    pub bytes: Vec<u8>,
    /// SHA-256 of the produced archive.
    pub artifact_sha256: String,
    /// Canonical source identity.
    pub source_sha256: String,
    /// Records kept byte-identically.
    pub retained_records: usize,
    /// Records replaced by zero-byte RAW tombstones.
    pub removed_records: usize,
    /// Canonical payload bytes of the retained records.
    pub retained_bytes: usize,
    /// Canonical payload bytes of the removed records.
    pub removed_bytes: usize,
    /// Canonical archive length.
    pub source_bytes: usize,
    /// Produced archive length.
    pub artifact_bytes: usize,
    /// Indexed removed records.
    pub removed: Vec<usize>,
    /// True when the input contract already carried an artifact identity, which this
    /// derivation supersedes. The receipt reports it so a stale contract is visible.
    pub contract_identity_superseded: bool,
}

/// Build a reduced archive from the original-format source named by the contract.
///
/// Every retained record keeps its canonical bytes, offset-independent payload and
/// declared precision. Every removed record becomes a zero-byte `RAW` tombstone with
/// an empty shape, which the original directory parser accepts and which no execution
/// path can read. The header, codebook and the 806-slot directory layout are preserved.
///
/// # Errors
/// Rejects a non-canonical source, a contract that omits a capability another retained
/// capability needs, a partition that does not account for every record, and any
/// resulting archive the standard parser does not accept.
pub fn reduce(source: &[u8], contract: &Contract) -> Result<Reduction> {
    contract.validate()?;
    // A contract may carry the identity of a previous derivation. Deriving is exactly
    // how that identity gets refreshed, but a caller must not believe the stale value
    // was honoured, so the mismatch is surfaced rather than silently overwritten.
    let stale_identity = contract.artifact_sha256.is_some();
    // The source must be the archive the contract names. It is normally the canonical
    // archive, but an adapted original-format archive may also be reduced, which is how
    // a specialist is derived from *trained* weights rather than from the baseline.
    ensure!(
        crate::semantic::paramend_sha256(source) == contract.source_archive_sha256,
        "specialist source does not match the contract's declared source"
    );
    let archive = Archive::parse(source)?;
    let count = archive.entries.len();
    ensure!(
        count == ARCHIVE_RECORDS,
        "specialist source record count differs"
    );
    ensure!(
        archive.entries.iter().all(|entry| entry.bytes > 0),
        "reduction source must be a full original-format archive, not a specialist"
    );
    // A declared source digest identifies bytes; it does not validate their
    // required tensor dimensions. Reject a broken source before producing output.
    VisualWeights::from_reduced_archive(source.to_vec().into(), contract.required_components())?;
    if contract
        .required_components()
        .contains(&Component::SemanticDecoder)
    {
        validate_decoder_records(&archive)?;
    }
    let codebook_len = u32le(source, 8);
    let table = ARCHIVE_HEADER + codebook_len * 4;
    let partition = Partition::canonical()?;
    let required = partition.required(contract);
    let removed = partition.removed(contract, count);
    ensure!(
        required.iter().all(|r| *r < count) && removed.iter().all(|r| *r < count),
        "partition names a record outside the archive"
    );
    ensure!(
        required.is_disjoint(&removed),
        "a record is both retained and removed"
    );
    ensure!(
        !required.is_empty() && required.len() + removed.len() <= count,
        "impossible record partition"
    );

    let mut output = Vec::with_capacity(source.len());
    output.extend_from_slice(&source[..table]);
    let header_end = ARCHIVE_HEADER + codebook_len * 4;
    let mut payload_at = header_end + ARCHIVE_ENTRY * count;
    let mut payload = Vec::new();
    let mut retained_bytes = 0usize;
    let mut removed_bytes = 0usize;
    for record in 0..count {
        let entry = directory(source, record, table);
        let bytes = u64le(source, table + ARCHIVE_ENTRY * record + 28);
        if required.contains(&record) {
            let offset = u64le(source, table + ARCHIVE_ENTRY * record + 20);
            payload.extend_from_slice(&source[offset..offset + bytes]);
            let mut rewritten = entry;
            rewritten[20..28].copy_from_slice(&(payload_at as u64).to_le_bytes());
            output.extend_from_slice(&rewritten);
            payload_at += bytes;
            retained_bytes += bytes;
        } else {
            // Zero-byte RAW tombstone: dtype 4, rank 0, empty shape. The offset is the
            // end of the record table, which is inside the archive and therefore passes
            // the parser's `offset >= table` bound, and its zero extent can never overlap
            // a real payload. Group and bits are zeroed rather than copied, because they
            // describe a quantization that no longer exists and a stale value would
            // invite a wrong reconstruction.
            let mut tombstone = [0u8; ARCHIVE_ENTRY];
            tombstone[0] = 4;
            tombstone[1] = 0;
            tombstone[20..28].copy_from_slice(&(payload_at as u64).to_le_bytes());
            tombstone[28..36].copy_from_slice(&0u64.to_le_bytes());
            output.extend_from_slice(&tombstone);
            removed_bytes += bytes;
        }
    }
    ensure!(
        output.len() == header_end + ARCHIVE_ENTRY * count,
        "directory length changed"
    );
    output.extend_from_slice(&payload);
    // The produced container must satisfy the original parser and every retained tensor.
    let produced = Archive::parse(&output).context("reduced archive is not a valid container")?;
    ensure!(produced.entries.len() == count, "record count changed");
    for record in 0..count {
        if required.contains(&record) {
            ensure!(
                produced.blob(record)?
                    == &source[{
                        let offset = u64le(source, table + ARCHIVE_ENTRY * record + 20);
                        let bytes = u64le(source, table + ARCHIVE_ENTRY * record + 28);
                        offset..offset + bytes
                    }],
                "retained payload changed at record {record}"
            );
        } else {
            ensure!(
                produced.entries[record].dtype == 4
                    && produced.entries[record].bytes == 0
                    && produced.entries[record].shape.is_empty(),
                "removed record {record} is not a tombstone"
            );
        }
    }
    let artifact_bytes = output.len();
    let artifact_sha256 = crate::semantic::paramend_sha256(&output);
    let removed: Vec<usize> = removed.into_iter().collect();
    Ok(Reduction {
        contract_identity_superseded: stale_identity,
        bytes: output,
        artifact_sha256,
        source_sha256: contract.source_archive_sha256.clone(),
        retained_records: required.len(),
        removed_records: removed.len(),
        retained_bytes,
        removed_bytes,
        source_bytes: source.len(),
        artifact_bytes,
        removed,
    })
}

/// A validated specialist archive plus its declared contract.
pub struct Specialist {
    contract: Contract,
    bytes: std::sync::Arc<[u8]>,
    weights: VisualWeights,
    artifact_sha256: String,
    retained_records: usize,
    removed_records: usize,
}
impl Specialist {
    /// Load a reduced artifact, checking it against the canonical source and the
    /// contract that claims it. The canonical source is used only for byte-preservation
    /// checks and is not retained.
    ///
    /// # Errors
    /// Rejects a contract/source mismatch, a modified retained record, a live payload in
    /// a removed slot, a missing tombstone, an unknown record count and any archive the
    /// standard parser refuses.
    pub fn load(bytes: Vec<u8>, source: &[u8], contract: &Contract) -> Result<Self> {
        contract.validate()?;
        ensure!(
            crate::semantic::paramend_sha256(source) == contract.source_archive_sha256,
            "specialist source does not match the contract's declared source"
        );
        let original = Archive::parse(source)?;
        let reduced = Archive::parse(&bytes)?;
        let count = original.entries.len();
        ensure!(
            count == ARCHIVE_RECORDS && reduced.entries.len() == count,
            "specialist record count differs"
        );
        ensure!(
            bytes.len() >= ARCHIVE_HEADER && bytes[..ARCHIVE_HEADER] == source[..ARCHIVE_HEADER],
            "specialist header differs from the canonical archive"
        );
        let codebook_len = u32le(source, 8);
        let table = ARCHIVE_HEADER + codebook_len * 4;
        ensure!(
            bytes[ARCHIVE_HEADER..table] == source[ARCHIVE_HEADER..table],
            "specialist codebook differs"
        );
        let partition = Partition::canonical()?;
        let required = partition.required(contract);
        let removed = partition.removed(contract, count);
        for record in 0..count {
            if required.contains(&record) {
                let mut expected = original.entries[record].clone();
                expected.offset = reduced.entries[record].offset;
                ensure!(
                    reduced.entries[record] == expected,
                    "retained record {record} metadata differs from the source"
                );
                let offset = u64le(source, table + ARCHIVE_ENTRY * record + 20);
                let size = u64le(source, table + ARCHIVE_ENTRY * record + 28);
                let kept = reduced.blob(record)?;
                ensure!(
                    kept.len() == size && kept == &source[offset..offset + size],
                    "retained record {record} differs from the canonical payload"
                );
            } else {
                ensure!(
                    removed.contains(&record),
                    "record {record} is neither required nor declared removed"
                );
                let entry = &reduced.entries[record];
                ensure!(
                    entry.dtype == 4 && entry.bytes == 0 && entry.shape.is_empty(),
                    "removed record {record} carries a live payload"
                );
            }
        }
        let artifact_sha256 = crate::semantic::paramend_sha256(&bytes);
        if let Some(expected) = &contract.artifact_sha256 {
            ensure!(
                &artifact_sha256 == expected,
                "specialist artifact identity differs"
            );
        }
        let bytes: std::sync::Arc<[u8]> = bytes.into();
        let weights =
            VisualWeights::from_reduced_archive(bytes.clone(), contract.required_components())?;
        Ok(Self {
            contract: contract.clone(),
            bytes,
            weights,
            artifact_sha256,
            retained_records: required.len(),
            removed_records: removed.len(),
        })
    }
    /// Load and validate a specialist **without** the canonical archive.
    ///
    /// This is the deployment path: the artifact is checked against the identity its own
    /// contract declares, and against the structural invariants that follow from the
    /// contract alone — every declared component's tensor binds to a live record, every
    /// record outside those components is a tombstone, and the directory, codebook and
    /// header are well-formed. Nothing here needs the omitted original bytes.
    ///
    /// What this cannot prove is that a retained payload still equals the canonical one.
    /// Only [`Specialist::load`] can, and that check belongs to derivation and audit, not
    /// to deployment.
    ///
    /// # Errors
    /// Rejects a contract with no artifact identity, a hash mismatch, a record-count
    /// change, a live payload outside the declared components, a tombstone inside them,
    /// or any archive the standard parser refuses.
    pub fn open(bytes: Vec<u8>, contract: &Contract) -> Result<Self> {
        contract.validate()?;
        let expected = contract
            .artifact_sha256
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("contract declares no artifact identity"))?;
        let sha = crate::semantic::paramend_sha256(&bytes);
        ensure!(sha == expected, "specialist artifact identity differs");
        let archive = Archive::parse(&bytes)?;
        let count = archive.entries.len();
        ensure!(count == ARCHIVE_RECORDS, "specialist record count differs");
        let partition = Partition::canonical()?;
        let required = partition.required(contract);
        ensure!(
            required.iter().all(|r| *r < count),
            "contract names a record outside the artifact"
        );
        // Every record the contract does not claim must be a tombstone, and every record
        // it does claim must be live. This is checked structurally, with no reference to
        // the canonical payloads.
        for record in 0..count {
            let entry = &archive.entries[record];
            if required.contains(&record) {
                ensure!(
                    entry.bytes > 0 && (entry.dtype != 4 || record == SEMANTIC_TOKENIZER_RECORD),
                    "record {record} is required by the contract but carries no payload"
                );
            } else {
                ensure!(
                    entry.dtype == 4 && entry.bytes == 0 && entry.shape.is_empty(),
                    "record {record} is not declared but carries a live payload"
                );
            }
        }
        if contract
            .required_components()
            .contains(&Component::SemanticDecoder)
        {
            validate_decoder_records(&archive)?;
        }
        let weights = VisualWeights::from_reduced_archive(
            bytes.clone().into(),
            contract.required_components(),
        )?;
        Ok(Self {
            contract: contract.clone(),
            bytes: bytes.into(),
            weights,
            artifact_sha256: sha,
            retained_records: required.len(),
            removed_records: count - required.len(),
        })
    }
    /// Produced archive bytes.
    pub fn bytes(&self) -> std::sync::Arc<[u8]> {
        self.bytes.clone()
    }
    /// Declared contract.
    pub fn contract(&self) -> &Contract {
        &self.contract
    }
    /// Produced archive identity.
    pub fn artifact_sha256(&self) -> &str {
        &self.artifact_sha256
    }
    /// Kept record count.
    pub fn retained_records(&self) -> usize {
        self.retained_records
    }
    /// Removed record count.
    pub fn removed_records(&self) -> usize {
        self.removed_records
    }
    /// Reduced archive view with the contract's component bindings.
    pub fn archive(&self) -> Result<Archive<'_>> {
        self.weights.archive()
    }
    /// Validated weight source restricted to the retained components.
    pub fn weights(&self) -> &VisualWeights {
        &self.weights
    }
    /// Move the validated weight source out, for a loader that owns it.
    pub fn take_weights(self) -> VisualWeights {
        self.weights
    }
}

/// Validate decoder records outside the visual binding table before deployment.
fn validate_decoder_records(archive: &Archive<'_>) -> Result<()> {
    let cq: Vec<CqBinding> = serde_json::from_str(include_str!("compact/cq_records.json"))?;
    let visual: BTreeMap<String, VisualBinding> =
        serde_json::from_str(include_str!("compact/visual_records.json"))?;
    for binding in cq {
        if visual.contains_key(&binding.name) {
            continue;
        }
        let entry = &archive.entries[binding.entry];
        ensure!(
            entry.dtype == 3 && entry.shape == binding.shape && entry.bits == binding.bits,
            "specialist decoder record {} layout differs",
            binding.entry
        );
    }
    let positional: serde_json::Value =
        serde_json::from_str(include_str!("compact/positional_records.json"))?;
    let shapes: BTreeMap<String, Vec<usize>> =
        serde_json::from_str(include_str!("semantic_shapes.json"))?;
    for (name, records) in positional["families"]
        .as_object()
        .context("missing positional families")?
    {
        let shape = shapes.get(name).context("unknown positional tensor")?;
        for record in records.as_array().context("invalid positional family")? {
            let record = record.as_u64().context("invalid positional record")? as usize;
            let local = if shape.len() == 1 {
                &[1][..]
            } else {
                &shape[1..]
            };
            archive
                .float_record(record, local)
                .with_context(|| format!("specialist positional record {record}: {name}"))?;
        }
    }
    for (record, shape) in [
        (217, vec![8]),
        (218, vec![8]),
        (219, vec![8]),
        (220, vec![8, 4]),
        (221, vec![8, 4]),
        (222, vec![8, 4, 4]),
        (226, vec![512]),
        (227, vec![512]),
        (231, vec![4, 512]),
        (235, vec![4, 512]),
        (236, vec![512]),
    ] {
        archive
            .float_record(record, &shape)
            .with_context(|| format!("specialist decoder control {record}"))?;
    }
    crate::compact::Vocabulary::from_archive(archive)?;
    Ok(())
}

impl VisualWeights {
    /// Bind a validated specialist archive. The archive must contain every tensor
    /// binding its retained components require.
    ///
    /// # Errors
    /// Rejects a tensor whose record is absent or a tombstone, and any binding whose
    /// component was not requested by the contract.
    pub fn from_reduced_archive(
        bytes: std::sync::Arc<[u8]>,
        components: BTreeSet<Component>,
    ) -> Result<Self> {
        let archive = Archive::parse(&bytes)?;
        let bindings: BTreeMap<String, ReducedBinding> =
            serde_json::from_str(include_str!("compact/visual_records.json"))?;
        let mut retained = Vec::new();
        for (name, binding) in bindings {
            if !components.contains(&component_of(&name)) {
                continue;
            }
            let entry = archive
                .entries
                .get(binding.record)
                .ok_or_else(|| anyhow::anyhow!("specialist binding outside archive"))?;
            ensure!(
                entry.dtype != 4 && entry.bytes > 0,
                "specialist tensor {name} occupies a removed record {}",
                binding.record
            );
            let expected = if binding.transpose {
                ensure!(
                    binding.shape.len() == 2,
                    "invalid transposed specialist binding"
                );
                vec![binding.shape[1], binding.shape[0]]
            } else if binding.shape.len() == 4 {
                vec![binding.shape[..3].iter().product(), binding.shape[3]]
            } else {
                binding.shape.clone()
            };
            ensure!(
                entry.shape == expected,
                "specialist tensor {name} dimensions differ"
            );
            retained.push(name);
        }
        Self::from_retained_bindings(bytes, retained)
    }
}
#[derive(Clone, Debug, Deserialize)]
struct ReducedBinding {
    record: usize,
    shape: Vec<usize>,
    transpose: bool,
}

/// Component that owns a compiled visual tensor name.
pub fn component_of(name: &str) -> Component {
    if name.starts_with("reader/") {
        Component::Reader
    } else if name.starts_with("slot_") || name == "pe_gate" {
        Component::RegionMemory
    } else if name.starts_with("dense/proto")
        || name.starts_with("dense/coef")
        || name.starts_with("dense/edge")
    {
        Component::MaskHeads
    } else if name.starts_with("dense/") {
        Component::Neck
    } else {
        Component::Encoder
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_contract() -> Contract {
        Contract {
            schema_version: 1,
            kind: CONTRACT_KIND.into(),
            name: "text-localisation".into(),
            source_archive_sha256: CANONICAL_ARCHIVE_SHA256.into(),
            retained: vec![Capability::TextLocalisation, Capability::ObjectLocalisation],
            optimised: vec![Capability::TextLocalisation],
            ignored: vec![
                Capability::SuppliedCropOcr,
                Capability::AutomaticOcr,
                Capability::InstanceSegmentation,
                Capability::SemanticForms,
            ],
            artifact_sha256: None,
            evaluation: vec!["text proposal recall at IoU 0.5".into()],
            resource_objectives: vec!["reduce stored archive bytes".into()],
        }
    }

    #[test]
    fn contract_rejects_retained_and_ignored_conflict() {
        let mut c = text_contract();
        c.ignored.push(Capability::TextLocalisation);
        assert!(c.validate().is_err());
    }
    #[test]
    fn contract_requires_exhaustive_capability_declaration() {
        let mut c = text_contract();
        c.ignored.clear();
        assert!(c.validate().is_err());
    }
    #[test]
    fn contract_rejects_wrong_kind_unsupported_version_and_mixed_forms() {
        let mut c = text_contract();
        assert!(c.validate().is_ok());
        c.kind = "paramend-specialist-info".into();
        assert!(
            c.validate().is_err(),
            "a report discriminator is not a stored contract"
        );
        c.kind = String::new();
        assert!(c.validate().is_err());
        let mut c = text_contract();
        c.schema_version = 2;
        assert!(
            c.validate().is_err(),
            "unsupported contract version must be refused"
        );
        c.schema_version = 0;
        assert!(c.validate().is_err());
        let mut c = text_contract();
        c.kind = "paramend-specialist-read-region".into();
        assert!(
            c.validate().is_err(),
            "another report kind is not a stored contract"
        );
    }
    #[test]
    fn contract_rejects_automatic_ocr_without_supplied_crop_reading() {
        let mut c = text_contract();
        c.retained.push(Capability::AutomaticOcr);
        c.ignored.retain(|x| *x != Capability::AutomaticOcr);
        assert!(c.validate().is_err());
        c.retained.push(Capability::SuppliedCropOcr);
        c.ignored.retain(|x| *x != Capability::SuppliedCropOcr);
        assert!(c.validate().is_ok());
    }
    #[test]
    fn contract_rejects_missing_proposal_dependencies() {
        let mut c = text_contract();
        c.retained.push(Capability::InstanceSegmentation);
        c.ignored
            .retain(|cap| *cap != Capability::InstanceSegmentation);
        c.retained
            .retain(|cap| *cap != Capability::ObjectLocalisation);
        c.ignored.push(Capability::ObjectLocalisation);
        assert!(c.validate().is_err());
        c.retained
            .retain(|cap| *cap != Capability::InstanceSegmentation);
        c.ignored.push(Capability::InstanceSegmentation);
        c.retained.push(Capability::SemanticForms);
        c.ignored.retain(|cap| *cap != Capability::SemanticForms);
        assert!(c.validate().is_err());
    }

    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn adapted_source_identity_is_reported_and_metadata_is_checked() -> Result<()> {
        let mut source = canonical()?;
        let table = ARCHIVE_HEADER + u32le(&source, 8) * 4;
        let offset = u64le(&source, table + 774 * ARCHIVE_ENTRY + 20);
        source[offset] ^= 1; // change a dropped reader payload, not the baseline file
        let mut contract = text_contract();
        contract.source_archive_sha256 = crate::semantic::paramend_sha256(&source);
        let reduction = reduce(&source, &contract)?;
        assert_eq!(reduction.source_sha256, contract.source_archive_sha256);
        assert!(!contract.from_canonical_baseline());
        let record = Partition::canonical()?
            .required(&contract)
            .into_iter()
            .find(|record| {
                let at = table + record * ARCHIVE_ENTRY;
                reduction.bytes[at + 1] == 2
                    && u32le(&reduction.bytes, at + 4) != u32le(&reduction.bytes, at + 8)
            })
            .context("no rectangular tensor")?;
        let mut tampered = reduction.bytes;
        let at = table + record * ARCHIVE_ENTRY;
        let first = tampered[at + 4..at + 8].to_vec();
        let second = tampered[at + 8..at + 12].to_vec();
        tampered[at + 4..at + 8].copy_from_slice(&second);
        tampered[at + 8..at + 12].copy_from_slice(&first);
        // Equal element counts and unchanged payloads are insufficient.
        assert!(Specialist::load(tampered.clone(), &source, &contract).is_err());
        contract.artifact_sha256 = Some(crate::semantic::paramend_sha256(&tampered));
        assert!(Specialist::open(tampered, &contract).is_err());
        finish_specialist(
            "specialist.adapted_source_identity_is_reported_and_metadata_is_checked",
            6,
            4,
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn semantic_specialist_preserves_decoder_controls_and_executes() -> Result<()> {
        let source = canonical()?;
        let mut contract = text_contract();
        contract.retained.push(Capability::SemanticForms);
        contract
            .ignored
            .retain(|cap| *cap != Capability::SemanticForms);
        let reduction = reduce(&source, &contract)?;
        contract.artifact_sha256 = Some(reduction.artifact_sha256);
        let specialist = Specialist::open(reduction.bytes, &contract)?;
        let original = Archive::parse(&source)?;
        let reduced = specialist.archive()?;
        for record in (217..=222).chain([226, 227, 231, 235, 236]) {
            assert_eq!(original.blob(record)?, reduced.blob(record)?);
        }
        let vocab = crate::compact::Vocabulary::from_archive(&reduced)?;
        let memory = vec![0.01; 512];
        let mut full = crate::compact::Session::new(&original, &memory, &[true])?;
        let mut subset = crate::compact::Session::new(&reduced, &memory, &[true])?;
        // Four steps exercise both Engram n-gram orders, routing and final norm.
        for token in [vocab.bos, vocab.id("<|en|>")?, vocab.eos, vocab.bos] {
            assert_eq!(
                full.step(token).context("full decoder step")?,
                subset.step(token).context("reduced decoder step")?
            );
        }
        finish_specialist(
            "specialist.semantic_specialist_preserves_decoder_controls_and_executes",
            12,
            10,
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn deployment_rejects_changed_directory_length() -> Result<()> {
        let source = canonical()?;
        let mut contract = text_contract();
        let mut bytes = reduce(&source, &contract)?.bytes;
        bytes[4..8].copy_from_slice(&805u32.to_le_bytes());
        contract.artifact_sha256 = Some(crate::semantic::paramend_sha256(&bytes));
        assert!(Specialist::open(bytes, &contract).is_err());
        finish_specialist(
            "specialist.deployment_rejects_changed_directory_length",
            2,
            1,
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn reduction_rejects_incomplete_and_malformed_declared_sources() -> Result<()> {
        let source = canonical()?;
        let mut contract = text_contract();
        let subset = reduce(&source, &contract)?;
        contract.source_archive_sha256 = subset.artifact_sha256;
        assert!(reduce(&subset.bytes, &contract).is_err());
        let mut malformed = source;
        let table = ARCHIVE_HEADER + u32le(&malformed, 8) * 4;
        let record = Partition::canonical()?
            .required(&text_contract())
            .into_iter()
            .find(|record| {
                let at = table + record * ARCHIVE_ENTRY;
                malformed[at] == 1
                    && malformed[at + 1] == 2
                    && u32le(&malformed, at + 4) != u32le(&malformed, at + 8)
            })
            .context("no rectangular float source tensor")?;
        let at = table + record * ARCHIVE_ENTRY;
        let first = malformed[at + 4..at + 8].to_vec();
        let second = malformed[at + 8..at + 12].to_vec();
        malformed[at + 4..at + 8].copy_from_slice(&second);
        malformed[at + 8..at + 12].copy_from_slice(&first);
        contract.source_archive_sha256 = crate::semantic::paramend_sha256(&malformed);
        assert!(reduce(&malformed, &contract).is_err());
        finish_specialist(
            "specialist.reduction_rejects_incomplete_and_malformed_declared_sources",
            6,
            4,
        )?;
        Ok(())
    }
    #[test]
    fn partition_accounts_for_every_named_record() -> Result<()> {
        let partition = Partition::canonical()?;
        let contract = text_contract();
        let required = partition.required(&contract);
        let removed = partition.removed(&contract, 806);
        assert!(required.is_disjoint(&removed));
        assert_eq!(required.len() + removed.len(), 806);
        // The charset and tokenizer are component-conditional, not unconditional: a
        // text specialist keeps neither, because it reads neither.
        assert!(!required.contains(&READER_CHARSET_RECORD));
        assert!(!required.contains(&SEMANTIC_TOKENIZER_RECORD));
        assert!(removed.contains(&SEMANTIC_TOKENIZER_RECORD));
        Ok(())
    }

    fn canonical() -> Result<Vec<u8>> {
        let verified = crate::test_support::load_verified_bytes("canonical_archive")?;
        assert_eq!(
            crate::semantic::paramend_sha256(&verified.bytes),
            CANONICAL_ARCHIVE_SHA256
        );
        Ok(verified.bytes)
    }

    fn finish_specialist(check_id: &str, assertions: u64, comparisons: u64) -> Result<()> {
        let cases = vec!["canonical_archive_806_records".to_owned()];
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: check_id.to_owned(),
            fixture_ids: vec!["canonical_archive".to_owned()],
            fixture_sha256: crate::test_support::BTreeMap::from([(
                "canonical_archive".to_owned(),
                crate::test_support::pin_sha256("canonical_archive")?,
            )]),
            comparator: "specialist_archive_exact".to_owned(),
            precision: "archive_bytes".to_owned(),
            tolerances: serde_json::json!({}),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: assertions,
            comparison_count: comparisons,
        })
    }

    /// A reduced artifact must load, keep every retained payload byte-identical and
    /// carry a tombstone in every removed slot. Positive control for the loader's own
    /// checks, independent of the CLI.
    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn reduction_roundtrip_keeps_retained_records_and_tombstones_the_rest() -> Result<()> {
        let source = canonical()?;
        let contract = text_contract();
        let reduction = reduce(&source, &contract)?;
        assert!(reduction.artifact_bytes < reduction.source_bytes);
        let loaded = Specialist::load(reduction.bytes.clone(), &source, &contract)?;
        assert_eq!(loaded.removed_records(), reduction.removed_records);
        assert_eq!(loaded.retained_records(), reduction.retained_records);
        finish_specialist(
            "specialist.reduction_roundtrip_keeps_retained_records_and_tombstones_the_rest",
            5,
            4,
        )?;
        Ok(())
    }

    /// Corrupting one retained payload byte must be rejected by the specialist loader
    /// itself, not merely by the container parser.
    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn specialist_loader_rejects_a_modified_retained_payload() -> Result<()> {
        let source = canonical()?;
        let contract = text_contract();
        let reduction = reduce(&source, &contract)?;
        let mut tampered = reduction.bytes.clone();
        let table = ARCHIVE_HEADER + u32le(&source, 8) * 4;
        let record = *Partition::canonical()?
            .required(&contract)
            .iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("contract retains no record"))?;
        let offset = u64le(&source, table + ARCHIVE_ENTRY * record + 20);
        let size = u64le(&source, table + ARCHIVE_ENTRY * record + 28);
        assert!(size > 0);
        let reduced_offset = u64le(&tampered, table + ARCHIVE_ENTRY * record + 20);
        assert_eq!(
            tampered[reduced_offset..reduced_offset + size],
            source[offset..offset + size]
        );
        tampered[reduced_offset] ^= 0xff;
        let error = Specialist::load(tampered, &source, &contract)
            .err()
            .ok_or_else(|| anyhow::anyhow!("tampered payload must be rejected"))?;
        assert!(
            format!("{error}").contains("differs from the canonical payload"),
            "{error}"
        );
        finish_specialist(
            "specialist.specialist_loader_rejects_a_modified_retained_payload",
            8,
            6,
        )?;
        Ok(())
    }

    /// A live payload restored into a removed slot must be rejected explicitly.
    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn specialist_loader_rejects_a_live_payload_in_a_removed_slot() -> Result<()> {
        let source = canonical()?;
        let contract = text_contract();
        let reduction = reduce(&source, &contract)?;
        let mut tampered = reduction.bytes.clone();
        let table = ARCHIVE_HEADER + u32le(&source, 8) * 4;
        let record = 774usize;
        assert!(reduction.removed.contains(&record));
        let offset = u64le(&source, table + ARCHIVE_ENTRY * record + 20);
        let size = u64le(&source, table + ARCHIVE_ENTRY * record + 28);
        assert!(size > 0, "record 774 must carry a canonical payload");
        let at = table + ARCHIVE_ENTRY * record;
        // The tombstone's declared offset is where its (empty) payload sits. A live
        // payload is written by growing the file and pointing the record at the tail.
        let live_offset = tampered.len();
        tampered[at] = 1;
        tampered[at + 1] = 1;
        tampered[at + 4..at + 8].copy_from_slice(&((size / 2) as u32).to_le_bytes());
        tampered[at + 20..at + 28].copy_from_slice(&(live_offset as u64).to_le_bytes());
        tampered[at + 28..at + 36].copy_from_slice(&(size as u64).to_le_bytes());
        tampered.extend_from_slice(&source[offset..offset + size]);
        let error = Specialist::load(tampered, &source, &contract)
            .err()
            .ok_or_else(|| anyhow::anyhow!("live payload must be rejected"))?;
        assert!(
            format!("{error}").contains("carries a live payload"),
            "{error}"
        );
        finish_specialist(
            "specialist.specialist_loader_rejects_a_live_payload_in_a_removed_slot",
            10,
            8,
        )?;
        Ok(())
    }

    /// The deployment path must work with no canonical archive, and must refuse an
    /// artifact whose identity its contract does not name.
    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn open_verifies_without_the_canonical_archive() -> Result<()> {
        let source = canonical()?;
        let mut contract = text_contract();
        let reduction = reduce(&source, &contract)?;

        // No identity: the contract cannot authenticate anything.
        let error = Specialist::open(reduction.bytes.clone(), &contract)
            .err()
            .ok_or_else(|| anyhow::anyhow!("identity-free contract must be refused"))?;
        assert!(
            format!("{error}").contains("no artifact identity"),
            "{error}"
        );

        // Wrong identity: the artifact is not the one the contract names.
        contract.artifact_sha256 = Some("0".repeat(64));
        let error = Specialist::open(reduction.bytes.clone(), &contract)
            .err()
            .ok_or_else(|| anyhow::anyhow!("mismatched identity must be refused"))?;
        assert!(format!("{error}").contains("identity differs"), "{error}");

        // Correct identity: loads with no canonical bytes in scope at all.
        contract.artifact_sha256 = Some(reduction.artifact_sha256.clone());
        let loaded = Specialist::open(reduction.bytes.clone(), &contract)?;
        assert_eq!(loaded.artifact_sha256(), reduction.artifact_sha256);
        assert_eq!(loaded.removed_records(), reduction.removed_records);
        finish_specialist(
            "specialist.open_verifies_without_the_canonical_archive",
            8,
            6,
        )?;
        Ok(())
    }

    /// A record that the contract does not claim must be a tombstone, so a specialist
    /// cannot smuggle undeclared payload through the deployment path.
    #[test]
    #[ignore = "external asset: canonical_archive"]
    fn open_rejects_an_undeclared_live_record() -> Result<()> {
        let source = canonical()?;
        let mut contract = text_contract();
        let reduction = reduce(&source, &contract)?;
        let mut tampered = reduction.bytes.clone();
        let table = ARCHIVE_HEADER + u32le(&source, 8) * 4;
        let record = 774usize;
        assert!(reduction.removed.contains(&record));
        let offset = u64le(&source, table + ARCHIVE_ENTRY * record + 20);
        let size = u64le(&source, table + ARCHIVE_ENTRY * record + 28);
        let at = table + ARCHIVE_ENTRY * record;
        let live_offset = tampered.len();
        tampered[at] = 1;
        tampered[at + 1] = 1;
        tampered[at + 4..at + 8].copy_from_slice(&((size / 2) as u32).to_le_bytes());
        tampered[at + 20..at + 28].copy_from_slice(&(live_offset as u64).to_le_bytes());
        tampered[at + 28..at + 36].copy_from_slice(&(size as u64).to_le_bytes());
        tampered.extend_from_slice(&source[offset..offset + size]);
        // Bind the *tampered* bytes so identity is not what rejects it.
        contract.artifact_sha256 = Some(crate::semantic::paramend_sha256(&tampered));
        let error = Specialist::open(tampered, &contract)
            .err()
            .ok_or_else(|| anyhow::anyhow!("undeclared live record must be refused"))?;
        assert!(
            format!("{error}").contains("not declared but carries a live payload"),
            "{error}"
        );
        finish_specialist("specialist.open_rejects_an_undeclared_live_record", 12, 9)?;
        Ok(())
    }
}
