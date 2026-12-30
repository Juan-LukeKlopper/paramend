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
//! Frozen original visual/reader record bindings. No FP32 checkpoint is consulted.
use super::Archive;
use crate::optim::FlatTensor;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug, Deserialize)]
struct Binding {
    record: usize,
    shape: Vec<usize>,
    transpose: bool,
}

/// Immutable original archive with checked visual/reader tensor identities.
/// CQ matrices are decoded only when a consumer requests a tensor. FP16/FP32
/// controls keep their declared precision on disk and use FP32 arithmetic.
/// This scalar reference source trades decoding scratch for operator reuse.
pub struct VisualWeights {
    bytes: Arc<[u8]>,
    bindings: BTreeMap<String, Binding>,
    restored: Option<Arc<BTreeMap<usize, Vec<f32>>>>,
    receipt: Option<RestorationReceipt>,
}
impl std::fmt::Debug for VisualWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisualWeights")
            .field("archive_bytes", &self.bytes.len())
            .field("bindings", &self.bindings.len())
            .finish()
    }
}
/// Explicit dense restoration experiment. Original archive bytes never change.
#[derive(Clone, Debug, Serialize)]
pub struct RestorationReceipt {
    /// Independent FP32 origin checkpoint identity.
    pub origin_sha256: String,
    /// Original logical tensor names requested by the experiment.
    pub tensors: Vec<String>,
    /// Records whose arithmetic now uses original FP32 values.
    pub records: Vec<usize>,
    /// Already-FP32 controls that require no restoration.
    pub skipped_fp32: Vec<String>,
    /// Retained dense override payload, excluding allocator overhead.
    pub dense_bytes: usize,
    /// Original on-disk payload for those same records.
    pub replaced_archive_bytes: usize,
}
#[derive(Deserialize)]
struct CqBinding {
    entry: usize,
    name: String,
    layer: Option<usize>,
    how: String,
}

/// One logical compact tensor and the original archive record that stores it.
#[derive(Clone, Debug, Serialize)]
pub struct TensorBinding {
    /// Logical model tensor name.
    pub tensor: String,
    /// Original positional archive record.
    pub record: usize,
    /// Stored record shape, before any logical transpose.
    pub shape: Vec<usize>,
    /// Whether the logical tensor is the transpose of the stored record.
    pub transpose: bool,
}

/// Every visual, reader and memory tensor binding compiled into this build.
/// This is static ownership metadata: it does not read or execute an archive.
///
/// # Errors
/// Fails only if the compiled binding table is malformed.
pub fn tensor_bindings() -> Result<Vec<TensorBinding>> {
    let bindings: BTreeMap<String, Binding> =
        serde_json::from_str(include_str!("visual_records.json"))?;
    Ok(bindings
        .into_iter()
        .map(|(tensor, binding)| TensorBinding {
            tensor,
            record: binding.record,
            shape: binding.shape,
            transpose: binding.transpose,
        })
        .collect())
}

impl VisualWeights {
    /// Restore selected original tensors in an otherwise genuine compact graph.
    /// The source must be the canonical FP32 checkpoint. Supports visual float
    /// records and the pinned CQ plan, including per-layer and shared mHC records.
    /// Already-FP32 records are reported and skipped. No archive is serialized.
    ///
    /// # Errors
    /// Rejects an untrusted checkpoint/archive, duplicate/unknown tensor names,
    /// invalid record shapes and nonfinite values. An empty effective policy fails.
    pub fn restored(
        bytes: Arc<[u8]>,
        checkpoint: &std::path::Path,
        names: &[String],
    ) -> Result<Self> {
        let origin = crate::data::file_hash(checkpoint)?;
        ensure!(
            origin == "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd",
            "restoration origin differs"
        );
        let mut source = Self::new(bytes)?;
        let base = crate::resume::load_model_weights(checkpoint)?;
        let plan: Vec<CqBinding> = serde_json::from_str(include_str!("cq_records.json"))?;
        let a = Archive::parse(&source.bytes)?;
        let mut map = BTreeMap::new();
        let mut seen = std::collections::BTreeSet::new();
        let mut skipped = Vec::new();
        for name in names {
            ensure!(seen.insert(name), "duplicate restoration tensor");
            let p = base.get(name).context("unknown restoration tensor")?;
            let cq: Vec<_> = plan.iter().filter(|b| b.name == *name).collect();
            if !cq.is_empty() {
                for b in cq {
                    let e = &a.entries[b.entry];
                    let (rows, cols) = (e.shape[0], e.shape[1]);
                    let values = if b.how == "T_per_layer" {
                        ensure!(
                            rows % 8 == 0 && p.shape == [8, cols, rows / 8],
                            "shared CQ restoration shape differs"
                        );
                        let local = rows / 8;
                        let mut v = vec![0.; rows * cols];
                        for l in 0..8 {
                            for i in 0..local {
                                for j in 0..cols {
                                    v[(l * local + i) * cols + j] =
                                        p.values[(l * cols + j) * local + i];
                                }
                            }
                        }
                        v
                    } else {
                        let slice = if let Some(l) = b.layer {
                            ensure!(p.shape[0] == 8, "stacked CQ restoration shape differs");
                            let n = p.values.len() / 8;
                            &p.values[l * n..(l + 1) * n]
                        } else {
                            &p.values
                        };
                        ensure!(
                            slice.len() == rows * cols,
                            "CQ restoration element count differs"
                        );
                        if b.how == "T" {
                            (0..rows * cols)
                                .map(|i| slice[(i % cols) * rows + i / cols])
                                .collect()
                        } else {
                            ensure!(b.how == "reshape", "unsupported CQ transform");
                            slice.to_vec()
                        }
                    };
                    ensure!(
                        map.insert(b.entry, values).is_none(),
                        "restoration record ownership overlaps"
                    );
                }
            } else {
                let b = source
                    .bindings
                    .get(name)
                    .context("tensor has no active restoration binding")?;
                let e = &a.entries[b.record];
                ensure!(
                    p.shape == b.shape && !b.transpose,
                    "float restoration shape differs"
                );
                if e.dtype == 2 {
                    skipped.push(name.clone());
                    continue;
                }
                ensure!(e.dtype == 1, "unsupported float restoration precision");
                map.insert(b.record, p.values.clone());
            }
        }
        ensure!(!map.is_empty(), "restoration has no effective records");
        let map = Arc::new(map);
        a.with_restored_records(map.clone())?;
        let records = map.keys().copied().collect::<Vec<_>>();
        let directory = Archive::parse(&source.bytes)?;
        source.receipt = Some(RestorationReceipt {
            origin_sha256: origin,
            tensors: names.to_vec(),
            records: records.clone(),
            skipped_fp32: skipped,
            dense_bytes: map.values().map(|v| v.len() * 4).sum(),
            replaced_archive_bytes: records.iter().map(|i| directory.entries[*i].bytes).sum(),
        });
        source.restored = Some(map);
        Ok(source)
    }
    /// Original archive view with this experiment's already-validated overrides.
    pub fn archive(&self) -> Result<Archive<'_>> {
        Ok(Archive::parse(&self.bytes)?.attach_restoration(self.restored.clone()))
    }
    /// Actual override memory and hypothetical storage accounting. Original
    /// archive length is unchanged; dense bytes are an in-memory intervention.
    pub fn restoration(&self) -> Option<&RestorationReceipt> {
        self.receipt.as_ref()
    }
    pub(crate) fn override_records(&self) -> Option<Arc<BTreeMap<usize, Vec<f32>>>> {
        self.restored.clone()
    }
    /// Bind the genuine original Mirage archive. Rejects any other hash, invalid
    /// map, shape mismatch or nonfinite tensor. Constructor validation decodes
    /// one tensor at a time and discards it. It never reads an FP32 checkpoint.
    pub fn new(bytes: Arc<[u8]>) -> Result<Self> {
        ensure!(
            crate::semantic::paramend_sha256(&bytes)
                == "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237",
            "original visual archive identity differs"
        );
        Self::validated(bytes)
    }
    /// Validate an adapted original-format archive against the genuine original.
    /// Every header, directory, codebook and undeclared payload byte must remain
    /// identical. Declared modifications support visual/reader/memory tensors
    /// every CQ record in the pinned decoder plan, including shared mHC, and
    /// the original decoder final-normalization FP16 record236.
    /// Partial slice ownership is established by the exporter receipt; this
    /// loader checks whole declared payloads. No FP32 checkpoint is needed.
    ///
    /// # Errors
    /// Rejects a different base hash, format change, duplicate/unsupported record,
    /// undeclared modification, false change declaration or nonfinite weights.
    pub fn composed(bytes: Arc<[u8]>, original: &[u8], changed: &[usize]) -> Result<Self> {
        ensure!(
            crate::semantic::paramend_sha256(original)
                == "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237",
            "composition base differs"
        );
        let a = Archive::parse(original)?;
        let b = Archive::parse(&bytes)?;
        ensure!(
            a.entries == b.entries && original.len() == bytes.len(),
            "composition directory differs"
        );
        let start = a
            .entries
            .iter()
            .map(|e| e.offset)
            .min()
            .context("empty original archive")?;
        ensure!(
            original[..start] == bytes[..start],
            "composition metadata/codebook differs"
        );
        let bindings: BTreeMap<String, Binding> =
            serde_json::from_str(include_str!("visual_records.json"))?;
        let cq: Vec<CqBinding> = serde_json::from_str(include_str!("cq_records.json"))?;
        let declared = changed
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        // Positional decoder float records have exact value identity but no name
        // records the archive hash it was derived from.
        let positional: serde_json::Value =
            serde_json::from_str(include_str!("positional_records.json"))?;
        let positional_admitted = positional["archive_sha256"]
            .as_str()
            .is_some_and(|h| h == crate::semantic::paramend_sha256(original));
        let positional_records: std::collections::BTreeSet<usize> = if positional_admitted {
            positional["families"]
                .as_object()
                .map(|families| {
                    families
                        .values()
                        .flat_map(|v| {
                            v.as_array()
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                                        .collect::<Vec<_>>()
                                })
                                .unwrap_or_default()
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            std::collections::BTreeSet::new()
        };
        ensure!(
            declared.len() == changed.len()
                && changed.iter().all(|i| cq.iter().any(|b| b.entry == *i)
                    || bindings.values().any(|b| b.record == *i)
                    || *i == 236
                    || positional_records.contains(i)),
            "unsupported or duplicate changed record"
        );
        let mut actual = std::collections::BTreeSet::new();
        for i in 0..a.entries.len() {
            if a.blob(i)? != b.blob(i)? {
                actual.insert(i);
            }
        }
        ensure!(actual == declared, "composition change declaration differs");
        // Check alignment/padding bytes too; they are not tensor payloads.
        let mut cursor = start;
        let mut ranges = a
            .entries
            .iter()
            .map(|e| (e.offset, e.offset + e.bytes))
            .collect::<Vec<_>>();
        ranges.sort_unstable();
        for (first, end) in ranges {
            ensure!(
                original[cursor..first] == bytes[cursor..first],
                "composition padding differs"
            );
            cursor = end;
        }
        ensure!(
            original[cursor..] == bytes[cursor..],
            "composition trailing bytes differ"
        );
        for &record in &declared {
            if record == 236 {
                ensure!(
                    b.entries[record].dtype == 1,
                    "decoder final normalization precision differs"
                );
                b.float_record(record, &[512])?;
            }
            if positional_records.contains(&record) {
                let entry = &b.entries[record];
                ensure!(
                    entry.dtype == 1 && !entry.shape.is_empty(),
                    "positional decoder record precision differs"
                );
                b.float_record(record, &entry.shape)?;
            }
            if b.entries[record].dtype == 3 {
                for row in 0..b.entries[record].shape[0] {
                    b.cq_row(record, row)?;
                }
            }
        }
        Self::validated(bytes)
    }
    /// Bind an already-validated archive with an explicit subset of the compiled
    /// visual binding table. Used by capability-declared specialists, whose archive
    /// physically omits the tensors of components they do not serve.
    ///
    /// The caller owns identity and tombstone validation; this constructor validates
    /// only that every requested binding decodes to finite values of its declared shape.
    ///
    /// # Errors
    /// Rejects an empty binding set, an absent or tombstone record, a shape mismatch
    /// and nonfinite decoded weights.
    pub(crate) fn from_retained_bindings(
        bytes: Arc<[u8]>,
        retained: impl IntoIterator<Item = String>,
    ) -> Result<Self> {
        let all: BTreeMap<String, Binding> =
            serde_json::from_str(include_str!("visual_records.json"))?;
        let mut bindings = BTreeMap::new();
        for name in retained {
            let binding = all.get(&name).context("unbound specialist tensor")?;
            bindings.insert(
                name,
                Binding {
                    record: binding.record,
                    shape: binding.shape.clone(),
                    transpose: binding.transpose,
                },
            );
        }
        ensure!(!bindings.is_empty(), "specialist retains no tensor");
        let source = Self {
            bytes,
            bindings,
            restored: None,
            receipt: None,
        };
        let mut ids = std::collections::BTreeSet::new();
        for (name, binding) in &source.bindings {
            ensure!(ids.insert(binding.record), "duplicate visual record");
            source.parameter(name)?;
        }
        Ok(source)
    }
    /// Validate an ADAPTED original-format archive that is not the canonical one.
    ///
    /// This is the measurement counterpart to [`Self::new`]: it checks that every
    /// bound record exists with the expected shape and that all decoded values are
    /// finite, then reports the archive's own identity in the receipt. It does not
    /// and cannot prove that the adapted payload descends from the canonical
    /// weights; use [`Self::composed`] when that provenance is the claim. Callers
    /// that need the canonical model must keep using [`Self::new`], which pins the
    /// exact canonical hash.
    pub fn adapted(bytes: Arc<[u8]>) -> Result<Self> {
        let s = Self::validated(bytes)?;
        ensure!(
            s.receipt.is_none(),
            "annotation-only archive has no composition receipt"
        );
        Ok(s)
    }

    fn validated(bytes: Arc<[u8]>) -> Result<Self> {
        let s = Self {
            bytes,
            bindings: serde_json::from_str(include_str!("visual_records.json"))?,
            restored: None,
            receipt: None,
        };
        let mut ids = std::collections::BTreeSet::new();
        for (name, b) in &s.bindings {
            ensure!(ids.insert(b.record), "duplicate visual record");
            s.parameter(name)?;
        }
        Ok(s)
    }
    /// Decode one named tensor with its original FP32-graph layout. Matrices
    /// reverse the packed output/input layout. Unknown names and shapes fail.
    /// Returned storage is consumer-owned scratch, not a global dense cache.
    pub fn parameter(&self, name: &str) -> Result<FlatTensor> {
        let b = self
            .bindings
            .get(name)
            .context("unbound compact visual tensor")?;
        let a = self.archive()?;
        let e = &a.entries[b.record];
        let values = if b.transpose {
            ensure!(
                e.dtype == 3 && e.shape.len() == 2 && b.shape == [e.shape[1], e.shape[0]],
                "compact matrix shape differs"
            );
            let (rows, cols) = (e.shape[0], e.shape[1]);
            let mut out = vec![0.; rows * cols];
            for row in 0..rows {
                for (col, v) in a.cq_row(b.record, row)?.into_iter().enumerate() {
                    out[col * rows + row] = v;
                }
            }
            out
        } else {
            ensure!(
                e.shape.iter().product::<usize>() == b.shape.iter().product::<usize>(),
                "compact float shape differs"
            );
            a.float_record(b.record, &e.shape)?
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite visual weight"
        );
        Ok(FlatTensor::new(b.shape.clone(), values)?)
    }
    /// Build an in-memory FP32 adapter for an existing component loader. It
    /// contains only the requested subsystem. No dense checkpoint is written.
    /// Missing names and incorrect expected shapes fail before serialization.
    ///
    /// # Errors
    /// Rejects unknown identities, wrong shapes and nonfinite decoded weights.
    pub fn component(
        &self,
        shapes: impl IntoIterator<Item = (String, Vec<usize>)>,
    ) -> Result<Vec<u8>> {
        let mut data = BTreeMap::new();
        for (name, shape) in shapes {
            let p = self.parameter(&name)?;
            ensure!(p.shape == shape, "compact component shape differs: {name}");
            data.insert(
                name,
                (
                    shape,
                    p.values
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                ),
            );
        }
        let views = data
            .iter()
            .map(|(n, (s, b))| {
                Ok((
                    n.clone(),
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        Ok(safetensors::tensor::serialize(views, &None)?)
    }
}

#[cfg(test)]
mod tests {
    use super::Result;
    use anyhow::ensure;

    /// The positional map must claim every decoder record at most once.  A pure
    /// value search can return two records for one layer when FP16 rounding
    /// collides; the decoder still reads exactly one of them.
    #[test]
    fn positional_map_claims_each_record_once() -> Result<()> {
        let map: serde_json::Value = serde_json::from_str(include_str!("positional_records.json"))?;
        let families = map["families"]
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("positional map has no families"))?;
        ensure!(families.len() == 27, "expected 27 positional families");
        let mut records = std::collections::BTreeSet::new();
        let mut count = 0usize;
        for (name, values) in families {
            let layers = values
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("positional family {name} is not a list"))?;
            ensure!(
                layers.len() == 8,
                "positional family {name} lacks eight layers"
            );
            for value in layers {
                let record = value
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("positional record is not an integer"))?
                    as usize;
                ensure!(
                    records.insert(record),
                    "positional record {record} is claimed twice"
                );
                count += 1;
            }
        }
        ensure!(count == 216, "expected 216 positional layer records");
        Ok(())
    }
}
