use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};
pub fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
pub fn file_hash(path: &Path) -> Result<String> {
    Ok(hash(
        &fs::read(path).with_context(|| format!("read {}", path.display()))?,
    ))
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
/// One cached-feature sample: a feature vector, its class label and its split.
pub struct Sample {
    /// Stable sample identifier, unique within the manifest.
    pub id: String,
    /// One of `train` or `validation`. There is no test split in this format.
    pub split: String,
    /// Class index into `classes`.
    pub label: usize,
    /// Capture or subject grouping. Samples sharing a group may not cross splits.
    pub group: String,
    /// SHA-256 of the source image, so the feature traces to the pixels it came from.
    pub image_sha256: String,
    /// The feature vector, of length `feature_dim`.
    pub features: Vec<f32>,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
/// A validated feature manifest: the features, their identity and the hashes that gate their use.
pub struct Features {
    /// Manifest schema version.
    pub schema_version: u32,
    /// Width of every feature vector in this file.
    pub feature_dim: usize,
    /// Class names in index order. A label is an index into this list.
    pub classes: Vec<String>,
    /// A validated feature manifest: the features, their identity and the hashes that gate
    /// their use.
    pub model_sha256: String,
    /// Hash of the pinned reference source the expected values came from.
    pub reference_sha256: String,
    /// Hash of the dataset manifest these features were derived from.
    pub source_manifest_sha256: String,
    /// Width of every feature vector in this file.
    pub split_sha256: String,
    /// Class names in index order. A label is an index into this list.
    pub samples: Vec<Sample>,
}
fn valid_hash(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}
impl Features {
    /// Load and validate this document.
    ///
    /// # Errors
    ///
    /// Fails on a missing or unreadable file, malformed syntax, an unsupported `schema_version`, or any field the validator rejects.
    pub fn load(path: &Path) -> Result<Self> {
        let d: Self = serde_json::from_slice(
            &fs::read(path).with_context(|| format!("read {}", path.display()))?,
        )
        .context("parse feature schema")?;
        d.validate()?;
        validate_provenance(path, &d)?;
        Ok(d)
    }
    /// Check every field against the supported set.
    ///
    /// # Errors
    ///
    /// Names the offending field rather than returning a generic rejection.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.schema_version == 1, "unsupported feature schema");
        ensure!(
            self.feature_dim > 0 && self.feature_dim <= 65536,
            "invalid feature dimension"
        );
        ensure!(self.classes.len() >= 2, "at least two classes required");
        let unique: HashSet<_> = self.classes.iter().collect();
        ensure!(
            unique.len() == self.classes.len() && self.classes.iter().all(|x| !x.is_empty()),
            "invalid class mapping"
        );
        for v in [
            &self.model_sha256,
            &self.reference_sha256,
            &self.source_manifest_sha256,
            &self.split_sha256,
        ] {
            ensure!(valid_hash(v), "invalid provenance hash");
        }
        let mut ids = HashSet::new();
        let mut images = HashSet::new();
        let mut groups = HashMap::new();
        for s in &self.samples {
            ensure!(
                !s.id.is_empty() && ids.insert(&s.id),
                "duplicate or empty sample ID"
            );
            ensure!(!s.group.is_empty(), "missing group");
            ensure!(
                matches!(s.split.as_str(), "train" | "validation"),
                "unsupported split"
            );
            ensure!(s.label < self.classes.len(), "label out of range");
            ensure!(
                valid_hash(&s.image_sha256) && images.insert(&s.image_sha256),
                "invalid or duplicate image hash"
            );
            ensure!(
                s.features.len() == self.feature_dim && s.features.iter().all(|x| x.is_finite()),
                "invalid features"
            );
            if let Some(previous) = groups.insert(&s.group, &s.split) {
                ensure!(previous == &s.split, "group crosses split boundary");
            }
        }
        for split in ["train", "validation"] {
            ensure!(
                self.samples.iter().any(|s| s.split == split),
                "missing split {split}"
            );
        }
        Ok(())
    }
    /// The samples of one split, in file order. `train` and `validation` are the only accepted names.
    pub fn samples(&self, split: &str) -> Vec<&Sample> {
        self.samples.iter().filter(|s| s.split == split).collect()
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
/// Saved predictions for one split, written by a run and read back for evaluation.
pub struct Predictions {
    /// The samples of one split, in file order. `train` and `validation` are the only
    /// accepted names; anything else yields an empty slice rather than a guess.
    pub ids: Vec<String>,
    /// Truth labels, indexed like `classes`.
    pub labels: Vec<usize>,
    /// Per-sample class probabilities, each of length `classes`.
    pub probabilities: Vec<Vec<f64>>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
/// Saved predictions for one split, written by a run and read back for evaluation.
pub struct Metrics {
    /// Sample ids, in the same order as `probabilities`.
    pub samples: usize,
    /// Truth labels, indexed like `classes`.
    pub loss: f64,
    /// Per-sample class probabilities, each of length `classes`.
    pub accuracy: f64,
    /// Unweighted mean F1 across classes.
    pub macro_f1: f64,
    /// Per-class precision, indexed like `classes`.
    pub precision: Vec<f64>,
    /// Evaluation metrics for a split. Every derived value is computed from the predictions
    /// and labels in the same record, so the file is self-checking.
    pub recall: Vec<f64>,
    /// Confusion matrix, rows are truth and columns are prediction.
    pub confusion: Vec<Vec<usize>>,
}
pub fn metrics(p: &Predictions, classes: usize) -> Result<Metrics> {
    ensure!(classes >= 2 && !p.labels.is_empty(), "empty metrics input");
    ensure!(
        p.ids.len() == p.labels.len() && p.probabilities.len() == p.labels.len(),
        "prediction lengths differ"
    );
    let mut confusion = vec![vec![0; classes]; classes];
    let mut loss = 0.0;
    for (&label, row) in p.labels.iter().zip(&p.probabilities) {
        ensure!(
            label < classes && row.len() == classes,
            "invalid prediction shape"
        );
        ensure!(
            row.iter().all(|x| x.is_finite() && *x >= 0.0 && *x <= 1.0),
            "invalid probability"
        );
        ensure!(
            (row.iter().sum::<f64>() - 1.0).abs() < 1e-5,
            "probabilities do not sum to one"
        );
        let predicted = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|x| x.0)
            .context("empty row")?;
        confusion[label][predicted] += 1;
        loss -= row[label].max(1e-30).ln();
    }
    let mut precision = Vec::new();
    let mut recall = Vec::new();
    let mut f1 = 0.0;
    for c in 0..classes {
        let tp = confusion[c][c] as f64;
        let predicted = confusion.iter().map(|r| r[c]).sum::<usize>() as f64;
        let gold = confusion[c].iter().sum::<usize>() as f64;
        let pr = if predicted > 0.0 { tp / predicted } else { 0.0 };
        let re = if gold > 0.0 { tp / gold } else { 0.0 };
        f1 += if pr + re > 0.0 {
            2.0 * pr * re / (pr + re)
        } else {
            0.0
        };
        precision.push(pr);
        recall.push(re);
    }
    let n = p.labels.len();
    Ok(Metrics {
        samples: n,
        loss: loss / n as f64,
        accuracy: (0..classes).map(|c| confusion[c][c]).sum::<usize>() as f64 / n as f64,
        macro_f1: f1 / classes as f64,
        precision,
        recall,
        confusion,
    })
}
/// Write `value` to `path` atomically: a sibling temporary, `sync_all`, `rename`, then a
/// directory sync where the platform supports one.
///
/// The file's own contents are flushed on `file.sync_all()` on **every** platform. The
/// directory sync that follows the rename is platform-specific; see [`sync_directory`] for
/// exactly what it does and does not guarantee on Windows.
pub fn atomic_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let temporary = path.with_extension(format!("{}.pending", std::process::id()));
    let bytes = serde_json::to_vec_pretty(value)?;
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    fs::rename(&temporary, path)?;
    if let Some(parent) = directory_to_sync(path) {
        sync_directory(parent)?;
    }
    Ok(())
}

/// The directory whose entry the `rename` created, or `None` when there is nothing to flush.
///
/// `Path::new("out.json").parent()` is `Some("")` — an empty path, not an absent one — and
/// opening `""` fails with `ENOENT` on Unix and `ERROR_PATH_NOT_FOUND` on Windows. Flushing it
/// was therefore a latent failure on Linux, not only on Windows; a bare relative artifact name
/// would have errored *after* its rename succeeded. Split out as a pure function so the case is
/// testable without changing the process working directory.
fn directory_to_sync(path: &Path) -> Option<&Path> {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
}

/// Flush the directory entry created by the `rename` in [`atomic_json`].
///
/// # Unix (Linux, macOS, the BSDs)
///
/// A directory is opened as a `File` and `sync_all()` reaches `fsync(2)` on the directory
/// descriptor. That is meaningful durability and not a ceremony: `file.sync_all()` only orders
/// the *file's* data and inode, so without the directory fsync a crash between the rename and
/// the next filesystem commit can lose the new *name* even though the new *contents* survived.
///
/// # Windows (and any other non-Unix target)
///
/// **The directory entry is not fsynced here. This is a documented gap, not an oversight.**
///
/// The Rust standard library cannot be asked to do it without leaving safe Rust. `File::open`
/// maps to `CreateFileW` with `GENERIC_READ` and no `FILE_FLAG_BACKUP_SEMANTICS`
/// (`std::sys::fs::windows::get_access_mode` / `get_flags_and_attributes`), and `CreateFileW`
/// refuses to open a *directory* without that flag, so the call fails with
/// `ERROR_ACCESS_DENIED`. std's own `remove_dir_all` sets the flag explicitly, with the comment
/// "`FILE_FLAG_BACKUP_SEMANTICS` allows opening directories" — which is the proof that the flag
/// is mandatory. The workspace sets `unsafe_code = "forbid"`, so this crate cannot pass the
/// flag through `OpenOptionsExt::custom_flags` and call `CreateFileW` itself.
///
/// What this means in practice:
///
/// * The rename is still **atomic**: `std::fs::rename` uses `MoveFileExW` with
///   `MOVEFILE_REPLACE_EXISTING`, so a reader sees either the old file or the new one, never a
///   partial document, and never both.
/// * The new file's **contents** are durable: `file.sync_all()` (`FlushFileBuffers`) has
///   already run before the rename.
/// * The **directory entry is not fsynced**, so the name is not guaranteed to survive a power
///   loss or a bug-check immediately after the write. On NTFS the metadata journal makes this
///   window small, but it is not zero and it is not a guarantee this crate can make.
///
/// Returning `Ok(())` is deliberate: the artifact *was* written and its contents *are* synced,
/// so reporting a failure here would be false. The gap is recorded in the documentation rather
/// than converted into either a silent success nobody knows about or a spurious error that
/// breaks every artifact write on Windows.
#[cfg(unix)]
fn sync_directory(path: &Path) -> Result<()> {
    fs::File::open(path)?.sync_all()?;
    Ok(())
}

/// See the Unix variant of this function for the full statement of the durability gap.
///
/// On non-Unix targets the rename is atomic and the file contents are synced, but the directory
/// entry is **not** fsynced: the new name is not guaranteed to survive a power loss immediately
/// after the write.
#[cfg(not(unix))]
fn sync_directory(_path: &Path) -> Result<()> {
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_metrics() -> Result<()> {
        let p = Predictions {
            ids: vec!["a".into(), "b".into(), "c".into()],
            labels: vec![0, 1, 1],
            probabilities: vec![vec![0.8, 0.2], vec![0.6, 0.4], vec![0.1, 0.9]],
        };
        let m = metrics(&p, 2)?;
        assert!((m.accuracy - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(m.confusion, vec![vec![1, 0], vec![1, 1]]);
        Ok(())
    }
    #[test]
    fn reject_invalid_probabilities() {
        let p = Predictions {
            ids: vec!["a".into()],
            labels: vec![0],
            probabilities: vec![vec![0.3, 0.3]],
        };
        assert!(metrics(&p, 2).is_err());
    }
}
pub fn validate_provenance(path: &Path, d: &Features) -> Result<()> {
    let p = path.with_extension("provenance-v2.json");
    let v: serde_json::Value = serde_json::from_slice(
        &fs::read(&p).with_context(|| format!("required provenance {}", p.display()))?,
    )?;
    ensure!(v["schema_version"] == 2, "unsupported provenance schema");
    ensure!(
        v["training_eligible"] == true && v["evaluation_eligible"] == true,
        "training/evaluation rights unresolved"
    );
    ensure!(
        v["dataset_sha256"].as_str() == Some(file_hash(path)?.as_str()),
        "feature artifact hash mismatch"
    );
    for key in [
        "source",
        "revision",
        "license_or_restrictions",
        "rights_evidence",
    ] {
        ensure!(
            v[key].as_str().is_some_and(|s| !s.trim().is_empty()),
            "missing provenance {key}"
        );
    }
    for (key, expected) in [
        ("model_path", &d.model_sha256),
        ("reference_path", &d.reference_sha256),
        ("source_manifest", &d.source_manifest_sha256),
        ("split_path", &d.split_sha256),
    ] {
        let source = Path::new(
            v[key]
                .as_str()
                .with_context(|| format!("missing provenance path {key}"))?,
        );
        ensure!(
            file_hash(source)? == *expected,
            "source hash mismatch: {key}"
        );
    }
    Ok(())
}
#[cfg(test)]
mod validation_tests {
    use super::*;
    fn fixture() -> Features {
        Features {
            schema_version: 1,
            feature_dim: 2,
            classes: vec!["a".into(), "b".into()],
            model_sha256: "a".repeat(64),
            reference_sha256: "b".repeat(64),
            source_manifest_sha256: "c".repeat(64),
            split_sha256: "d".repeat(64),
            samples: vec![
                Sample {
                    id: "a".into(),
                    split: "train".into(),
                    label: 0,
                    group: "train".into(),
                    image_sha256: "e".repeat(64),
                    features: vec![1.0, 0.0],
                },
                Sample {
                    id: "b".into(),
                    split: "validation".into(),
                    label: 1,
                    group: "validation".into(),
                    image_sha256: "f".repeat(64),
                    features: vec![0.0, 1.0],
                },
            ],
        }
    }
    #[test]
    fn reject_duplicate_ids() {
        let mut d = fixture();
        d.samples[1].id = "a".into();
        assert!(d.validate().is_err());
    }
    #[test]
    fn reject_split_group_overlap() {
        let mut d = fixture();
        d.samples[1].group = "train".into();
        assert!(d.validate().is_err());
    }
    #[test]
    fn reject_nonfinite_features() {
        let mut d = fixture();
        d.samples[0].features[0] = f32::NAN;
        assert!(d.validate().is_err());
    }
    #[test]
    fn reject_shape_and_label() {
        let mut d = fixture();
        d.samples[0].features.pop();
        assert!(d.validate().is_err());
        let mut d = fixture();
        d.samples[0].label = 2;
        assert!(d.validate().is_err());
    }
    #[test]
    fn tie_uses_first_class() -> Result<()> {
        let p = Predictions {
            ids: vec!["a".into()],
            labels: vec![0],
            probabilities: vec![vec![0.5, 0.5]],
        };
        assert_eq!(metrics(&p, 2)?.accuracy, 1.0);
        Ok(())
    }
    #[test]
    fn valid_fixture() {
        assert!(fixture().validate().is_ok());
    }
}

#[cfg(test)]
mod atomic_tests {
    use super::*;

    /// A scratch directory under the shared runner scratch root, unique per test, removed on drop.
    struct Scratch(crate::test_support::ScratchDir);

    impl Scratch {
        fn new(name: &str) -> Result<Self> {
            Ok(Self(crate::test_support::scratch_root(name)?))
        }
    }

    /// The directory fsync must never be attempted on a path with no directory component.
    ///
    /// `Path::new("out.json").parent()` is `Some("")`, and `File::open("")` fails everywhere, so
    /// the pre-fix code could fail an artifact write on Linux by name alone. This asserts the
    /// decision function, not the syscall, because changing the process CWD in a test would race
    /// the rest of the suite.
    #[test]
    fn bare_relative_path_has_no_directory_to_sync() {
        assert_eq!(Path::new("out.json").parent(), Some(Path::new("")));
        assert_eq!(directory_to_sync(Path::new("out.json")), None);
        assert_eq!(
            directory_to_sync(Path::new("./out.json")),
            Some(Path::new("."))
        );
        assert_eq!(
            directory_to_sync(Path::new("/var/tmp/out.json")),
            Some(Path::new("/var/tmp"))
        );
    }

    /// `atomic_json` writes the document, leaves no `.pending` sibling behind, and is idempotent
    /// enough to overwrite an existing file (which is what a re-run of any artifact producer
    /// does). This exercises the real rename-plus-directory-sync path on the host platform.
    #[test]
    fn writes_and_replaces_atomically() -> Result<()> {
        let scratch = Scratch::new("atomic")?;
        let path = scratch.0.join("artifact.json");
        atomic_json(&path, &serde_json::json!({"a": 1}))?;
        assert_eq!(fs::read_to_string(&path)?, "{\n  \"a\": 1\n}");
        assert!(directory_to_sync(&path).is_some_and(|parent| parent.exists()));
        let strays = fs::read_dir(scratch.0.path())?
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().contains(".pending"))
            .count();
        assert_eq!(strays, 0, "a .pending file survived a successful write");

        atomic_json(&path, &serde_json::json!({"a": 2}))?;
        assert_eq!(fs::read_to_string(&path)?, "{\n  \"a\": 2\n}");
        Ok(())
    }
}
