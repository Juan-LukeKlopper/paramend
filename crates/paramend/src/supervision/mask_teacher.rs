//! Strict training-only fitted-mask teacher receipts.
use super::*;
use serde::Deserialize;

pub(super) const OBJECTIVE: &str = "frozen-prototype-bce-ridge-0.001-v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    schema_version: u32,
    model_sha256: String,
    manifest_sha256: String,
    objective: String,
    #[serde(deserialize_with = "unique_records")]
    records: BTreeMap<String, String>,
}

fn unique_records<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Unique;
    impl<'de> serde::de::Visitor<'de> for Unique {
        type Value = BTreeMap<String, String>;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("unique training record IDs and receipt hashes")
        }
        fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
        where
            M: serde::de::MapAccess<'de>,
        {
            let mut records = BTreeMap::new();
            while let Some((id, digest)) = map.next_entry::<String, String>()? {
                if records.insert(id, digest).is_some() {
                    return Err(serde::de::Error::custom("duplicate mask teacher record ID"));
                }
            }
            Ok(records)
        }
    }
    deserializer.deserialize_map(Unique)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema_version: u32,
    model_sha256: String,
    manifest_sha256: String,
    image_sha256: String,
    features_sha256: String,
    record_id: String,
    split: String,
    objective: String,
    instances: Vec<Teacher>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Teacher {
    id: String,
    mask_sha256: String,
    box_canvas: [f32; 4],
    cell: [usize; 2],
    coefficients: [f32; mask::PROTOTYPES],
}

pub(super) fn load(
    c: &Config,
    r: &Runtime<impl Backend>,
    record: &Record,
    instance: &data::InstanceAnnotation,
    meta: &Cached,
    bbox: [f32; 4],
) -> Result<[f32; mask::PROTOTYPES]> {
    ensure!(
        record.split == "train",
        "mask teacher requires training record"
    );
    let directory = c.run_cache()?.join("mask-teachers");
    let index_bytes = fs::read(directory.join("index.json"))?;
    ensure!(
        c.mask_teacher_sha256.as_deref() == Some(hash(&index_bytes).as_str()),
        "mask teacher index hash differs"
    );
    let index: Index = serde_json::from_slice(&index_bytes)?;
    ensure!(
        index.schema_version == 1
            && index.model_sha256 == r.origin
            && index.manifest_sha256 == r.manifest
            && index.objective == OBJECTIVE,
        "mask teacher index identity differs"
    );
    // Inspect metadata only. Never load sealed image or mask payloads here.
    let manifest: Manifest = serde_json::from_slice(&fs::read(c.single_manifest()?)?)?;
    let training: std::collections::BTreeSet<_> = manifest
        .records
        .iter()
        .filter(|record| record.split == "train" && record.mask_supervised())
        .map(|record| record.id.as_str())
        .collect();
    let indexed: std::collections::BTreeSet<_> = index.records.keys().map(String::as_str).collect();
    ensure!(
        indexed == training,
        "mask teacher index training membership differs"
    );
    let bytes = fs::read(directory.join(format!("{}.json", record.id)))?;
    ensure!(
        index.records.get(&record.id) == Some(&hash(&bytes)),
        "mask teacher receipt hash differs"
    );
    let receipt: Receipt = serde_json::from_slice(&bytes)?;
    ensure!(
        receipt.schema_version == 1
            && receipt.model_sha256 == r.origin
            && receipt.manifest_sha256 == r.manifest
            && receipt.image_sha256 == record.image_sha256
            && receipt.features_sha256 == meta.features_sha256
            && receipt.record_id == record.id
            && receipt.split == "train"
            && receipt.objective == OBJECTIVE,
        "mask teacher receipt identity differs"
    );
    let expected: std::collections::BTreeSet<_> = record
        .instances
        .iter()
        .filter(|i| !i.crowd && !i.ignored && i.mask.is_some())
        .map(|i| i.id.as_str())
        .collect();
    let actual: std::collections::BTreeSet<_> =
        receipt.instances.iter().map(|i| i.id.as_str()).collect();
    ensure!(
        actual.len() == receipt.instances.len() && actual == expected,
        "mask teacher instance membership differs"
    );
    let teacher = receipt
        .instances
        .iter()
        .find(|i| i.id == instance.id)
        .ok_or_else(|| anyhow::anyhow!("mask teacher instance absent"))?;
    ensure!(
        Some(&teacher.mask_sha256) == instance.mask_sha256.as_ref()
            && teacher.box_canvas == bbox
            && teacher.cell == mask::centre_cell(bbox)
            && teacher.coefficients.iter().all(|v| v.is_finite()),
        "mask teacher target identity or values differ"
    );
    Ok(teacher.coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_index_ids_fail_instead_of_replacing_a_hash() {
        let duplicate = r#"{"schema_version":1,"model_sha256":"m","manifest_sha256":"d","objective":"o","records":{"x":"first","x":"second"}}"#;
        assert!(serde_json::from_str::<Index>(duplicate).is_err());
        let distinct = r#"{"schema_version":1,"model_sha256":"m","manifest_sha256":"d","objective":"o","records":{"x":"first","y":"second"}}"#;
        assert_eq!(
            serde_json::from_str::<Index>(distinct)
                .map(|i| i.records.len())
                .ok(),
            Some(2)
        );
    }
}
