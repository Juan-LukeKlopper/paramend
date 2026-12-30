//! Reader group configuration and sealed-image access controls.
use anyhow::Result;
use paramend::training::{Config, Manifest, ReaderGroup, Record, validate_dataset};
use sha2::{Digest, Sha256};
use std::{
    fs,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn reader_group_is_typed_and_task_bound() -> Result<()> {
    let mut c = Config {
        checkpoint_sha256: "a".repeat(64),
        ..Default::default()
    };
    c.reader_group = ReaderGroup::LastBlock;
    assert!(c.validate().is_err());
    c.task = "text-recognition".into();
    c.canvas = 320;
    c.decoder = "ctc-greedy".into();
    c.primary_metric = "recognition_cer".into();
    assert!(c.validate().is_ok());
    let encoded = toml::to_string(&c)?;
    assert_eq!(
        toml::from_str::<Config>(&encoded)?.reader_group,
        ReaderGroup::LastBlock
    );
    assert!(toml::from_str::<Config>(&encoded.replace("last-block", "all-reader")).is_err());
    Ok(())
}

#[test]
fn preflight_does_not_open_sealed_images() -> Result<()> {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("paramend-sealed-{}-{stamp}", std::process::id()));
    fs::create_dir(&dir)?;
    let mut records = Vec::new();
    for (split, value) in [("train", 0), ("validation", 255)] {
        let path = dir.join(format!("{split}.png"));
        image::RgbImage::from_pixel(8, 8, image::Rgb([value, value, value])).save(&path)?;
        records.push(Record {
            id: split.into(),
            group: split.into(),
            split: split.into(),
            image: path.file_name().unwrap_or_default().into(),
            sha256: hex::encode(Sha256::digest(fs::read(&path)?)),
            width: 8,
            height: 8,
            boxes: vec![[0., 0., 8., 8.]],
            class_ids: vec![],
            transcriptions: vec![],
        });
    }
    let mut sealed = records[0].clone();
    sealed.id = "sealed".into();
    sealed.group = "sealed".into();
    sealed.split = "test".into();
    sealed.image = "missing-sealed-image.png".into();
    sealed.sha256 = "b".repeat(64);
    records.push(sealed);
    let mut manifest = Manifest {
        dataset_id: "sealed-io-control".into(),
        source: "generated test pixels".into(),
        license: "CC0".into(),
        class_names: vec![],
        records,
    };
    let c = Config {
        dataset_root: dir.clone(),
        manifest: dir.join("manifest.json"),
        ..Default::default()
    };
    fs::write(&c.manifest, serde_json::to_vec(&manifest)?)?;
    assert!(
        validate_dataset(&c).is_ok(),
        "sealed missing file must remain unopened"
    );
    manifest.records[2].sha256 = manifest.records[0].sha256.clone();
    fs::write(&c.manifest, serde_json::to_vec(&manifest)?)?;
    assert!(
        validate_dataset(&c).is_err(),
        "sealed metadata must still detect cross-split content identity"
    );
    fs::remove_dir_all(dir)?;
    Ok(())
}
