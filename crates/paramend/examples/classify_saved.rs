//! Ground-truth region classification with the actual joint-training head.
use anyhow::{Context, Result, ensure};
use burn::backend::NdArray;
use paramend::region_classifier::Head;
use serde_json::{Value, json};
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    let diagnostic: Value = serde_json::from_slice(&std::fs::read(
        a.first().context("features weights classes output")?,
    )?)?;
    let params = paramend::resume::load_model_weights(std::path::Path::new(&a[1]))?;
    let classes: usize = a[2].parse()?;
    let head = Head::<NdArray<f32>>::load(&params, classes)?;
    let mut confusion = vec![vec![0; classes]; classes];
    let mut rows = vec![];
    for row in diagnostic["rows"].as_array().context("rows")? {
        let f: Vec<Vec<f32>> = serde_json::from_value(row["gt_features"].clone())?;
        let labels: Vec<usize> = serde_json::from_value(row["class_ids"].clone())?;
        ensure!(f.len() == labels.len(), "feature-label alignment");
        for (p, label) in head.probabilities(&f)?.into_iter().zip(labels) {
            let pred = p
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .context("empty class output")?
                .0;
            confusion[label][pred] += 1;
            rows.push(json!({"id":row["id"],"truth":label,"predicted":pred,"probabilities":p}));
        }
    }
    let count = rows.len();
    let correct = (0..classes).map(|c| confusion[c][c]).sum::<usize>();
    std::fs::write(
        &a[3],
        serde_json::to_vec_pretty(
            &json!({"instances":count,"accuracy":correct as f64/count as f64,"confusion":confusion,"rows":rows,"features_manifest_sha256":diagnostic["manifest_sha256"]}),
        )?,
    )?;
    Ok(())
}
