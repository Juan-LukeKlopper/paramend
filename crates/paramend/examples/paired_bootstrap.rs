//! Conditional image-bootstrap intervals after final selection. No model fitting or scoring.
use anyhow::{Context, Result};
use paramend::{
    detection_metrics::{self, Image},
    resume::Order,
};
use serde_json::json;
use std::collections::BTreeMap;
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    let images: Vec<Image> = serde_json::from_slice(&std::fs::read(
        a.first().context("samples classes confidence output")?,
    )?)?;
    let classes: usize = a[1].parse()?;
    let confidence: f32 = a[2].parse()?;
    let mut strata: BTreeMap<usize, Vec<&Image>> = BTreeMap::new();
    for im in &images {
        strata
            .entry(im.truth.first().map_or(classes, |t| t.class_id))
            .or_default()
            .push(im);
    }
    let mut order = Order::new(12012);
    let mut values = vec![];
    for _ in 0..200 {
        let mut sample = vec![];
        for group in strata.values() {
            for _ in 0..group.len() {
                let mut im =
                    (*group[order.next_index(group.len()).context("empty stratum")?]).clone();
                im.id = format!("{}-resample-{}", im.id, sample.len());
                sample.push(im);
            }
        }
        let m = detection_metrics::evaluate(&sample, classes, &[confidence])?;
        let p = &m.operating_points[0];
        values.push([
            m.ap50.unwrap_or(0.),
            m.ap75.unwrap_or(0.),
            p.precision,
            p.recall,
            p.false_positives_per_image,
        ]);
    }
    let mut intervals = BTreeMap::new();
    for (i, name) in [
        "ap50",
        "ap75",
        "precision",
        "recall",
        "false_positives_per_image",
    ]
    .iter()
    .enumerate()
    {
        let mut v = values.iter().map(|r| r[i]).collect::<Vec<_>>();
        v.sort_by(f64::total_cmp);
        intervals.insert(
            *name,
            json!({"lower_95_percentile":v[4],"upper_95_percentile":v[194]}),
        );
    }
    std::fs::write(
        &a[3],
        serde_json::to_vec_pretty(
            &json!({"method":"200 image resamples within ground-truth species strata, with replacement; percentile ranks 2.5/97.5%; fixed selected checkpoint and operating point","seed":12012,"images":images.len(),"confidence":confidence,"intervals":intervals,"raw":values,"limits":"Conditional on this subset and trained model. Subject identity is unavailable; images are not proven independent animals. This is not broad scientific validation."}),
        )?,
    )?;
    Ok(())
}
