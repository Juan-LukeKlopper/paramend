//! Frozen region feature diagnostic, independent of neck training.
use anyhow::{Context, Result, ensure};
use burn::backend::{Autodiff, NdArray};
use paramend::{
    optim::{AdamW, GroupConfig, ParamMap, ParameterUpdate, Scheduler},
    region_classifier::{self, Head},
    resume::Order,
};
use serde_json::{Value, json};
fn features(row: &Value, key: &str) -> Result<Vec<Vec<f32>>> {
    Ok(serde_json::from_value(row[key].clone())?)
}
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    let train: Value = serde_json::from_slice(&std::fs::read(&a[0])?)?;
    let val: Value = serde_json::from_slice(&std::fs::read(&a[1])?)?;
    let mut x = vec![];
    let mut y = vec![];
    for r in train["rows"].as_array().context("training rows")? {
        x.extend(features(r, "gt_features")?);
        y.extend(serde_json::from_value::<Vec<usize>>(
            r["class_ids"].clone(),
        )?);
    }
    ensure!(
        x.len() == y.len() && y.iter().all(|c| *c < 2),
        "expected two species"
    );
    let mut centroids = vec![vec![0.; 512]; 2];
    let mut counts = [0; 2];
    for (f, &c) in x.iter().zip(&y) {
        counts[c] += 1;
        for (j, v) in f.iter().enumerate() {
            centroids[c][j] += v;
        }
    }
    for (c, f) in centroids.iter_mut().enumerate() {
        for v in f.iter_mut() {
            *v /= counts[c] as f32;
        }
        let n = f.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in f.iter_mut() {
            *v /= n;
        }
    }
    let mut p = ParamMap::new();
    region_classifier::initialize(&mut p, 2, 11)?;
    let mut opt = AdamW::new(vec![GroupConfig::all(0.001)]);
    let mut order = Order::new(11);
    let mut history = vec![];
    for step in 0..2000 {
        let i = order.next_index(x.len()).context("empty")?;
        let h = Head::<Autodiff<NdArray<f32>>>::load(&p, 2)?;
        let loss = h.loss(&[x[i].clone()], &[y[i]])?;
        if step % 100 == 0 {
            history.push(json!({"step":step,"loss":loss.clone().into_scalar()}));
        }
        let g = loss.backward();
        opt.step(&mut p, &h.gradients(&g)?, &Scheduler::Constant)?;
    }
    let h = Head::<NdArray<f32>>::load(&p, 2)?;
    let mut rows = vec![];
    for (r, s) in val["rows"]
        .as_array()
        .context("val rows")?
        .iter()
        .zip(val["corrected_samples"].as_array().context("samples")?)
    {
        let labels: Vec<usize> = serde_json::from_value(r["class_ids"].clone())?;
        let gt = features(r, "gt_features")?;
        let proposals = features(r, "proposal_features")?;
        let gt_probs = h.probabilities(&gt)?;
        let pred_probs = if proposals.is_empty() {
            vec![]
        } else {
            h.probabilities(&proposals)?
        };
        for (i, &label) in labels.iter().enumerate() {
            let centroid = centroids
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    let dot = |f: &Vec<f32>| f.iter().zip(&gt[i]).map(|(a, b)| a * b).sum::<f32>();
                    dot(a).total_cmp(&dot(b))
                })
                .context("centroid")?
                .0;
            let bbox = serde_json::from_value::<[f32; 4]>(s["truth"][i]["bbox"].clone())?;
            let best = s["predictions"]
                .as_array()
                .context("predictions")?
                .iter()
                .enumerate()
                .map(|(j, p)| {
                    Ok((
                        j,
                        paramend::intersection_over_union(
                            bbox,
                            serde_json::from_value(p["bbox"].clone())?,
                        ),
                    ))
                })
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .max_by(|a, b| a.1.total_cmp(&b.1));
            let predicted = best.and_then(|(j, v)| {
                if v >= 0.5 {
                    Some(pred_probs[j].clone())
                } else {
                    None
                }
            });
            rows.push(json!({"id":r["id"],"label":label,"centroid":centroid,"gt_probabilities":gt_probs[i],"predicted_region_probabilities":predicted}));
        }
    }
    let n = rows.len();
    let correct = |p: &Value, l: &Value| {
        p.as_array()
            .and_then(|a| {
                a.iter().enumerate().max_by(|a, b| {
                    a.1.as_f64()
                        .unwrap_or(0.)
                        .total_cmp(&b.1.as_f64().unwrap_or(0.))
                })
            })
            .is_some_and(|(i, _)| Some(i as u64) == l.as_u64())
    };
    let matched = rows
        .iter()
        .filter(|r| !r["predicted_region_probabilities"].is_null())
        .count();
    let result = json!({"training_instances":x.len(),"validation_instances":n,"majority_baseline_accuracy":0.5,"centroid_gt_accuracy":rows.iter().filter(|r|r["centroid"]==r["label"]).count() as f64/n as f64,"linear_gt_accuracy":rows.iter().filter(|r|correct(&r["gt_probabilities"],&r["label"])).count() as f64/n as f64,"matched_predicted_instances":matched,"linear_matched_predicted_accuracy":rows.iter().filter(|r|correct(&r["predicted_region_probabilities"],&r["label"])).count() as f64/matched.max(1) as f64,"seed":11,"steps":2000,"learning_rate":0.001,"rows":rows,"history":history});
    std::fs::write(&a[2], serde_json::to_vec_pretty(&result)?)?;
    println!(
        "{}",
        json!({"gt_accuracy":result["linear_gt_accuracy"],"predicted_accuracy":result["linear_matched_predicted_accuracy"]})
    );
    Ok(())
}
