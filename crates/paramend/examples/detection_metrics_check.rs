use anyhow::{Context, Result};
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let cases: Vec<Vec<paramend::detection_metrics::Image>> = serde_json::from_slice(
        &std::fs::read(args.first().context("input output classes")?)?,
    )?;
    let classes = args[2].parse()?;
    let thresholds: Vec<f32> = args
        .get(3)
        .map(|s| serde_json::from_str(s))
        .transpose()?
        .unwrap_or_else(|| vec![0.05, 0.3, 0.5, 0.9]);
    let result = cases
        .iter()
        .map(|c| paramend::detection_metrics::evaluate(c, classes, &thresholds))
        .collect::<Result<Vec<_>>>()?;
    std::fs::write(&args[1], serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}
