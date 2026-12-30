//! Run a hash-bound dense/compact box evaluation from one JSON config.
use anyhow::{Context, Result, ensure};
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 1, "usage: deployment_eval CONFIG.json");
    let config: paramend::deployment_eval::Config =
        serde_json::from_slice(&std::fs::read(&args[0]).context("read evaluation config")?)?;
    paramend::deployment_eval::run(&config)
}
