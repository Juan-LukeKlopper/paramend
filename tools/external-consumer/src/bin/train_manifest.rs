//! External consumer: no CLI, SQLite, Python orchestration or private source includes.
use anyhow::{Context, Result};
fn main() -> Result<()> {
    let path=std::env::args_os().nth(1).context("usage: train_manifest CONFIG.toml")?;
    let config=paramend::training::Config::load(std::path::Path::new(&path))?;
    println!("{}",paramend::training::train(config,Some(2))?.display());
    Ok(())
}
