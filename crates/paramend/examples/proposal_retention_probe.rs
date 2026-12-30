//! Export an independently inspectable unit retention gradient on a training input.
//! This does not train, select a coefficient or evaluate held-out quality.
use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    sample: String,
    #[arg(long)]
    state: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
}
fn main() -> Result<()> {
    let args = Args::parse();
    let config = paramend::supervision::Config::load(&args.config)?;
    paramend::supervision::proposal_retention_gradients(
        &config,
        &args.sample,
        args.state.as_deref(),
        &args.output,
    )
}
