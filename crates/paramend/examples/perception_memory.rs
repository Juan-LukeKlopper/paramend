//! Bounded repeated complete-perception memory check with one loaded model.
use anyhow::{Result, ensure};
use paramend::{DescribeOptions, Mirage};
use serde::Deserialize;
use std::{fs, path::PathBuf, time::Instant};
#[derive(Deserialize)]
struct Corpus {
    records: Vec<Input>,
}
#[derive(Deserialize)]
struct Input {
    id: String,
    path: PathBuf,
}
fn memory(key: &str) -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find(|l| l.starts_with(key))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}
fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    ensure!(
        args.len() == 4,
        "perception_memory CHECKPOINT ARCHIVE CORPUS OUTPUT"
    );
    let corpus: Corpus = serde_json::from_slice(&fs::read(&args[2])?)?;
    ensure!(
        !corpus.records.is_empty() && corpus.records.len() <= 16,
        "bounded corpus required"
    );
    let start = Instant::now();
    ensure!(!args[3].exists(), "output already exists");
    let model = if args[0].as_os_str() == "-" {
        Mirage::load_compact(&args[1])?
    } else {
        Mirage::load(&args[0], &args[1])?
    };
    let load = start.elapsed().as_secs_f64();
    let options = DescribeOptions {
        max_tokens: 32,
        ..Default::default()
    };
    let mut rows = Vec::new();
    for repeat in 0..2 {
        for row in &corpus.records {
            let image = image::open(&row.path)?.into_rgb8();
            let result = model.describe(
                image.as_raw(),
                [image.width() as usize, image.height() as usize],
                &options,
            )?;
            let summary = serde_json::json!({"id":row.id,"repeat":repeat,"regions":result.regions.len(),"tokens":result.tokens.len(),"seconds":result.seconds,"rss_kib":memory("VmRSS:"),"peak_rss_kib":memory("VmHWM:")});
            drop(result);
            rows.push(summary);
        }
    }
    fs::write(
        &args[3],
        serde_json::to_vec_pretty(
            &serde_json::json!({"load_seconds":load,"calls":rows,"scope":"one loaded model; two corpus cycles; all sections; generation bounded to32 tokens; outputs dropped each call; not a lifetime leak proof"}),
        )?,
    )?;
    Ok(())
}
