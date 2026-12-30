//! Measure one native compact product in one process.
//!
//! Model loading, first inference and repeated inference have separate clocks.
//! `--warm-runs 0` is evaluation only; benchmarks require at least five runs.
//! Outputs are created exclusively. No Python, queue or tracker is required.
use anyhow::{Result, ensure};
use clap::Parser;
use paramend::{
    compact::Archive,
    perception::{DescribeOptions, Mirage},
    specialist::Contract,
};
use std::{fs, io::Write, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    /// Actual model artifact. This is never the source of a different product.
    #[arg(long)]
    artifact: PathBuf,
    /// Bound specialist contract. Omit for a full original-format model.
    #[arg(long, conflicts_with = "composition")]
    contract: Option<PathBuf>,
    /// Keep full source bytes but load only the contract's declared components.
    #[arg(long, requires = "contract")]
    selective: bool,
    /// Composition receipt for an adapted original-format model.
    #[arg(long, requires = "source")]
    composition: Option<PathBuf>,
    /// Canonical source for composition validation only.
    #[arg(long, requires = "composition")]
    source: Option<PathBuf>,
    /// Identical request configuration for all products under comparison.
    #[arg(long)]
    options: PathBuf,
    /// One or more representative inputs. Repeated flags preserve order.
    #[arg(long, required = true)]
    image: Vec<PathBuf>,
    /// Repeated in-process calls per image. Zero selects evaluation only.
    #[arg(long, default_value_t = 5)]
    warm_runs: usize,
    /// New report path; existing evidence is never replaced.
    #[arg(long)]
    output: PathBuf,
}

fn fingerprint(output: &paramend::perception::PerceptionResult) -> Result<String> {
    let mut value = serde_json::to_value(output)?;
    value
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("invalid output"))?
        .remove("seconds");
    Ok(paramend::semantic::paramend_sha256(&serde_json::to_vec(
        &value,
    )?))
}

fn file_hash(path: &std::path::Path) -> Result<String> {
    Ok(paramend::semantic::paramend_sha256(&fs::read(path)?))
}

fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    Some(if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.
    } else {
        sorted[middle]
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.warm_runs == 0 || (5..=1000).contains(&args.warm_runs),
        "benchmark needs 5..1000 warm runs; use 0 for evaluation only"
    );
    ensure!(!args.output.exists(), "report already exists");
    let options: DescribeOptions = serde_json::from_slice(&fs::read(&args.options)?)?;
    let start = Instant::now();
    let bytes = fs::read(&args.artifact)?;
    let sha = paramend::semantic::paramend_sha256(&bytes);
    let archive = Archive::parse(&bytes)?;
    let live_records = archive.entries.iter().filter(|e| e.bytes > 0).count();
    let stored_tensor_values: usize = archive
        .entries
        .iter()
        .enumerate()
        .filter(|(index, e)| *index != 804 && e.dtype != 4)
        .map(|(_, e)| e.shape.iter().product::<usize>())
        .sum();
    let model = if let Some(path) = &args.contract {
        let contract: Contract = serde_json::from_slice(&fs::read(path)?)?;
        if args.selective {
            Mirage::load_selective_compact_bytes(bytes.clone(), &contract)?
        } else {
            Mirage::open_specialist(bytes.clone(), &contract)?
        }
    } else if let (Some(receipt), Some(source)) = (&args.composition, &args.source) {
        Mirage::load_compact_receipt_bytes(
            bytes.clone(),
            &fs::read(source)?,
            &fs::read_to_string(receipt)?,
        )?
    } else {
        Mirage::load_compact_bytes(bytes.clone())?
    };
    let load_seconds = start.elapsed().as_secs_f64();
    let mut rows = Vec::new();
    for path in &args.image {
        let input_start = Instant::now();
        let image = image::open(path)?.into_rgb8();
        let size = [image.width() as usize, image.height() as usize];
        let input_seconds = input_start.elapsed().as_secs_f64();
        let first_start = Instant::now();
        let first = model.describe(image.as_raw(), size, &options)?;
        let first_seconds = first_start.elapsed().as_secs_f64();
        let expected = fingerprint(&first)?;
        let mut warm = Vec::new();
        for _ in 0..args.warm_runs {
            let start = Instant::now();
            let output = model.describe(image.as_raw(), size, &options)?;
            warm.push(start.elapsed().as_secs_f64());
            ensure!(
                fingerprint(&output)? == expected,
                "repeated output changed for {}",
                path.display()
            );
        }
        rows.push(
            serde_json::json!({"image":path, "image_sha256":file_hash(path)?,
            "input_seconds":input_seconds, "first_inference_seconds":first_seconds,
            "warm_seconds":warm, "warm_median_seconds":median(&warm),
            "output_sha256_without_timings":expected, "output":first}),
        );
    }
    let executable = std::env::current_exe()?;
    let runtime_bytes = executable.metadata()?.len();
    let contract_bytes = args
        .contract
        .as_ref()
        .map(fs::metadata)
        .transpose()?
        .map_or(0, |m| m.len());
    let peak_rss_kib = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        });
    let report = serde_json::json!({"schema_version":1, "kind":"native-capability-density-v2",
        "source_sha256":env!("PARAMEND_SOURCE_SHA256"), "artifact":args.artifact, "artifact_sha256":sha,
        "model_bytes":bytes.len(), "contract_bytes":contract_bytes,
        "runtime":executable, "runtime_sha256":file_hash(&executable)?, "runtime_bytes":runtime_bytes,
        "deployment_bytes":bytes.len() as u64 + runtime_bytes + contract_bytes,
        "deployment_scope":"model + bound contract if used + this executable; operating-system libraries excluded",
        "live_records":live_records, "stored_tensor_values":stored_tensor_values,
        "parameter_count_scope":"stored non-RAW tensor elements excluding reader charset; not FP32 selection size",
        "capabilities":model.capabilities(), "full_weight_selective":args.selective, "load_seconds":load_seconds, "peak_process_rss_kib":peak_rss_kib,
        "memory_scope":"Linux process VmHWM after all calls; null on systems without /proc",
        "timing_boundary":"load includes file read, identity/shape validation and materialisation; inference excludes input decoding, report serialization and fingerprinting; warm calls reuse this loaded model in this process",
        "cold_scope":"load_seconds + first fixture first_inference_seconds; filesystem cache state is uncontrolled",
        "warm_runs_per_image":args.warm_runs, "fixtures":rows});
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(args.output)?
        .write_all(&serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
