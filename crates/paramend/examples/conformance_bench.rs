//! Run a frozen RGB corpus with one loaded Mirage model and repeated warm calls.
//! Usage: conformance_bench PLAN_JSON NEW_OUTPUT_DIRECTORY
use anyhow::{Result, ensure};
use paramend::perception::{DescribeOptions, Mirage};
use serde::Deserialize;
use std::{fs, path::PathBuf, time::Instant};

#[derive(Deserialize)]
struct Case {
    name: String,
    rgb: PathBuf,
    size: [usize; 2],
    options: DescribeOptions,
}
#[derive(Deserialize)]
struct Plan {
    model: PathBuf,
    trials: usize,
    cases: Vec<Case>,
}
fn main() -> Result<()> {
    let args = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    ensure!(args.len() == 2, "conformance_bench PLAN NEW_DIRECTORY");
    let plan: Plan = serde_json::from_slice(&fs::read(&args[0])?)?;
    ensure!((2..=4).contains(&plan.trials), "trials must be 2..4");
    ensure!(
        !plan.cases.is_empty() && plan.cases.len() <= 32,
        "case budget exceeded"
    );
    fs::create_dir(&args[1])?;
    let started = Instant::now();
    let model = Mirage::load_compact(&plan.model)?;
    let load_seconds = started.elapsed().as_secs_f64();
    for (index, case) in plan.cases.iter().enumerate() {
        let pixels = case.size[0]
            .checked_mul(case.size[1])
            .filter(|n| *n <= 64_000_000);
        let expected = pixels
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| anyhow::anyhow!("invalid image budget"))?;
        ensure!(
            case.size.iter().all(|v| *v > 0 && *v <= 16384),
            "invalid image dimensions"
        );
        ensure!(
            fs::metadata(&case.rgb)?.len() == expected as u64,
            "RGB extent differs"
        );
        let rgb = fs::read(&case.rgb)?;
        for trial in 0..=plan.trials {
            let started = Instant::now();
            let result = model.describe(&rgb, case.size, &case.options)?;
            let inference_seconds = started.elapsed().as_secs_f64();
            let conversion = Instant::now();
            let result = serde_json::to_value(result)?;
            let conversion_seconds = conversion.elapsed().as_secs_f64();
            let row = serde_json::json!({"case":case.name,"trial":trial,"warmup":trial==0,
                "load_seconds":load_seconds,"inference_seconds":inference_seconds,
                "conversion_seconds":conversion_seconds,"result":result});
            let file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(args[1].join(format!("{index:02}-{trial}.json")))?;
            serde_json::to_writer(file, &row)?;
            println!("{} trial {trial}: {inference_seconds:.3}s", case.name);
        }
    }
    Ok(())
}
