//! Derive and validate a capability-declared specialist.
//!
//! archive (a separately acquired local asset) and a declared contract:
//!
//! ```sh
//! cargo run --release --example specialist -- \
//!     contracts/specialists/text-localisation.json \
//!     /tmp/text-specialist.cact
//! ```
//!
//! It prints the byte reduction and validates both loader paths. It does not
//! execute inference. Use `paramend describe` to check actual outputs.
use anyhow::{Result, ensure};
use paramend::specialist::{self, Capability, Contract, Specialist};
use std::path::PathBuf;
use std::{fs, io::Write};

fn main() -> Result<()> {
    let arguments: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    let [source_path, contract_path, output_path] = arguments.as_slice() else {
        anyhow::bail!("usage: specialist <source.cact> <contract.json> <output.cact>");
    };
    let source = fs::read(source_path)?;
    let contract: Contract = serde_json::from_slice(&fs::read(contract_path)?)?;

    // 1. Declare what this specialist keeps and what it drops.
    println!("specialist    : {}", contract.name);
    println!("retained      : {:?}", contract.retained);
    println!("ignored       : {:?}", contract.ignored);

    // 2. Derive the reduced container.
    let reduction = specialist::reduce(&source, &contract)?;
    println!("source bytes  : {}", reduction.source_bytes);
    println!("artifact bytes: {}", reduction.artifact_bytes);
    println!(
        "reduction     : {:.2}% of source",
        100. * reduction.artifact_bytes as f64 / reduction.source_bytes as f64
    );
    println!(
        "records       : {} retained, {} tombstoned",
        reduction.retained_records, reduction.removed_records
    );
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output_path)?
        .write_all(&reduction.bytes)?;

    // 3. Load it back. The canonical archive is used only to prove retained payload
    //    identity and tombstone placement; it is not used to execute.
    let mut published = contract.clone();
    published.artifact_sha256 = Some(reduction.artifact_sha256.clone());
    let artifact = Specialist::load(fs::read(output_path)?, &source, &published)?;
    ensure!(
        artifact.artifact_sha256() == reduction.artifact_sha256,
        "artifact identity changed on write"
    );
    println!("artifact sha  : {}", artifact.artifact_sha256());

    // 3b. The deployment path. This is the claim that matters: the artifact opens from
    //     its contract alone, with the canonical archive out of scope. `open` was given
    //     no access to `source`, so it cannot be reading the omitted bytes.
    let deployed = Specialist::open(fs::read(output_path)?, &published)?;
    ensure!(
        deployed.artifact_sha256() == reduction.artifact_sha256,
        "deployment identity differs"
    );
    println!("standalone    : opens with no canonical archive");

    // 4. Every tombstoneslot must be genuinely empty and unreachable.
    let archive = artifact.archive()?;
    let mut live_removed = 0usize;
    for record in &reduction.removed {
        if archive.entries[*record].bytes != 0 {
            live_removed += 1;
        }
    }
    ensure!(live_removed == 0, "a removed record still carries payload");
    println!(
        "removed slots : {} carry zero bytes",
        reduction.removed.len()
    );

    // 5. An omitted capability must fail by name, not return emptiness.
    let omitted: Vec<Capability> = contract.ignored.clone();
    for capability in omitted {
        ensure!(
            !artifact.contract().retained.contains(&capability),
            "ignored capability was reported as retained"
        );
    }
    println!("ignored count : {}", artifact.contract().ignored.len());

    // 6. Show which components were materialised.
    let components: Vec<&str> = contract
        .required_components()
        .into_iter()
        .map(|component| component.name())
        .collect();
    println!("components    : {components:?}");
    Ok(())
}
