//! Compare connected packed decoder logits with independent dequantized execution.
use anyhow::{Result, ensure};
use paramend::compact::{Archive, Session};
use serde::Deserialize;
use std::{fs, io::Write, time::Instant};
#[derive(Deserialize)]
struct Case {
    tokens: Vec<usize>,
    logits: Vec<f32>,
    fp32_logits: Vec<f32>,
}
#[derive(Deserialize)]
struct Fixture {
    archive_sha256: String,
    memory: Vec<f32>,
    valid: Vec<bool>,
    cases: Vec<Case>,
    generation: Generation,
    indices: Vec<Index>,
    lookups: Vec<Lookup>,
}
#[derive(Deserialize)]
struct Generation {
    prefix: Vec<usize>,
    allowed: Vec<bool>,
    eos: usize,
    expected: Vec<usize>,
}
#[derive(Deserialize)]
struct Index {
    tokens: Vec<usize>,
    oi: usize,
    order: usize,
    head: usize,
    index: usize,
}
#[derive(Deserialize)]
struct Lookup {
    record: usize,
    row: usize,
    values: Vec<f32>,
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        [3, 4].contains(&args.len()),
        "packed_decoder_probe ARCHIVE FIXTURE NEW_OUTPUT [STRESS_TOKENS]"
    );
    let bytes = fs::read(&args[0])?;
    let fixture: Fixture = serde_json::from_slice(&fs::read(&args[1])?)?;
    ensure!(
        paramend::semantic::paramend_sha256(&bytes) == fixture.archive_sha256,
        "archive differs"
    );
    let arc = Archive::parse(&bytes)?;
    ensure!(
        arc.semantic_logits(&[8299], &fixture.memory, &fixture.valid)
            .is_err(),
        "invalid token accepted"
    );
    ensure!(
        arc.engram(3, &[1], &[]).is_err(),
        "invalid Engram geometry accepted"
    );
    ensure!(arc.cq_row(0, 8299).is_err(), "invalid table row accepted");
    let mut lookup_max = 0f32;
    for c in &fixture.lookups {
        let row = arc.cq_row(c.record, c.row)?;
        ensure!(row.len() == c.values.len(), "lookup extent differs");
        let error = row
            .iter()
            .zip(&c.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        ensure!(error < 0.00002, "lookup differs: {error}");
        lookup_max = lookup_max.max(error);
    }
    for i in &fixture.indices {
        ensure!(
            paramend::semantic_decoder::engram_index(
                &i.tokens,
                i.tokens.len() - 1,
                i.oi,
                i.order,
                i.head
            ) == i.index,
            "Engram index differs"
        );
    }
    // Fail after all eight layers have appended state, at final projection.
    // This deliberately invalid diagnostic weight is never a model-quality arm.
    let broken = Archive::parse(&bytes)?.with_restored_records(std::sync::Arc::new(
        std::collections::BTreeMap::from([(236, vec![f32::MAX; 512])]),
    ))?;
    let mut failed = Session::new(&broken, &fixture.memory, &fixture.valid)?;
    let empty = failed.cache_bytes();
    for _ in 0..2 {
        ensure!(
            failed.step(fixture.generation.prefix[0]).is_err()
                && failed.tokens().is_empty()
                && failed.cache_bytes() == empty
                && failed.transaction_bytes() == 0,
            "late failure contaminated session"
        );
    }
    let mut session = Session::new(&arc, &fixture.memory, &fixture.valid)?;
    let mut eos_only = vec![false; 8299];
    eos_only[fixture.generation.eos] = true;
    let mut eos_session = Session::new(&arc, &fixture.memory, &fixture.valid)?;
    ensure!(
        eos_session.generate(
            &fixture.generation.prefix,
            &eos_only,
            fixture.generation.eos,
            8
        )? == vec![fixture.generation.eos],
        "EOS did not stop generation"
    );
    let mut invalid_session = Session::new(&arc, &fixture.memory, &fixture.valid)?;
    ensure!(
        invalid_session
            .generate(&[8299], &eos_only, fixture.generation.eos, 8)
            .is_err()
            && invalid_session.tokens().is_empty(),
        "invalid prefix changed session"
    );
    let mut wrong_eos_mask = eos_only.clone();
    wrong_eos_mask[0] = true;
    ensure!(
        invalid_session
            .generate(&fixture.generation.prefix, &wrong_eos_mask, 0, 8)
            .is_err()
            && invalid_session.tokens().is_empty(),
        "non-original EOS accepted"
    );
    let gen_start = Instant::now();
    let generated = session.generate(
        &fixture.generation.prefix,
        &fixture.generation.allowed,
        fixture.generation.eos,
        8,
    )?;
    let generation_seconds = gen_start.elapsed().as_secs_f64();
    ensure!(
        generated == fixture.generation.expected,
        "packed generation differs"
    );
    let before = session.tokens().to_vec();
    ensure!(
        session.step(8299).is_err() && session.tokens() == before,
        "invalid step changed history"
    );
    let mut rows = Vec::new();
    let mut max_incremental_error = 0f32;
    let mut incremental_rows = 0;
    let mut prepared_seconds = 0.;
    let mut step_seconds = 0.;
    for case in fixture.cases {
        let start = Instant::now();
        let output = arc.semantic_logits(&case.tokens, &fixture.memory, &fixture.valid)?;
        let seconds = start.elapsed().as_secs_f64();
        let last = &output[output.len() - 8299..];
        let prepared_start = Instant::now();
        let mut cached = Session::new(&arc, &fixture.memory, &fixture.valid)?;
        prepared_seconds += prepared_start.elapsed().as_secs_f64();
        let step_start = Instant::now();
        let mut first = Vec::new();
        for (pos, &token) in case.tokens.iter().enumerate() {
            let logits = cached.step(token)?;
            if pos == 0 {
                first = logits.clone();
            }
            let err = logits
                .iter()
                .zip(&output[pos * 8299..(pos + 1) * 8299])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            ensure!(
                err <= 0.0005,
                "incremental/full-prefix differs at {pos}: {err}"
            );
            max_incremental_error = max_incremental_error.max(err);
            incremental_rows += 1;
        }
        step_seconds += step_start.elapsed().as_secs_f64();
        let cache_bytes = cached.cache_bytes();
        let mut fork = cached.clone();
        let original_tokens = cached.tokens().to_vec();
        fork.step((case.tokens[0] + 1) % 8203)?;
        ensure!(
            cached.tokens() == original_tokens && cached.cache_bytes() == cache_bytes,
            "fork changed original session"
        );
        fork.reset();
        ensure!(
            cached.tokens() == original_tokens,
            "fork reset changed original session"
        );
        cached.reset();
        ensure!(cached.tokens().is_empty(), "reset retained tokens");
        ensure!(
            cached.step(case.tokens[0])? == first,
            "reset contaminated cache"
        );
        ensure!(case.logits.len() == 8299, "reference logit shape differs");
        let fp32_rel = (last
            .iter()
            .zip(&case.fp32_logits)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / case
                .fp32_logits
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>())
        .sqrt();
        let max = last
            .iter()
            .zip(&case.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let rel = (last
            .iter()
            .zip(&case.logits)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / case
                .logits
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>())
        .sqrt();
        ensure!(
            rel < 0.0005,
            "decoder parity failed: max {max}, relative {rel}"
        );
        ensure!(
            arc.semantic_logits(&case.tokens, &fixture.memory, &fixture.valid)? == output,
            "repeat differs"
        );
        rows.push(serde_json::json!({"tokens":case.tokens,"max_absolute":max,"l2_relative":rel,"fp32_weight_l2_relative":fp32_rel,"seconds":seconds,"logits_bytes":output.len()*4,"cache_bytes":cache_bytes}));
    }
    let mut stress = Vec::new();
    if let Some(n) = args.get(3) {
        let n: usize = n.parse()?;
        ensure!((1..=1536).contains(&n), "invalid stress length");
        let mut cached = Session::new(&arc, &fixture.memory, &fixture.valid)?;
        let start = Instant::now();
        let mut incremental_seconds = 0.;
        for pos in 0..n {
            let token_start = Instant::now();
            let logits = cached.step((pos * 137 + 1) % 8203)?;
            incremental_seconds += token_start.elapsed().as_secs_f64();
            if [15, 63, 255, 511, 1023, 1535].contains(&pos) || pos + 1 == n {
                let full_start = Instant::now();
                let reference =
                    arc.semantic_logits(cached.tokens(), &fixture.memory, &fixture.valid)?;
                let full_seconds = full_start.elapsed().as_secs_f64();
                let err = logits
                    .iter()
                    .zip(&reference[reference.len() - 8299..])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                ensure!(err <= 0.0005, "stress mismatch at {}: {err}", pos + 1);
                stress.push(serde_json::json!({"length":pos+1,"max_absolute":err,"cache_bytes":cached.cache_bytes(),"transaction_bytes":cached.transaction_bytes(),"elapsed_seconds":start.elapsed().as_secs_f64(),"incremental_seconds":incremental_seconds,"full_prefix_seconds":full_seconds}));
            }
        }
        if n == 1536 {
            let before = cached.tokens().to_vec();
            let bytes = cached.cache_bytes();
            ensure!(
                cached.step(1).is_err()
                    && cached.tokens() == before
                    && cached.cache_bytes() == bytes,
                "overflow changed cache"
            );
        }
    }
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args[2])?;
    writeln!(
        f,
        "{}",
        serde_json::json!({"probe_source_sha256":paramend::semantic::paramend_sha256(include_bytes!("packed_decoder_probe.rs")),"source_sha256":env!("PARAMEND_SOURCE_SHA256"),"archive_bytes":bytes.len(),"late_failure_atomicity_checked":true,"eos_stop_checked":true,"wrong_eos_rejected":true,"lookup_max_absolute":lookup_max,"generated_tokens":generated,"generation_seconds":generation_seconds,"engram_indices_checked":fixture.indices.len(),"comparison":"A: packed versus independent dense same quantized weights; FP32 activations/KV","official_runtime_parity":false,"cases":rows,"incremental_rows":incremental_rows,"incremental_max_absolute":max_incremental_error,"prepared_seconds":prepared_seconds,"incremental_step_seconds":step_seconds,"stress":stress})
    )?;
    Ok(())
}
