//! Execute real packed Mirage CQ records against independent dense dequantization.
use anyhow::{Result, ensure};
use paramend::compact::{Archive, Vocabulary};
use serde::Deserialize;
use std::{fs, path::PathBuf, time::Instant};
#[derive(Deserialize)]
struct Case {
    index: usize,
    input: Vec<f32>,
    output: Vec<f32>,
}
#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
    token_strings: Vec<String>,
    token_ids: Vec<Vec<usize>>,
}
fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if args.len() == 4 && args[3].as_os_str() == "--quantize" {
        #[derive(Deserialize)]
        struct Input {
            record: usize,
            values: Vec<f32>,
        }
        let data = fs::read(&args[0])?;
        let archive = Archive::parse(&data)?;
        let input: Input = serde_json::from_slice(&fs::read(&args[1])?)?;
        let original = archive.inspect_cq(input.record)?;
        let encoded = archive.quantize_cq(input.record, &input.values)?;
        let file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&args[2])?;
        serde_json::to_writer(
            file,
            &serde_json::json!({"archive_sha256":paramend::semantic::paramend_sha256(&data),"original":original,"encoded":encoded,"source_sha256":env!("PARAMEND_SOURCE_SHA256")}),
        )?;
        return Ok(());
    }
    ensure!(args.len() == 3, "compact_probe ARCHIVE FIXTURE OUTPUT");
    let data = fs::read(&args[0])?;
    let archive = Archive::parse(&data)?;
    let fixture: Fixture = serde_json::from_slice(&fs::read(&args[1])?)?;
    let vocab = Vocabulary::from_archive(&archive)?;
    let mask = vocab.generation_mask(&[8203, 8267])?;
    ensure!(
        mask[8203..].iter().filter(|v| **v).count() == 2
            && mask[8203]
            && mask[8267]
            && !mask[vocab.id("<|en|>")?],
        "reference-slot mask"
    );
    ensure!(
        vocab.generation_mask(&[8199]).is_err(),
        "invalid reference mask control"
    );
    let mut results = Vec::new();
    for c in fixture.cases {
        let started = Instant::now();
        let actual = archive.matvec(c.index, &c.input)?;
        let seconds = started.elapsed().as_secs_f64();
        ensure!(actual.len() == c.output.len(), "matrix output shape");
        let max = actual
            .iter()
            .zip(&c.output)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let peak = c.output.iter().map(|v| v.abs()).fold(0f32, f32::max);
        ensure!(
            max / peak.max(1.) < 2e-5,
            "packed operation mismatch: {max}"
        );
        let e = &archive.entries[c.index];
        results.push(serde_json::json!({"index":c.index,"bits":e.bits,"shape":e.shape,"packed_bytes":e.bytes,"dense_fp32_bytes":e.shape.iter().product::<usize>()*4,"scratch_input_bytes":c.input.len().div_ceil(128)*128*4,"max_absolute":max,"peak_scaled":max/peak.max(1.),"seconds":seconds}));
    }
    let mut tokens = Vec::new();
    for (text, expected) in fixture.token_strings.iter().zip(fixture.token_ids) {
        let ids = vocab.encode(text)?;
        ensure!(
            ids == expected,
            "tokenization differs for {text:?}: {ids:?} versus {expected:?}"
        );
        ensure!(vocab.decode(&ids)? == *text, "round trip differs");
        tokens.push(serde_json::json!({"text":text,"tokens":ids}));
    }
    ensure!(
        Archive::parse(&data[..100]).is_err(),
        "short archive control"
    );
    let mut corrupt = data.clone();
    corrupt[0] ^= 1;
    ensure!(Archive::parse(&corrupt).is_err(), "tag control");
    ensure!(archive.matvec(0, &[1.]).is_err(), "input shape control");
    let mut wrong_tokenizer = data.clone();
    let raw = &archive.entries[805];
    wrong_tokenizer[raw.offset + raw.bytes - 1] ^= 1;
    ensure!(
        Vocabulary::from_archive(&Archive::parse(&wrong_tokenizer)?).is_err(),
        "tokenizer identity control"
    );
    fs::write(
        &args[2],
        serde_json::to_vec_pretty(
            &serde_json::json!({"operations":results,"tokenization":tokens,"negative_controls":5,"entries":archive.entries.len()}),
        )?,
    )?;
    Ok(())
}
