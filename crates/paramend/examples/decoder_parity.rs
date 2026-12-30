//! Compare every next-token logit with an independently captured FP32 reference.
use anyhow::{Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use paramend::semantic_decoder::{Decoder, DecoderWeights};
use serde::Deserialize;
use std::{fs, path::PathBuf};
#[derive(Deserialize)]
struct Capture {
    memory: Vec<Vec<f32>>,
    valid: Vec<bool>,
    prefix: Vec<usize>,
    generated: Vec<usize>,
    logits: Vec<Vec<f32>>,
}
fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    ensure!(args.len() == 3, "decoder_parity CHECKPOINT CAPTURE OUTPUT");
    let capture: Capture = serde_json::from_slice(&fs::read(&args[1])?)?;
    let device = Default::default();
    let weights = DecoderWeights::<NdArray<f32>>::from_bytes(&fs::read(&args[0])?, &device)?;
    let n = capture.memory.len();
    let memory = Tensor::from_data(
        TensorData::new(
            capture.memory.into_iter().flatten().collect::<Vec<_>>(),
            [n, 512],
        ),
        &device,
    );
    let mut decoder = Decoder::new(weights, memory, &capture.valid)?;
    let mut logits = None;
    for token in capture.prefix {
        logits = Some(decoder.step(token)?);
    }
    let mut max = 0f32;
    let mut sum = 0f64;
    let mut count = 0;
    let mut rankings = 0;
    let start = std::time::Instant::now();
    for (i, reference) in capture.logits.iter().enumerate() {
        let data = logits
            .take()
            .ok_or_else(|| anyhow::anyhow!("empty prefix"))?
            .into_data();
        let actual = data
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        ensure!(actual.len() == reference.len(), "logit shape");
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
        };
        rankings += usize::from(argmax(actual) == argmax(reference));
        for (a, b) in actual.iter().zip(reference) {
            let d = (a - b).abs();
            max = max.max(d);
            sum += f64::from(d * d);
            count += 1;
        }
        if i + 1 < capture.logits.len() {
            logits = Some(decoder.step(capture.generated[i])?);
        }
    }
    let report = serde_json::json!({"max_absolute":max,"rms_error":(sum/count as f64).sqrt(),"argmax_equal":rankings,"steps":capture.logits.len(),"seconds":start.elapsed().as_secs_f64(),"elements":count});
    fs::write(&args[2], serde_json::to_vec_pretty(&report)?)?;
    println!("{report}");
    ensure!(
        max < 0.02 && rankings == capture.logits.len(),
        "decoder parity failed"
    );
    Ok(())
}
