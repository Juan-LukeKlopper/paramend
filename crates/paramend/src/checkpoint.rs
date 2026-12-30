use crate::data::{atomic_json, file_hash};
use anyhow::{Context, Result, ensure};
use std::{fs, io::Read, path::Path};
pub fn inspect(checkpoint: &Path, output: Option<&Path>) -> Result<serde_json::Value> {
    let bytes = fs::read(checkpoint)?;
    safetensors::SafeTensors::deserialize(&bytes)
        .map_err(|e| anyhow::anyhow!("invalid safetensors: {e}"))?;
    let mut file = fs::File::open(checkpoint)?;
    let mut length = [0u8; 8];
    file.read_exact(&mut length)?;
    let n = u64::from_le_bytes(length);
    ensure!(n <= 100_000_000, "excessive safetensors header");
    let mut bytes = vec![0; n as usize];
    file.read_exact(&mut bytes)?;
    let header: serde_json::Value = serde_json::from_slice(&bytes)?;
    let tensors = header.as_object().context("invalid safetensors header")?;
    let mut count = 0u64;
    let mut rows = Vec::new();
    for (name, v) in tensors {
        if name == "__metadata__" {
            continue;
        }
        let shape = v["shape"].as_array().context("missing shape")?;
        let params = shape
            .iter()
            .try_fold(1u64, |acc, x| acc.checked_mul(x.as_u64()?))
            .context("shape overflow")?;
        count = count
            .checked_add(params)
            .context("parameter count overflow")?;
        rows.push(serde_json::json!({"name":name,"shape":shape,"dtype":v["dtype"],"parameters":params,"data_offsets":v["data_offsets"]}));
    }
    let report = serde_json::json!({"schema_version":1,"checkpoint":checkpoint,"sha256":file_hash(checkpoint)?,"storage_bytes":fs::metadata(checkpoint)?.len(),"tensor_count":rows.len(),"parameters":count,"tensors":rows});
    if let Some(path) = output {
        atomic_json(path, &report)?;
    }
    Ok(report)
}
