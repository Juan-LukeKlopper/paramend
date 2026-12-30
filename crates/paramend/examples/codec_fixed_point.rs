//!
//! A decoded compact tensor is not necessarily a fixed point of re-encoding. That
//! matters because compact-derived training starts the master at decoded values,
//! then the export encodes that master again. If the round trip moves the values,
//! part of the measured deployed loss is representation churn rather than
//! learning.
//!
//! This probe measures, per declared reader record:
//!
//!   original payload bytes
//!   decoded values            v1 = decode(payload)
//!   re-encoded payload        p2 = encode(v1)
//!   second decoded values     v2 = decode(p2)
//!   changed code fraction, changed norm fraction
//!   relative L2 of (v2 - v1)
//!   byte identity, code identity, norm identity
//!
//! It also asks the same question of the *stored* order the trainer uses, so a
//! transpose bug and a codec fixed-point failure are distinguishable.
//!

use anyhow::Result;
use paramend::compact::Archive;
use std::{fs, io::Write};

/// Reader CQ record identities, inherited from `compact/cq_records.json`.
const READER: [(usize, &str, bool); 12] = [
    (777, "reader/pw_0/kernel", true),
    (780, "reader/pw_1/kernel", true),
    (783, "reader/pw_2/kernel", true),
    (787, "reader/up_0/kernel", true),
    (788, "reader/down_0/kernel", true),
    (791, "reader/up_1/kernel", true),
    (792, "reader/down_1/kernel", true),
    (795, "reader/up_2/kernel", true),
    (796, "reader/down_2/kernel", true),
    (799, "reader/up_3/kernel", true),
    (800, "reader/down_3/kernel", true),
    (802, "reader/out/kernel", true),
];

fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    // `values` is row-major `rows x cols`; the result is `cols x rows`.
    let mut out = vec![0f32; values.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = values[r * cols + c];
        }
    }
    out
}

fn relative_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut diff, mut base) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        diff += f64::from(x - y).powi(2);
        base += f64::from(*y).powi(2);
    }
    (diff / base.max(1e-30)).sqrt()
}

fn second_decode(
    encoded: &paramend::compact::CqEncoding,
    rows: usize,
    cols: usize,
    transposed: bool,
) -> Vec<f32> {
    if transposed {
        transpose(&encoded.values, rows, cols)
    } else {
        encoded.values.clone()
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.len() == 2, "usage: codec_fixed_point ARCHIVE OUTPUT");
    let bytes = fs::read(&args[0])?;
    let archive = Archive::parse(&bytes)?;
    let mut rows = Vec::new();
    let (mut changed_codes, mut total_codes) = (0usize, 0usize);
    let (mut changed_norms, mut total_norms) = (0usize, 0usize);
    for (record, name, transposed) in READER {
        let entry = &archive.entries[record];
        let [stored_rows, stored_cols] = [entry.shape[0], entry.shape[1]];
        let original = archive.inspect_cq(record)?;
        // Logical order is the transpose of stored order for every reader record.
        let logical = if transposed {
            transpose(&original.values, stored_rows, stored_cols)
        } else {
            original.values.clone()
        };
        // Rebuild the stored-order master the encoder expects, then encode.
        let stored = if transposed {
            transpose(&logical, stored_cols, stored_rows)
        } else {
            logical.clone()
        };
        let reencoded = archive.quantize_cq(record, &stored)?;
        let second_logical = second_decode(&reencoded, stored_rows, stored_cols, transposed);
        let codes_changed = reencoded
            .codes
            .iter()
            .zip(&original.codes)
            .filter(|(a, b)| a != b)
            .count();
        let norms_changed = reencoded
            .scales
            .iter()
            .zip(&original.scales)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        changed_codes += codes_changed;
        total_codes += original.codes.len();
        changed_norms += norms_changed;
        total_norms += original.scales.len();
        rows.push(serde_json::json!({
            "record": record,
            "name": name,
            "stored_shape": [stored_rows, stored_cols],
            "transpose": transposed,
            "elements": logical.len(),
            "bytes": entry.bytes,
            "payload_byte_identical": reencoded.payload == original.payload,
            "codes_identical": codes_changed == 0,
            "norms_identical": norms_changed == 0,
            "changed_codes": codes_changed,
            "total_codes": original.codes.len(),
            "changed_norms": norms_changed,
            "total_norms": original.scales.len(),
            "reencoded_relative_l2": relative_l2(&second_logical, &logical),
            "original_norm_min": original.scales.iter().cloned().fold(f32::INFINITY, f32::min),
            "original_norm_max": original.scales.iter().cloned().fold(0f32, f32::max),
            "zero_norms": original.scales.iter().filter(|s| **s == 0.).count(),
            "boundary_margin": reencoded.boundary_margin,
        }));
    }
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[1])?;
    writeln!(
        out,
        "{}",
        serde_json::json!({
            "schema_version": 1,
            "kind": "paramend-codec-fixed-point",
            "archive_sha256": paramend::semantic::paramend_sha256(&bytes),
            "probe_source_sha256": paramend::semantic::paramend_sha256(
                include_bytes!("codec_fixed_point.rs")),
            "question": "is decode(encode(decode(original))) the identity for the twelve reader CQ records?",
            "totals": {
                "changed_codes": changed_codes,
                "total_codes": total_codes,
                "changed_code_fraction": changed_codes as f64 / total_codes.max(1) as f64,
                "changed_norms": changed_norms,
                "total_norms": total_norms,
                "changed_norm_fraction": changed_norms as f64 / total_norms.max(1) as f64,
            },
            "records": rows,
            "scope": "one round trip of the maintained codec; not a claim about repeated encodes",
        })
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reencoded_payload_is_the_second_decode() -> Result<()> {
        // One CQ2 row with unit stored norm. Its decoded norm is not one,
        // so re-encoding must move it. No external model fixture is needed.
        let mut bytes = vec![0u8; 386];
        bytes[..4].copy_from_slice(&0x05e12a84u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&28u32.to_le_bytes());
        for (i, value) in [-0.15f32, -0.04, 0.04, 0.15].iter().enumerate() {
            bytes[196 + 4 * i..200 + 4 * i].copy_from_slice(&value.to_le_bytes());
        }
        let table = 308;
        bytes[table] = 3;
        bytes[table + 1] = 2;
        bytes[table + 4..table + 8].copy_from_slice(&1u32.to_le_bytes());
        bytes[table + 8..table + 12].copy_from_slice(&128u32.to_le_bytes());
        bytes[table + 20..table + 28].copy_from_slice(&352u64.to_le_bytes());
        bytes[table + 28..table + 36].copy_from_slice(&34u64.to_le_bytes());
        bytes[table + 36..table + 40].copy_from_slice(&128u32.to_le_bytes());
        bytes[table + 40..table + 44].copy_from_slice(&2u32.to_le_bytes());
        bytes[384..386].copy_from_slice(&0x3c00u16.to_le_bytes());
        let archive = Archive::parse(&bytes)?;
        let original = archive.inspect_cq(0)?;
        let reencoded = archive.quantize_cq(0, &original.values)?;
        let second = second_decode(&reencoded, 1, 128, false);
        assert!(relative_l2(&second, &original.values) > 0.1);
        let mut replaced = bytes.clone();
        replaced[352..].copy_from_slice(&reencoded.payload);
        let decoded_payload = Archive::parse(&replaced)?.inspect_cq(0)?;
        assert_eq!(decoded_payload.values, second);
        Ok(())
    }
}
