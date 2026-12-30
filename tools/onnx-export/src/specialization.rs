//! Optional v2 fixed-vocabulary classifier graph, using the existing ONNX graph writer.
use crate::{
    graph::Graph,
    proto::{self, Attr},
    sha256_file, write_json,
};
use anyhow::{Context, Result, ensure};
use paramend::{
    region_classifier::{BIAS, WEIGHT, WIDTH},
    training_state::TrainingState,
};
use std::{fs, path::Path};

/// The suffix every class-aware architecture records, so a new strategy does not need a new
/// string grammar in the exporter.
const CLASS_MARKER: &str = "; classes=";

pub fn classes(state: &TrainingState) -> Result<Option<Vec<String>>> {
    let architecture = &state.model.architecture;
    // Recognize only a Mirage class model whose architecture ends with the declared marker.
    // The frozen-encoder string is the historical case; selective-encoder strings carry their
    // group identity before the same marker.
    if !architecture.starts_with("Mirage") || !architecture.contains("region classifier v2") {
        return Ok(None);
    }
    let Some(index) = architecture.rfind(CLASS_MARKER) else {
        // A class-model string that lost its mapping must fail, not silently export no classifier.
        ensure!(
            !architecture.contains("region classifier"),
            "class-aware architecture does not declare a parseable class mapping"
        );
        return Ok(None);
    };
    let names: Vec<String> = serde_json::from_str(&architecture[index + CLASS_MARKER.len()..])
        .context("parse class mapping from the architecture string")?;
    ensure!(
        names.len() >= 2
            && names.iter().all(|n| !n.is_empty())
            && names
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == names.len(),
        "invalid class mapping"
    );
    Ok(Some(names))
}
pub fn emit(
    checkpoint: &Path,
    state: &TrainingState,
    out: &Path,
    operating_point: Option<&Path>,
) -> Result<Option<serde_json::Value>> {
    let Some(names) = classes(state)? else {
        return Ok(None);
    };
    let params = paramend::resume::load_model_weights(checkpoint)?;
    let w = params.get(WEIGHT).context("missing semantic kernel")?;
    let b = params.get(BIAS).context("missing semantic bias")?;
    ensure!(
        w.shape == [WIDTH, names.len()] && b.shape == [names.len()],
        "invalid region_v2 class shapes"
    );
    let mut g = Graph::new();
    g.inputs.push(("region".into(), vec![1, WIDTH as i64]));
    let w = g.weight(WEIGHT, &w.shape, &w.values);
    let b = g.weight(BIAS, &b.shape, &b.values);
    let logits = g.matmul("semantic/matmul", "region", &w);
    let logits = g.add("semantic/bias", &logits, &b);
    g.node(
        "semantic/softmax",
        "Softmax",
        &[&logits],
        &["probabilities".into()],
        vec![("axis", Attr::Int(1))],
    );
    g.outputs
        .push(("probabilities".into(), vec![1, names.len() as i64]));
    let bytes = proto::model_proto(
        &g.nodes,
        &g.inits,
        &g.inputs,
        &g.outputs,
        "paramend-region-v2",
        "RMS-normalized area-pooled Mirage encoder features -> fixed vocabulary probabilities",
        "paramend",
        13,
        8,
        &[],
    );
    fs::write(out.join("classifier.onnx"), bytes)?;
    let op = if let Some(p) = operating_point {
        let v: serde_json::Value = serde_json::from_slice(&fs::read(p)?)?;
        ensure!(
            v["weights_sha256"] == state.weights.file_sha256
                && v["classes"] == serde_json::to_value(&names)?
                && v["canvas"] == state.model.canvas,
            "operating point identity mismatch"
        );
        v
    } else {
        serde_json::json!({"confidence":0.05,"nms_iou":0.5,"selection":"training default, not selected"})
    };
    for key in ["confidence", "nms_iou"] {
        let f = op[key].as_f64().context("missing operating point value")?;
        ensure!(
            f.is_finite() && (0.0..=1.0).contains(&f),
            "invalid operating point"
        );
    }
    let document = serde_json::json!({"version":1,"kind":"paramend.fixed-vocabulary-region-classifier","classes":names,"graph":"classifier.onnx","graph_sha256":sha256_file(&out.join("classifier.onnx"))?,"parameters":[WEIGHT,BIAS],"canvas":state.model.canvas,"feature":"encoder E [1,(canvas/32)^2,512]","pooling":"area overlap with clipped valid-image box; row-major f32 sum; RMS sqrt(mean(x*x)+1e-12)","decoder":"valid-object","confidence":op["confidence"],"nms_iou":op["nms_iou"],"confidence_rule":"objectness * maximum class probability; no background semantic class","operating_point":op,"trained_weights_sha256":state.weights.file_sha256,"training_state_model":state.model,"claim":"Paramend specialization; original Mirage semantic decoder is not implemented by this branch"});
    write_json(
        &out.join("classes.json"),
        &serde_json::json!({
            "version": 1,
            "classes": names.iter().enumerate().map(|(id, name)|
                serde_json::json!({"id": id, "name": name})
            ).collect::<Vec<_>>(),
            "scope": "region-v2 vocabulary; object/text kinds remain in labels.json"
        }),
    )?;
    write_json(&out.join("specialization.json"), &document)?;
    Ok(Some(document))
}
