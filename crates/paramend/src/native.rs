//! First Mirage stem operator. This does not implement the complete encoder.
use crate::data::{atomic_json, file_hash};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData, backend::Backend, module::conv2d, ops::ConvOptions},
};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, time::Instant};
type B = Autodiff<NdArray<f32>>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    schema_version: u32,
    model_sha256: String,
    reference_sha256: String,
    image_sha256: String,
    input_shape: [usize; 4],
    input: Vec<f32>,
    output_shape: [usize; 4],
    output: Vec<f32>,
    target: Vec<f32>,
    loss: f64,
    weight_gradient: Vec<f32>,
    scale_gradient: Vec<f32>,
}
#[derive(Debug, Serialize)]
struct Errors {
    max_absolute: f64,
    mean_absolute: f64,
    max_relative: f64,
}
fn errors(actual: &[f32], expected: &[f32]) -> Result<Errors> {
    ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "parity shape differs"
    );
    ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "nonfinite parity values"
    );
    let mut maximum = 0.0f64;
    let mut sum = 0.0;
    let mut relative = 0.0f64;
    for (a, e) in actual.iter().zip(expected) {
        let delta = (*a as f64 - *e as f64).abs();
        maximum = maximum.max(delta);
        sum += delta;
        relative = relative.max(delta / (*e as f64).abs().max(1e-8));
    }
    Ok(Errors {
        max_absolute: maximum,
        mean_absolute: sum / actual.len() as f64,
        max_relative: relative,
    })
}
fn values<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data: {e:?}"))?
        .to_vec())
}
fn weight(archive: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let tensor = archive
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    ensure!(tensor.dtype() == Dtype::F32, "{name}: F32 required");
    let data = tensor
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect::<Vec<_>>();
    ensure!(
        data.iter().all(|v| v.is_finite()),
        "nonfinite tensor {name}"
    );
    Ok((tensor.shape().to_vec(), data))
}
pub fn stem<C: Backend>(
    input: Tensor<C, 4>,
    hwio: Tensor<C, 4>,
    scale: Tensor<C, 1>,
) -> Tensor<C, 4> {
    let channels = scale.dims()[0];
    let x = conv2d(
        input,
        hwio.permute([3, 2, 0, 1]),
        None,
        ConvOptions::new([2, 2], [1, 1], [1, 1], 1),
    );
    let inverse = (x.clone().powf_scalar(2.0).mean_dim(1) + 1e-6)
        .sqrt()
        .recip();
    x * inverse * (scale.reshape([1, channels, 1, 1]) + 1.0)
}
pub fn verify(
    fixture_path: &Path,
    checkpoint_path: &Path,
    output_path: &Path,
) -> Result<serde_json::Value> {
    let start = Instant::now();
    let f: Fixture = serde_json::from_slice(&fs::read(fixture_path)?)?;
    ensure!(
        f.schema_version == 1 && f.input_shape == [1, 3, 16, 16] && f.output_shape == [1, 32, 8, 8],
        "unsupported native fixture shape/version"
    );
    ensure!(
        f.input.len() == 768
            && f.output.len() == 2048
            && f.target.len() == 2048
            && f.weight_gradient.len() == 864
            && f.scale_gradient.len() == 32,
        "native fixture lengths differ"
    );
    ensure!(
        f.input.iter().chain(&f.target).all(|v| v.is_finite()) && f.loss.is_finite(),
        "nonfinite native fixture"
    );
    ensure!(
        file_hash(checkpoint_path)? == f.model_sha256,
        "native checkpoint hash mismatch"
    );
    let bytes = fs::read(checkpoint_path)?;
    let archive = SafeTensors::deserialize(&bytes)?;
    let (wshape, wdata) = weight(&archive, "stem/w0")?;
    let (sshape, sdata) = weight(&archive, "stem/norm_0/scale")?;
    ensure!(
        wshape == [3, 3, 3, 32] && sshape == [32],
        "unexpected native weight shapes"
    );
    let device = Default::default();
    B::seed(&device, 0);
    let x = Tensor::<B, 4>::from_data(TensorData::new(f.input.clone(), f.input_shape), &device);
    let w = Tensor::<B, 4>::from_data(TensorData::new(wdata.clone(), [3, 3, 3, 32]), &device)
        .require_grad();
    let scale =
        Tensor::<B, 1>::from_data(TensorData::new(sdata.clone(), [32]), &device).require_grad();
    let y = stem(x.clone(), w.clone(), scale.clone());
    ensure!(y.dims() == f.output_shape, "native output shape mismatch");
    let forward = errors(&values(y.clone())?, &f.output)?;
    let target =
        Tensor::<B, 4>::from_data(TensorData::new(f.target.clone(), f.output_shape), &device);
    let loss = (y * target).mean();
    let actual_loss = loss.clone().into_scalar() as f64;
    let grads = loss.backward();
    let gw = w.grad(&grads).context("stem weight missing gradient")?;
    let gs = scale.grad(&grads).context("stem scale missing gradient")?;
    let wg = values(gw.clone())?;
    let sg = values(gs.clone())?;
    let weight_error = errors(&wg, &f.weight_gradient)?;
    let scale_error = errors(&sg, &f.scale_gradient)?;
    let lr = 0.001f32;
    let new_w = values(w.inner() - gw * lr)?;
    let new_scale = values(scale.inner() - gs * lr)?;
    let delta: f64 = new_w
        .iter()
        .chain(&new_scale)
        .zip(wdata.iter().chain(&sdata))
        .map(|(a, b)| (*a as f64 - *b as f64).abs())
        .sum();
    ensure!(delta > 0.0, "native update did not change weights");
    let passed = forward.max_absolute <= 3e-5
        && weight_error.max_absolute <= 1e-5
        && scale_error.max_absolute <= 1e-6
        && (actual_loss - f.loss).abs() <= 1e-6;
    let report = serde_json::json!({"schema_version":1,"component":"Mirage stem/w0 conv3 + stem/norm_0 channel RMS","backend":"Burn0.20.1 NdArray Autodiff F32 CPU","fixture_sha256":file_hash(fixture_path)?,"checkpoint_sha256":f.model_sha256,"reference_sha256":f.reference_sha256,"image_sha256":f.image_sha256,"input_shape":f.input_shape,"output_shape":f.output_shape,"forward_errors":forward,"weight_gradient_errors":weight_error,"scale_gradient_errors":scale_error,"rust_loss":actual_loss,"reference_loss":f.loss,"learning_rate":lr,"update_l1":delta,"seconds":start.elapsed().as_secs_f64(),"tolerances":{"forward_absolute":3e-5,"weight_gradient_absolute":1e-5,"scale_gradient_absolute":1e-6,"loss_absolute":1e-6},"passed":passed,"limitation":"Real pretrained component and image-derived operator fixture. No complete encoder or task fine-tune claim."});
    atomic_json(output_path, &report)?;
    atomic_json(
        &output_path.with_extension("updated-weights.json"),
        &serde_json::json!({"schema_version":1,"original_checkpoint_sha256":f.model_sha256,"weights":[{"name":"stem/w0","shape":[3,3,3,32],"values":new_w},{"name":"stem/norm_0/scale","shape":[32],"values":new_scale}]}),
    )?;
    ensure!(
        passed,
        "native stem numerical parity failed; inspect {}",
        output_path.display()
    );
    Ok(report)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parity_rejects_nonfinite() {
        assert!(errors(&[f32::NAN], &[0.0]).is_err());
    }
    #[test]
    fn parity_reports_error() -> Result<()> {
        let e = errors(&[1.0, 3.0], &[1.0, 2.0])?;
        assert_eq!(e.max_absolute, 1.0);
        assert_eq!(e.mean_absolute, 0.5);
        Ok(())
    }
}
