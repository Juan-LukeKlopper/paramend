use crate::{
    config::Config,
    data::{Features, Predictions, Sample},
};
use anyhow::{Context, Result, ensure};
use burn::{
    module::{Module, Param},
    nn::{Dropout, DropoutConfig, Linear, LinearConfig},
    tensor::{Int, Tensor, TensorData, activation, backend::Backend},
};
use serde::{Deserialize, Serialize};
#[derive(Module, Debug)]
pub struct Head<B: Backend> {
    pub layers: Vec<Linear<B>>,
    dropout: Dropout,
}
impl<B: Backend> Head<B> {
    pub fn new(c: &Config, d: &Features, device: &B::Device) -> Self {
        let dims: Vec<_> = std::iter::once(d.feature_dim)
            .chain(c.hidden.iter().copied())
            .chain(std::iter::once(d.classes.len()))
            .collect();
        Self {
            layers: dims
                .windows(2)
                .map(|w| LinearConfig::new(w[0], w[1]).init(device))
                .collect(),
            dropout: DropoutConfig::new(c.dropout).init(),
        }
    }
    pub fn forward(&self, mut x: Tensor<B, 2>, c: &Config, train: bool) -> Tensor<B, 2> {
        for (i, l) in self.layers.iter().enumerate() {
            x = l.forward(x);
            if i + 1 < self.layers.len() {
                x = match c.activation.as_str() {
                    "gelu" => activation::gelu(x),
                    "tanh" => activation::tanh(x),
                    _ => activation::relu(x),
                };
                if train {
                    x = self.dropout.forward(x);
                }
            }
        }
        x
    }
    pub fn export(&self, c: &Config, d: &Features) -> Result<Checkpoint> {
        let mut layers = Vec::new();
        for l in &self.layers {
            let [input, output] = l.weight.val().dims();
            let data = l.weight.val().into_data();
            let values = data
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("weight data: {e:?}"))?;
            let weight = (0..output)
                .map(|o| (0..input).map(|i| values[i * output + o]).collect())
                .collect();
            let bias = l
                .bias
                .as_ref()
                .context("missing bias")?
                .val()
                .into_data()
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("bias data: {e:?}"))?
                .to_vec();
            ensure!(
                values.iter().chain(&bias).all(|x| x.is_finite()),
                "nonfinite model weights"
            );
            layers.push(Layer { weight, bias });
        }
        Ok(Checkpoint {
            schema_version: 1,
            input_dim: d.feature_dim,
            classes: d.classes.clone(),
            layers,
            activation: c.activation.clone(),
            dropout: c.dropout,
        })
    }
    pub fn restore(c: &Config, d: &Features, p: &Checkpoint, device: &B::Device) -> Result<Self> {
        ensure!(
            p.schema_version == 1 && p.input_dim == d.feature_dim && p.classes == d.classes,
            "checkpoint mapping differs"
        );
        ensure!(
            p.activation == c.activation && p.dropout == c.dropout,
            "checkpoint activation/dropout differs from config"
        );
        let mut m = Self::new(c, d, device);
        ensure!(p.layers.len() == m.layers.len(), "checkpoint layer count");
        for (l, s) in m.layers.iter_mut().zip(&p.layers) {
            let [input, output] = l.weight.val().dims();
            ensure!(
                s.weight.len() == output
                    && s.weight.iter().all(|r| r.len() == input)
                    && s.bias.len() == output,
                "checkpoint shape"
            );
            let flat: Vec<_> = (0..input)
                .flat_map(|i| (0..output).map(move |o| s.weight[o][i]))
                .collect();
            ensure!(
                flat.iter().chain(&s.bias).all(|x| x.is_finite()),
                "nonfinite checkpoint"
            );
            l.weight = Param::from_tensor(Tensor::from_data(
                TensorData::new(flat, [input, output]),
                device,
            ));
            l.bias = Some(Param::from_tensor(Tensor::from_data(
                TensorData::new(s.bias.clone(), [output]),
                device,
            )));
        }
        Ok(m)
    }
    pub fn predict(
        &self,
        c: &Config,
        samples: &[&Sample],
        device: &B::Device,
    ) -> Result<Predictions> {
        ensure!(!samples.is_empty(), "no prediction samples");
        let (x, _) = batch(samples, device);
        let values = activation::softmax(self.forward(x, c, false), 1).into_data();
        let probabilities = values
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("prediction data: {e:?}"))?
            .chunks(
                self.layers
                    .last()
                    .context("missing head")?
                    .weight
                    .val()
                    .dims()[1],
            )
            .map(|r| r.iter().map(|x| *x as f64).collect())
            .collect();
        Ok(Predictions {
            ids: samples.iter().map(|s| s.id.clone()).collect(),
            labels: samples.iter().map(|s| s.label).collect(),
            probabilities,
        })
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Layer {
    pub weight: Vec<Vec<f32>>,
    pub bias: Vec<f32>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Checkpoint {
    pub schema_version: u32,
    pub input_dim: usize,
    pub classes: Vec<String>,
    pub layers: Vec<Layer>,
    pub activation: String,
    pub dropout: f64,
}
pub fn batch<B: Backend>(
    samples: &[&Sample],
    device: &B::Device,
) -> (Tensor<B, 2>, Tensor<B, 1, Int>) {
    let x = samples
        .iter()
        .flat_map(|s| s.features.iter().copied())
        .collect::<Vec<_>>();
    let y = samples.iter().map(|s| s.label as i64).collect::<Vec<_>>();
    (
        Tensor::from_data(
            TensorData::new(x, [samples.len(), samples[0].features.len()]),
            device,
        ),
        Tensor::from_data(TensorData::new(y, [samples.len()]), device),
    )
}
