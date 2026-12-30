//! Paramend v2 fixed-vocabulary specialization, not Mirage's semantic decoder.
//! Area-weighted pooling of stride-32 encoder tokens, RMS normalization, linear softmax.
//! No background class: objectness handles background. Only annotated instances supervise this
//! head. At inference the detection confidence is objectness times maximum class probability.
use crate::optim::{FlatTensor, GradMap, ParamMap};
use anyhow::{Context, Result, ensure};
use burn::tensor::{
    Tensor, TensorData, activation,
    backend::{AutodiffBackend, Backend},
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
/// Width of the region feature vector the classifier consumes.
pub const WIDTH: usize = 512;
/// Checkpoint name of the classifier weight.
pub const WEIGHT: &str = "paramend/region_v2/kernel";
/// Checkpoint name of the classifier bias.
pub const BIAS: &str = "paramend/region_v2/bias";

/// Area-overlap weights of one clipped box over a `side x side` token grid.
///
/// This is the single geometry implementation behind both the frozen host-vector path and the
/// differentiable tensor path. Returning the *unnormalized* weights plus their total lets the
/// tensor path perform `sum(w_i f_i) / total` — the same operation and the same rounding order as
/// [`pool`] — instead of pre-dividing the weights.
pub fn overlap_weights(side: usize, bbox: [f32; 4], valid: [f32; 2]) -> Result<(Vec<f32>, f32)> {
    ensure!(side > 0, "region grid must be non-empty");
    ensure!(
        bbox.iter().all(|x| x.is_finite())
            && valid.iter().all(|v| v.is_finite() && *v > 0. && *v <= 1.),
        "invalid region geometry"
    );
    let b = [
        bbox[0].max(0.),
        bbox[1].max(0.),
        bbox[2].min(valid[0]),
        bbox[3].min(valid[1]),
    ];
    let mut weights = vec![0f32; side * side];
    let mut total = 0f32;
    for y in 0..side {
        for x in 0..side {
            let overlap =
                (b[2].min((x + 1) as f32 / side as f32) - b[0].max(x as f32 / side as f32)).max(0.)
                    * (b[3].min((y + 1) as f32 / side as f32) - b[1].max(y as f32 / side as f32))
                        .max(0.);
            if overlap > 0. {
                weights[y * side + x] = overlap;
                total += overlap;
            }
        }
    }
    ensure!(total > 0., "region has no valid image area");
    Ok((weights, total))
}

/// Area-overlap pool a box in canvas fractions. Only valid image content contributes.
/// Feature storage is [1, side*side, 512], row-major. Returns RMS-normalized features.
pub fn pool(features: &[f32], side: usize, bbox: [f32; 4], valid: [f32; 2]) -> Result<Vec<f32>> {
    ensure!(
        side > 0 && features.len() == side * side * WIDTH,
        "region feature shape mismatch"
    );
    ensure!(
        features.iter().all(|x| x.is_finite()),
        "invalid region features"
    );
    let (weights, total) = overlap_weights(side, bbox, valid)?;
    let mut out = vec![0f32; WIDTH];
    for (token, weight) in weights.iter().enumerate() {
        if *weight > 0. {
            for c in 0..WIDTH {
                out[c] += features[token * WIDTH + c] * weight;
            }
        }
    }
    for v in &mut out {
        *v /= total;
    }
    let rms = (out.iter().map(|v| v * v).sum::<f32>() / WIDTH as f32 + 1e-12).sqrt();
    for v in &mut out {
        *v /= rms;
    }
    Ok(out)
}

/// RMS normalization with the region-classifier epsilon, as one tensor operation.
pub fn rms_normalize<C: Backend>(features: Tensor<C, 2>) -> Tensor<C, 2> {
    let [rows, width] = features.dims();
    let rms = (features
        .clone()
        .powf_scalar(2.)
        .sum_dim(1)
        .div_scalar(width as f32)
        .add_scalar(1e-12))
    .sqrt()
    .reshape([rows, 1]);
    features / rms
}

/// The differentiable area-overlap pooling that [`pool`] implements on the host.
///
/// `features` is the encoder output `[1, side*side, WIDTH]`; `boxes` are canvas-fraction
/// half-open boxes. The geometric weights are computed on the host from fixed box geometry, but
/// the feature tensor is never converted, copied into a constant, or detached: the returned
/// `[regions, WIDTH]` tensor stays connected to whatever produced `features`.
pub fn pooled_tensor_regions<C: Backend>(
    features: Tensor<C, 3>,
    side: usize,
    boxes: &[[f32; 4]],
    valid: [f32; 2],
) -> Result<Tensor<C, 2>> {
    ensure!(!boxes.is_empty(), "regional pooling needs at least one box");
    ensure!(
        features.dims() == [1, side * side, WIDTH],
        "region feature tensor shape mismatch"
    );
    let device = features.device();
    let mut weights = Vec::with_capacity(boxes.len() * side * side);
    let mut totals = Vec::with_capacity(boxes.len());
    for bbox in boxes {
        let (w, total) = overlap_weights(side, *bbox, valid)?;
        weights.extend_from_slice(&w);
        totals.push(total);
    }
    let regions = boxes.len();
    let weights = Tensor::from_data(TensorData::new(weights, [regions, side * side]), &device);
    let totals = Tensor::from_data(TensorData::new(totals, [regions, 1]), &device);
    let content = features.reshape([side * side, WIDTH]);
    Ok(weights.matmul(content) / totals)
}

/// Area-overlap pooling of one box, differentiable, RMS-normalized like [`pool`].
pub fn pool_tensor<C: Backend>(
    features: Tensor<C, 3>,
    side: usize,
    bbox: [f32; 4],
    valid: [f32; 2],
) -> Result<Tensor<C, 1>> {
    let pooled = pooled_tensor_regions(features, side, &[bbox], valid)?;
    Ok(rms_normalize(pooled).reshape([WIDTH]))
}

/// Pool the centre token of a fine grid: the region-centre feature Mirage's region memory uses.
///
/// `features` is `[1, channels, side, side]` (the stride-16/stride-8 skips). The token containing
/// the box centre is selected; ties at an exact grid boundary take the lower (left/top) index,
/// matching the half-open box convention.
pub fn center_token<C: Backend>(
    features: Tensor<C, 4>,
    side: usize,
    bbox: [f32; 4],
    valid: [f32; 2],
) -> Result<Tensor<C, 1>> {
    let [batch, channels, height, width] = features.dims();
    ensure!(
        batch == 1 && height == side && width == side,
        "center feature grid shape mismatch"
    );
    ensure!(
        bbox.iter().all(|x| x.is_finite()) && bbox[2] > bbox[0] && bbox[3] > bbox[1],
        "invalid center geometry"
    );
    let centre_x = ((bbox[0] + bbox[2]) * 0.5).clamp(0., valid[0]);
    let centre_y = ((bbox[1] + bbox[3]) * 0.5).clamp(0., valid[1]);
    let x = ((centre_x * side as f32) as usize).min(side - 1);
    let y = ((centre_y * side as f32) as usize).min(side - 1);
    Ok(features
        .slice([0..1, 0..channels, y..y + 1, x..x + 1])
        .reshape([channels]))
}

/// Area-overlap pool a `[1, channels, side, side]` fine grid, differentiable.
pub fn pool_fine_tensor<C: Backend>(
    features: Tensor<C, 4>,
    side: usize,
    bbox: [f32; 4],
    valid: [f32; 2],
) -> Result<Tensor<C, 1>> {
    let [batch, channels, height, width] = features.dims();
    ensure!(
        batch == 1 && height == side && width == side,
        "fine feature grid shape mismatch"
    );
    let (weights, total) = overlap_weights(side, bbox, valid)?;
    let device = features.device();
    let weights = Tensor::from_data(TensorData::new(weights, [1, side * side]), &device);
    let content = features.reshape([side * side, channels]);
    Ok((weights.matmul(content) / total).reshape([channels]))
}
/// Write a deterministic initial classifier into `map`.
///
/// # Errors
///
/// Fails if `classes` is zero or the map already holds a tensor at either name.
pub fn initialize(map: &mut ParamMap, classes: usize, seed: u64) -> Result<()> {
    ensure!(classes >= 2, "at least two semantic classes required");
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xface_0120);
    map.insert(
        WEIGHT.into(),
        FlatTensor::new(
            vec![WIDTH, classes],
            (0..WIDTH * classes)
                .map(|_| rng.gen_range(-0.001..0.001))
                .collect(),
        )?,
    );
    map.insert(
        BIAS.into(),
        FlatTensor::new(vec![classes], vec![0.; classes])?,
    );
    Ok(())
}
/// A linear region classifier over pooled encoder features.
pub struct Head<C: Backend> {
    /// Linear weight, `[features, classes]`.
    pub weight: Tensor<C, 2>,
    /// Linear bias, `[classes]`.
    pub bias: Tensor<C, 1>,
    /// Number of classes this head was built for.
    pub classes: usize,
}
impl<C: Backend> Head<C> {
    /// A sentence read from the reader output.
    pub fn load(map: &ParamMap, classes: usize) -> Result<Self> {
        let w = map.get(WEIGHT).context("missing region_v2 kernel")?;
        let b = map.get(BIAS).context("missing region_v2 bias")?;
        ensure!(
            w.shape == [WIDTH, classes] && b.shape == [classes],
            "region_v2 parameter shape mismatch"
        );
        Ok(Self {
            weight: Tensor::from_data(
                TensorData::new(w.values.clone(), [WIDTH, classes]),
                &C::Device::default(),
            )
            .require_grad(),
            bias: Tensor::from_data(
                TensorData::new(b.values.clone(), [classes]),
                &C::Device::default(),
            )
            .require_grad(),
            classes,
        })
    }
    /// A sentence read from the reader output.
    pub fn logits(&self, features: &[Vec<f32>]) -> Result<Tensor<C, 2>> {
        ensure!(
            !features.is_empty() && features.iter().all(|v| v.len() == WIDTH),
            "invalid classifier input"
        );
        let x = Tensor::from_data(
            TensorData::new(
                features.iter().flatten().copied().collect(),
                [features.len(), WIDTH],
            ),
            &C::Device::default(),
        );
        self.logits_tensor(x)
    }
    /// Classifier logits from an already-connected `[regions, WIDTH]` feature tensor.
    ///
    /// This is the path a selectively adapted encoder must use: the pooled tensor is a graph
    /// value, so the cross-entropy below differentiates back into the encoder instead of stopping
    /// at a host-vector copy.
    pub fn logits_tensor(&self, features: Tensor<C, 2>) -> Result<Tensor<C, 2>> {
        ensure!(
            features.dims()[1] == WIDTH,
            "classifier tensor width differs from {WIDTH}"
        );
        let rows = features.dims()[0];
        ensure!(rows > 0, "invalid classifier input");
        Ok(features.matmul(self.weight.clone()) + self.bias.clone().reshape([1, self.classes]))
    }
    /// Cross-entropy on connected feature rows.
    pub fn loss_tensor(&self, features: Tensor<C, 2>, labels: &[usize]) -> Result<Tensor<C, 1>> {
        ensure!(
            labels.len() == features.dims()[0] && labels.iter().all(|l| *l < self.classes),
            "invalid semantic labels"
        );
        let rows = labels.len();
        let mut target = vec![0.; rows * self.classes];
        for (i, &l) in labels.iter().enumerate() {
            target[i * self.classes + l] = 1.;
        }
        let target = Tensor::from_data(
            TensorData::new(target, [rows, self.classes]),
            &C::Device::default(),
        );
        Ok(
            (activation::log_softmax(self.logits_tensor(features)?, 1) * target)
                .sum()
                .neg()
                .div_scalar(rows as f32),
        )
    }
    /// A sentence read from the reader output.
    pub fn loss(&self, features: &[Vec<f32>], labels: &[usize]) -> Result<Tensor<C, 1>> {
        ensure!(
            labels.len() == features.len() && labels.iter().all(|l| *l < self.classes),
            "invalid semantic labels"
        );
        let mut target = vec![0.; labels.len() * self.classes];
        for (i, &l) in labels.iter().enumerate() {
            target[i * self.classes + l] = 1.;
        }
        let target = Tensor::from_data(
            TensorData::new(target, [labels.len(), self.classes]),
            &C::Device::default(),
        );
        Ok(
            (activation::log_softmax(self.logits(features)?, 1) * target)
                .sum()
                .neg()
                .div_scalar(labels.len() as f32),
        )
    }
    /// A sentence read from the reader output.
    pub fn probabilities(&self, features: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !C::ad_enabled(),
            "classifier probability inference requires a non-autodiff backend"
        );
        let data = activation::softmax(self.logits(features)?, 1).into_data();
        let v = data
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("class output {e:?}"))?;
        Ok(v.chunks(self.classes).map(|v| v.to_vec()).collect())
    }
}
impl<C: AutodiffBackend> Head<C> {
    /// A sentence read from the reader output.
    pub fn gradients(&self, g: &C::Gradients) -> Result<GradMap> {
        let mut out = GradMap::new();
        let w = self
            .weight
            .grad(g)
            .context("semantic kernel has no gradient")?
            .into_data();
        let b = self
            .bias
            .grad(g)
            .context("semantic bias has no gradient")?
            .into_data();
        out.insert(
            WEIGHT.into(),
            FlatTensor::new(
                vec![WIDTH, self.classes],
                w.as_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("class gradient {e:?}"))?
                    .to_vec(),
            )?,
        );
        out.insert(
            BIAS.into(),
            FlatTensor::new(
                vec![self.classes],
                b.as_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("class gradient {e:?}"))?
                    .to_vec(),
            )?,
        );
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::{AdamW, GroupConfig, ParameterUpdate, Scheduler};
    use burn::backend::ndarray::NdArrayDevice;
    use burn::backend::{Autodiff, NdArray};

    fn features_host(side: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..side * side * WIDTH)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) as f32 / 8_388_608.0) - 1.0
            })
            .collect()
    }

    fn tensor_features(side: usize, seed: u32) -> Tensor<NdArray<f32>, 3> {
        Tensor::from_data(
            TensorData::new(features_host(side, seed), [1, side * side, WIDTH]),
            &NdArrayDevice::Cpu,
        )
    }

    fn tensor_features_ad(side: usize, seed: u32) -> Tensor<Autodiff<NdArray<f32>>, 3> {
        Tensor::from_data(
            TensorData::new(features_host(side, seed), [1, side * side, WIDTH]),
            &NdArrayDevice::Cpu,
        )
    }

    #[test]
    fn overlap_weights_hand_computed() -> Result<()> {
        // side 2, box covering the whole top row: two half-area tokens, zero elsewhere.
        let (w, total) = overlap_weights(2, [0., 0., 1., 0.5], [1., 1.])?;
        assert!((total - 0.5).abs() < 1e-6);
        assert!((w[0] - 0.25).abs() < 1e-6 && (w[1] - 0.25).abs() < 1e-6);
        assert!(w[2] == 0. && w[3] == 0.);
        // Partial cell: left column fully covered, second column half covered, top row half height.
        let (w, total) = overlap_weights(2, [0., 0., 0.75, 0.5], [1., 1.])?;
        assert!((total - 0.375).abs() < 1e-6);
        assert!((w[0] - 0.25).abs() < 1e-6 && (w[1] - 0.125).abs() < 1e-6);
        // Border clip: a box extending past the valid extent contributes only the valid part.
        let (w, total) = overlap_weights(2, [0.5, 0., 2., 1.], [1., 0.5])?;
        assert!((total - 0.25).abs() < 1e-6);
        assert!((w[1] - 0.25).abs() < 1e-6 && w[0] == 0. && w[2] == 0. && w[3] == 0.);
        // Degenerate box: no area, explicit error rather than a zero feature.
        assert!(overlap_weights(2, [0.25, 0.25, 0.25, 0.25], [1., 1.]).is_err());
        // Entirely in the letterbox: the same refusal.
        assert!(overlap_weights(2, [0., 0.75, 1., 1.], [1., 0.5]).is_err());
        Ok(())
    }

    fn reference_pool(features: &[f32], side: usize, bbox: [f32; 4], valid: [f32; 2]) -> Vec<f32> {
        let b = [
            bbox[0].max(0.),
            bbox[1].max(0.),
            bbox[2].min(valid[0]),
            bbox[3].min(valid[1]),
        ];
        let mut out = vec![0f64; WIDTH];
        let mut total = 0f64;
        for y in 0..side {
            for x in 0..side {
                let w = (b[2].min((x + 1) as f32 / side as f32) - b[0].max(x as f32 / side as f32))
                    .max(0.) as f64
                    * (b[3].min((y + 1) as f32 / side as f32) - b[1].max(y as f32 / side as f32))
                        .max(0.) as f64;
                if w > 0. {
                    for c in 0..WIDTH {
                        out[c] += f64::from(features[(y * side + x) * WIDTH + c]) * w;
                    }
                    total += w;
                }
            }
        }
        for v in &mut out {
            *v /= total;
        }
        let rms = (out.iter().map(|v| v * v).sum::<f64>() / WIDTH as f64).sqrt();
        out.iter().map(|v| (v / rms) as f32).collect()
    }

    #[test]
    fn host_pool_matches_independent_f64_reference() -> Result<()> {
        for (side, bbox, valid) in [
            (2, [0., 0., 0.5, 0.5], [1., 1.]),
            (2, [0.1, 0.2, 0.9, 0.8], [0.8, 1.]),
            (4, [0.13, 0.31, 0.67, 0.94], [1., 0.75]),
            (8, [0., 0.4, 1., 1.], [0.5, 1.]),
        ] {
            let f = features_host(side, side as u32 * 7 + 3);
            let a = pool(&f, side, bbox, valid)?;
            let b = reference_pool(&f, side, bbox, valid);
            let error = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(error < 2e-4, "side {side} bbox {bbox:?}: {error}");
        }
        Ok(())
    }

    #[test]
    fn tensor_pooling_matches_host_pool_at_every_geometry() -> Result<()> {
        for (side, bbox, valid) in [
            (2, [0., 0., 0.75, 0.5], [1., 1.]),
            (2, [0.25, 0., 1., 1.], [1., 1.]),
            (4, [0.13, 0.31, 0.67, 0.94], [1., 0.75]),
            (4, [0., 0.4, 1., 0.9], [1., 0.5]),
            (8, [0.31, 0., 0.44, 1.], [1., 1.]),
            // A very small region inside one token, and a region at the far border.
            (8, [0.01, 0.01, 0.02, 0.02], [1., 1.]),
            (4, [0.99, 0.99, 1., 1.], [1., 1.]),
        ] {
            let f = features_host(side, side as u32 * 11 + 5);
            let expected = pool(&f, side, bbox, valid)?;
            let actual = pool_tensor(
                tensor_features(side, side as u32 * 11 + 5),
                side,
                bbox,
                valid,
            )?
            .into_data();
            let actual = actual
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("tensor pool output {e:?}"))?;
            let error = expected
                .iter()
                .zip(actual)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(error < 2e-4, "side {side} bbox {bbox:?}: max error {error}");
        }
        Ok(())
    }

    #[test]
    fn center_token_selects_the_token_containing_the_centre() -> Result<()> {
        type B = NdArray<f32>;
        // [1, 256, 4, 4] layout: token (y, x) in channel c is at c*16 + y*4 + x.
        let mut values = vec![0f32; 256 * 4 * 4];
        for c in 0..256 {
            for token in 0..16 {
                values[c * 16 + token] = token as f32;
            }
        }
        let features =
            Tensor::<B, 4>::from_data(TensorData::new(values, [1, 256, 4, 4]), &NdArrayDevice::Cpu);
        // Centre (0.25, 0.25) lands in token (row 1, col 1) -> index 5.
        let token = center_token(features.clone(), 4, [0., 0., 0.5, 0.5], [1., 1.])?;
        assert!(
            token
                .clone()
                .into_data()
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?
                .iter()
                .all(|v| *v == 5.)
        );
        // Centre exactly on a grid line takes the lower index: token (0,0) -> 0.
        let token = center_token(features, 4, [-0.25, -0.25, 0.25, 0.25], [1., 1.])?;
        assert!(
            token
                .into_data()
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?
                .iter()
                .all(|v| *v == 0.)
        );
        Ok(())
    }

    /// The gradient of a weighted average with respect to each feature is the normalized
    /// geometric weight. Written as a direct assertion so it fails if the tensor is detached.
    #[test]
    fn pooling_gradient_is_proportional_to_overlap() -> Result<()> {
        let side = 2;
        let features = tensor_features_ad(side, 1234).require_grad();
        let bbox = [0., 0., 0.75, 0.5];
        let valid = [1f32, 1f32];
        let (weights, total) = overlap_weights(side, bbox, valid)?;
        let pooled = pooled_tensor_regions(features.clone(), side, &[bbox], valid)?;
        let loss = pooled.sum();
        let grads = loss.backward();
        let gradient = features
            .grad(&grads)
            .context("pooling must connect the feature tensor to the graph")?
            .into_data();
        let values = gradient
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("pool gradient {e:?}"))?;
        for token in 0..side * side {
            let expected = weights[token] / total;
            for c in 0..WIDTH {
                let actual = values[token * WIDTH + c];
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "token {token} channel {c}: gradient {actual}, expected {expected}"
                );
            }
        }
        Ok(())
    }

    /// A deliberately detached feature path produces no feature gradient. This is the gate that
    /// a host-vector copy or an accidental `.detach()` in the training loop would trip.
    #[test]
    fn detached_features_carry_no_gradient() -> Result<()> {
        let features = tensor_features_ad(2, 99).require_grad();
        let detached = features.clone().detach();
        let pooled = pooled_tensor_regions(detached.clone(), 2, &[[0., 0., 0.5, 1.]], [1., 1.])?;
        let grads = pooled.sum().backward();
        assert!(
            features.grad(&grads).is_none(),
            "detaching before pooling must sever the source feature tensor"
        );
        // A host copy has the same property: a fresh constant receives nothing either.
        let copied = tensor_features_ad(2, 99);
        let loss = pooled_tensor_regions(copied.clone(), 2, &[[0., 0., 0.5, 1.]], [1., 1.])?.sum();
        assert!(copied.grad(&loss.backward()).is_none());
        Ok(())
    }

    #[test]
    fn classifier_tensor_loss_reaches_features_and_head_parameters() -> Result<()> {
        type A = Autodiff<NdArray<f32>>;
        let mut map = ParamMap::new();
        initialize(&mut map, 2, 7)?;
        let head = Head::<A>::load(&map, 2)?;
        let features = tensor_features_ad(2, 4242).require_grad();
        let pooled = pooled_tensor_regions(features.clone(), 2, &[[0., 0., 1., 1.]], [1., 1.])?;
        let normalized = rms_normalize(pooled);
        let loss = head.loss_tensor(normalized, &[1])?;
        let grads = loss.backward();
        assert!(features.grad(&grads).is_some(), "feature gradient missing");
        assert!(
            head.weight.grad(&grads).is_some(),
            "kernel gradient missing"
        );
        assert!(head.bias.grad(&grads).is_some(), "bias gradient missing");
        Ok(())
    }

    #[test]
    fn frozen_parameter_receives_no_gradient() -> Result<()> {
        type A = Autodiff<NdArray<f32>>;
        let mut map = ParamMap::new();
        initialize(&mut map, 2, 8)?;
        let head = Head::<A>::load(&map, 2)?;
        let frozen_weight = head.weight.clone().detach();
        let features = tensor_features_ad(2, 4242).require_grad();
        let pooled = pooled_tensor_regions(features, 2, &[[0., 0., 1., 1.]], [1., 1.])?;
        let loss = head.loss_tensor(rms_normalize(pooled), &[0])?;
        let grads = loss.backward();
        assert!(frozen_weight.grad(&grads).is_none());
        Ok(())
    }

    #[test]
    fn pool_geometry_and_padding() -> Result<()> {
        let mut f = vec![0.; 4 * WIDTH];
        for (i, v) in f.iter_mut().enumerate() {
            *v = (i / WIDTH + 1) as f32;
        }
        let p = pool(&f, 2, [0., 0., 0.5, 0.5], [1., 1.])?;
        assert!(p.iter().all(|v| (*v - 1.).abs() < 1e-6));
        assert!(pool(&f, 2, [0., 0.75, 1., 1.], [1., 0.5]).is_err());
        Ok(())
    }
    #[test]
    fn learnable_fixture_gradients_reload_and_exact_resume() -> Result<()> {
        type A = Autodiff<NdArray<f32>>;
        let mut map = ParamMap::new();
        initialize(&mut map, 2, 11)?;
        let original = map.clone();
        let mut a = vec![0.; WIDTH];
        a[0] = 1.;
        let mut b = vec![0.; WIDTH];
        b[0] = -1.;
        let x = vec![a, b];
        let mut opt = AdamW::new(vec![GroupConfig::all(0.05)]);
        let mut at10 = None;
        for step in 0..200 {
            let h = Head::<A>::load(&map, 2)?;
            let l = h.loss(&x, &[0, 1])?;
            let g = l.backward();
            opt.step(&mut map, &h.gradients(&g)?, &Scheduler::Constant)?;
            if step == 9 {
                at10 = Some((map.clone(), opt.state()));
            }
        }
        assert_ne!(map[WEIGHT], original[WEIGHT]);
        let h = Head::<NdArray<f32>>::load(&map, 2)?;
        let p = h.probabilities(&x)?;
        assert!(p[0][0] > 0.98 && p[1][1] > 0.98);
        let path =
            std::env::temp_dir().join(format!("paramend-class-{}.safetensors", std::process::id()));
        crate::resume::save_model_weights(&map, &path)?;
        let loaded = crate::resume::load_model_weights(&path)?;
        assert_eq!(map, loaded);
        std::fs::remove_file(path)?;
        let (mut resumed, state) = at10.context("fixture checkpoint")?;
        let mut opt = crate::optim::rehydrate(state)?;
        for _ in 10..200 {
            let h = Head::<A>::load(&resumed, 2)?;
            let g = h.loss(&x, &[0, 1])?.backward();
            opt.step(&mut resumed, &h.gradients(&g)?, &Scheduler::Constant)?;
        }
        assert_eq!(map, resumed);
        Ok(())
    }

    #[test]
    fn region_v2_parameter_identity_shapes_and_payloads_are_exact() -> Result<()> {
        assert_eq!(WEIGHT, "paramend/region_v2/kernel");
        assert_eq!(BIAS, "paramend/region_v2/bias");
        let mut map = ParamMap::new();
        initialize(&mut map, 3, 5)?;
        assert_eq!(map.len(), 2);
        assert_eq!(map[WEIGHT].shape, vec![WIDTH, 3]);
        assert_eq!(map[BIAS].shape, vec![3]);
        let original = map.clone();
        let path = std::env::temp_dir().join(format!(
            "paramend-region-v2-{}.safetensors",
            std::process::id()
        ));
        crate::resume::save_model_weights(&map, &path)?;
        let loaded = crate::resume::load_model_weights(&path)?;
        let mut names: Vec<String> = loaded.keys().cloned().collect();
        names.sort();
        assert_eq!(names, vec![BIAS.to_owned(), WEIGHT.to_owned()]);
        for name in [WEIGHT, BIAS] {
            assert_eq!(loaded[name].shape, original[name].shape);
            assert_eq!(loaded[name].values, original[name].values);
        }
        std::fs::remove_file(&path)?;
        // Missing members are refused, not filled in or silently reinterpreted.
        let mut missing_bias = map.clone();
        missing_bias.remove(BIAS);
        assert!(Head::<NdArray<f32>>::load(&missing_bias, 3).is_err());
        let mut missing_kernel = map.clone();
        missing_kernel.remove(WEIGHT);
        assert!(Head::<NdArray<f32>>::load(&missing_kernel, 3).is_err());
        // Wrong shapes and an unexpected class count are refused.
        let mut transposed = map.clone();
        transposed.insert(
            WEIGHT.into(),
            FlatTensor::new(vec![3, WIDTH], vec![0.; WIDTH * 3])?,
        );
        assert!(Head::<NdArray<f32>>::load(&transposed, 3).is_err());
        assert!(Head::<NdArray<f32>>::load(&map, 2).is_err());
        assert!(Head::<NdArray<f32>>::load(&map, 3).is_ok());
        Ok(())
    }
}
