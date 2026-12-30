//! Masked next-token loss for original semantic streams and form answers.
use super::*;

/// Mean next-token cross entropy over explicitly supervised positions.
///
/// `logits` is `[T,V]`. `targets` contains the already shifted next-token IDs.
/// `supervised` has `T` flags. False positions are excluded before reduction;
/// their target IDs may be padding sentinels. `allowed` has `V` flags and must
/// come from the tokenizer and occupied reference slots. A supervised target
/// outside that set is an error. No gradient passes through IDs or masks.
/// `smoothing` in `[0,1)` mixes the target NLL with the mean NLL over allowed
/// tokens only. The result averages tokens, including supervised EOS.
/// Missing supervision is an error, never a background or null target.
pub fn token_loss<B: Backend>(
    logits: Tensor<B, 2>,
    targets: &[usize],
    supervised: &[bool],
    allowed: &[bool],
    smoothing: f64,
) -> Result<Tensor<B, 1>> {
    let [t, v] = logits.dims();
    ensure!(
        targets.len() == t && supervised.len() == t && allowed.len() == v,
        "token loss shape mismatch"
    );
    ensure!(
        smoothing.is_finite() && (0.0..1.0).contains(&smoothing),
        "invalid label smoothing"
    );
    let columns: Vec<usize> = (0..v).filter(|i| allowed[*i]).collect();
    let rows: Vec<usize> = (0..t).filter(|i| supervised[*i]).collect();
    ensure!(
        !columns.is_empty() && !rows.is_empty(),
        "no valid supervised tokens"
    );
    let mut labels = Vec::new();
    for &i in &rows {
        ensure!(
            targets[i] < v && allowed[targets[i]],
            "unsupported or unoccupied target at {i}"
        );
        labels.push(
            columns
                .binary_search(&targets[i])
                .map_err(|_| anyhow::anyhow!("target map"))? as i64,
        );
    }
    let device = logits.device();
    let ids = |x: &[usize]| {
        Tensor::<B, 1, Int>::from_data(
            TensorData::new(x.iter().map(|i| *i as i64).collect::<Vec<_>>(), [x.len()]),
            &device,
        )
    };
    let logp = activation::log_softmax(logits.select(0, ids(&rows)).select(1, ids(&columns)), 1);
    let labels = Tensor::<B, 2, Int>::from_data(TensorData::new(labels, [rows.len(), 1]), &device);
    let nll = logp.clone().gather(1, labels).neg().mean();
    Ok(if smoothing == 0. {
        nll
    } else {
        nll * (1. - smoothing) - logp.mean() * smoothing
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, NdArray};
    type A = Autodiff<NdArray<f32>>;
    #[test]
    fn masking_excludes_padding_and_forbidden_gradients() -> Result<()> {
        let x = Tensor::<A, 2>::from_data(
            TensorData::new(vec![0f32, 0., 900., 0., 12., -3., 99., -22.], [2, 4]),
            &Default::default(),
        )
        .require_grad();
        let loss = token_loss(
            x.clone(),
            &[1, usize::MAX],
            &[true, false],
            &[true, true, false, true],
            0.,
        )?;
        assert!((loss.clone().into_scalar() - 3f32.ln()).abs() < 1e-6);
        let grads = loss.backward();
        let g = x
            .grad(&grads)
            .ok_or_else(|| anyhow::anyhow!("missing gradient"))?
            .into_data();
        let g = g.as_slice::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        assert!((g[0] - 1. / 3.).abs() < 1e-6);
        assert!((g[1] + 2. / 3.).abs() < 1e-6);
        assert_eq!(g[2], 0.);
        assert!(g[4..].iter().all(|v| *v == 0.));
        Ok(())
    }
    #[test]
    fn invalid_targets_and_missing_annotations_fail() {
        let x = Tensor::<A, 2>::zeros([1, 4], &Default::default());
        assert!(token_loss(x.clone(), &[2], &[true], &[true, true, false, true], 0.).is_err());
        assert!(token_loss(x.clone(), &[0], &[false], &[true; 4], 0.).is_err());
        assert!(token_loss(x, &[4], &[true], &[true; 4], 0.).is_err());
    }
}
