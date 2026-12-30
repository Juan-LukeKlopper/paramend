//! Partial annotation and independent finite-difference controls for the original head.
use anyhow::Result;
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData},
};
use paramend::{
    PreprocessGeometry as Geometry,
    detection::{self, BoxKind, BoxTarget, DetectionConfig},
};
type B = NdArray<f32>;
type A = Autodiff<B>;
fn geometry() -> Geometry {
    Geometry {
        source_width: 512,
        source_height: 512,
        width: 512,
        height: 512,
        ratio: 1.,
    }
}
fn boxes() -> Vec<BoxTarget> {
    vec![
        BoxTarget {
            canvas_box: [0.05, 0.05, 0.35, 0.35],
            kind: BoxKind::Object,
        },
        BoxTarget {
            canvas_box: [0.55, 0.55, 0.95, 0.95],
            kind: BoxKind::Object,
        },
    ]
}
fn score(x: Vec<f32>, boxes: &[BoxTarget], neg: &[Vec<usize>; 2]) -> Result<f32> {
    let t = detection::encode_targets::<B>(boxes, &geometry(), 2, &Default::default())?;
    let (loss, _) = detection::scoped_detection_loss(
        Tensor::<B, 4>::from_data(TensorData::new(x, [1, 2, 2, 10]), &Default::default()),
        &t,
        &DetectionConfig::default(),
        neg,
    )?;
    Ok(loss.into_scalar())
}
#[test]
fn scoped_gradients_match_finite_differences_and_real_updates() -> Result<()> {
    let x: Vec<f32> = (0..40).map(|i| 0.13 + i as f32 * 0.011).collect();
    let target = detection::encode_targets::<A>(&boxes(), &geometry(), 2, &Default::default())?;
    let leaf = Tensor::<A, 4>::from_data(
        TensorData::new(x.clone(), [1, 2, 2, 10]),
        &Default::default(),
    )
    .require_grad();
    let neg = [vec![1], vec![]];
    let (loss, parts) =
        detection::scoped_detection_loss(leaf.clone(), &target, &DetectionConfig::default(), &neg)?;
    assert_eq!(parts.positives, 2);
    let grad = leaf
        .grad(&loss.backward())
        .ok_or_else(|| anyhow::anyhow!("gradient absent"))?
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut maximum = 0f32;
    for i in 0..40 {
        let mut plus = x.clone();
        let mut minus = x.clone();
        plus[i] += 0.001;
        minus[i] -= 0.001;
        let numeric = (score(plus, &boxes(), &neg)? - score(minus, &boxes(), &neg)?) / 0.002;
        maximum = maximum.max((numeric - grad[i]).abs());
    }
    assert!(maximum < 0.0002, "finite difference error {maximum}");
    // Unknown object cell2 and all text channels have exactly zero derivative.
    assert_eq!(grad[20], 0.);
    for cell in 0..4 {
        for channel in [1, 4, 5, 8, 9] {
            assert_eq!(grad[cell * 10 + channel], 0.);
        }
    }
    let updated: Vec<f32> = x.iter().zip(&grad).map(|(v, g)| v - 0.01 * g).collect();
    assert!(updated.iter().zip(&x).any(|(a, b)| a != b));
    assert!(score(updated, &boxes(), &neg)? < score(x, &boxes(), &neg)?);
    Ok(())
}
#[test]
fn missing_and_empty_targets_do_not_create_negatives() -> Result<()> {
    let x = vec![0.3; 40];
    let unknown = [vec![], vec![]];
    assert_eq!(score(x.clone(), &[], &unknown)?, 0.);
    let t = detection::encode_targets::<A>(&[], &geometry(), 2, &Default::default())?;
    let leaf = Tensor::<A, 4>::from_data(
        TensorData::new(x.clone(), [1, 2, 2, 10]),
        &Default::default(),
    )
    .require_grad();
    let (loss, _) =
        detection::scoped_detection_loss(leaf.clone(), &t, &DetectionConfig::default(), &unknown)?;
    let grad = leaf
        .grad(&loss.backward())
        .ok_or_else(|| anyhow::anyhow!("zero gradient absent"))?
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    assert!(grad.iter().all(|g| *g == 0.));
    assert!(score(x.clone(), &[], &[vec![1], vec![]])? > 0.);
    let one = &boxes()[..1];
    assert!(score(x, one, &unknown)? > 0.);
    Ok(())
}
#[test]
fn invalid_and_conflicting_scope_fails() -> Result<()> {
    let x = vec![0.2; 40];
    for scope in [[vec![4], vec![]], [vec![1, 1], vec![]], [vec![0], vec![]]] {
        assert!(score(x.clone(), &boxes(), &scope).is_err());
    }
    let mut bad = x;
    bad[1] = f32::NAN;
    assert!(score(bad, &boxes(), &[vec![], vec![]]).is_err());
    let mut duplicate = boxes();
    duplicate.push(duplicate[0]);
    let t = detection::encode_targets::<B>(&duplicate, &geometry(), 2, &Default::default())?;
    assert_eq!(t.collisions, 1);
    assert_eq!(
        t.assignments.iter().map(|a| a.source).collect::<Vec<_>>(),
        vec![0, 1]
    );
    let mut invalid = boxes();
    invalid[0].canvas_box[2] = f32::NAN;
    assert!(detection::encode_targets::<B>(&invalid, &geometry(), 2, &Default::default()).is_err());
    Ok(())
}

#[test]
fn altered_target_identity_and_dimensions_fail_closed() -> Result<()> {
    let raw = Tensor::<B, 4>::zeros([1, 2, 2, 10], &Default::default());
    let mut t = detection::encode_targets::<B>(&boxes(), &geometry(), 2, &Default::default())?;
    t.object_centres.push(t.object_centres[0]);
    assert!(
        detection::scoped_detection_loss(raw.clone(), &t, &Default::default(), &[vec![], vec![]])
            .is_err()
    );
    let mut t = detection::encode_targets::<B>(&boxes(), &geometry(), 2, &Default::default())?;
    t.positive_mask = Tensor::zeros([1, 2, 1, 1], &Default::default());
    assert!(
        detection::scoped_detection_loss(raw, &t, &Default::default(), &[vec![], vec![]]).is_err()
    );
    Ok(())
}

#[test]
fn forged_assignment_source_is_rejected() -> Result<()> {
    let raw = Tensor::<B, 4>::zeros([1, 2, 2, 10], &Default::default());
    let mut t = detection::encode_targets::<B>(&boxes(), &geometry(), 2, &Default::default())?;
    t.assignments[0].source = 99;
    assert!(
        detection::scoped_detection_loss(raw, &t, &Default::default(), &[vec![], vec![]]).is_err()
    );
    Ok(())
}
