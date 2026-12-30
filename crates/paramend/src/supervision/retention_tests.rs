use super::*;

#[test]
fn proposal_mse_has_independent_scalar_and_gradient() -> Result<()> {
    let n = 64 * 64 * 10;
    let student_values: Vec<f32> = (0..n).map(|i| (i % 17) as f32 / 16.).collect();
    let teacher_values: Vec<f32> = (0..n).map(|i| (i % 11) as f32 / 10.).collect();
    let student = Tensor::<A, 4>::from_data(
        TensorData::new(student_values.clone(), [1, 64, 64, 10]),
        &Default::default(),
    )
    .require_grad();
    let teacher = Tensor::<A, 4>::from_data(
        TensorData::new(teacher_values.clone(), [1, 64, 64, 10]),
        &Default::default(),
    )
    .require_grad();
    let (loss, denominator) = proposal_retention_loss(student.clone(), teacher.clone(), 17, 9)?;
    assert_eq!(denominator, 3 * 2 * 10);
    let scalar = values(loss.clone())?[0];
    let gradients = loss.backward();
    let observed = values(
        student
            .grad(&gradients)
            .ok_or_else(|| anyhow::anyhow!("student derivative absent"))?,
    )?;
    assert!(
        teacher.grad(&gradients).is_none(),
        "teacher must be detached"
    );
    let mut independent = 0f64;
    for i in 0..n {
        let row = i / (64 * 10);
        let col = i / 10 % 64;
        let delta = student_values[i] - teacher_values[i];
        let expected = if row < 3 && col < 2 {
            independent += f64::from(delta).powi(2) / denominator as f64;
            2. * delta / denominator as f32
        } else {
            0.
        };
        assert!(
            (observed[i] - expected).abs() <= 1e-8,
            "independent raw derivative {i}"
        );
    }
    assert!((f64::from(scalar) - independent).abs() <= 1e-7);
    assert!(
        (f64::from(scalar) + independent).abs() > 0.01,
        "wrong sign control must fail"
    );
    Ok(())
}

#[test]
fn proposal_mse_rejects_invalid_grid_and_extent() {
    let make = || Tensor::<B, 4>::zeros([1, 64, 64, 10], &Default::default());
    assert!(proposal_retention_loss(make(), make(), 0, 512).is_err());
    assert!(proposal_retention_loss(make(), make(), 512, 513).is_err());
    assert!(
        proposal_retention_loss(
            Tensor::<B, 4>::zeros([1, 8, 8, 10], &Default::default()),
            make(),
            64,
            64,
        )
        .is_err()
    );
}

#[test]
#[ignore = "external asset: shared_text_config_graph"]
fn proposal_retention_full_neck_component_gradients() -> Result<()> {
    let shared = crate::test_support::load_verified_file("shared_text_config")?;
    let mut config = Config::load(&shared.path)?;
    config.proposal_retention_weight = 0.;
    let manifest = Manifest::load(&config.single_manifest()?)?;
    let runtime = Runtime::<A>::new(&config)?;
    let mut params = runtime.initial()?;
    ensure!(
        params.len() == 18,
        "verification requires all18 original tensors"
    );
    // Fixed parameter perturbation admits a nonzero retention derivative. It is
    // a numerical control, not a learning or dataset-quality condition.
    params
        .get_mut("dense/bias")
        .ok_or_else(|| anyhow::anyhow!("bias absent"))?
        .values[0] += 0.125;
    let record = manifest
        .records
        .iter()
        .find(|r| r.split == "train" && r.text_supervised())
        .ok_or_else(|| anyhow::anyhow!("training text input absent"))?;
    let (meta, features) = Cached::load(
        config.run_cache()?,
        record,
        &runtime.origin,
        &runtime.manifest,
    )?;
    let differentiate = |kind: usize| -> Result<(f32, ParamMap)> {
        let leaves = runtime.leaves(&params, true)?;
        let loss = if kind == 1 {
            let mut local_meta = meta.clone();
            let student = visual(&runtime, record, &mut local_meta, &features, &leaves)?;
            let original = runtime
                .neck
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("head absent"))?;
            let teacher = crate::neck::raw_head(
                tensor(&features, "D")?,
                original.head_out.clone(),
                original.head_bias.clone(),
            )?;
            proposal_retention_loss(
                raw_detector(&runtime, &student, &leaves)?,
                teacher,
                meta.h,
                meta.w,
            )?
            .0
        } else {
            let mut c = config.clone();
            c.proposal_retention_weight = if kind == 2 { 0.3 } else { 0. };
            joint_loss(&c, &runtime, &manifest, record, &meta, &features, &leaves)?.0
        };
        let scalar = values(loss.clone())?[0];
        let gradients = loss.backward();
        let arrays = leaves
            .iter()
            .map(|(name, leaf)| {
                let g = leaf
                    .grad(&gradients)
                    .ok_or_else(|| anyhow::anyhow!("gradient absent {name}"))?;
                Ok((
                    name.clone(),
                    FlatTensor::new(params[name].shape.clone(), values(g)?)?,
                ))
            })
            .collect::<Result<ParamMap>>()?;
        Ok((scalar, arrays))
    };
    let (task_loss, task) = differentiate(0)?;
    let (retention_loss, retention) = differentiate(1)?;
    let (combined_loss, combined) = differentiate(2)?;
    assert!(retention_loss > 0.);
    assert!((combined_loss - (task_loss + 0.3 * retention_loss)).abs() <= 1e-6);
    for (name, g) in &combined {
        for (i, &observed) in g.values.iter().enumerate() {
            let expected = task[name].values[i] + 0.3 * retention[name].values[i];
            assert!(
                (observed - expected).abs() <= 2e-6 + 2e-4 * expected.abs(),
                "retention component derivative {name}:{i}"
            );
        }
    }
    // No teacher objective is consulted on validation inputs.
    let mut validation = record.clone();
    validation.split = "validation".into();
    let leaves = runtime.leaves(&params, false)?;
    let mut c = config.clone();
    c.proposal_retention_weight = 0.3;
    let (_, rows) = joint_loss(
        &c,
        &runtime,
        &manifest,
        &validation,
        &meta,
        &features,
        &leaves,
    )?;
    assert!(rows.iter().all(|r| r["task"] != "proposal_retention"));
    println!(
        "new full18 retention verification: nonzero scalar, component gradients, validation exclusion passed"
    );
    let cases = crate::test_support::case_ids(&[
        "task_loss",
        "retention_loss",
        "combined_loss",
        "validation_exclusion",
    ]);
    crate::test_support::finish_check(&crate::test_support::CheckReceipt {
        check_id: "retention.proposal_retention_full_neck_component_gradients".to_owned(),
        fixture_ids: vec!["shared_text_config".to_owned()],
        fixture_sha256: crate::test_support::BTreeMap::from([(
            "shared_text_config".to_owned(),
            shared.sha256,
        )]),
        comparator: "retention_component_bound".to_owned(),
        precision: "f32".to_owned(),
        tolerances: serde_json::json!({
            "combined_absolute": 1e-6,
            "component_absolute": 2e-6,
            "component_relative": 2e-4
        }),
        expected_case_ids: cases.clone(),
        observed_case_ids: cases,
        assertion_count: 8,
        comparison_count: 6,
    })?;
    Ok(())
}
