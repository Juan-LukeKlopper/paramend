//! Real-input text equivalence and task ownership controls. No quality labels are invented.
use super::*;
use crate::optim::{AdamW, GroupConfig, ParameterUpdate, Scheduler};

fn differentiate(
    c: &Config,
    runtime: &Runtime<A>,
    manifest: &Manifest,
    record: &Record,
    meta: &Cached,
    features: &ParamMap,
    params: &ParamMap,
) -> Result<(f32, ParamMap)> {
    let leaves = runtime.leaves(params, true)?;
    let (loss, _) = joint_loss(c, runtime, manifest, record, meta, features, &leaves)?;
    let scalar = values(loss.clone())?[0];
    let gradients = loss.backward();
    let result = leaves
        .iter()
        .map(|(name, leaf)| {
            let gradient = leaf
                .grad(&gradients)
                .ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
            Ok((
                name.clone(),
                FlatTensor::new(params[name].shape.clone(), values(gradient)?)?,
            ))
        })
        .collect::<Result<_>>()?;
    Ok((scalar, result))
}

#[test]
#[ignore = "external asset: shared_text_config_graph"]
fn real_text_matches_standalone_and_weighted_tasks() -> Result<()> {
    let shared = crate::test_support::load_verified_file("shared_text_config")?;
    let legacy_file = crate::test_support::load_verified_file("legacy_text_config")?;
    let c = Config::load(&shared.path)?;
    let legacy = crate::training::Config::load(&legacy_file.path)?;
    let manifest = Manifest::load(&c.single_manifest()?)?;
    let runtime = Runtime::<A>::new(&c)?;
    let params = runtime.initial()?;
    ensure!(
        params.len() == 18,
        "equivalence must cover all original neck/head tensors"
    );
    let record = manifest
        .records
        .iter()
        .find(|r| r.split == "train" && r.text_supervised())
        .ok_or_else(|| anyhow::anyhow!("no text sample"))?;
    let (meta, features) =
        Cached::load(c.run_cache()?, record, &runtime.origin, &runtime.manifest)?;
    let leaves = runtime.leaves(&params, false)?;
    let mut local_meta = meta.clone();
    let visual = visual(&runtime, record, &mut local_meta, &features, &leaves)?;
    let raw = values(raw_detector(&runtime, &visual, &leaves)?)?;
    let (reference_raw, reference_loss, reference_gradients) =
        crate::training::text_step_reference(&legacy, &record.id, &params)?;
    ensure!(
        raw.iter()
            .zip(&reference_raw)
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && raw.len() == reference_raw.len(),
        "standalone/shared raw output differs"
    );
    let (loss, gradients) =
        differentiate(&c, &runtime, &manifest, record, &meta, &features, &params)?;
    assert_eq!(f64::from(loss), reference_loss);
    let mut numeric_rows = Vec::new();
    for (name, g) in &gradients {
        let reference = &reference_gradients[name];
        ensure!(g.shape == reference.shape, "gradient shape differs {name}");
        let mut max_absolute = 0f64;
        let mut square_error = 0f64;
        let mut square_reference = 0f64;
        let mut bit_differences = 0;
        for (a, b) in g.values.iter().zip(&reference.values) {
            let error = (f64::from(*a) - f64::from(*b)).abs();
            max_absolute = max_absolute.max(error);
            square_error += error * error;
            square_reference += f64::from(*b).powi(2);
            bit_differences += usize::from(a.to_bits() != b.to_bits());
            ensure!(
                error <= 1e-6 + 1e-4 * f64::from(*b).abs(),
                "standalone/shared derivative outside historical float criterion {name}"
            );
        }
        numeric_rows.push(serde_json::json!({"parameter":name,"max_absolute":max_absolute,"relative_l2":(square_error/square_reference.max(1e-30)).sqrt(),"bit_differences":bit_differences}));
    }
    println!(
        "text gradient comparison {}",
        serde_json::to_string(&numeric_rows)?
    );
    ensure!(
        numeric_rows.iter().all(|r| r["bit_differences"] == 0),
        "original text gradients must remain bit exact after target mapping correction"
    );
    let mut left = params.clone();
    let mut right = params.clone();
    let group = GroupConfig::all(1e-4).with_clip(crate::optim::ClipConfig::global(1.));
    let mut opt_left = AdamW::new(vec![group.clone()]);
    let mut opt_right = AdamW::new(vec![group]);
    opt_left.step(&mut left, &gradients, &Scheduler::Constant)?;
    opt_right.step(&mut right, &reference_gradients, &Scheduler::Constant)?;
    for (name, l) in &left {
        ensure!(
            l.values
                .iter()
                .zip(&right[name].values)
                .all(|(a, b)| (*a - *b).abs() <= 5e-7),
            "representable update differs {name}"
        );
    }
    let ls = opt_left.state();
    let rs = opt_right.state();
    ensure!(
        left == right && ls == rs,
        "original text updates and Adam state must remain exact"
    );
    ensure!(
        ls.step == rs.step && ls.groups == rs.groups,
        "optimizer configuration differs"
    );
    for (name, slots) in &ls.slots {
        for (slot, l) in &slots.slots {
            ensure!(
                l.iter()
                    .zip(&rs.slots[name].slots[slot])
                    .all(|(a, b)| (*a - *b).abs() <= 1e-6 + 1e-4 * b.abs()),
                "Adam moment differs {name}"
            );
        }
    }
    for name in crate::neck::HEAD_NAMES {
        for (i, (a, b)) in left[name]
            .values
            .iter()
            .zip(&params[name].values)
            .enumerate()
        {
            if [0, 2, 3, 6, 7].contains(&(i % 10)) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    // Synthetic label placement is ONLY a derivative-composition control.
    let mut both = record.clone();
    both.detection_state = Some(AnnotationState::Partial);
    both.instances = vec![record.texts[0].clone()];
    let mut joint = c.clone();
    joint.objectives = vec![
        super::super::Objective {
            task: Task::Detection,
            weight: 0.7,
            start_step: 0,
            end_step: None,
        },
        super::super::Objective {
            task: Task::Text,
            weight: 1.3,
            start_step: 0,
            end_step: None,
        },
    ];
    let mut only_object = joint.clone();
    only_object.objectives[0].weight = 1.;
    only_object.objectives[1].weight = 0.;
    let mut only_text = joint.clone();
    only_text.objectives[0].weight = 0.;
    only_text.objectives[1].weight = 1.;
    let (ol, og) = differentiate(
        &only_object,
        &runtime,
        &manifest,
        &both,
        &meta,
        &features,
        &params,
    )?;
    let (tl, tg) = differentiate(
        &only_text, &runtime, &manifest, &both, &meta, &features, &params,
    )?;
    let (jl, jg) = differentiate(
        &joint, &runtime, &manifest, &both, &meta, &features, &params,
    )?;
    assert!((jl - (0.7 * ol + 1.3 * tl)).abs() < 1e-6);
    for (name, g) in &jg {
        for (i, a) in g.values.iter().enumerate() {
            let expected = 0.7 * og[name].values[i] + 1.3 * tg[name].values[i];
            assert!(
                (*a - expected).abs() <= 1e-6 + 1e-4 * expected.abs(),
                "weighted derivative {name}:{i}"
            );
        }
    }
    let (missing_loss, missing_gradient) = differentiate(
        &joint, &runtime, &manifest, record, &meta, &features, &params,
    )?;
    assert!((missing_loss - 1.3 * tl).abs() < 1e-6);
    for (name, g) in missing_gradient {
        for (a, b) in g.values.iter().zip(&tg[&name].values) {
            assert!((*a - 1.3 * b).abs() <= 1e-6 + 1e-4 * b.abs());
        }
    }
    let mut masked = joint.clone();
    masked.freeze_inactive = true;
    for i in 0..10 {
        assert_eq!(
            value_active(&masked, record, "dense/bias", i),
            [1, 4, 5, 8, 9].contains(&i)
        );
    }
    let mut unknown = record.clone();
    unknown.text_state = None;
    unknown.texts.clear();
    assert!(!unknown.text_supervised() && !unknown.detection_supervised());
    assert!((0..10).all(|i| !value_active(&masked, &unknown, "dense/bias", i)));
    assert!(
        joint_loss(
            &joint,
            &runtime,
            &manifest,
            &unknown,
            &meta,
            &features,
            &runtime.leaves(&params, true)?
        )
        .is_err()
    );
    println!(
        "real text: raw/loss exact; all18 gradients/update/Adam within declared bounds; weighted and missing-task controls passed"
    );
    let cases = crate::test_support::case_ids(&[
        "raw_output",
        "loss",
        "gradients",
        "weighted_tasks",
        "missing_task",
    ]);
    crate::test_support::finish_check(&crate::test_support::CheckReceipt {
        check_id: "text.real_text_matches_standalone_and_weighted_tasks".to_owned(),
        fixture_ids: vec![
            "shared_text_config".to_owned(),
            "legacy_text_config".to_owned(),
        ],
        fixture_sha256: crate::test_support::BTreeMap::from([
            ("shared_text_config".to_owned(), shared.sha256),
            ("legacy_text_config".to_owned(), legacy_file.sha256),
        ]),
        comparator: "shared_legacy_bit_and_bound".to_owned(),
        precision: "f32".to_owned(),
        tolerances: serde_json::json!({
            "gradient_absolute": 1e-6,
            "gradient_relative": 1e-4,
            "update_absolute": 5e-7,
            "adam_absolute": 1e-6,
            "adam_relative": 1e-4,
            "weighted_absolute": 1e-6,
            "weighted_relative": 1e-4
        }),
        expected_case_ids: cases.clone(),
        observed_case_ids: cases,
        assertion_count: 12,
        comparison_count: 10,
    })?;
    Ok(())
}
