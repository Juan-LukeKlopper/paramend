//! Validation selection receipts, separate from optimizer recovery.
use super::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Best {
    pub metric: String,
    pub value: f64,
    value_bits: u64,
    pub minimize: bool,
    pub state: PathBuf,
    state_sha256: String,
    weights_sha256: String,
    source: life::SourceRevision,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    version: u32,
    boundary_sha256: String,
    best: Best,
}

pub(super) fn metric(name: &str, value: Option<f64>) -> Result<(String, f64, bool)> {
    let (canonical, minimize) = match name {
        "validation_loss" => ("validation.loss", true),
        // Explicit compatibility alias: this historically selected proposal AP.
        "dataset_ap50" | "proposal_ap50" => ("validation.proposal_ap50", false),
        "class_aware_ap50" => ("validation.class_aware_ap50", false),
        "recognition_cer" => ("validation.recognition_cer", true),
        _ => anyhow::bail!("unknown selection metric {name}"),
    };
    let v = value.with_context(|| format!("missing selection metric {canonical}"))?;
    ensure!(v.is_finite(), "nonfinite selection metric {canonical}");
    Ok((canonical.into(), v, minimize))
}

fn sidecar(path: &Path) -> PathBuf {
    path.with_extension("selection.json")
}

pub(super) fn restore(c: &Config) -> Result<Option<Best>> {
    let Some(boundary) = &c.resume else {
        return Ok(None);
    };
    let receipt_path = sidecar(boundary);
    let mut r: Receipt = serde_json::from_slice(&fs::read(&receipt_path).with_context(|| {
        format!(
            "missing selection receipt {}; legacy optimizer state cannot prove historical best",
            receipt_path.display()
        )
    })?)?;
    ensure!(
        r.version == 1 && r.boundary_sha256 == file_hash(boundary)?,
        "selection boundary identity differs"
    );
    let exact = f64::from_bits(r.best.value_bits);
    ensure!(
        exact.is_finite()
            && (r.best.value - exact).abs() <= 2. * f64::EPSILON * exact.abs().max(1.),
        "selection value bits differ"
    );
    r.best.value = exact;
    let boundary_state = life::TrainingState::load(boundary)?;
    let best_state = life::TrainingState::load(&r.best.state)?;
    let expected = metric(&c.primary_metric, Some(r.best.value))?;
    ensure!(
        r.best.metric == expected.0 && r.best.minimize == expected.2,
        "selection metric differs"
    );
    ensure!(
        r.best.state_sha256 == file_hash(&r.best.state)?
            && r.best.weights_sha256 == best_state.weights.file_sha256
            && r.best.source == best_state.source
            && best_state.config == boundary_state.config
            && best_state.dataset == boundary_state.dataset
            && best_state.model == boundary_state.model
            && best_state.update_step() <= boundary_state.update_step(),
        "selected checkpoint identity differs"
    );
    best_state.load_weights()?;
    Ok(Some(r.best))
}

pub(super) fn observe(
    best: &mut Option<Best>,
    name: &str,
    value: Option<f64>,
    path: &Path,
) -> Result<()> {
    let (canonical, value, minimize) = metric(name, value)?;
    if let Some(b) = best.as_ref() {
        ensure!(
            b.metric == canonical && b.minimize == minimize,
            "selection identity changed"
        );
        if if minimize {
            value >= b.value
        } else {
            value <= b.value
        } {
            return Ok(());
        }
    }
    let state = life::TrainingState::load(path)?;
    *best = Some(Best {
        metric: canonical,
        value,
        value_bits: value.to_bits(),
        minimize,
        state: fs::canonicalize(path)?,
        state_sha256: file_hash(path)?,
        weights_sha256: state.weights.file_sha256,
        source: state.source,
    });
    Ok(())
}

pub(super) fn save(best: &Option<Best>, boundary: &Path) -> Result<()> {
    let receipt = Receipt {
        version: 1,
        boundary_sha256: file_hash(boundary)?,
        best: best.clone().context("no selected checkpoint")?,
    };
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(sidecar(boundary))?;
    serde_json::to_writer_pretty(&mut f, &receipt)?;
    f.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worse_validation_after_repeated_resume_keeps_best() -> Result<()> {
        let scratch = life::tests::Scratch::new("selection-lineage")?;
        let mut best = None;
        let mut c = Config::default();
        let mut paths = Vec::new();
        for (step, value) in [(5, 0.2), (6, 0.7), (7, 0.9)] {
            let path = scratch.join(&format!("step-{step}.json"));
            let (state, _) =
                life::tests::state_for_steps(&scratch, &format!("weights-{step}"), step)?;
            state.save(&path)?;
            observe(&mut best, "validation_loss", Some(value), &path)?;
            save(&best, &path)?;
            c.resume = Some(path.clone());
            best = restore(&c)?;
            let selected = best.as_ref().context("missing best")?;
            assert_eq!(selected.value, 0.2);
            assert_eq!(life::TrainingState::load(&selected.state)?.update_step(), 5);
            assert_eq!(
                restore(&c)?.context("repeat missing")?.weights_sha256,
                selected.weights_sha256
            );
            paths.push(path);
        }
        // Broken control: resetting the score chooses a worse, different model.
        let mut broken = None;
        observe(&mut broken, "validation_loss", Some(0.9), &paths[2])?;
        assert_ne!(
            broken.context("broken missing")?.weights_sha256,
            best.context("best missing")?.weights_sha256
        );
        let mut r: Receipt = serde_json::from_slice(&fs::read(sidecar(&paths[2]))?)?;
        r.best.metric = "validation.class_aware_ap50".into();
        fs::write(sidecar(&paths[2]), serde_json::to_vec(&r)?)?;
        assert!(restore(&c).is_err());
        c.resume = Some(scratch.join("legacy.json"));
        assert!(restore(&c).is_err());
        Ok(())
    }
    #[test]
    fn metrics_fail_closed_and_preserve_alias() -> Result<()> {
        assert!(metric("wrong", Some(1.)).is_err());
        assert!(metric("proposal_ap50", None).is_err());
        assert!(metric("validation_loss", Some(f64::NAN)).is_err());
        assert_eq!(
            metric("dataset_ap50", Some(0.2))?,
            metric("proposal_ap50", Some(0.2))?
        );
        assert_ne!(
            metric("class_aware_ap50", Some(0.2))?.0,
            metric("proposal_ap50", Some(0.2))?.0
        );
        Ok(())
    }
}
