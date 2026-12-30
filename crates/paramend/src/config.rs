use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// A versioned feature-head training configuration, loaded from TOML.
pub struct Config {
    /// Configuration schema version.
    pub schema_version: u32,
    /// Path to the feature manifest, for the feature-based path.
    pub features: String,
    /// Output directory. Must be new; an existing directory is refused.
    pub output: String,
    /// Hidden layer widths.
    pub hidden: Vec<usize>,
    /// Activation name, validated against the supported set.
    pub activation: String,
    /// Dropout probability in `[0, 1)`.
    pub dropout: f64,
    /// Head learning rate.
    pub learning_rate: f64,
    /// Optimizer name, validated against the supported set.
    pub optimizer: String,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Epoch count.
    pub epochs: usize,
    /// Batch size for the head step.
    pub batch_size: usize,
    /// RNG seed; the same seed reproduces the same data order and initialisation.
    pub seed: u64,
    /// Global gradient-norm clip, or zero for no clipping.
    pub gradient_clip: f32,
}
impl Config {
    /// Load and validate this document.
    ///
    /// # Errors
    ///
    /// Fails on a missing or unreadable file, malformed syntax, an unsupported `schema_version`, or any field the validator rejects.
    pub fn load(path: &Path) -> Result<Self> {
        let c: Self = toml::from_str(&std::fs::read_to_string(path)?)?;
        c.validate()?;
        Ok(c)
    }
    /// Check every field against the supported set.
    ///
    /// # Errors
    ///
    /// Names the offending field rather than returning a generic rejection.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.schema_version == 1, "unsupported config version");
        ensure!(
            !self.features.is_empty() && !self.output.is_empty(),
            "missing paths"
        );
        ensure!(
            self.hidden.len() <= 4 && self.hidden.iter().all(|x| *x > 0 && *x <= 8192),
            "invalid hidden dimensions"
        );
        ensure!(
            matches!(self.activation.as_str(), "relu" | "gelu" | "tanh"),
            "unsupported activation"
        );
        ensure!(
            self.dropout.is_finite() && (0.0..1.0).contains(&self.dropout),
            "dropout must be in [0,1)"
        );
        ensure!(
            self.learning_rate.is_finite()
                && self.learning_rate > 0.0
                && self.learning_rate <= 10.0,
            "invalid learning rate"
        );
        ensure!(
            self.weight_decay.is_finite() && self.weight_decay >= 0.0,
            "invalid weight decay"
        );
        ensure!(
            self.gradient_clip.is_finite() && self.gradient_clip > 0.0,
            "invalid gradient clipping"
        );
        ensure!(
            matches!(self.optimizer.as_str(), "adam" | "adamw" | "sgd"),
            "unsupported optimizer"
        );
        ensure!(
            self.epochs > 0
                && self.epochs <= 10000
                && self.batch_size > 0
                && self.batch_size <= 65536,
            "invalid training budget"
        );
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// Source-defined copy of `configs/experiments/linear.toml` preserving every key/value, so
    /// the crate's ordinary tests compile from an extracted package with no parent path.
    const LINEAR_TOML: &str = "schema_version = 1\nfeatures = \"datasets/mirage-frozen-v1.json\"\noutput = \"runs\"\nhidden = []\nactivation = \"relu\"\ndropout = 0.0\nlearning_rate = 0.001\noptimizer = \"adam\"\nweight_decay = 0.0\nepochs = 50\nbatch_size = 16\nseed = 42\ngradient_clip = 1.0\n";
    fn valid() -> Result<Config> {
        Ok(toml::from_str(LINEAR_TOML)?)
    }
    #[test]
    fn parse_config() -> Result<()> {
        valid()?.validate()
    }
    #[test]
    fn invalid_version_and_learning_rate() -> Result<()> {
        let mut c = valid()?;
        c.schema_version = 2;
        assert!(c.validate().is_err());
        c.schema_version = 1;
        c.learning_rate = f64::NAN;
        assert!(c.validate().is_err());
        Ok(())
    }
    #[test]
    fn invalid_budgets() -> Result<()> {
        let mut c = valid()?;
        c.batch_size = 0;
        assert!(c.validate().is_err());
        Ok(())
    }
}
