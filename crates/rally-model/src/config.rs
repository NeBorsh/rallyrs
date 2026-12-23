use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("invalid model config: {0}")]
    Invalid(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
}

impl ModelConfig {
    pub fn tiny_debug(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            hidden_size: 128,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 384,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
        }
    }

    pub fn rally_30m() -> Self {
        Self {
            vocab_size: 16_384,
            hidden_size: 384,
            num_layers: 12,
            num_heads: 6,
            num_kv_heads: 2,
            intermediate_size: 1_024,
            max_seq_len: 2_048,
            rope_theta: 100_000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
        }
    }

    pub fn rally_135m() -> Self {
        Self {
            vocab_size: 16_384,
            hidden_size: 768,
            num_layers: 20,
            num_heads: 12,
            num_kv_heads: 4,
            intermediate_size: 2_048,
            max_seq_len: 4_096,
            rope_theta: 100_000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn num_kv_groups(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.num_layers == 0
            || self.intermediate_size == 0
            || self.max_seq_len == 0
        {
            return Err(ConfigError::Invalid(
                "vocab_size, hidden_size, num_layers, intermediate_size, and max_seq_len must be > 0"
                    .into(),
            ));
        }
        if self.num_heads == 0 || self.num_kv_heads == 0 {
            return Err(ConfigError::Invalid(
                "num_heads and num_kv_heads must be > 0".into(),
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(ConfigError::Invalid(format!(
                "hidden_size ({}) must be divisible by num_heads ({})",
                self.hidden_size, self.num_heads
            )));
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(ConfigError::Invalid(format!(
                "num_heads ({}) must be divisible by num_kv_heads ({})",
                self.num_heads, self.num_kv_heads
            )));
        }
        if !self.head_dim().is_multiple_of(2) {
            return Err(ConfigError::Invalid(format!(
                "head_dim ({}) must be even for RoPE",
                self.head_dim()
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(ConfigError::Invalid(
                "rope_theta must be finite and > 0".into(),
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(ConfigError::Invalid(
                "rms_norm_eps must be finite and > 0".into(),
            ));
        }
        Ok(())
    }

    pub fn estimated_params(&self) -> usize {
        let embed = self.vocab_size * self.hidden_size;
        let lm_head = if self.tie_word_embeddings { 0 } else { embed };

        let kv_dim = self.num_kv_heads * self.head_dim();
        let attn_per_layer =
            2 * self.hidden_size * self.hidden_size + 2 * self.hidden_size * kv_dim;
        let mlp_per_layer = 3 * self.hidden_size * self.intermediate_size;
        let norms_per_layer = 2 * self.hidden_size;

        let all_layers = self.num_layers * (attn_per_layer + mlp_per_layer + norms_per_layer);
        let final_norm = self.hidden_size;

        embed + all_layers + final_norm + lm_head
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let raw = std::fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&raw)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ConfigError> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_validate_and_match_expected_parameter_budgets() {
        let tiny = ModelConfig::tiny_debug(1_024);
        tiny.validate().expect("tiny valid");
        assert!(tiny.estimated_params() < 2_000_000);

        let small = ModelConfig::rally_30m();
        small.validate().expect("30m valid");
        let small_m = small.estimated_params() as f64 / 1e6;
        assert!((25.0..=35.0).contains(&small_m), "got {small_m:.2}M");

        let flagship = ModelConfig::rally_135m();
        flagship.validate().expect("135m valid");
        let flagship_m = flagship.estimated_params() as f64 / 1e6;
        assert!(
            (130.0..=145.0).contains(&flagship_m),
            "got {flagship_m:.2}M"
        );
    }
}
