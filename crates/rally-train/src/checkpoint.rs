use std::path::Path;

use anyhow::{Context, Result};
use candle_core::Device;
use candle_nn::VarMap;
use rally_model::ModelConfig;
use serde::{Deserialize, Serialize};

use crate::optimizer::AdamW;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TrainerState {
    pub step: usize,
    pub tokens_seen: u64,
    pub best_val_loss: Option<f64>,
}

pub fn save_checkpoint(
    dir: impl AsRef<Path>,
    varmap: &VarMap,
    optimizer: &AdamW,
    model_config: &ModelConfig,
    state: &TrainerState,
) -> Result<()> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir)
        .with_context(|| format!("failed to create checkpoint dir {}", dir.display()))?;

    let weights_path = dir.join("model.safetensors");
    varmap
        .save(&weights_path)
        .with_context(|| format!("failed to save weights to {}", weights_path.display()))?;

    let opt_path = dir.join("optimizer.safetensors");
    optimizer
        .save_state(&opt_path)
        .with_context(|| format!("failed to save optimizer state to {}", opt_path.display()))?;

    model_config
        .save(dir.join("config.json"))
        .context("failed to save config.json")?;

    let state_json = serde_json::to_string_pretty(state)?;
    std::fs::write(dir.join("trainer_state.json"), state_json)
        .context("failed to save trainer_state.json")?;

    Ok(())
}

pub fn load_checkpoint(
    dir: impl AsRef<Path>,
    varmap: &mut VarMap,
    optimizer: Option<&mut AdamW>,
    device: &Device,
) -> Result<TrainerState> {
    let dir = dir.as_ref();
    let weights_path = dir.join("model.safetensors");
    varmap
        .load(&weights_path)
        .with_context(|| format!("failed to load weights from {}", weights_path.display()))?;

    let state_path = dir.join("trainer_state.json");
    let raw = std::fs::read_to_string(&state_path)
        .with_context(|| format!("failed to read {}", state_path.display()))?;
    let state: TrainerState = serde_json::from_str(&raw)?;

    if let Some(opt) = optimizer {
        opt.set_step_count(state.step);
        let opt_path = dir.join("optimizer.safetensors");
        if opt_path.exists() {
            opt.load_state(&opt_path, device).with_context(|| {
                format!("failed to load optimizer state from {}", opt_path.display())
            })?;
        }
    }

    Ok(state)
}
