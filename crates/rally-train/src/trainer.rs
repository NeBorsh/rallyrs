use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::VarMap;
use rally_data::{Batch, TokenDataset};
use rally_model::RallyModel;

use crate::checkpoint::{TrainerState, save_checkpoint};
use crate::optimizer::{AdamW, AdamWConfig};
use crate::schedule::CosineSchedule;

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub total_steps: usize,
    pub warmup_steps: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub batch_size: usize,
    pub grad_accum_steps: usize,
    pub log_interval: usize,
    pub eval_interval: usize,
    pub eval_batches: usize,
    pub checkpoint_interval: usize,
    pub output_dir: PathBuf,
    pub adamw: AdamWConfig,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            total_steps: 10_000,
            warmup_steps: 500,
            max_lr: 6e-4,
            min_lr: 6e-5,
            batch_size: 8,
            grad_accum_steps: 4,
            log_interval: 10,
            eval_interval: 250,
            eval_batches: 20,
            checkpoint_interval: 500,
            output_dir: PathBuf::from("checkpoints"),
            adamw: AdamWConfig::default(),
        }
    }
}

pub struct Trainer {
    model: RallyModel,
    varmap: VarMap,
    optimizer: AdamW,
    schedule: CosineSchedule,
    config: TrainConfig,
    state: TrainerState,
    device: Device,
}

impl Trainer {
    pub fn new(
        model: RallyModel,
        varmap: VarMap,
        config: TrainConfig,
        state: TrainerState,
        device: Device,
    ) -> Result<Self> {
        let mut optimizer = AdamW::new(&varmap, config.adamw)?;
        optimizer.set_step_count(state.step);
        let schedule = CosineSchedule {
            max_lr: config.max_lr,
            min_lr: config.min_lr,
            warmup_steps: config.warmup_steps,
            total_steps: config.total_steps,
        };

        Ok(Self {
            model,
            varmap,
            optimizer,
            schedule,
            config,
            state,
            device,
        })
    }

    pub fn resume_from(&mut self, ckpt_dir: impl AsRef<std::path::Path>) -> Result<()> {
        let loaded = crate::checkpoint::load_checkpoint(
            ckpt_dir,
            &mut self.varmap,
            Some(&mut self.optimizer),
            &self.device,
        )?;
        self.state = loaded;
        Ok(())
    }

    pub fn state(&self) -> &TrainerState {
        &self.state
    }

    pub fn train_step(&mut self, train_data: &mut TokenDataset) -> Result<(f64, f64, f64)> {
        let accum = self.config.grad_accum_steps.max(1);
        let mut step_loss = 0.0_f64;

        for _ in 0..accum {
            let batch = train_data.next_random_batch(self.config.batch_size);
            let (inputs, targets) = batch_to_tensors(&batch, &self.device)?;

            let loss = self.model.compute_loss(&inputs, &targets)?;
            step_loss += loss.to_scalar::<f32>()? as f64 / accum as f64;

            let grads = loss.backward()?;
            self.optimizer.accumulate_grads(&grads, accum)?;

            self.state.tokens_seen += (batch.batch_size * batch.seq_len) as u64;
        }

        let lr = self.schedule.lr_at(self.state.step);
        let grad_norm = self.optimizer.step(lr)?;
        self.state.step += 1;

        Ok((step_loss, grad_norm, lr))
    }

    pub fn evaluate(&self, val_data: &mut TokenDataset, num_batches: usize) -> Result<f64> {
        let mut total_loss = 0.0_f64;
        let count = num_batches.max(1);

        for _ in 0..count {
            let batch = val_data.next_random_batch(self.config.batch_size);
            let (inputs, targets) = batch_to_tensors(&batch, &self.device)?;
            let loss = self.model.compute_loss(&inputs, &targets)?;
            total_loss += loss.to_scalar::<f32>()? as f64;
        }

        Ok(total_loss / count as f64)
    }

    pub fn run(
        &mut self,
        train_data: &mut TokenDataset,
        mut val_data: Option<&mut TokenDataset>,
    ) -> Result<()> {
        let start_time = Instant::now();

        while self.state.step < self.config.total_steps {
            let step_start = Instant::now();
            let (loss, grad_norm, lr) = self.train_step(train_data)?;
            let step_ms = step_start.elapsed().as_secs_f64() * 1000.0;

            let step = self.state.step;
            if step == 1 || step.is_multiple_of(self.config.log_interval.max(1)) {
                println!(
                    "step {step:>6}/{} | loss {loss:.4} | grad_norm {grad_norm:.3} | lr {lr:.2e} | tokens {} | {step_ms:.1} ms/step",
                    self.config.total_steps, self.state.tokens_seen
                );
            }

            if self.config.eval_interval > 0
                && step.is_multiple_of(self.config.eval_interval)
                && let Some(val_ds) = val_data.as_deref_mut()
            {
                let val_loss = self.evaluate(val_ds, self.config.eval_batches)?;
                println!("  [eval] step {step} | val_loss {val_loss:.4}");

                let is_best = self.state.best_val_loss.is_none_or(|best| val_loss < best);
                if is_best {
                    self.state.best_val_loss = Some(val_loss);
                    save_checkpoint(
                        self.config.output_dir.join("best"),
                        &self.varmap,
                        &self.optimizer,
                        self.model.config(),
                        &self.state,
                    )?;
                }
            }

            if self.config.checkpoint_interval > 0
                && step.is_multiple_of(self.config.checkpoint_interval)
            {
                let ckpt_dir = self.config.output_dir.join(format!("step-{step:06}"));
                save_checkpoint(
                    &ckpt_dir,
                    &self.varmap,
                    &self.optimizer,
                    self.model.config(),
                    &self.state,
                )?;
                save_checkpoint(
                    self.config.output_dir.join("latest"),
                    &self.varmap,
                    &self.optimizer,
                    self.model.config(),
                    &self.state,
                )?;
                println!("  [ckpt] saved {}", ckpt_dir.display());
            }
        }

        save_checkpoint(
            self.config.output_dir.join("latest"),
            &self.varmap,
            &self.optimizer,
            self.model.config(),
            &self.state,
        )?;
        println!(
            "Training finished at step {} ({} tokens) in {:.1}s",
            self.state.step,
            self.state.tokens_seen,
            start_time.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

fn batch_to_tensors(batch: &Batch, device: &Device) -> Result<(Tensor, Tensor)> {
    let inputs = Tensor::from_slice(&batch.inputs, (batch.batch_size, batch.seq_len), device)?;
    let targets = Tensor::from_slice(&batch.targets, (batch.batch_size, batch.seq_len), device)?;
    Ok((inputs, targets))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::load_checkpoint;
    use candle_core::DType;
    use candle_nn::VarBuilder;
    use rally_data::{ShardReader, ShardWriter};
    use rally_model::ModelConfig;
    use tempfile::tempdir;

    #[test]
    fn tiny_model_overfits_repeating_pattern_and_resumes_checkpoint() -> Result<()> {
        let dir = tempdir()?;
        let shard_path = dir.path().join("tiny.bin");

        let pattern: Vec<u32> = (1..=16).cycle().take(512).collect();
        let mut writer = ShardWriter::create(&shard_path, 64)?;
        writer.write_tokens(&pattern)?;
        writer.finish()?;

        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let model_cfg = ModelConfig {
            vocab_size: 64,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
        };
        let model = RallyModel::new(model_cfg.clone(), vb)?;

        let train_cfg = TrainConfig {
            total_steps: 25,
            warmup_steps: 5,
            max_lr: 5e-3,
            min_lr: 1e-3,
            batch_size: 4,
            grad_accum_steps: 2,
            log_interval: 100,
            eval_interval: 0,
            eval_batches: 0,
            checkpoint_interval: 0,
            output_dir: dir.path().join("ckpts"),
            adamw: AdamWConfig::default(),
        };

        let mut dataset = TokenDataset::new(ShardReader::open(&shard_path)?, 16, 42);
        let mut trainer = Trainer::new(
            model,
            varmap,
            train_cfg,
            TrainerState::default(),
            device.clone(),
        )?;

        let (first_loss, _, _) = trainer.train_step(&mut dataset)?;
        let mut last_loss = first_loss;
        for _ in 1..25 {
            let (loss, _, _) = trainer.train_step(&mut dataset)?;
            last_loss = loss;
        }

        assert!(
            last_loss < first_loss * 0.4,
            "expected substantial loss drop on repeating pattern (first={first_loss:.4}, last={last_loss:.4})"
        );

        let ckpt_dir = dir.path().join("ckpts/saved");
        save_checkpoint(
            &ckpt_dir,
            &trainer.varmap,
            &trainer.optimizer,
            &model_cfg,
            &trainer.state,
        )?;

        let mut resumed_varmap = VarMap::new();
        let resumed_vb = VarBuilder::from_varmap(&resumed_varmap, DType::F32, &device);
        let _resumed_model = RallyModel::new(model_cfg, resumed_vb)?;
        let mut resumed_opt = AdamW::new(&resumed_varmap, AdamWConfig::default())?;
        let resumed_state = load_checkpoint(
            &ckpt_dir,
            &mut resumed_varmap,
            Some(&mut resumed_opt),
            &device,
        )?;
        assert_eq!(resumed_state.step, 25);

        Ok(())
    }
}
