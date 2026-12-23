use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor, Var, backprop::GradStore, safetensors};
use candle_nn::VarMap;

#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
            max_grad_norm: 1.0,
        }
    }
}

struct ParamState {
    name: String,
    var: Var,
    apply_weight_decay: bool,
    m: Tensor,
    v: Tensor,
    accum_grad: Option<Tensor>,
}

pub struct AdamW {
    params: Vec<ParamState>,
    config: AdamWConfig,
    step_count: usize,
}

impl AdamW {
    pub fn new(varmap: &VarMap, config: AdamWConfig) -> Result<Self> {
        let data = varmap.data().lock().expect("lock varmap");
        let mut entries: Vec<(String, Var)> = data
            .iter()
            .map(|(name, var)| (name.clone(), var.clone()))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut params = Vec::with_capacity(entries.len());
        for (name, var) in entries {
            let shape = var.shape();
            let device = var.device();
            let apply_weight_decay = shape.dims().len() >= 2;

            let m = Tensor::zeros(shape, DType::F32, device)?;
            let v = Tensor::zeros(shape, DType::F32, device)?;

            params.push(ParamState {
                name,
                var,
                apply_weight_decay,
                m,
                v,
                accum_grad: None,
            });
        }

        Ok(Self {
            params,
            config,
            step_count: 0,
        })
    }

    pub fn set_step_count(&mut self, step: usize) {
        self.step_count = step;
    }

    pub fn save_state(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut tensors = HashMap::with_capacity(self.params.len() * 2);
        for state in &self.params {
            tensors.insert(format!("m.{}", state.name), state.m.clone());
            tensors.insert(format!("v.{}", state.name), state.v.clone());
        }
        safetensors::save(&tensors, path)
    }

    pub fn load_state(&mut self, path: impl AsRef<Path>, device: &Device) -> Result<()> {
        let tensors = safetensors::load(path, device)?;
        for state in &mut self.params {
            if let Some(m) = tensors.get(&format!("m.{}", state.name)) {
                state.m = m.to_dtype(DType::F32)?;
            }
            if let Some(v) = tensors.get(&format!("v.{}", state.name)) {
                state.v = v.to_dtype(DType::F32)?;
            }
        }
        Ok(())
    }

    pub fn accumulate_grads(&mut self, grads: &GradStore, grad_accum_steps: usize) -> Result<()> {
        let scale = 1.0 / grad_accum_steps.max(1) as f64;

        for state in &mut self.params {
            let Some(grad) = grads.get(state.var.as_tensor()) else {
                continue;
            };

            let scaled = (grad.to_dtype(DType::F32)? * scale)?;
            state.accum_grad = match state.accum_grad.take() {
                Some(existing) => Some((existing + scaled)?),
                None => Some(scaled),
            };
        }

        Ok(())
    }

    pub fn step(&mut self, lr: f64) -> Result<f64> {
        self.step_count += 1;

        let mut total_norm_sq = 0.0_f64;
        for state in &self.params {
            if let Some(grad) = &state.accum_grad {
                let norm_sq = grad.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
                total_norm_sq += norm_sq;
            }
        }
        let global_norm = total_norm_sq.sqrt();

        let clip_coef =
            if self.config.max_grad_norm > 0.0 && global_norm > self.config.max_grad_norm {
                self.config.max_grad_norm / (global_norm + 1e-6)
            } else {
                1.0
            };

        let beta1 = self.config.beta1;
        let beta2 = self.config.beta2;
        let bias_corr1 = 1.0 - beta1.powi(self.step_count as i32);
        let bias_corr2 = 1.0 - beta2.powi(self.step_count as i32);

        for state in &mut self.params {
            let Some(raw_grad) = state.accum_grad.take() else {
                continue;
            };

            let grad = if (clip_coef - 1.0).abs() > 1e-12 {
                (raw_grad * clip_coef)?
            } else {
                raw_grad
            };

            state.m = ((&state.m * beta1)? + (&grad * (1.0 - beta1))?)?;
            state.v = ((&state.v * beta2)? + (grad.sqr()? * (1.0 - beta2))?)?;

            let m_hat = (&state.m / bias_corr1)?;
            let v_hat = (&state.v / bias_corr2)?;
            let denom = (v_hat.sqrt()? + self.config.eps)?;
            let step_delta = (m_hat.broadcast_div(&denom)? * lr)?;

            let mut weight_f32 = state.var.as_tensor().to_dtype(DType::F32)?;
            if state.apply_weight_decay && self.config.weight_decay > 0.0 {
                weight_f32 = (weight_f32 * (1.0 - lr * self.config.weight_decay))?;
            }

            let updated = (weight_f32 - step_delta)?.to_dtype(state.var.dtype())?;
            state.var.set(&updated)?;
        }

        Ok(global_norm)
    }
}
