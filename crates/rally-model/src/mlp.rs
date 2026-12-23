use candle_core::{Result, Tensor};
use candle_nn::{Init, Module, VarBuilder, ops::silu};

use crate::config::ModelConfig;
use crate::linear::LinearLayer;

#[derive(Debug, Clone)]
pub struct SwiGluMlp {
    gate_proj: LinearLayer,
    up_proj: LinearLayer,
    down_proj: LinearLayer,
}

impl SwiGluMlp {
    pub fn new(config: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let std_init = Init::Randn {
            mean: 0.0,
            stdev: 0.02,
        };
        let resid_init = Init::Randn {
            mean: 0.0,
            stdev: 0.02 / (2.0 * config.num_layers as f64).sqrt(),
        };

        let gate_w = vb.pp("gate_proj").get_with_hints(
            (config.intermediate_size, config.hidden_size),
            "weight",
            std_init,
        )?;
        let up_w = vb.pp("up_proj").get_with_hints(
            (config.intermediate_size, config.hidden_size),
            "weight",
            std_init,
        )?;
        let down_w = vb.pp("down_proj").get_with_hints(
            (config.hidden_size, config.intermediate_size),
            "weight",
            resid_init,
        )?;

        Ok(Self {
            gate_proj: LinearLayer::dense(gate_w),
            up_proj: LinearLayer::dense(up_w),
            down_proj: LinearLayer::dense(down_w),
        })
    }

    pub fn quantize_q8(&mut self) -> Result<()> {
        self.gate_proj.quantize_q8()?;
        self.up_proj.quantize_q8()?;
        self.down_proj.quantize_q8()?;
        Ok(())
    }
}

impl Module for SwiGluMlp {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gated = silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gated * up)?)
    }
}
