use candle_core::{Result, Tensor};
use candle_nn::{Module, VarBuilder};

use crate::attention::GroupedQueryAttention;
use crate::cache::LayerKvCache;
use crate::config::ModelConfig;
use crate::mlp::SwiGluMlp;
use crate::norm::RmsNorm;
use crate::rope::RotaryEmbedding;

#[derive(Debug, Clone)]
pub struct TransformerBlock {
    input_norm: RmsNorm,
    attention: GroupedQueryAttention,
    post_attn_norm: RmsNorm,
    mlp: SwiGluMlp,
}

impl TransformerBlock {
    pub fn new(config: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let input_norm =
            RmsNorm::new(config.hidden_size, config.rms_norm_eps, vb.pp("input_norm"))?;
        let attention = GroupedQueryAttention::new(config, vb.pp("self_attn"))?;
        let post_attn_norm = RmsNorm::new(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("post_attn_norm"),
        )?;
        let mlp = SwiGluMlp::new(config, vb.pp("mlp"))?;

        Ok(Self {
            input_norm,
            attention,
            post_attn_norm,
            mlp,
        })
    }

    pub fn quantize_q8(&mut self) -> Result<()> {
        self.attention.quantize_q8()?;
        self.mlp.quantize_q8()?;
        Ok(())
    }

    pub fn forward(
        &self,
        x: &Tensor,
        rope: &RotaryEmbedding,
        start_pos: usize,
        cache: Option<&mut LayerKvCache>,
    ) -> Result<Tensor> {
        let normed = self.input_norm.forward(x)?;
        let attn_out = self.attention.forward(&normed, rope, start_pos, cache)?;
        let residual = (x + attn_out)?;

        let normed_mlp = self.post_attn_norm.forward(&residual)?;
        let mlp_out = self.mlp.forward(&normed_mlp)?;
        residual + mlp_out
    }
}
