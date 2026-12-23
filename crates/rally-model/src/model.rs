use candle_core::{DType, Result, Tensor};
use candle_nn::{Embedding, Init, Module, VarBuilder, loss};

use crate::block::TransformerBlock;
use crate::cache::KvCache;
use crate::config::ModelConfig;
use crate::linear::LinearLayer;
use crate::norm::RmsNorm;
use crate::rope::RotaryEmbedding;

#[derive(Debug, Clone)]
pub struct RallyModel {
    config: ModelConfig,
    embed_tokens: Embedding,
    layers: Vec<TransformerBlock>,
    final_norm: RmsNorm,
    lm_head: Option<LinearLayer>,
    rope: RotaryEmbedding,
}

impl RallyModel {
    pub fn new(config: ModelConfig, vb: VarBuilder) -> Result<Self> {
        config
            .validate()
            .map_err(|err| candle_core::Error::Msg(err.to_string()))?;

        let embed_init = Init::Randn {
            mean: 0.0,
            stdev: 0.02,
        };
        let embed_weight = vb.pp("embed_tokens").get_with_hints(
            (config.vocab_size, config.hidden_size),
            "weight",
            embed_init,
        )?;
        let embed_tokens = Embedding::new(embed_weight, config.hidden_size);

        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_idx in 0..config.num_layers {
            let layer_vb = vb.pp(format!("layers.{layer_idx}"));
            layers.push(TransformerBlock::new(&config, layer_vb)?);
        }

        let final_norm =
            RmsNorm::new(config.hidden_size, config.rms_norm_eps, vb.pp("final_norm"))?;

        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            let head_w = vb.pp("lm_head").get_with_hints(
                (config.vocab_size, config.hidden_size),
                "weight",
                embed_init,
            )?;
            Some(LinearLayer::dense(head_w))
        };

        let rope = RotaryEmbedding::new(
            config.head_dim(),
            config.max_seq_len,
            config.rope_theta,
            vb.device(),
        )?;

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            rope,
        })
    }

    pub fn quantize_q8(&mut self) -> Result<()> {
        for layer in &mut self.layers {
            layer.quantize_q8()?;
        }
        if let Some(head) = &mut self.lm_head {
            head.quantize_q8()?;
        } else {
            let mut tied_head = LinearLayer::dense(self.embed_tokens.embeddings().clone());
            tied_head.quantize_q8()?;
            self.lm_head = Some(tied_head);
        }
        Ok(())
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new(self.config.num_layers)
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.forward_internal(input_ids, 0, None)
    }

    pub fn forward_with_cache(&self, input_ids: &Tensor, cache: &mut KvCache) -> Result<Tensor> {
        let start_pos = cache.seq_len();
        self.forward_internal(input_ids, start_pos, Some(cache))
    }

    pub fn compute_loss(&self, input_ids: &Tensor, target_ids: &Tensor) -> Result<Tensor> {
        let logits = self.forward(input_ids)?;
        let (batch, seq_len, vocab_size) = logits.dims3()?;

        let flat_logits = logits
            .reshape((batch * seq_len, vocab_size))?
            .to_dtype(DType::F32)?;
        let flat_targets = target_ids.reshape(batch * seq_len)?;

        loss::cross_entropy(&flat_logits, &flat_targets)
    }

    fn forward_internal(
        &self,
        input_ids: &Tensor,
        start_pos: usize,
        mut cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let mut hidden = self.embed_tokens.forward(input_ids)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let layer_cache = cache.as_deref_mut().map(|c| c.layer_mut(layer_idx));
            hidden = layer.forward(&hidden, &self.rope, start_pos, layer_cache)?;
        }

        let hidden = self.final_norm.forward(&hidden)?;

        match &self.lm_head {
            Some(head) => head.forward(&hidden),
            None => {
                let weight_t = self.embed_tokens.embeddings().t()?;
                hidden.broadcast_matmul(&weight_t)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    #[test]
    fn kv_cache_decoding_matches_full_forward_pass() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let config = ModelConfig::tiny_debug(256);
        let model = RallyModel::new(config, vb)?;

        let full_ids = Tensor::new(&[[1u32, 42, 17, 99, 5, 200]], &device)?;
        let full_logits = model.forward(&full_ids)?;

        let mut cache = model.new_kv_cache();
        let prefill = full_ids.narrow(1, 0, 3)?;
        let prefill_logits = model.forward_with_cache(&prefill, &mut cache)?;
        assert_eq!(cache.seq_len(), 3);

        let mut step_logits = vec![prefill_logits];
        for pos in 3..6 {
            let next_tok = full_ids.narrow(1, pos, 1)?;
            let logits = model.forward_with_cache(&next_tok, &mut cache)?;
            step_logits.push(logits);
        }
        assert_eq!(cache.seq_len(), 6);

        let cached_logits = Tensor::cat(&step_logits, 1)?;
        let max_diff = (full_logits - cached_logits)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;

        assert!(
            max_diff < 1e-4,
            "KV-Cache diverged from full forward pass (max_diff={max_diff})"
        );
        Ok(())
    }

    #[test]
    fn loss_and_backward_pass_produce_finite_gradients() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let config = ModelConfig::tiny_debug(128);
        let model = RallyModel::new(config, vb)?;

        let inputs = Tensor::new(&[[1u32, 2, 3, 4], [5, 6, 7, 8]], &device)?;
        let targets = Tensor::new(&[[2u32, 3, 4, 5], [6, 7, 8, 9]], &device)?;

        let loss = model.compute_loss(&inputs, &targets)?;
        let loss_val = loss.to_scalar::<f32>()?;
        let expected_init_loss = (128.0_f32).ln();
        assert!(
            loss_val.is_finite() && (loss_val - expected_init_loss).abs() < 1.5,
            "initial loss ({loss_val:.3}) should be close to ln(vocab_size)={expected_init_loss:.3}"
        );

        let grads = loss.backward()?;
        let data = varmap.data().lock().expect("lock varmap");
        assert!(!data.is_empty(), "model must register trainable variables");
        for (name, var) in data.iter() {
            let grad = grads
                .get(var.as_tensor())
                .unwrap_or_else(|| panic!("parameter `{name}` did not receive a gradient"));
            let finite = grad.sqr()?.sum_all()?.to_scalar::<f32>()?.is_finite();
            assert!(finite, "gradient for `{name}` must be finite");
        }
        Ok(())
    }
}
