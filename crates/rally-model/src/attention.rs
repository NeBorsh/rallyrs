use candle_core::{D, DType, Device, Result, Tensor};
use candle_nn::{Init, Module, VarBuilder, ops::softmax};

use crate::cache::LayerKvCache;
use crate::config::ModelConfig;
use crate::linear::LinearLayer;
use crate::rope::RotaryEmbedding;

#[derive(Debug, Clone)]
pub struct GroupedQueryAttention {
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    o_proj: LinearLayer,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl GroupedQueryAttention {
    pub fn new(config: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let head_dim = config.head_dim();
        let hidden = config.hidden_size;
        let kv_dim = config.num_kv_heads * head_dim;

        let std_init = Init::Randn {
            mean: 0.0,
            stdev: 0.02,
        };
        let resid_init = Init::Randn {
            mean: 0.0,
            stdev: 0.02 / (2.0 * config.num_layers as f64).sqrt(),
        };

        let q_proj = LinearLayer::dense(vb.pp("q_proj").get_with_hints(
            (hidden, hidden),
            "weight",
            std_init,
        )?);
        let k_proj = LinearLayer::dense(vb.pp("k_proj").get_with_hints(
            (kv_dim, hidden),
            "weight",
            std_init,
        )?);
        let v_proj = LinearLayer::dense(vb.pp("v_proj").get_with_hints(
            (kv_dim, hidden),
            "weight",
            std_init,
        )?);
        let o_proj = LinearLayer::dense(vb.pp("o_proj").get_with_hints(
            (hidden, hidden),
            "weight",
            resid_init,
        )?);

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: config.num_heads,
            num_kv_heads: config.num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    pub fn quantize_q8(&mut self) -> Result<()> {
        self.q_proj.quantize_q8()?;
        self.k_proj.quantize_q8()?;
        self.v_proj.quantize_q8()?;
        self.o_proj.quantize_q8()?;
        Ok(())
    }

    pub fn forward(
        &self,
        x: &Tensor,
        rope: &RotaryEmbedding,
        start_pos: usize,
        cache: Option<&mut LayerKvCache>,
    ) -> Result<Tensor> {
        let (batch, seq_len, hidden_size) = x.dims3()?;

        let q = self
            .q_proj
            .forward(x)?
            .reshape((batch, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let k = self
            .k_proj
            .forward(x)?
            .reshape((batch, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let v = self
            .v_proj
            .forward(x)?
            .reshape((batch, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rope.apply(&q, start_pos)?;
        let k = rope.apply(&k, start_pos)?;

        let (k, v) = match cache {
            Some(layer_cache) => layer_cache.append(k, v)?,
            None => (k, v),
        };

        let total_len = k.dim(2)?;
        let n_rep = self.num_heads / self.num_kv_heads;
        let k = repeat_kv(k, n_rep)?;
        let v = repeat_kv(v, n_rep)?;

        let mut scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;

        if seq_len > 1 {
            let mask =
                build_causal_mask(seq_len, total_len, start_pos, scores.dtype(), x.device())?;
            scores = scores.broadcast_add(&mask)?;
        }

        let weights = softmax(&scores.to_dtype(DType::F32)?, D::Minus1)?.to_dtype(v.dtype())?;
        let context = weights
            .matmul(&v.contiguous()?)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq_len, hidden_size))?;

        self.o_proj.forward(&context)
    }
}

fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }

    let (batch, num_kv_heads, seq_len, head_dim) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((batch, num_kv_heads, n_rep, seq_len, head_dim))?
        .reshape((batch, num_kv_heads * n_rep, seq_len, head_dim))
}

fn build_causal_mask(
    seq_len: usize,
    total_len: usize,
    start_pos: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mut data = vec![0.0_f32; seq_len * total_len];

    for q_idx in 0..seq_len {
        let max_allowed_key = start_pos + q_idx;
        for k_idx in (max_allowed_key + 1)..total_len {
            data[q_idx * total_len + k_idx] = f32::NEG_INFINITY;
        }
    }

    Tensor::from_vec(data, (1, 1, seq_len, total_len), device)?.to_dtype(dtype)
}
