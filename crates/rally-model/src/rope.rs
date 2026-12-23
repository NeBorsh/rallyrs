use candle_core::{D, DType, Device, Result, Tensor};

#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
    head_dim: usize,
}

impl RotaryEmbedding {
    pub fn new(head_dim: usize, max_seq_len: usize, theta: f64, device: &Device) -> Result<Self> {
        let half_dim = head_dim / 2;

        let inv_freq: Vec<f32> = (0..half_dim)
            .map(|i| {
                let exp = (2 * i) as f64 / head_dim as f64;
                (1.0 / theta.powf(exp)) as f32
            })
            .collect();

        let inv_freq = Tensor::from_vec(inv_freq, (1, half_dim), device)?;
        let positions = Tensor::arange(0u32, max_seq_len as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;

        let freqs = positions.matmul(&inv_freq)?;
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;

        Ok(Self { cos, sin, head_dim })
    }

    pub fn apply(&self, x: &Tensor, start_pos: usize) -> Result<Tensor> {
        let (_batch, _heads, seq_len, head_dim) = x.dims4()?;
        debug_assert_eq!(head_dim, self.head_dim);

        let half = head_dim / 2;
        let dtype = x.dtype();

        let cos = self
            .cos
            .narrow(0, start_pos, seq_len)?
            .to_dtype(dtype)?
            .reshape((1, 1, seq_len, half))?;
        let sin = self
            .sin
            .narrow(0, start_pos, seq_len)?
            .to_dtype(dtype)?
            .reshape((1, 1, seq_len, half))?;

        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;

        let rotated_first = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let rotated_second = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;

        Tensor::cat(&[&rotated_first, &rotated_second], D::Minus1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_is_an_orthogonal_rotation_that_preserves_norms() -> Result<()> {
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new(8, 64, 100_000.0, &device)?;

        let x = Tensor::randn(0.0_f32, 1.0, (2, 4, 5, 8), &device)?;
        let y = rope.apply(&x, 7)?;

        let norm_x = x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
        let norm_y = y.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
        let max_diff = (norm_x - norm_y)?.abs()?.max_all()?.to_scalar::<f32>()?;

        assert!(max_diff < 1e-5, "RoPE distorted vector norm by {max_diff}");
        Ok(())
    }
}
