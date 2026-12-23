use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Init, Module, VarBuilder};

#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn new(hidden_size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints(hidden_size, "weight", Init::Const(1.0))?;
        Ok(Self { weight, eps })
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;

        let mean_sq = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.sqrt()?.recip()?;
        let normed = x_f32.broadcast_mul(&inv_rms)?.to_dtype(orig_dtype)?;

        normed.broadcast_mul(&self.weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::VarMap;

    #[test]
    fn rmsnorm_normalizes_last_dimension_to_unit_rms() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let norm = RmsNorm::new(4, 1e-6, vb.pp("norm"))?;
        let x = Tensor::new(&[[1.0_f32, 2.0, 3.0, 4.0]], &device)?;
        let y = norm.forward(&x)?;

        let rms = y.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
        assert!((rms - 1.0).abs() < 1e-5, "expected rms ~1.0, got {rms}");
        Ok(())
    }
}
