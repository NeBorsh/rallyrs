use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Module, Result, Tensor};
use candle_nn::Linear;

#[derive(Debug, Clone)]
pub enum LinearLayer {
    Dense(Linear),
    Quantized(QMatMul),
}

impl LinearLayer {
    pub fn dense(weight: Tensor) -> Self {
        Self::Dense(Linear::new(weight, None))
    }

    pub fn quantize_q8(&mut self) -> Result<()> {
        let Self::Dense(linear) = self else {
            return Ok(());
        };
        let weight = linear.weight();
        let (_out_dim, in_dim) = weight.dims2()?;
        if !in_dim.is_multiple_of(32) {
            return Ok(());
        }
        let qtensor = QTensor::quantize(weight, GgmlDType::Q8_0)?;
        *self = Self::Quantized(QMatMul::from_qtensor(qtensor)?);
        Ok(())
    }
}

impl Module for LinearLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(linear) => linear.forward(x),
            Self::Quantized(qmm) => qmm.forward(x),
        }
    }
}
