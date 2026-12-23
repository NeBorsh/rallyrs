use candle_core::{Device, Result};

pub fn select_device(prefer_gpu: bool) -> Result<Device> {
    if prefer_gpu && cfg!(feature = "cuda") {
        return Device::new_cuda(0);
    }

    Ok(Device::Cpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Tensor;

    #[test]
    fn cpu_smoke_matmul() -> Result<()> {
        let device = select_device(false)?;
        assert!(device.is_cpu());

        let lhs = Tensor::new(&[[1.0_f32, 2.0], [3.0, 4.0]], &device)?;
        let rhs = Tensor::new(&[[5.0_f32, 6.0], [7.0, 8.0]], &device)?;

        let product = lhs.matmul(&rhs)?;
        let values = product.to_vec2::<f32>()?;

        assert_eq!(values, vec![vec![19.0, 22.0], vec![43.0, 50.0]]);
        Ok(())
    }
}
