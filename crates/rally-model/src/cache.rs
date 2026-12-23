use candle_core::{Result, Tensor};

#[derive(Debug, Default, Clone)]
pub struct LayerKvCache {
    key: Option<Tensor>,
    value: Option<Tensor>,
}

impl LayerKvCache {
    pub fn append(&mut self, k: Tensor, v: Tensor) -> Result<(Tensor, Tensor)> {
        let (full_k, full_v) = match (&self.key, &self.value) {
            (Some(prev_k), Some(prev_v)) => {
                let full_k = Tensor::cat(&[prev_k, &k], 2)?;
                let full_v = Tensor::cat(&[prev_v, &v], 2)?;
                (full_k, full_v)
            }
            _ => (k, v),
        };

        self.key = Some(full_k.clone());
        self.value = Some(full_v.clone());
        Ok((full_k, full_v))
    }

    pub fn seq_len(&self) -> usize {
        self.key
            .as_ref()
            .and_then(|tensor| tensor.dim(2).ok())
            .unwrap_or(0)
    }

    pub fn clear(&mut self) {
        self.key = None;
        self.value = None;
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len == 0 {
            self.clear();
            return Ok(());
        }
        if let (Some(k), Some(v)) = (&self.key, &self.value) {
            let cur_len = k.dim(2)?;
            if new_len < cur_len {
                self.key = Some(k.narrow(2, 0, new_len)?.contiguous()?);
                self.value = Some(v.narrow(2, 0, new_len)?.contiguous()?);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct KvCache {
    layers: Vec<LayerKvCache>,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvCache::default(); num_layers],
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layers.first().map_or(0, LayerKvCache::seq_len)
    }

    pub fn layer_mut(&mut self, layer_idx: usize) -> &mut LayerKvCache {
        &mut self.layers[layer_idx]
    }

    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.truncate(new_len)?;
        }
        Ok(())
    }
}
