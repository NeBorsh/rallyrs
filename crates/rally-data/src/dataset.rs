use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::shard::ShardReader;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    pub batch_size: usize,
    pub seq_len: usize,
    pub inputs: Vec<u32>,
    pub targets: Vec<u32>,
}

pub struct TokenDataset {
    shard: ShardReader,
    seq_len: usize,
    rng: ChaCha8Rng,
}

impl TokenDataset {
    pub fn new(shard: ShardReader, seq_len: usize, seed: u64) -> Self {
        assert!(seq_len > 0, "seq_len must be > 0");
        assert!(
            shard.len() > seq_len,
            "shard has {} tokens, which is too small for seq_len={seq_len}",
            shard.len()
        );

        Self {
            shard,
            seq_len,
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    pub fn total_tokens(&self) -> usize {
        self.shard.len()
    }

    pub fn vocab_size(&self) -> u32 {
        self.shard.header().vocab_size
    }

    pub fn next_random_batch(&mut self, batch_size: usize) -> Batch {
        let max_start = self.shard.len() - self.seq_len - 1;
        let total_elems = batch_size * self.seq_len;

        let mut inputs = Vec::with_capacity(total_elems);
        let mut targets = Vec::with_capacity(total_elems);
        let mut window = Vec::with_capacity(self.seq_len + 1);

        for _ in 0..batch_size {
            let start = self.rng.random_range(0..=max_start);
            window.clear();
            self.shard.read_slice(start, self.seq_len + 1, &mut window);

            inputs.extend_from_slice(&window[..self.seq_len]);
            targets.extend_from_slice(&window[1..]);
        }

        Batch {
            batch_size,
            seq_len: self.seq_len,
            inputs,
            targets,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard::ShardWriter;
    use tempfile::tempdir;

    #[test]
    fn batch_targets_are_shifted_by_one_token() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("val.bin");

        let tokens: Vec<u32> = (100..300).collect();
        let mut writer = ShardWriter::create(&path, 16_384).expect("create");
        writer.write_tokens(&tokens).expect("write");
        writer.finish().expect("finish");

        let shard = ShardReader::open(&path).expect("open");
        let mut dataset = TokenDataset::new(shard, 16, 123);

        let batch = dataset.next_random_batch(4);
        assert_eq!(batch.inputs.len(), 4 * 16);
        assert_eq!(batch.targets.len(), 4 * 16);

        for (&inp, &tgt) in batch.inputs.iter().zip(batch.targets.iter()) {
            assert_eq!(tgt, inp + 1);
        }
    }
}
