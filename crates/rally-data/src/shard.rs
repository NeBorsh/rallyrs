use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use memmap2::Mmap;
use thiserror::Error;

const SHARD_MAGIC: &[u8; 8] = b"RALLYBIN";
const SHARD_VERSION: u32 = 1;
const HEADER_SIZE: usize = 24;

#[derive(Debug, Error)]
pub enum ShardError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("corrupted shard: invalid magic header")]
    InvalidMagic,

    #[error("unsupported shard version: {0}")]
    UnsupportedVersion(u32),

    #[error("shard size mismatch: header declares {declared} tokens, file holds {actual}")]
    SizeMismatch { declared: u64, actual: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardHeader {
    pub version: u32,
    pub vocab_size: u32,
    pub token_count: u64,
}

pub struct ShardWriter {
    writer: BufWriter<File>,
    vocab_size: u32,
    token_count: u64,
}

impl ShardWriter {
    pub fn create(path: impl AsRef<Path>, vocab_size: u32) -> Result<Self, ShardError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;

        let mut writer = BufWriter::new(file);
        writer.write_all(&[0u8; HEADER_SIZE])?;

        Ok(Self {
            writer,
            vocab_size,
            token_count: 0,
        })
    }

    pub fn write_tokens(&mut self, tokens: &[u32]) -> Result<(), ShardError> {
        for &token in tokens {
            self.writer.write_all(&token.to_le_bytes())?;
        }
        self.token_count += tokens.len() as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<ShardHeader, ShardError> {
        self.writer.flush()?;

        let mut file = self.writer.into_inner().map_err(|err| err.into_error())?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(SHARD_MAGIC)?;
        file.write_all(&SHARD_VERSION.to_le_bytes())?;
        file.write_all(&self.vocab_size.to_le_bytes())?;
        file.write_all(&self.token_count.to_le_bytes())?;
        file.flush()?;

        Ok(ShardHeader {
            version: SHARD_VERSION,
            vocab_size: self.vocab_size,
            token_count: self.token_count,
        })
    }
}

pub struct ShardReader {
    mmap: Mmap,
    header: ShardHeader,
}

impl ShardReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ShardError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        if mmap.len() < HEADER_SIZE || &mmap[0..8] != SHARD_MAGIC {
            return Err(ShardError::InvalidMagic);
        }

        let version = u32::from_le_bytes(mmap[8..12].try_into().expect("4 bytes"));
        if version != SHARD_VERSION {
            return Err(ShardError::UnsupportedVersion(version));
        }

        let vocab_size = u32::from_le_bytes(mmap[12..16].try_into().expect("4 bytes"));
        let token_count = u64::from_le_bytes(mmap[16..24].try_into().expect("8 bytes"));

        let payload_bytes = (mmap.len() - HEADER_SIZE) as u64;
        if token_count.checked_mul(4) != Some(payload_bytes) {
            return Err(ShardError::SizeMismatch {
                declared: token_count,
                actual: payload_bytes / 4,
            });
        }

        Ok(Self {
            mmap,
            header: ShardHeader {
                version,
                vocab_size,
                token_count,
            },
        })
    }

    pub fn header(&self) -> ShardHeader {
        self.header
    }

    pub fn len(&self) -> usize {
        self.header.token_count as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn read_slice(&self, start: usize, len: usize, out: &mut Vec<u32>) {
        debug_assert!(start.saturating_add(len) <= self.len());
        let byte_start = HEADER_SIZE + start * 4;
        let byte_end = byte_start + len * 4;
        let bytes = &self.mmap[byte_start..byte_end];

        out.reserve(len);
        for chunk in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn write_and_read_shard_roundtrip() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("train.bin");

        let tokens: Vec<u32> = (0..1_000).map(|i| (i * 7) % 16_384).collect();

        let mut writer = ShardWriter::create(&path, 16_384).expect("create shard");
        writer.write_tokens(&tokens[..400]).expect("write part 1");
        writer.write_tokens(&tokens[400..]).expect("write part 2");
        let header = writer.finish().expect("finish shard");

        assert_eq!(header.vocab_size, 16_384);
        assert_eq!(header.token_count, 1_000);

        let reader = ShardReader::open(&path).expect("open shard");
        assert_eq!(reader.header(), header);

        let mut loaded = Vec::new();
        reader.read_slice(0, reader.len(), &mut loaded);
        assert_eq!(loaded, tokens);
    }
}
