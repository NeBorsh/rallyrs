use std::path::Path;

use thiserror::Error;
use tokenizers::Tokenizer;

use crate::special_tokens::{FimMode, SpecialTokenIds};

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("no Rust source files found to train the tokenizer")]
    EmptyCorpus,

    #[error("I/O error: {0}")]
    Io(String),

    #[error("tokenizer backend error: {0}")]
    Backend(String),

    #[error("invalid tokenizer vocabulary: {0}")]
    InvalidVocabulary(String),
}

pub struct RallyTokenizer {
    inner: Tokenizer,
    special_ids: SpecialTokenIds,
}

impl RallyTokenizer {
    pub fn from_inner(inner: Tokenizer) -> Result<Self, TokenizerError> {
        let special_ids =
            SpecialTokenIds::from_tokenizer(&inner).map_err(TokenizerError::InvalidVocabulary)?;
        Ok(Self { inner, special_ids })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let inner = Tokenizer::from_file(path.as_ref())
            .map_err(|err| TokenizerError::Backend(err.to_string()))?;
        Self::from_inner(inner)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), TokenizerError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|err| TokenizerError::Io(err.to_string()))?;
        }

        self.inner
            .save(path, true)
            .map_err(|err| TokenizerError::Backend(err.to_string()))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn special_ids(&self) -> SpecialTokenIds {
        self.special_ids
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        let encoding = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|err| TokenizerError::Backend(err.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|err| TokenizerError::Backend(err.to_string()))
    }

    pub fn encode_fim_training(
        &self,
        prefix: &str,
        suffix: &str,
        middle: &str,
        mode: FimMode,
    ) -> Result<Vec<u32>, TokenizerError> {
        let prefix_ids = self.encode(prefix, false)?;
        let suffix_ids = self.encode(suffix, false)?;
        let middle_ids = self.encode(middle, false)?;

        let total_len = 5 + prefix_ids.len() + suffix_ids.len() + middle_ids.len();
        let mut tokens = Vec::with_capacity(total_len);

        tokens.push(self.special_ids.bos);
        match mode {
            FimMode::Psm => {
                tokens.push(self.special_ids.fim_prefix);
                tokens.extend_from_slice(&prefix_ids);
                tokens.push(self.special_ids.fim_suffix);
                tokens.extend_from_slice(&suffix_ids);
            }
            FimMode::Spm => {
                tokens.push(self.special_ids.fim_suffix);
                tokens.extend_from_slice(&suffix_ids);
                tokens.push(self.special_ids.fim_prefix);
                tokens.extend_from_slice(&prefix_ids);
            }
        }
        tokens.push(self.special_ids.fim_middle);
        tokens.extend_from_slice(&middle_ids);
        tokens.push(self.special_ids.eos);

        Ok(tokens)
    }

    pub fn encode_fim_prompt(
        &self,
        prefix: &str,
        suffix: &str,
    ) -> Result<Vec<u32>, TokenizerError> {
        let prefix_ids = self.encode(prefix, false)?;
        let suffix_ids = self.encode(suffix, false)?;

        let total_len = 4 + prefix_ids.len() + suffix_ids.len();
        let mut tokens = Vec::with_capacity(total_len);

        tokens.push(self.special_ids.bos);
        tokens.push(self.special_ids.fim_prefix);
        tokens.extend_from_slice(&prefix_ids);
        tokens.push(self.special_ids.fim_suffix);
        tokens.extend_from_slice(&suffix_ids);
        tokens.push(self.special_ids.fim_middle);

        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer::{TrainerConfig, train_bpe_from_files};
    use tempfile::tempdir;

    const SAMPLE_RUST: &str = r#"
use std::collections::HashMap;

pub fn count_tokens<'a>(items: &[&'a str]) -> Result<HashMap<&'a str, usize>, String> {
    let mut counts = HashMap::new();
    for &item in items {
        *counts.entry(item).or_insert(0) += 1;
    }
    Ok(counts)
}
"#;

    fn train_test_tokenizer() -> (tempfile::TempDir, RallyTokenizer) {
        let dir = tempdir().expect("create temp dir");
        let file_path = dir.path().join("sample.rs");
        std::fs::write(&file_path, SAMPLE_RUST.repeat(20)).expect("write sample rust");

        let config = TrainerConfig {
            vocab_size: 512,
            min_frequency: 2,
            show_progress: false,
        };
        let tokenizer = train_bpe_from_files(&[file_path], &config).expect("train tokenizer");
        (dir, tokenizer)
    }

    #[test]
    fn lossless_roundtrip_and_save_reload() {
        let (dir, tokenizer) = train_test_tokenizer();

        let encoded = tokenizer.encode(SAMPLE_RUST, false).expect("encode");
        let decoded = tokenizer.decode(&encoded, false).expect("decode");
        assert_eq!(decoded, SAMPLE_RUST);

        let saved_path = dir.path().join("tokenizer.json");
        tokenizer.save(&saved_path).expect("save tokenizer");

        let reloaded = RallyTokenizer::from_file(&saved_path).expect("reload tokenizer");
        assert_eq!(reloaded.vocab_size(), tokenizer.vocab_size());
        assert_eq!(reloaded.special_ids(), tokenizer.special_ids());
        assert_eq!(
            reloaded.encode(SAMPLE_RUST, false).expect("re-encode"),
            encoded
        );
    }

    #[test]
    fn fim_psm_and_spm_layout_is_exact() {
        let (_dir, tokenizer) = train_test_tokenizer();
        let ids = tokenizer.special_ids();

        let prefix = "pub fn add(a: i32, b: i32) -> i32 {\n    ";
        let middle = "a + b";
        let suffix = "\n}\n";

        let psm = tokenizer
            .encode_fim_training(prefix, suffix, middle, FimMode::Psm)
            .expect("encode psm");
        assert_eq!(psm.first().copied(), Some(ids.bos));
        assert_eq!(psm.get(1).copied(), Some(ids.fim_prefix));
        assert!(psm.contains(&ids.fim_suffix));
        assert!(psm.contains(&ids.fim_middle));
        assert_eq!(psm.last().copied(), Some(ids.eos));

        let spm = tokenizer
            .encode_fim_training(prefix, suffix, middle, FimMode::Spm)
            .expect("encode spm");
        assert_eq!(spm.first().copied(), Some(ids.bos));
        assert_eq!(spm.get(1).copied(), Some(ids.fim_suffix));
        assert!(spm.contains(&ids.fim_prefix));
        assert_eq!(spm.last().copied(), Some(ids.eos));

        let prompt = tokenizer
            .encode_fim_prompt(prefix, suffix)
            .expect("encode prompt");
        assert_eq!(prompt.first().copied(), Some(ids.bos));
        assert_eq!(prompt.last().copied(), Some(ids.fim_middle));
    }

    #[test]
    fn preserves_utf8_comments_and_indentation() {
        let (_dir, tokenizer) = train_test_tokenizer();
        let snippet = "    // Проверка кириллицы и отступов\n    let x: &mut Vec<u32> = &mut v;\n";

        let encoded = tokenizer.encode(snippet, false).expect("encode");
        let decoded = tokenizer.decode(&encoded, false).expect("decode");
        assert_eq!(decoded, snippet);
    }
}
