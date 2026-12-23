use std::collections::HashSet;
use std::path::{Path, PathBuf};

use tokenizers::Tokenizer;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::TrainerWrapper;
use tokenizers::models::bpe::{BPE, BpeTrainerBuilder};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::processors::byte_level::ByteLevel as ByteLevelProcessor;
use walkdir::WalkDir;

use crate::special_tokens::special_added_tokens;
use crate::wrapper::{RallyTokenizer, TokenizerError};

#[derive(Debug, Clone)]
pub struct TrainerConfig {
    pub vocab_size: usize,
    pub min_frequency: u64,
    pub show_progress: bool,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            vocab_size: 16_384,
            min_frequency: 2,
            show_progress: true,
        }
    }
}

pub fn collect_rust_files(root: &Path) -> Result<Vec<PathBuf>, TokenizerError> {
    let mut files = Vec::new();

    let walker = WalkDir::new(root).into_iter().filter_entry(|entry| {
        let name = entry.file_name().to_string_lossy();
        name != "target" && name != ".git"
    });

    for entry in walker {
        let entry = entry.map_err(|err| TokenizerError::Io(err.to_string()))?;
        if !entry.file_type().is_file() {
            continue;
        }

        let path = entry.path();
        let is_rust = path.extension().is_some_and(|ext| ext == "rs");
        let is_manifest = path.file_name().is_some_and(|name| name == "Cargo.toml");

        if is_rust || is_manifest {
            files.push(path.to_path_buf());
        }
    }

    files.sort();
    Ok(files)
}

pub fn train_bpe_from_files(
    files: &[PathBuf],
    config: &TrainerConfig,
) -> Result<RallyTokenizer, TokenizerError> {
    if files.is_empty() {
        return Err(TokenizerError::EmptyCorpus);
    }

    let mut tokenizer = Tokenizer::new(BPE::default());
    let byte_level = ByteLevel::new(false, true, true);
    tokenizer.with_pre_tokenizer(Some(byte_level));
    tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, true, true)));
    tokenizer.with_post_processor(Some(ByteLevelProcessor::new(false, true, true)));

    let initial_alphabet: HashSet<char> = ByteLevel::alphabet().into_iter().collect();

    let mut trainer: TrainerWrapper = BpeTrainerBuilder::new()
        .vocab_size(config.vocab_size)
        .min_frequency(config.min_frequency)
        .special_tokens(special_added_tokens())
        .initial_alphabet(initial_alphabet)
        .show_progress(config.show_progress)
        .build()
        .into();

    let file_paths: Vec<String> = files
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect();

    tokenizer
        .train_from_files(&mut trainer, file_paths)
        .map_err(|err| TokenizerError::Backend(err.to_string()))?;

    RallyTokenizer::from_inner(tokenizer)
}
