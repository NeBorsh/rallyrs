use rally_tokenizer::{FimMode, RallyTokenizer, TokenizerError};
use rand::Rng;

#[derive(Debug, Clone)]
pub struct FimConfig {
    pub fim_rate: f64,
    pub spm_rate: f64,
    pub min_middle_chars: usize,
    pub max_middle_chars: usize,
}

impl Default for FimConfig {
    fn default() -> Self {
        Self {
            fim_rate: 0.7,
            spm_rate: 0.5,
            min_middle_chars: 8,
            max_middle_chars: 512,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FimSplit<'a> {
    pub prefix: &'a str,
    pub middle: &'a str,
    pub suffix: &'a str,
}

pub fn sample_fim_split<'a, R: Rng + ?Sized>(
    source: &'a str,
    config: &FimConfig,
    rng: &mut R,
) -> Option<FimSplit<'a>> {
    let mut char_offsets: Vec<usize> = source.char_indices().map(|(idx, _)| idx).collect();
    char_offsets.push(source.len());

    let total_chars = char_offsets.len().saturating_sub(1);
    if total_chars <= config.min_middle_chars + 2 {
        return None;
    }

    let max_span = config
        .max_middle_chars
        .min(total_chars / 2)
        .max(config.min_middle_chars);
    let span_chars = rng.random_range(config.min_middle_chars..=max_span);

    let max_start = total_chars.saturating_sub(span_chars + 1).max(1);
    let start_char = rng.random_range(1..=max_start);
    let end_char = (start_char + span_chars).min(total_chars);

    let start_byte = char_offsets[start_char];
    let end_byte = char_offsets[end_char];

    Some(FimSplit {
        prefix: &source[..start_byte],
        middle: &source[start_byte..end_byte],
        suffix: &source[end_byte..],
    })
}

pub fn format_document_tokens<R: Rng + ?Sized>(
    source: &str,
    tokenizer: &RallyTokenizer,
    config: &FimConfig,
    rng: &mut R,
) -> Result<Vec<u32>, TokenizerError> {
    let use_fim = rng.random_bool(config.fim_rate.clamp(0.0, 1.0));

    if use_fim && let Some(split) = sample_fim_split(source, config, rng) {
        let mode = if rng.random_bool(config.spm_rate.clamp(0.0, 1.0)) {
            FimMode::Spm
        } else {
            FimMode::Psm
        };
        return tokenizer.encode_fim_training(split.prefix, split.suffix, split.middle, mode);
    }

    let content = tokenizer.encode(source, false)?;
    let ids = tokenizer.special_ids();

    let mut tokens = Vec::with_capacity(content.len() + 2);
    tokens.push(ids.bos);
    tokens.extend_from_slice(&content);
    tokens.push(ids.eos);
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn fim_split_reconstructs_original_utf8_source() {
        let source = "fn greet() {\n    // Hello, world!\n    println!(\"hello world\");\n}\n";
        let config = FimConfig {
            min_middle_chars: 4,
            max_middle_chars: 20,
            ..Default::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        for _ in 0..50 {
            let split = sample_fim_split(source, &config, &mut rng).expect("valid split");
            let reconstructed = format!("{}{}{}", split.prefix, split.middle, split.suffix);
            assert_eq!(reconstructed, source);
            assert!(!split.middle.is_empty());
        }
    }
}
