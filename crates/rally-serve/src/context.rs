use rally_tokenizer::{RallyTokenizer, TokenizerError};

const MIN_PREFIX_FOR_HEADER_PIN: usize = 64;
const MAX_PINNED_HEADER_TOKENS: usize = 160;

pub fn build_fim_prompt_tokens(
    tokenizer: &RallyTokenizer,
    prefix: &str,
    suffix: &str,
    max_prompt_tokens: usize,
) -> Result<Vec<u32>, TokenizerError> {
    let special_overhead = 4;
    let available = max_prompt_tokens.saturating_sub(special_overhead);

    let prefix_ids = tokenizer.encode(prefix, false)?;
    let suffix_ids = tokenizer.encode(suffix, false)?;

    let (prefix_head, prefix_tail, suffix_slice) =
        if prefix_ids.len() + suffix_ids.len() <= available {
            (&[][..], prefix_ids.as_slice(), suffix_ids.as_slice())
        } else {
            let base_prefix_budget = (available * 3) / 4;
            let base_suffix_budget = available - base_prefix_budget;

            let prefix_len = if suffix_ids.len() < base_suffix_budget {
                let extra = base_suffix_budget - suffix_ids.len();
                prefix_ids.len().min(base_prefix_budget + extra)
            } else {
                prefix_ids.len().min(base_prefix_budget)
            };

            let suffix_len = suffix_ids.len().min(available.saturating_sub(prefix_len));

            if prefix_ids.len() > prefix_len && prefix_len >= MIN_PREFIX_FOR_HEADER_PIN {
                let header_len = (prefix_len / 5).min(MAX_PINNED_HEADER_TOKENS);
                let tail_len = prefix_len - header_len;
                let tail_start = prefix_ids.len() - tail_len;
                (
                    &prefix_ids[..header_len],
                    &prefix_ids[tail_start..],
                    &suffix_ids[..suffix_len],
                )
            } else {
                let p_start = prefix_ids.len() - prefix_len;
                (&[][..], &prefix_ids[p_start..], &suffix_ids[..suffix_len])
            }
        };

    let ids = tokenizer.special_ids();
    let mut prompt = Vec::with_capacity(
        special_overhead + prefix_head.len() + prefix_tail.len() + suffix_slice.len(),
    );
    prompt.push(ids.bos);
    prompt.push(ids.fim_suffix);
    prompt.extend_from_slice(suffix_slice);
    prompt.push(ids.fim_prefix);
    prompt.extend_from_slice(prefix_head);
    prompt.extend_from_slice(prefix_tail);
    prompt.push(ids.fim_middle);

    Ok(prompt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rally_tokenizer::{TrainerConfig, train_bpe_from_files};
    use tempfile::tempdir;

    #[test]
    fn trims_outer_context_while_preserving_code_near_cursor() {
        let dir = tempdir().expect("tempdir");
        let file = dir.path().join("lib.rs");
        let sample = "pub fn compute(x: usize) -> usize { x + 1 }\n".repeat(30);
        std::fs::write(&file, &sample).expect("write");

        let tokenizer = train_bpe_from_files(
            &[file],
            &TrainerConfig {
                vocab_size: 256,
                min_frequency: 2,
                show_progress: false,
            },
        )
        .expect("train");

        let prefix = format!("{}let near_cursor = ", "let old = 1;\n".repeat(40));
        let suffix = format!(" + 42;\n{}", "let far_below = 2;\n".repeat(40));

        let prompt = build_fim_prompt_tokens(&tokenizer, &prefix, &suffix, 32).expect("build");
        assert!(prompt.len() <= 32);

        let decoded = tokenizer.decode(&prompt, false).expect("decode");
        assert!(decoded.contains("near_cursor"));
        assert!(decoded.contains("42"));
    }

    #[test]
    fn pins_file_header_imports_when_truncating_long_prefix() {
        let dir = tempdir().expect("tempdir");
        let file = dir.path().join("lib.rs");
        let sample =
            "use std::collections::HashMap;\npub fn compute(x: usize) -> usize { x + 1 }\n"
                .repeat(20);
        std::fs::write(&file, &sample).expect("write");

        let tokenizer = train_bpe_from_files(
            &[file],
            &TrainerConfig {
                vocab_size: 256,
                min_frequency: 2,
                show_progress: false,
            },
        )
        .expect("train");

        let prefix = format!(
            "use std::collections::HashMap;\n{}let near_cursor = ",
            "let filler_line = 12345;\n".repeat(80)
        );
        let suffix = ";\n";

        let prompt = build_fim_prompt_tokens(&tokenizer, &prefix, suffix, 180).expect("build");
        assert!(prompt.len() <= 180);

        let decoded = tokenizer.decode(&prompt, false).expect("decode");
        assert!(
            decoded.contains("HashMap"),
            "expected pinned header import to survive truncation, got: {decoded}"
        );
        assert!(
            decoded.contains("near_cursor"),
            "expected cursor tail to survive truncation, got: {decoded}"
        );
    }
}
