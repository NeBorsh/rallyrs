use clap::ValueEnum;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum CompletionMode {
    Raw,
    SingleLine,
    #[default]
    SmartBlock,
    Auto,
}

const AUTO_SINGLE_LINE_MAX_TOKENS: usize = 32;

pub fn resolve_effective_mode(
    mode: CompletionMode,
    prefix: &str,
    suffix: &str,
    max_tokens: usize,
) -> (CompletionMode, usize) {
    if mode != CompletionMode::Auto {
        return (mode, max_tokens);
    }

    let current_line_prefix = prefix.rsplit('\n').next().unwrap_or(prefix).trim();
    let current_line_suffix = suffix.split('\n').next().unwrap_or(suffix).trim();

    if !current_line_suffix.is_empty() {
        return (
            CompletionMode::SingleLine,
            max_tokens.min(AUTO_SINGLE_LINE_MAX_TOKENS),
        );
    }

    let block_context = current_line_prefix.is_empty()
        || current_line_prefix.ends_with('{')
        || current_line_prefix.ends_with("=>")
        || current_line_prefix.ends_with("else");

    if block_context {
        (CompletionMode::SmartBlock, max_tokens)
    } else {
        (
            CompletionMode::SingleLine,
            max_tokens.min(AUTO_SINGLE_LINE_MAX_TOKENS),
        )
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LexSummary {
    pub paren_depth: i32,
    pub bracket_depth: i32,
    pub brace_depth: i32,
    pub min_paren_depth: i32,
    pub min_bracket_depth: i32,
    pub min_brace_depth: i32,
    pub first_negative_pos: Option<usize>,
    pub first_blank_line_pos: Option<usize>,
    pub unclosed_literal_or_comment: bool,
}

impl LexSummary {
    pub fn is_balanced(&self) -> bool {
        !self.unclosed_literal_or_comment
            && self.paren_depth == 0
            && self.bracket_depth == 0
            && self.brace_depth == 0
            && self.min_paren_depth >= 0
            && self.min_bracket_depth >= 0
            && self.min_brace_depth >= 0
    }
}

pub fn scan_rust_lexical(text: &str) -> LexSummary {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    let mut summary = LexSummary::default();
    let mut seen_code = false;
    let mut in_line_comment = false;
    let mut block_comment_depth: usize = 0;
    let mut in_string = false;
    let mut raw_string_hashes: Option<usize> = None;

    while i < len {
        let b = bytes[i];

        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
                if seen_code
                    && summary.first_blank_line_pos.is_none()
                    && let Some(blank_pos) = detect_blank_line_at(bytes, i)
                {
                    summary.first_blank_line_pos = Some(blank_pos);
                }
            }
            i += 1;
            continue;
        }

        if block_comment_depth > 0 {
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                block_comment_depth += 1;
                i += 2;
            } else if b == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                block_comment_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        if in_string {
            if b == b'\\' {
                i += 2;
            } else if b == b'"' {
                in_string = false;
                i += 1;
            } else {
                i += 1;
            }
            continue;
        }

        if let Some(hashes) = raw_string_hashes {
            if b == b'"' && has_n_hashes(bytes, i + 1, hashes) {
                raw_string_hashes = None;
                i += 1 + hashes;
            } else {
                i += 1;
            }
            continue;
        }

        if !b.is_ascii_whitespace() {
            seen_code = true;
        }

        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            in_line_comment = true;
            i += 2;
            continue;
        }

        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            block_comment_depth = 1;
            i += 2;
            continue;
        }

        let at_word_boundary = i == 0 || !is_ident_byte(bytes[i - 1]);
        if at_word_boundary
            && (b == b'r' || ((b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'r'))
            && let Some((hashes, after_quote)) = parse_raw_string_start(bytes, i)
        {
            raw_string_hashes = Some(hashes);
            i = after_quote;
            continue;
        }

        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }

        if b == b'\'' {
            if let Some(after_char) = skip_char_literal(bytes, i) {
                i = after_char;
                continue;
            }
            i += 1;
            continue;
        }

        if b == b'\n'
            && seen_code
            && summary.first_blank_line_pos.is_none()
            && let Some(blank_pos) = detect_blank_line_at(bytes, i)
        {
            summary.first_blank_line_pos = Some(blank_pos);
        }

        match b {
            b'(' => summary.paren_depth += 1,
            b')' => {
                summary.paren_depth -= 1;
                if summary.paren_depth < summary.min_paren_depth {
                    summary.min_paren_depth = summary.paren_depth;
                }
                if summary.paren_depth < 0 && summary.first_negative_pos.is_none() {
                    summary.first_negative_pos = Some(i);
                }
            }
            b'[' => summary.bracket_depth += 1,
            b']' => {
                summary.bracket_depth -= 1;
                if summary.bracket_depth < summary.min_bracket_depth {
                    summary.min_bracket_depth = summary.bracket_depth;
                }
                if summary.bracket_depth < 0 && summary.first_negative_pos.is_none() {
                    summary.first_negative_pos = Some(i);
                }
            }
            b'{' => summary.brace_depth += 1,
            b'}' => {
                summary.brace_depth -= 1;
                if summary.brace_depth < summary.min_brace_depth {
                    summary.min_brace_depth = summary.brace_depth;
                }
                if summary.brace_depth < 0 && summary.first_negative_pos.is_none() {
                    summary.first_negative_pos = Some(i);
                }
            }
            _ => {}
        }

        i += 1;
    }

    summary.unclosed_literal_or_comment =
        in_string || raw_string_hashes.is_some() || block_comment_depth > 0;
    summary
}

pub fn check_early_stop(text: &str, suffix: &str, mode: CompletionMode) -> Option<usize> {
    match mode {
        CompletionMode::Raw => None,
        CompletionMode::SingleLine => {
            if let Some(loop_pos) = find_repetition_loop(text) {
                return Some(loop_pos);
            }
            if let Some(boundary_pos) = find_suffix_boundary_stop(text, suffix) {
                return Some(boundary_pos);
            }
            let first_non_ws = text.find(|c: char| !c.is_whitespace())?;
            text[first_non_ws..]
                .find('\n')
                .map(|rel| first_non_ws + rel)
        }
        CompletionMode::SmartBlock | CompletionMode::Auto => {
            let scan = scan_rust_lexical(text);

            if let Some(neg_pos) = scan.first_negative_pos {
                return Some(neg_pos);
            }

            if let Some(blank_pos) = scan.first_blank_line_pos {
                return Some(blank_pos);
            }

            if let Some(boundary_pos) = find_suffix_boundary_stop(text, suffix) {
                return Some(boundary_pos);
            }

            if let Some(dup_pos) = find_suffix_line_duplication(text, suffix) {
                return Some(dup_pos);
            }

            if let Some(loop_pos) = find_repetition_loop(text) {
                return Some(loop_pos);
            }

            None
        }
    }
}

pub fn finalize_completion(
    prefix: &str,
    raw_completion: &str,
    suffix: &str,
    mode: CompletionMode,
) -> String {
    if mode == CompletionMode::Raw {
        return raw_completion.to_string();
    }

    let cut = match check_early_stop(raw_completion, suffix, mode) {
        Some(idx) => &raw_completion[..idx],
        None => raw_completion,
    };

    let deduped = trim_suffix_overlap(cut, suffix).trim_end();
    if deduped.trim().is_empty() {
        return String::new();
    }

    validate_and_trim_with_syn(prefix, deduped, suffix).unwrap_or_default()
}

pub fn trim_suffix_overlap<'a>(completion: &'a str, suffix: &str) -> &'a str {
    let mut trimmed = completion.trim_end_matches(['\r', '\n']);

    let suffix_lines: Vec<&str> = suffix
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();

    if !suffix_lines.is_empty() {
        while let Some((head, last_line)) = split_last_line(trimmed) {
            let last_trimmed = last_line.trim();
            if last_trimmed.is_empty() {
                trimmed = head;
                continue;
            }
            if suffix_lines.first().copied() == Some(last_trimmed) {
                trimmed = head.trim_end_matches(['\r', '\n']);
                continue;
            }
            break;
        }
    }

    let suffix_trimmed_start = suffix.trim_start_matches([' ', '\t']);
    if !suffix_trimmed_start.is_empty() && !trimmed.is_empty() {
        let max_overlap = trimmed.len().min(suffix_trimmed_start.len());
        for overlap in (1..=max_overlap).rev() {
            if !trimmed.is_char_boundary(trimmed.len() - overlap)
                || !suffix_trimmed_start.is_char_boundary(overlap)
            {
                continue;
            }
            let tail = &trimmed[trimmed.len() - overlap..];
            if tail == &suffix_trimmed_start[..overlap] {
                let is_punct_or_delim = tail
                    .chars()
                    .all(|c| matches!(c, ')' | ']' | '}' | ';' | ',' | '.'));
                if is_punct_or_delim || overlap >= 3 {
                    trimmed = &trimmed[..trimmed.len() - overlap];
                    break;
                }
            }
        }
    }

    trimmed
}

fn validate_and_trim_with_syn(prefix: &str, completion: &str, suffix: &str) -> Option<String> {
    let candidates = line_backtrack_candidates(completion);

    for cand in &candidates {
        let full = format!("{prefix}{cand}{suffix}");
        if syn::parse_file(&full).is_ok() {
            return Some((*cand).to_string());
        }
    }

    if syn::parse_file(&format!("{prefix}{suffix}")).is_ok() {
        return None;
    }

    let current_line_prefix = prefix.rsplit('\n').next().unwrap_or(prefix);
    let current_line_suffix = suffix.split('\n').next().unwrap_or(suffix);

    for cand in &candidates {
        let scan = scan_rust_lexical(cand);
        if scan.unclosed_literal_or_comment {
            continue;
        }
        let line_combined = format!("{current_line_prefix}{cand}{current_line_suffix}");
        if scan_rust_lexical(&line_combined).is_balanced() || scan.is_balanced() {
            return Some((*cand).to_string());
        }
    }

    None
}

fn line_backtrack_candidates(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut current = text.trim_end();
    while !current.trim().is_empty() {
        out.push(current);
        match current.rfind('\n') {
            Some(idx) => current = current[..idx].trim_end(),
            None => break,
        }
    }
    out
}

fn find_repetition_loop(text: &str) -> Option<usize> {
    let mut seen_lines: Vec<&str> = Vec::new();
    let mut offset = 0usize;
    for raw_line in text.split_inclusive('\n') {
        let trimmed = raw_line.trim();
        if trimmed.len() >= 6 && raw_line.ends_with('\n') {
            if seen_lines.contains(&trimmed) {
                return Some(offset);
            }
            seen_lines.push(trimmed);
        }
        offset += raw_line.len();
    }

    let bytes = text.as_bytes();
    let len = bytes.len();
    let max_unit = (len / 3).min(32);
    for unit_len in 3..=max_unit {
        let start3 = len - unit_len;
        let start2 = start3 - unit_len;
        let start1 = start2 - unit_len;
        if !text.is_char_boundary(start1)
            || !text.is_char_boundary(start2)
            || !text.is_char_boundary(start3)
        {
            continue;
        }
        let chunk = &bytes[start3..];
        if chunk.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        if bytes[start1..start2] == *chunk && bytes[start2..start3] == *chunk {
            return Some(start2);
        }
    }

    None
}

fn find_suffix_boundary_stop(text: &str, suffix: &str) -> Option<usize> {
    let suffix_line = suffix
        .split('\n')
        .next()
        .unwrap_or(suffix)
        .trim_start_matches([' ', '\t']);
    if suffix_line.is_empty() || text.trim().is_empty() {
        return None;
    }

    let first_char = suffix_line.chars().next()?;
    if !matches!(first_char, ';' | ',' | ')' | ']' | '}') {
        return None;
    }

    if matches!(first_char, ')' | ']' | '}') {
        return scan_rust_lexical(text).first_negative_pos;
    }

    if text.ends_with(first_char) {
        let cut = text.len() - first_char.len_utf8();
        if text[..cut].trim().is_empty() {
            return None;
        }
        if scan_rust_lexical(&text[..cut]).is_balanced() {
            return Some(cut);
        }
    }

    None
}

fn find_suffix_line_duplication(text: &str, suffix: &str) -> Option<usize> {
    let target = suffix.lines().map(str::trim).find(|l| !l.is_empty())?;
    if target.len() < 3 {
        return None;
    }

    let mut offset = 0;
    for (line_idx, raw_line) in text.split_inclusive('\n').enumerate() {
        if line_idx > 0 && raw_line.trim() == target {
            return Some(offset);
        }
        offset += raw_line.len();
    }
    None
}

fn split_last_line(text: &str) -> Option<(&str, &str)> {
    if text.is_empty() {
        return None;
    }
    match text.rfind('\n') {
        Some(idx) => Some((&text[..idx], &text[idx + 1..])),
        None => Some(("", text)),
    }
}

fn detect_blank_line_at(bytes: &[u8], newline_idx: usize) -> Option<usize> {
    let mut j = newline_idx + 1;
    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'\n' {
        Some(newline_idx)
    } else {
        None
    }
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_n_hashes(bytes: &[u8], start: usize, n: usize) -> bool {
    start + n <= bytes.len() && bytes[start..start + n].iter().all(|&b| b == b'#')
}

fn parse_raw_string_start(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    let mut j = if bytes[start] == b'b' || bytes[start] == b'c' {
        start + 2
    } else {
        start + 1
    };
    let mut hashes = 0;
    while j < bytes.len() && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'"' {
        Some((hashes, j + 1))
    } else {
        None
    }
}

fn skip_char_literal(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    if start + 2 >= len {
        return None;
    }
    if bytes[start + 1] == b'\\' {
        let search_end = (start + 12).min(len);
        let mut j = start + 3;
        while j < search_end {
            if bytes[j] == b'\'' {
                return Some(j + 1);
            }
            if bytes[j] == b'\n' {
                return None;
            }
            j += 1;
        }
        return None;
    }
    let rest = std::str::from_utf8(&bytes[start + 1..]).ok()?;
    let ch = rest.chars().next()?;
    if ch == '\n' || ch == '\'' {
        return None;
    }
    let after_ch = start + 1 + ch.len_utf8();
    if after_ch < len && bytes[after_ch] == b'\'' {
        Some(after_ch + 1)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_scanner_ignores_strings_comments_and_lifetimes() {
        let code = r##"fn foo<'a>(s: &'a str) -> &'a str {
            let a = "}}}";
            let b = r#"((("#;
            let c = '}';
            // }}}
            /* /* }}} */ */
            s
        }"##;
        let scan = scan_rust_lexical(code);
        assert!(scan.is_balanced(), "expected balanced scan, got {scan:?}");
    }

    #[test]
    fn smart_block_stops_at_outer_closing_brace_and_blank_line() {
        let raw = ".map(|i| i.abs())\n        .collect()\n}\n\nfn main() {\n";
        let cut = check_early_stop(raw, "\n}\n", CompletionMode::SmartBlock);
        assert_eq!(cut, Some(raw.find('}').unwrap()));
    }

    #[test]
    fn suffix_dedup_strips_repeated_return_line() {
        let prefix = "use std::fs;\nuse std::path::Path;\nfn read(p: &Path) -> Result<String, std::io::Error> {\n    let content = ";
        let raw = "fs::read_to_string(p)?;\n    Ok(content)\n}\n\nfn other() {}";
        let suffix = "\n    Ok(content)\n}\n";

        let out = finalize_completion(prefix, raw, suffix, CompletionMode::SmartBlock);
        assert_eq!(out, "fs::read_to_string(p)?;");
    }

    #[test]
    fn syn_backtracks_broken_trailing_line() {
        let prefix = "fn sum(nums: &[i32]) -> i32 {\n    let mut total = 0;\n    ";
        let raw = "for &n in nums {\n        total += n;\n    }\n    let broken = foo(";
        let suffix = "\n    total\n}\n";

        let out = finalize_completion(prefix, raw, suffix, CompletionMode::SmartBlock);
        assert_eq!(out, "for &n in nums {\n        total += n;\n    }");
    }

    #[test]
    fn rejects_invalid_completion_when_file_was_otherwise_valid() {
        let prefix = "fn ok() -> i32 {\n    ";
        let raw = "1 + ((";
        let suffix = "\n}\n";

        let out = finalize_completion(prefix, raw, suffix, CompletionMode::SmartBlock);
        assert!(out.is_empty(), "expected empty rejection, got {out:?}");
    }

    #[test]
    fn dirty_file_fallback_allows_clean_completion() {
        let prefix = "fn broken_above( {\nfn read(p: &str) -> String {\n    let s = ";
        let raw = "String::from(p);\n    s\n}\n\nfn main() {}";
        let suffix = "\n    s\n}\n";

        let out = finalize_completion(prefix, raw, suffix, CompletionMode::SmartBlock);
        assert_eq!(out, "String::from(p);");
    }

    #[test]
    fn single_line_mode_cuts_cleanly_at_first_newline() {
        let prefix = "fn add(a: i32, b: i32) -> i32 {\n    ";
        let raw = "a + b\n}\nfn extra() {}";
        let suffix = "\n}\n";

        let out = finalize_completion(prefix, raw, suffix, CompletionMode::SingleLine);
        assert_eq!(out, "a + b");
    }

    #[test]
    fn repetition_loop_kills_inline_and_multiline_loops() {
        let inline = "let path = \"resource/resource/resource/";
        assert_eq!(
            find_repetition_loop(inline),
            Some("let path = \"resource/".len())
        );

        let multiline = "let mut s = String::new();\nreader.read_to_string(&mut s)?;\nlet mut s = String::new();\n";
        assert_eq!(
            find_repetition_loop(multiline),
            Some("let mut s = String::new();\nreader.read_to_string(&mut s)?;\n".len())
        );
    }

    #[test]
    fn auto_mode_picks_single_line_mid_expression_and_smart_block_on_new_block() {
        assert_eq!(
            resolve_effective_mode(CompletionMode::Auto, "let x = foo.", "", 128),
            (CompletionMode::SingleLine, 32)
        );
        assert_eq!(
            resolve_effective_mode(CompletionMode::Auto, "foo(a, ", ");\n", 128),
            (CompletionMode::SingleLine, 32)
        );
        assert_eq!(
            resolve_effective_mode(CompletionMode::Auto, "fn main() {\n    ", "\n}\n", 128),
            (CompletionMode::SmartBlock, 128)
        );
        assert_eq!(
            resolve_effective_mode(
                CompletionMode::Auto,
                "match x {\n    Some(v) =>",
                "\n}\n",
                128
            ),
            (CompletionMode::SmartBlock, 128)
        );
    }

    #[test]
    fn early_stop_cuts_at_suffix_semicolon_and_closing_paren() {
        assert_eq!(
            check_early_stop("bar(1, 2);", ";\n", CompletionMode::SingleLine),
            Some("bar(1, 2)".len())
        );
        assert_eq!(
            check_early_stop("arg1, arg2)", ");\n", CompletionMode::SingleLine),
            Some("arg1, arg2".len())
        );
        assert_eq!(
            check_early_stop("foo(bar)", ");\n", CompletionMode::SingleLine),
            None
        );
    }
}
