use tokenizers::{AddedToken, Tokenizer};

pub const PAD_TOKEN: &str = "<|pad|>";
pub const BOS_TOKEN: &str = "<|bos|>";
pub const EOS_TOKEN: &str = "<|eos|>";

pub const FIM_PREFIX_TOKEN: &str = "<|fim_prefix|>";
pub const FIM_SUFFIX_TOKEN: &str = "<|fim_suffix|>";
pub const FIM_MIDDLE_TOKEN: &str = "<|fim_middle|>";

pub const REPO_NAME_TOKEN: &str = "<|repo_name|>";
pub const FILE_SEP_TOKEN: &str = "<|file_sep|>";

pub const NUM_SPECIAL_TOKENS: usize = 16;

pub const ALL_SPECIAL_TOKENS: [&str; NUM_SPECIAL_TOKENS] = [
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    FIM_PREFIX_TOKEN,
    FIM_SUFFIX_TOKEN,
    FIM_MIDDLE_TOKEN,
    REPO_NAME_TOKEN,
    FILE_SEP_TOKEN,
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
    "<|reserved_4|>",
    "<|reserved_5|>",
    "<|reserved_6|>",
    "<|reserved_7|>",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FimMode {
    Psm,
    Spm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialTokenIds {
    pub pad: u32,
    pub bos: u32,
    pub eos: u32,
    pub fim_prefix: u32,
    pub fim_suffix: u32,
    pub fim_middle: u32,
    pub repo_name: u32,
    pub file_sep: u32,
}

impl SpecialTokenIds {
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Self, String> {
        let lookup = |token: &str| -> Result<u32, String> {
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| format!("missing required special token: {token}"))
        };

        Ok(Self {
            pad: lookup(PAD_TOKEN)?,
            bos: lookup(BOS_TOKEN)?,
            eos: lookup(EOS_TOKEN)?,
            fim_prefix: lookup(FIM_PREFIX_TOKEN)?,
            fim_suffix: lookup(FIM_SUFFIX_TOKEN)?,
            fim_middle: lookup(FIM_MIDDLE_TOKEN)?,
            repo_name: lookup(REPO_NAME_TOKEN)?,
            file_sep: lookup(FILE_SEP_TOKEN)?,
        })
    }
}

pub fn special_added_tokens() -> Vec<AddedToken> {
    ALL_SPECIAL_TOKENS
        .iter()
        .map(|&token| AddedToken::from(token, true))
        .collect()
}
