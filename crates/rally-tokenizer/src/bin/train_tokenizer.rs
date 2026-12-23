use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use rally_tokenizer::{TrainerConfig, collect_rust_files, train_bpe_from_files};

#[derive(Debug, Parser)]
#[command(
    name = "train-tokenizer",
    about = "Train a Rust-focused Byte-Level BPE tokenizer with FIM special tokens"
)]
struct Args {
    #[arg(short, long)]
    input: PathBuf,

    #[arg(short, long, default_value = "artifacts/tokenizer.json")]
    output: PathBuf,

    #[arg(long, default_value_t = 16_384)]
    vocab_size: usize,

    #[arg(long, default_value_t = 2)]
    min_frequency: u64,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let files = collect_rust_files(&args.input)?;
    println!(
        "Found {} Rust source/manifest files under {}",
        files.len(),
        args.input.display()
    );

    let config = TrainerConfig {
        vocab_size: args.vocab_size,
        min_frequency: args.min_frequency,
        show_progress: true,
    };

    let tokenizer = train_bpe_from_files(&files, &config)?;
    tokenizer.save(&args.output)?;

    println!(
        "Saved tokenizer (vocab_size={}) to {}",
        tokenizer.vocab_size(),
        args.output.display()
    );

    let probe = "pub fn parse_config(input: &str) -> Result<Config, anyhow::Error> {\n    let mut cfg = Config::default();\n    Ok(cfg)\n}\n";
    let ids = tokenizer.encode(probe, false)?;
    let bytes_per_token = probe.len() as f64 / ids.len().max(1) as f64;
    println!(
        "Probe compression: {} bytes -> {} tokens ({:.2} bytes/token)",
        probe.len(),
        ids.len(),
        bytes_per_token
    );

    Ok(())
}
