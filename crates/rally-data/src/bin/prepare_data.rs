use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use rally_data::filter::normalized_content_hash;
use rally_data::{
    FilterConfig, FilterDecision, FimConfig, RejectReason, ShardWriter, evaluate_rust_source,
    format_document_tokens,
};
use rally_tokenizer::{RallyTokenizer, collect_rust_files};
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const CHUNK_SIZE: usize = 4_096;
const PROGRESS_INTERVAL: usize = 25_000;

#[derive(Debug, Parser)]
#[command(
    name = "prepare-data",
    about = "Filter Rust code, apply FIM formatting, and pack binary train/val token shards"
)]
struct Args {
    #[arg(short, long)]
    input: PathBuf,

    #[arg(short, long, default_value = "artifacts/tokenizer.json")]
    tokenizer: PathBuf,

    #[arg(short, long, default_value = "data/shards")]
    output_dir: PathBuf,

    #[arg(long, default_value_t = 0.02)]
    val_ratio: f64,

    #[arg(long, default_value_t = 0.7)]
    fim_rate: f64,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    #[arg(short = 'j', long)]
    threads: Option<usize>,
}

enum FileOutcome {
    ReadError,
    Rejected(RejectReason),
    Accepted { hash: u64, tokens: Vec<u32> },
}

fn process_file(
    path: &Path,
    idx: usize,
    seed: u64,
    tokenizer: &RallyTokenizer,
    filter_cfg: FilterConfig,
    fim_cfg: &FimConfig,
) -> Result<FileOutcome> {
    let is_rust = path.extension().is_some_and(|ext| ext == "rs");
    let Ok(source) = std::fs::read_to_string(path) else {
        return Ok(FileOutcome::ReadError);
    };

    let file_filter_cfg = FilterConfig {
        validate_rust_syntax: is_rust && filter_cfg.validate_rust_syntax,
        ..filter_cfg
    };

    match evaluate_rust_source(&source, &file_filter_cfg) {
        FilterDecision::Accept => {}
        FilterDecision::Reject(reason) => return Ok(FileOutcome::Rejected(reason)),
    }

    let hash = normalized_content_hash(&source);
    let file_seed = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut file_rng = ChaCha8Rng::seed_from_u64(file_seed);
    let tokens = format_document_tokens(&source, tokenizer, fim_cfg, &mut file_rng)?;

    Ok(FileOutcome::Accepted { hash, tokens })
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(num_threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build_global()
            .context("failed to configure rayon thread pool")?;
    }

    let tokenizer = RallyTokenizer::from_file(&args.tokenizer)
        .with_context(|| format!("failed to load tokenizer from {}", args.tokenizer.display()))?;
    let vocab_size = tokenizer.vocab_size() as u32;

    let mut files = collect_rust_files(&args.input)?;
    let total_files = files.len();
    println!(
        "Discovered {total_files} files under {} (using {} threads)",
        args.input.display(),
        rayon::current_num_threads()
    );

    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    files.shuffle(&mut rng);

    let filter_cfg = FilterConfig::default();
    let fim_cfg = FimConfig {
        fim_rate: args.fim_rate,
        ..Default::default()
    };

    let mut train_writer = ShardWriter::create(args.output_dir.join("train.bin"), vocab_size)?;
    let mut val_writer = ShardWriter::create(args.output_dir.join("val.bin"), vocab_size)?;

    let mut seen_hashes = HashSet::new();
    let mut rejected: HashMap<RejectReason, usize> = HashMap::new();
    let mut duplicates = 0usize;
    let mut accepted = 0usize;
    let mut processed = 0usize;
    let start_time = Instant::now();

    for (chunk_idx, chunk) in files.chunks(CHUNK_SIZE).enumerate() {
        let chunk_start = chunk_idx * CHUNK_SIZE;
        let outcomes: Vec<FileOutcome> = chunk
            .par_iter()
            .enumerate()
            .map(|(offset, path)| {
                process_file(
                    path,
                    chunk_start + offset,
                    args.seed,
                    &tokenizer,
                    filter_cfg,
                    &fim_cfg,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        for (offset, outcome) in outcomes.into_iter().enumerate() {
            let idx = chunk_start + offset;
            match outcome {
                FileOutcome::ReadError => {}
                FileOutcome::Rejected(reason) => {
                    *rejected.entry(reason).or_insert(0) += 1;
                }
                FileOutcome::Accepted { hash, tokens } => {
                    if !seen_hashes.insert(hash) {
                        duplicates += 1;
                    } else {
                        let send_to_val = (idx as f64 / total_files.max(1) as f64) < args.val_ratio;
                        if send_to_val {
                            val_writer.write_tokens(&tokens)?;
                        } else {
                            train_writer.write_tokens(&tokens)?;
                        }
                        accepted += 1;
                    }
                }
            }

            processed += 1;
            if processed.is_multiple_of(PROGRESS_INTERVAL) {
                let elapsed = start_time.elapsed().as_secs_f64().max(1e-6);
                let rate = processed as f64 / elapsed;
                println!(
                    "Progress: {processed}/{total_files} files processed \
                     (accepted: {accepted}, duplicates: {duplicates}, {rate:.0} files/s)"
                );
            }
        }
    }

    let train_header = train_writer.finish()?;
    let val_header = val_writer.finish()?;

    println!(
        "Accepted files: {accepted} (duplicates skipped: {duplicates}) in {:.1}s",
        start_time.elapsed().as_secs_f64()
    );
    if !rejected.is_empty() {
        println!("Rejected breakdown: {rejected:?}");
    }
    println!(
        "Wrote train.bin ({} tokens) and val.bin ({} tokens) to {}",
        train_header.token_count,
        val_header.token_count,
        args.output_dir.display()
    );

    Ok(())
}
