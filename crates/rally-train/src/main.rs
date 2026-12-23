use std::path::PathBuf;

use anyhow::Result;
use candle_core::DType;
use candle_nn::{VarBuilder, VarMap};
use clap::{Parser, ValueEnum};
use rally_data::{ShardReader, TokenDataset};
use rally_model::{ModelConfig, RallyModel, select_device};
use rally_train::{AdamWConfig, TrainConfig, Trainer, TrainerState};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ModelPreset {
    Tiny,
    Small30m,
    Flagship135m,
}

#[derive(Debug, Parser)]
#[command(
    name = "rally-train",
    about = "Train a Rust FIM Transformer model with Candle"
)]
struct Args {
    #[arg(long)]
    train_shard: PathBuf,

    #[arg(long)]
    val_shard: Option<PathBuf>,

    #[arg(long, value_enum, default_value_t = ModelPreset::Tiny)]
    preset: ModelPreset,

    #[arg(long, default_value_t = 512)]
    seq_len: usize,

    #[arg(long, default_value_t = 4)]
    batch_size: usize,

    #[arg(long, default_value_t = 4)]
    grad_accum_steps: usize,

    #[arg(long, default_value_t = 2_000)]
    total_steps: usize,

    #[arg(long, default_value_t = 100)]
    warmup_steps: usize,

    #[arg(long, default_value_t = 6e-4)]
    max_lr: f64,

    #[arg(long, default_value_t = 6e-5)]
    min_lr: f64,

    #[arg(long, default_value = "checkpoints")]
    output_dir: PathBuf,

    #[arg(long)]
    resume: Option<PathBuf>,

    #[arg(long, default_value_t = 10)]
    log_interval: usize,

    #[arg(long, default_value_t = 250)]
    eval_interval: usize,

    #[arg(long, default_value_t = 500)]
    checkpoint_interval: usize,

    #[arg(long, default_value_t = false)]
    bf16: bool,

    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let device = select_device(true)?;
    let dtype = if args.bf16 && device.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };

    let train_shard = ShardReader::open(&args.train_shard)?;
    let vocab_size = train_shard.header().vocab_size as usize;

    let model_config = match args.preset {
        ModelPreset::Tiny => ModelConfig::tiny_debug(vocab_size),
        ModelPreset::Small30m => ModelConfig {
            vocab_size,
            ..ModelConfig::rally_30m()
        },
        ModelPreset::Flagship135m => ModelConfig {
            vocab_size,
            ..ModelConfig::rally_135m()
        },
    };

    println!(
        "Initializing rally-train on {device:?} ({dtype:?}) | preset={:?} | params={:.2}M",
        args.preset,
        model_config.estimated_params() as f64 / 1e6
    );

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, dtype, &device);
    let model = RallyModel::new(model_config, vb)?;

    let mut train_data = TokenDataset::new(train_shard, args.seq_len, args.seed);
    let mut val_data = match &args.val_shard {
        Some(path) => Some(TokenDataset::new(
            ShardReader::open(path)?,
            args.seq_len,
            args.seed + 1,
        )),
        None => None,
    };

    let train_config = TrainConfig {
        total_steps: args.total_steps,
        warmup_steps: args.warmup_steps,
        max_lr: args.max_lr,
        min_lr: args.min_lr,
        batch_size: args.batch_size,
        grad_accum_steps: args.grad_accum_steps,
        log_interval: args.log_interval,
        eval_interval: args.eval_interval,
        checkpoint_interval: args.checkpoint_interval,
        output_dir: args.output_dir,
        adamw: AdamWConfig::default(),
        ..Default::default()
    };

    let mut trainer = Trainer::new(model, varmap, train_config, TrainerState::default(), device)?;
    if let Some(ckpt_dir) = &args.resume {
        trainer.resume_from(ckpt_dir)?;
        println!(
            "Resumed checkpoint from {} at step {} ({} tokens)",
            ckpt_dir.display(),
            trainer.state().step,
            trainer.state().tokens_seen
        );
    }

    trainer.run(&mut train_data, val_data.as_mut())
}
