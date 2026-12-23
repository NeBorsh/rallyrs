use std::path::PathBuf;

use anyhow::Result;
use candle_core::DType;
use clap::Parser;
use rally_model::select_device;
use rally_serve::{
    CompletionEngine, CompletionMode, ProjectContextCollector,
    project_context::DEFAULT_MAX_CONTEXT_CHARS, server::serve_http,
};

#[derive(Debug, Parser)]
#[command(
    name = "rally-serve",
    about = "Run the local Rust FIM code completion server for Zed"
)]
struct Args {
    #[arg(long, default_value = ".")]
    model_dir: PathBuf,

    #[arg(long)]
    tokenizer: Option<PathBuf>,

    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 11435)]
    port: u16,

    #[arg(long, default_value_t = false)]
    bf16: bool,

    #[arg(long, default_value_t = false)]
    q8: bool,

    #[arg(long, value_enum, default_value_t = CompletionMode::Auto)]
    mode: CompletionMode,

    #[arg(long)]
    workspace_dir: Option<PathBuf>,

    #[arg(long, default_value_t = -2.5, allow_hyphen_values = true)]
    min_avg_logprob: f32,

    #[arg(long, default_value_t = false)]
    no_confidence_gate: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let device = select_device(true)?;
    let dtype = if args.bf16 && device.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };

    println!(
        "Loading rallyrs checkpoint from {} on {device:?} ({dtype:?}, q8={})...",
        args.model_dir.display(),
        args.q8
    );
    let tokenizer = args
        .tokenizer
        .unwrap_or_else(|| args.model_dir.join("tokenizer.json"));
    let engine = CompletionEngine::load(&args.model_dir, &tokenizer, device, dtype, args.q8)?;

    let collector = Some(ProjectContextCollector::new(
        args.workspace_dir.unwrap_or_else(|| PathBuf::from(".")),
        DEFAULT_MAX_CONTEXT_CHARS,
    ));
    let min_avg_logprob = (!args.no_confidence_gate).then_some(args.min_avg_logprob);
    let addr = format!("{}:{}", args.host, args.port);
    serve_http(&addr, engine, args.mode, collector, min_avg_logprob)
}
