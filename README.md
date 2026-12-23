<p align="center"><img src="images/rallyrs-badge.png" alt="rally.rs" width="300"></p>

# rallyrs

A small (~138M) Rust-only Fill-in-the-Middle code completion model.

Inference, tokenizer, data prep, and the local server for Zed are written in Rust (`candle` + `syn`). Pretraining runs in Python (`scripts/train_torch.py`) because Candle was way too slow on A100 — both trainers read the same `RALLYBIN` shards and use the same `safetensors` + JSON checkpoints. There's also `crates/rally-train`, the original Candle trainer, left in the workspace for reference and CPU tests.

## Model & Pipeline

- **Tokenizer (`rally-tokenizer`)** — Byte-level BPE trained on Rust code, `vocab_size = 16,384` (~2.98 bytes/token), 16 special tokens (`PAD`, `BOS`, `EOS`, `FIM_PREFIX`, `FIM_SUFFIX`, `FIM_MIDDLE`, `REPO_NAME`, `FILE_SEP`).
- **Model (`rally-model`)** — LLaMA-style decoder-only Transformer (`flagship135m`: 20 layers, `d_model = 768`, 12 Q / 4 KV heads GQA, SwiGLU, NeoX RoPE, FP32 RMSNorm, tied embeddings, KV-cache).
- **Weights** — `model.safetensors` (~277 MB in BF16) + `config.json`.
- **Server (`rally-serve`)** — local completion server (OpenAI `/v1/completions` and Ollama `/api/generate` compatible) for Zed.

## Training Benchmarks

A100 80 GB, `flagship135m`, `32,768 tok/step`:

| Trainer | Micro-batch / Accum | VRAM | Speed | MFU |
| :--- | :---: | :---: | :---: | :---: |
| `rally-train` (Candle) | 8 / 4 | 70.0 GB | 5,756 ms/step | ~1.5% |
| `scripts/train_torch.py` (PyTorch, SDPA, `torch.compile`) | 32 / 1 | 21.6 GB | 217 ms/step | ~40.2% |

Checkpoints are interchangeable between the two (tested resuming mid-run without a jump in `val_loss`).

## Layout

- `crates/rally-tokenizer` — BPE training, encoding/decoding, FIM layout
- `crates/rally-data` — `syn`-based Rust filtering, FIM formatting, `RALLYBIN` shards
- `crates/rally-model` — Transformer, KV-cache, device helpers, safetensors I/O
- `crates/rally-train` — reference Candle trainer (FP32 AdamW, checkpoints)
- `crates/rally-serve` — inference engine, sampling, context assembly, HTTP server
- `scripts/train_torch.py` — PyTorch GPU trainer (SDPA, BF16, `torch.compile`, fused AdamW)

## Quick Start

```bash
# Run workspace tests
cargo test --workspace

# Build completion server with CUDA
cargo build --release -p rally-serve --features cuda

# Train on GPU (A100 / L4 / RTX 4060)
pip install -r scripts/requirements.txt
python scripts/train_torch.py \
  --train-shard shards/train.bin \
  --val-shard shards/val.bin \
  --preset flagship135m \
  --seq-len 1024 \
  --batch-size 32 \
  --grad-accum-steps 1 \
  --total-steps 8000 \
  --warmup-steps 300 \
  --bf16 --compile \
  --output-dir checkpoints
```
