#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint

SHARD_MAGIC = b"RALLYBIN"
SHARD_VERSION = 1
HEADER_SIZE = 24


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    max_seq_len: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @classmethod
    def from_file(cls, path: Path) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_preset(cls, preset: str, vocab_size: int) -> "ModelConfig":
        if preset == "tiny":
            return cls(vocab_size, 128, 4, 4, 2, 384, 512, 10_000.0, 1e-6, True)
        if preset == "small30m":
            return cls(vocab_size, 384, 12, 6, 2, 1_024, 2_048, 100_000.0, 1e-6, True)
        if preset == "flagship135m":
            return cls(vocab_size, 768, 20, 12, 4, 2_048, 4_096, 100_000.0, 1e-6, True)
        raise ValueError(f"Unknown preset: {preset}")


class TokenShardDataset:
    def __init__(self, path: Path, seq_len: int, seed: int) -> None:
        with open(path, "rb") as f:
            header = f.read(HEADER_SIZE)
        if len(header) < HEADER_SIZE or header[:8] != SHARD_MAGIC:
            raise ValueError(f"Invalid shard magic in {path}")
        version, vocab_size, token_count = struct.unpack("<IIQ", header[8:24])
        if version != SHARD_VERSION:
            raise ValueError(f"Unsupported shard version {version} in {path}")

        self.vocab_size = int(vocab_size)
        self.token_count = int(token_count)
        self.seq_len = seq_len
        self.tokens = np.memmap(path, dtype="<u4", mode="r", offset=HEADER_SIZE, shape=(token_count,))
        self.rng = np.random.default_rng(seed)
        self.max_start = self.token_count - seq_len - 1
        if self.max_start < 0:
            raise ValueError(f"Shard {path} ({token_count} tokens) too small for seq_len={seq_len}")

    def next_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, self.max_start + 1, size=batch_size)
        offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        idx = starts[:, None] + offsets
        chunk = np.asarray(self.tokens[idx], dtype=np.int64)
        t = torch.from_numpy(chunk)
        if device.type == "cuda":
            t = t.pin_memory()
        x = t[:, :-1].to(device, non_blocking=True)
        y = t[:, 1:].to(device, non_blocking=True)
        return x, y


class RmsNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(orig_dtype) * self.weight.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float) -> None:
        super().__init__()
        half_dim = head_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half_dim, dtype=torch.float64) * 2.0 / head_dim))
        positions = torch.arange(0, max_seq_len, dtype=torch.float64)
        freqs = torch.outer(positions, inv_freq).float()
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(2)
        half = x.size(-1) // 2
        cos = self.cos[:seq_len].to(x.dtype).view(1, 1, seq_len, half)
        sin = self.sin[:seq_len].to(x.dtype).view(1, 1, seq_len, half)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        kv_dim = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = rope.apply(q)
        k = rope.apply(k)

        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(bsz, self.num_kv_heads, self.n_rep, seq_len, self.head_dim)
            k = k.reshape(bsz, self.num_heads, seq_len, self.head_dim)
            v = v.unsqueeze(2).expand(bsz, self.num_kv_heads, self.n_rep, seq_len, self.head_dim)
            v = v.reshape(bsz, self.num_heads, seq_len, self.head_dim)

        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
        return self.o_proj(context)


class SwiGluMlp(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_norm = RmsNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config)
        self.post_attn_norm = RmsNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGluMlp(config)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        x = x + self.self_attn(self.input_norm(x), rope)
        x = x + self.mlp(self.post_attn_norm(x))
        return x


class RallyModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = RmsNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head: Optional[nn.Linear] = (
            None if config.tie_word_embeddings else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * self.config.num_layers)
        for name, param in self.named_parameters():
            if name.endswith("norm.weight"):
                nn.init.ones_(param)
            elif name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)
            else:
                nn.init.normal_(param, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        use_grad_checkpoint: bool = False,
    ) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            if use_grad_checkpoint and self.training:
                hidden = grad_checkpoint(layer, hidden, self.rope, use_reentrant=False)
            else:
                hidden = layer(hidden, self.rope)
        hidden = self.final_norm(hidden)
        if self.lm_head is not None:
            logits = self.lm_head(hidden)
        else:
            logits = F.linear(hidden, self.embed_tokens.weight)

        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))


def cosine_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * ((step + 1) / warmup_steps)
    if step >= total_steps or total_steps <= warmup_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def load_model_weights(ckpt_dir: Path, raw_model: RallyModel, device: torch.device) -> None:
    weights = load_file(str(ckpt_dir / "model.safetensors"), device=str(device))
    missing, unexpected = raw_model.load_state_dict(
        {k: v.to(dtype=torch.float32) for k, v in weights.items()}, strict=True
    )
    if missing or unexpected:
        raise RuntimeError(f"Weight mismatch: missing={missing}, unexpected={unexpected}")


def save_checkpoint(
    ckpt_dir: Path,
    raw_model: RallyModel,
    optimizer: torch.optim.AdamW,
    state: dict,
    save_bf16: bool,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_dtype = torch.bfloat16 if save_bf16 else torch.float32

    weights = {
        name: param.detach().to(dtype=save_dtype, device="cpu").contiguous()
        for name, param in raw_model.named_parameters()
    }
    save_file(weights, str(ckpt_dir / "model.safetensors"))

    opt_tensors = {}
    for name, param in raw_model.named_parameters():
        p_state = optimizer.state.get(param)
        if p_state and "exp_avg" in p_state and "exp_avg_sq" in p_state:
            opt_tensors[f"m.{name}"] = p_state["exp_avg"].detach().to(dtype=torch.float32, device="cpu").contiguous()
            opt_tensors[f"v.{name}"] = p_state["exp_avg_sq"].detach().to(dtype=torch.float32, device="cpu").contiguous()
    if opt_tensors:
        save_file(opt_tensors, str(ckpt_dir / "optimizer.safetensors"))

    raw_model.config.save(ckpt_dir / "config.json")
    with open(ckpt_dir / "trainer_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def load_checkpoint(
    ckpt_dir: Path,
    raw_model: RallyModel,
    optimizer: torch.optim.AdamW,
    device: torch.device,
) -> dict:
    load_model_weights(ckpt_dir, raw_model, device)

    with open(ckpt_dir / "trainer_state.json", "r", encoding="utf-8") as f:
        state = json.load(f)

    opt_path = ckpt_dir / "optimizer.safetensors"
    if opt_path.exists():
        opt_tensors = load_file(str(opt_path), device=str(device))
        step_val = float(state["step"])
        loaded_count = 0
        for name, param in raw_model.named_parameters():
            m_key, v_key = f"m.{name}", f"v.{name}"
            if m_key in opt_tensors and v_key in opt_tensors:
                optimizer.state[param] = {
                    "step": torch.tensor(step_val, dtype=torch.float32, device=device),
                    "exp_avg": opt_tensors[m_key].to(device=device, dtype=torch.float32),
                    "exp_avg_sq": opt_tensors[v_key].to(device=device, dtype=torch.float32),
                }
                loaded_count += 1
        print(f"Loaded FP32 AdamW moments for {loaded_count} parameters from {opt_path}")

    return state


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_data: TokenShardDataset,
    batch_size: int,
    num_batches: int,
    device: torch.device,
    use_bf16: bool,
) -> float:
    model.eval()
    total = 0.0
    for _ in range(num_batches):
        x, y = val_data.next_batch(batch_size, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(x, y)
        total += loss.item()
    model.train()
    return total / max(1, num_batches)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast PyTorch trainer for rallyrs")
    parser.add_argument("--train-shard", type=Path, required=True)
    parser.add_argument("--val-shard", type=Path, default=None)
    parser.add_argument("--preset", type=str, default="flagship135m")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--total-steps", type=int, default=8000)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Resume full training state (weights + optimizer + step)")
    parser.add_argument("--init-from", type=Path, default=None, help="Warm-start model weights only with fresh optimizer & LR schedule")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = args.bf16 and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    train_data = TokenShardDataset(args.train_shard, args.seq_len, args.seed)
    val_data = TokenShardDataset(args.val_shard, args.seq_len, args.seed + 1) if args.val_shard else None

    cfg_source = args.resume or args.init_from
    if cfg_source and (cfg_source / "config.json").exists():
        config = ModelConfig.from_file(cfg_source / "config.json")
    else:
        config = ModelConfig.from_preset(args.preset, train_data.vocab_size)

    raw_model = RallyModel(config).to(device=device, dtype=torch.float32)
    num_params = sum(p.numel() for p in raw_model.parameters())
    print(
        f"Initializing rally-train (PyTorch) on {device} (bf16={use_bf16}, compile={args.compile}) "
        f"| params={num_params / 1e6:.2f}M | effective_batch={args.batch_size * args.grad_accum_steps * args.seq_len} tok/step",
        flush=True,
    )

    decay_params = [p for p in raw_model.parameters() if p.dim() >= 2]
    nodecay_params = [p for p in raw_model.parameters() if p.dim() < 2]
    use_fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.max_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=use_fused,
    )

    state = {"step": 0, "tokens_seen": 0, "best_val_loss": None}
    if args.resume:
        state = load_checkpoint(args.resume, raw_model, optimizer, device)
        print(
            f"Resumed checkpoint from {args.resume} at step {state['step']} ({state['tokens_seen']} tokens)",
            flush=True,
        )
    elif args.init_from:
        load_model_weights(args.init_from, raw_model, device)
        print(f"Warm-started model weights from {args.init_from} (fresh optimizer & schedule)", flush=True)

    model: nn.Module = torch.compile(raw_model) if args.compile else raw_model

    if args.resume and val_data is not None:
        init_val = evaluate(raw_model, val_data, min(args.batch_size, 8), args.eval_batches, device, use_bf16)
        print(f"  [verify-resume] step {state['step']} | val_loss {init_val:.4f}", flush=True)

    start_time = time.perf_counter()
    accum = max(1, args.grad_accum_steps)
    tokens_per_micro = args.batch_size * args.seq_len

    while state["step"] < args.total_steps:
        step_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(accum):
            x, y = train_data.next_batch(args.batch_size, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(x, y, args.grad_checkpointing) / accum
            loss.backward()
            step_loss += loss.item()
            state["tokens_seen"] += tokens_per_micro

        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.max_grad_norm).item()
        lr = cosine_lr(state["step"], args.warmup_steps, args.total_steps, args.max_lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        state["step"] += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        step_ms = (time.perf_counter() - step_t0) * 1000.0
        step = state["step"]

        if step == 1 or step % max(1, args.log_interval) == 0:
            print(
                f"step {step:>6}/{args.total_steps} | loss {step_loss:.4f} | grad_norm {grad_norm:.3f} "
                f"| lr {lr:.2e} | tokens {state['tokens_seen']} | {step_ms:.1f} ms/step",
                flush=True,
            )

        if args.eval_interval > 0 and step % args.eval_interval == 0 and val_data is not None:
            val_loss = evaluate(raw_model, val_data, min(args.batch_size, 8), args.eval_batches, device, use_bf16)
            print(f"  [eval] step {step} | val_loss {val_loss:.4f}", flush=True)
            if state["best_val_loss"] is None or val_loss < state["best_val_loss"]:
                state["best_val_loss"] = val_loss
                save_checkpoint(args.output_dir / "best", raw_model, optimizer, state, use_bf16)

        if args.checkpoint_interval > 0 and step % args.checkpoint_interval == 0:
            ckpt_dir = args.output_dir / f"step-{step:06d}"
            save_checkpoint(ckpt_dir, raw_model, optimizer, state, use_bf16)
            save_checkpoint(args.output_dir / "latest", raw_model, optimizer, state, use_bf16)
            print(f"  [ckpt] saved {ckpt_dir}", flush=True)

    save_checkpoint(args.output_dir / "latest", raw_model, optimizer, state, use_bf16)
    elapsed = time.perf_counter() - start_time
    print(f"Training finished at step {state['step']} ({state['tokens_seen']} tokens) in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
