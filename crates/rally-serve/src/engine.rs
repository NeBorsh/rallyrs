use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use rally_model::{ModelConfig, RallyModel};
use rally_tokenizer::RallyTokenizer;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::context::build_fim_prompt_tokens;
use crate::postprocess::{
    CompletionMode, check_early_stop, finalize_completion, resolve_effective_mode,
};
use crate::sampler::{SamplingParams, apply_repetition_penalty, sample_next_token, token_logprob};

const EARLY_CONFIDENCE_CHECK_TOKENS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Eos,
    StopSequence,
    Length,
    LowConfidence,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub prefix: String,
    pub suffix: String,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub mode: CompletionMode,
    pub sampling: SamplingParams,
    pub min_avg_logprob: Option<f32>,
}

impl Default for CompletionRequest {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            suffix: String::new(),
            max_tokens: 128,
            stop: Vec::new(),
            mode: CompletionMode::SmartBlock,
            sampling: SamplingParams::default(),
            min_avg_logprob: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub text: String,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub completion_tokens: usize,
    pub elapsed_ms: f64,
    pub finish_reason: FinishReason,
    pub avg_logprob: Option<f32>,
}

struct DecodeSession {
    effective_mode: CompletionMode,
    prompt_tokens: usize,
    cached_prefix_tokens: usize,
    start: Instant,
}

impl DecodeSession {
    fn finalize(
        &self,
        req: &CompletionRequest,
        raw_text: &str,
        completion_tokens: usize,
        finish_reason: FinishReason,
        avg_logprob: Option<f32>,
    ) -> CompletionResponse {
        if self.effective_mode != CompletionMode::Raw
            && let (Some(threshold), Some(mean_lp)) = (req.min_avg_logprob, avg_logprob)
            && mean_lp < threshold
        {
            return CompletionResponse {
                text: String::new(),
                prompt_tokens: self.prompt_tokens,
                cached_prefix_tokens: self.cached_prefix_tokens,
                completion_tokens,
                elapsed_ms: self.start.elapsed().as_secs_f64() * 1000.0,
                finish_reason: FinishReason::LowConfidence,
                avg_logprob,
            };
        }

        let text = finalize_completion(&req.prefix, raw_text, &req.suffix, self.effective_mode);
        CompletionResponse {
            text,
            prompt_tokens: self.prompt_tokens,
            cached_prefix_tokens: self.cached_prefix_tokens,
            completion_tokens,
            elapsed_ms: self.start.elapsed().as_secs_f64() * 1000.0,
            finish_reason,
            avg_logprob,
        }
    }
}

pub struct CompletionEngine {
    model: RallyModel,
    tokenizer: RallyTokenizer,
    device: Device,
    kv_cache: rally_model::KvCache,
    cached_prompt_ids: Vec<u32>,
}

impl CompletionEngine {
    pub fn from_parts(model: RallyModel, tokenizer: RallyTokenizer, device: Device) -> Self {
        let kv_cache = model.new_kv_cache();
        Self {
            model,
            tokenizer,
            device,
            kv_cache,
            cached_prompt_ids: Vec::new(),
        }
    }

    pub fn load(
        model_dir: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        device: Device,
        dtype: DType,
        quantize_q8: bool,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let config = ModelConfig::from_file(model_dir.join("config.json"))
            .context("failed to load model config.json")?;
        let tokenizer =
            RallyTokenizer::from_file(tokenizer_path).context("failed to load tokenizer.json")?;

        let weights_path = model_dir.join("model.safetensors");
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], dtype, &device)? };
        let mut model = RallyModel::new(config, vb)?;
        if quantize_q8 {
            model.quantize_q8()?;
        }

        Ok(Self::from_parts(model, tokenizer, device))
    }

    pub fn model_config(&self) -> &ModelConfig {
        self.model.config()
    }

    pub fn complete(&mut self, req: &CompletionRequest) -> Result<CompletionResponse> {
        self.complete_with_cancel(req, None)
    }

    pub fn complete_with_cancel(
        &mut self,
        req: &CompletionRequest,
        cancel: Option<(&AtomicU64, u64)>,
    ) -> Result<CompletionResponse> {
        let start = Instant::now();
        if is_cancelled(cancel) {
            return Ok(cancelled_response(0, 0, 0, start));
        }

        let (effective_mode, effective_max_tokens) =
            resolve_effective_mode(req.mode, &req.prefix, &req.suffix, req.max_tokens);
        let max_seq_len = self.model.config().max_seq_len;
        let max_gen = effective_max_tokens.min(max_seq_len.saturating_sub(8));
        let max_prompt_tokens = max_seq_len.saturating_sub(max_gen).max(8);

        let prompt_ids =
            build_fim_prompt_tokens(&self.tokenizer, &req.prefix, &req.suffix, max_prompt_tokens)?;
        let prompt_tokens = prompt_ids.len();

        let common_len = longest_common_prefix(&self.cached_prompt_ids, &prompt_ids);
        let reuse_len = common_len
            .min(prompt_tokens.saturating_sub(1))
            .min(self.kv_cache.seq_len());

        self.kv_cache.truncate(reuse_len)?;
        self.cached_prompt_ids.truncate(reuse_len);

        let delta_ids = &prompt_ids[reuse_len..];
        let prompt_tensor = Tensor::from_slice(delta_ids, (1, delta_ids.len()), &self.device)?;
        let prefill_logits = self
            .model
            .forward_with_cache(&prompt_tensor, &mut self.kv_cache)?;
        self.cached_prompt_ids.extend_from_slice(delta_ids);
        let mut last_logits = extract_last_logits(&prefill_logits)?;

        let session = DecodeSession {
            effective_mode,
            prompt_tokens,
            cached_prefix_tokens: reuse_len,
            start,
        };

        let mut rng = ChaCha8Rng::seed_from_u64(req.sampling.seed);
        let special = self.tokenizer.special_ids();
        let mut generated_ids = Vec::with_capacity(max_gen);
        let mut finish_reason = FinishReason::Length;
        let mut logprob_sum = 0.0_f32;
        let mut logprob_count = 0usize;

        for step in 0..max_gen {
            if is_cancelled(cancel) {
                return Ok(cancelled_response(
                    prompt_tokens,
                    reuse_len,
                    generated_ids.len(),
                    start,
                ));
            }

            apply_repetition_penalty(
                &mut last_logits,
                &generated_ids,
                req.sampling.repetition_penalty,
            );
            let next_id = sample_next_token(&last_logits, &req.sampling, &mut rng);

            if next_id == special.eos || next_id == special.pad {
                finish_reason = FinishReason::Eos;
                break;
            }

            let lp = token_logprob(&last_logits, next_id);
            if lp.is_finite() {
                logprob_sum += lp;
                logprob_count += 1;
            }
            generated_ids.push(next_id);

            if effective_mode != CompletionMode::Raw
                && let Some(threshold) = req.min_avg_logprob
                && logprob_count >= EARLY_CONFIDENCE_CHECK_TOKENS
            {
                let mean_lp = logprob_sum / logprob_count as f32;
                if mean_lp < threshold {
                    return Ok(CompletionResponse {
                        text: String::new(),
                        prompt_tokens,
                        cached_prefix_tokens: reuse_len,
                        completion_tokens: generated_ids.len(),
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        finish_reason: FinishReason::LowConfidence,
                        avg_logprob: Some(mean_lp),
                    });
                }
            }

            let needs_live_check = !req.stop.is_empty() || effective_mode != CompletionMode::Raw;
            if needs_live_check {
                let current_text = self.tokenizer.decode(&generated_ids, true)?;

                if let Some(cut_idx) = find_earliest_stop(&current_text, &req.stop) {
                    return Ok(session.finalize(
                        req,
                        &current_text[..cut_idx],
                        generated_ids.len(),
                        FinishReason::StopSequence,
                        mean_logprob(logprob_sum, logprob_count),
                    ));
                }

                if let Some(cut_idx) = check_early_stop(&current_text, &req.suffix, effective_mode)
                {
                    return Ok(session.finalize(
                        req,
                        &current_text[..cut_idx],
                        generated_ids.len(),
                        FinishReason::StopSequence,
                        mean_logprob(logprob_sum, logprob_count),
                    ));
                }
            }

            if step + 1 < max_gen {
                let step_tensor = Tensor::from_slice(&[next_id], (1, 1), &self.device)?;
                let step_logits = self
                    .model
                    .forward_with_cache(&step_tensor, &mut self.kv_cache)?;
                last_logits = extract_last_logits(&step_logits)?;
            }
        }

        let raw_text = self.tokenizer.decode(&generated_ids, true)?;
        Ok(session.finalize(
            req,
            &raw_text,
            generated_ids.len(),
            finish_reason,
            mean_logprob(logprob_sum, logprob_count),
        ))
    }
}

fn is_cancelled(cancel: Option<(&AtomicU64, u64)>) -> bool {
    cancel.is_some_and(|(latest, my_gen)| latest.load(Ordering::Acquire) != my_gen)
}

fn cancelled_response(
    prompt_tokens: usize,
    cached_prefix_tokens: usize,
    completion_tokens: usize,
    start: Instant,
) -> CompletionResponse {
    CompletionResponse {
        text: String::new(),
        prompt_tokens,
        cached_prefix_tokens,
        completion_tokens,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        finish_reason: FinishReason::Cancelled,
        avg_logprob: None,
    }
}

fn mean_logprob(sum: f32, count: usize) -> Option<f32> {
    (count > 0).then(|| sum / count as f32)
}

fn extract_last_logits(logits: &Tensor) -> Result<Vec<f32>> {
    let (_batch, seq_len, _vocab) = logits.dims3()?;
    let last = logits
        .narrow(1, seq_len - 1, 1)?
        .squeeze(1)?
        .squeeze(0)?
        .to_dtype(DType::F32)?;
    Ok(last.to_vec1::<f32>()?)
}

fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;
    use rally_tokenizer::{TrainerConfig, train_bpe_from_files};
    use tempfile::tempdir;

    #[test]
    fn engine_generates_fim_completion_end_to_end() -> Result<()> {
        let dir = tempdir()?;
        let file = dir.path().join("sample.rs");
        std::fs::write(
            &file,
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n".repeat(20),
        )?;

        let tokenizer = train_bpe_from_files(
            &[file],
            &TrainerConfig {
                vocab_size: 256,
                min_frequency: 2,
                show_progress: false,
            },
        )?;

        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = RallyModel::new(ModelConfig::tiny_debug(tokenizer.vocab_size()), vb)?;

        let mut engine = CompletionEngine::from_parts(model, tokenizer, device);
        let response = engine.complete(&CompletionRequest {
            prefix: "pub fn add(a: i32, b: i32) -> i32 {\n    ".into(),
            suffix: "\n}\n".into(),
            max_tokens: 12,
            mode: CompletionMode::Raw,
            ..Default::default()
        })?;

        assert!(response.prompt_tokens > 4);
        assert_eq!(response.cached_prefix_tokens, 0);
        assert!(response.completion_tokens <= 12);
        assert!(response.elapsed_ms >= 0.0);

        let second = engine.complete(&CompletionRequest {
            prefix: "pub fn add(a: i32, b: i32) -> i32 {\n    a + ".into(),
            suffix: "\n}\n".into(),
            max_tokens: 12,
            mode: CompletionMode::Raw,
            ..Default::default()
        })?;
        assert!(
            second.cached_prefix_tokens > 4,
            "expected Prefix KV-Cache reuse, got cached_prefix_tokens={}",
            second.cached_prefix_tokens
        );

        let gen_counter = AtomicU64::new(5);
        let cancelled = engine.complete_with_cancel(
            &CompletionRequest {
                prefix: "pub fn add(a: i32, b: i32) -> i32 {\n    ".into(),
                suffix: "\n}\n".into(),
                max_tokens: 12,
                mode: CompletionMode::SmartBlock,
                ..Default::default()
            },
            Some((&gen_counter, 4)),
        )?;
        assert_eq!(cancelled.finish_reason, FinishReason::Cancelled);
        assert!(cancelled.text.is_empty());

        let low_conf = engine.complete(&CompletionRequest {
            prefix: "pub fn add(a: i32, b: i32) -> i32 {\n    ".into(),
            suffix: "\n}\n".into(),
            max_tokens: 12,
            mode: CompletionMode::SmartBlock,
            min_avg_logprob: Some(-0.0001),
            ..Default::default()
        })?;
        assert_eq!(low_conf.finish_reason, FinishReason::LowConfidence);
        assert!(low_conf.text.is_empty());

        Ok(())
    }
}
