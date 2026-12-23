use std::collections::VecDeque;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::engine::{CompletionEngine, CompletionRequest, CompletionResponse, FinishReason};
use crate::postprocess::CompletionMode;
use crate::project_context::ProjectContextCollector;
use crate::sampler::SamplingParams;

const RESPONSE_CACHE_CAPACITY: usize = 64;

struct ServerState {
    engine: CompletionEngine,
    collector: Option<ProjectContextCollector>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CacheKey {
    prefix_hash: u64,
    suffix_hash: u64,
    prefix_len: usize,
    suffix_len: usize,
    mode: CompletionMode,
    max_tokens: usize,
}

impl CacheKey {
    fn new(prefix: &str, suffix: &str, mode: CompletionMode, max_tokens: usize) -> Self {
        Self {
            prefix_hash: hash_str(prefix),
            suffix_hash: hash_str(suffix),
            prefix_len: prefix.len(),
            suffix_len: suffix.len(),
            mode,
            max_tokens,
        }
    }
}

struct ResponseCache {
    entries: VecDeque<(CacheKey, CompletionResponse)>,
    capacity: usize,
}

impl ResponseCache {
    fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    fn get(&mut self, key: &CacheKey) -> Option<CompletionResponse> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let (k, mut resp) = self.entries.remove(pos)?;
        self.entries.push_back((k, resp.clone()));
        resp.elapsed_ms = 0.0;
        Some(resp)
    }

    fn insert(&mut self, key: CacheKey, resp: CompletionResponse) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((key, resp));
    }
}

fn hash_str(s: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    s.hash(&mut hasher);
    hasher.finish()
}

struct SharedServer {
    state: Mutex<ServerState>,
    cache: Mutex<ResponseCache>,
    latest_generation: AtomicU64,
    default_mode: CompletionMode,
    min_avg_logprob: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct OpenAiCompletionReq {
    #[serde(default = "default_model_name")]
    model: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    suffix: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default)]
    stop: Vec<String>,
    #[serde(default)]
    mode: Option<CompletionMode>,
}

#[derive(Debug, Serialize)]
struct OpenAiCompletionResp {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<OpenAiChoice>,
    usage: OpenAiUsage,
}

#[derive(Debug, Serialize)]
struct OpenAiChoice {
    text: String,
    index: usize,
    finish_reason: FinishReason,
}

#[derive(Debug, Serialize)]
struct OpenAiUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateReq {
    #[serde(default = "default_model_name")]
    model: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    suffix: String,
    #[serde(default)]
    options: OllamaOptions,
    #[serde(default)]
    mode: Option<CompletionMode>,
}

#[derive(Debug, Default, Deserialize)]
struct OllamaOptions {
    num_predict: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    stop: Option<Vec<String>>,
}

#[derive(Debug, Serialize)]
struct OllamaGenerateResp {
    model: String,
    response: String,
    done: bool,
    prompt_eval_count: usize,
    eval_count: usize,
}

#[derive(Debug, Serialize)]
struct HealthResp {
    status: &'static str,
    model: &'static str,
    vocab_size: usize,
    estimated_params: usize,
    max_seq_len: usize,
}

fn default_max_tokens() -> usize {
    128
}

fn default_top_p() -> f32 {
    0.95
}

fn default_model_name() -> String {
    "rallyrs".to_string()
}

pub fn serve_http(
    addr: &str,
    engine: CompletionEngine,
    default_mode: CompletionMode,
    collector: Option<ProjectContextCollector>,
    min_avg_logprob: Option<f32>,
) -> Result<()> {
    let server = Server::http(addr)
        .map_err(|err| anyhow::anyhow!("failed to bind HTTP server on {addr}: {err}"))?;
    let has_ctx = collector.is_some();
    let shared = Arc::new(SharedServer {
        state: Mutex::new(ServerState { engine, collector }),
        cache: Mutex::new(ResponseCache::new(RESPONSE_CACHE_CAPACITY)),
        latest_generation: AtomicU64::new(0),
        default_mode,
        min_avg_logprob,
    });

    println!(
        "rally-serve listening on http://{addr} (default_mode={default_mode:?}, cross_file_ctx={has_ctx}, min_avg_logprob={min_avg_logprob:?})"
    );
    println!("  GET  /health");
    println!("  POST /v1/completions  (OpenAI FIM)");
    println!("  POST /api/generate    (Ollama FIM)");

    for request in server.incoming_requests() {
        let method = request.method().clone();
        let url = request.url().to_string();

        match (method, url.as_str()) {
            (Method::Get, "/health") => {
                let guard = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                let cfg = guard.engine.model_config();
                let payload = HealthResp {
                    status: "ok",
                    model: "rallyrs",
                    vocab_size: cfg.vocab_size,
                    estimated_params: cfg.estimated_params(),
                    max_seq_len: cfg.max_seq_len,
                };
                drop(guard);
                respond_json(request, StatusCode(200), &payload);
            }
            (Method::Post, "/v1/completions") => {
                let gen_id = shared.latest_generation.fetch_add(1, Ordering::AcqRel) + 1;
                let shared_ref = Arc::clone(&shared);
                std::thread::spawn(move || {
                    handle_openai_completion(request, &shared_ref, gen_id);
                });
            }
            (Method::Post, "/api/generate") => {
                let gen_id = shared.latest_generation.fetch_add(1, Ordering::AcqRel) + 1;
                let shared_ref = Arc::clone(&shared);
                std::thread::spawn(move || {
                    handle_ollama_generate(request, &shared_ref, gen_id);
                });
            }
            _ => {
                let err = serde_json::json!({ "error": "not found" });
                respond_json(request, StatusCode(404), &err);
            }
        }
    }

    Ok(())
}

fn run_cached_completion(
    shared: &SharedServer,
    mut req: CompletionRequest,
    gen_id: u64,
) -> Result<(CompletionResponse, bool)> {
    let cacheable = req.sampling.temperature <= 1e-6 && req.stop.is_empty();
    let cache_key =
        cacheable.then(|| CacheKey::new(&req.prefix, &req.suffix, req.mode, req.max_tokens));

    if let Some(key) = &cache_key
        && let Some(hit) = shared
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
    {
        return Ok((hit, true));
    }

    let mut guard = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    if shared.latest_generation.load(Ordering::Acquire) != gen_id {
        return Ok((
            CompletionResponse {
                text: String::new(),
                prompt_tokens: 0,
                cached_prefix_tokens: 0,
                completion_tokens: 0,
                elapsed_ms: 0.0,
                finish_reason: FinishReason::Cancelled,
                avg_logprob: None,
            },
            false,
        ));
    }

    if let Some(collector) = guard.collector.as_mut() {
        let extra = collector.collect_for_prefix(&req.prefix);
        if !extra.is_empty() {
            req.prefix = format!("{extra}\n\n{}", req.prefix);
        }
    }
    req.min_avg_logprob = shared.min_avg_logprob;

    let res = guard
        .engine
        .complete_with_cancel(&req, Some((&shared.latest_generation, gen_id)))?;
    drop(guard);

    if let Some(key) = cache_key
        && res.finish_reason != FinishReason::Cancelled
    {
        shared
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, res.clone());
    }

    Ok((res, false))
}

fn read_json_body<T: DeserializeOwned>(request: &mut Request) -> Result<T, String> {
    let mut body = String::new();
    request
        .as_reader()
        .read_to_string(&mut body)
        .map_err(|_| "failed to read request body".to_string())?;
    serde_json::from_str(&body).map_err(|err| format!("invalid JSON: {err}"))
}

fn log_completion(endpoint: &str, res: &CompletionResponse, from_cache: bool) {
    let tag = if from_cache { " [CACHE]" } else { "" };
    let lp_str = res
        .avg_logprob
        .map(|lp| format!(" | lp={lp:.2}"))
        .unwrap_or_default();
    println!(
        "[{endpoint}]{tag} prompt={} tok ({} cached) | out={} tok | {:.0} ms{lp_str} | {:?} | {:?}",
        res.prompt_tokens,
        res.cached_prefix_tokens,
        res.completion_tokens,
        res.elapsed_ms,
        res.finish_reason,
        res.text
    );
}

fn handle_openai_completion(mut request: Request, shared: &SharedServer, gen_id: u64) {
    let req: OpenAiCompletionReq = match read_json_body(&mut request) {
        Ok(parsed) => parsed,
        Err(msg) => {
            respond_json(
                request,
                StatusCode(400),
                &serde_json::json!({ "error": msg }),
            );
            return;
        }
    };

    let (prefix, suffix) = extract_fim_parts(&req.prompt, &req.suffix);
    let mode = req.mode.unwrap_or(shared.default_mode);
    let completion = run_cached_completion(
        shared,
        CompletionRequest {
            prefix,
            suffix,
            max_tokens: req.max_tokens,
            stop: req.stop,
            mode,
            sampling: SamplingParams {
                temperature: req.temperature,
                top_p: req.top_p,
                seed: 42,
                ..Default::default()
            },
            min_avg_logprob: None,
        },
        gen_id,
    );

    match completion {
        Ok((res, from_cache)) => {
            log_completion("POST /v1/completions", &res, from_cache);
            let created = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let resp = OpenAiCompletionResp {
                id: "rally-fim-0".to_string(),
                object: "text_completion",
                created,
                model: req.model,
                choices: vec![OpenAiChoice {
                    text: res.text,
                    index: 0,
                    finish_reason: res.finish_reason,
                }],
                usage: OpenAiUsage {
                    prompt_tokens: res.prompt_tokens,
                    completion_tokens: res.completion_tokens,
                    total_tokens: res.prompt_tokens + res.completion_tokens,
                },
            };
            respond_json(request, StatusCode(200), &resp);
        }
        Err(err) => {
            respond_json(
                request,
                StatusCode(500),
                &serde_json::json!({ "error": err.to_string() }),
            );
        }
    }
}

fn handle_ollama_generate(mut request: Request, shared: &SharedServer, gen_id: u64) {
    let req: OllamaGenerateReq = match read_json_body(&mut request) {
        Ok(parsed) => parsed,
        Err(msg) => {
            respond_json(
                request,
                StatusCode(400),
                &serde_json::json!({ "error": msg }),
            );
            return;
        }
    };

    let (prefix, suffix) = extract_fim_parts(&req.prompt, &req.suffix);
    let mode = req.mode.unwrap_or(shared.default_mode);
    let completion = run_cached_completion(
        shared,
        CompletionRequest {
            prefix,
            suffix,
            max_tokens: req.options.num_predict.unwrap_or(128),
            stop: req.options.stop.unwrap_or_default(),
            mode,
            sampling: SamplingParams {
                temperature: req.options.temperature.unwrap_or(0.0),
                top_p: req.options.top_p.unwrap_or(0.95),
                seed: 42,
                ..Default::default()
            },
            min_avg_logprob: None,
        },
        gen_id,
    );

    match completion {
        Ok((res, from_cache)) => {
            log_completion("POST /api/generate", &res, from_cache);
            let resp = OllamaGenerateResp {
                model: req.model,
                response: res.text,
                done: true,
                prompt_eval_count: res.prompt_tokens,
                eval_count: res.completion_tokens,
            };
            respond_json(request, StatusCode(200), &resp);
        }
        Err(err) => {
            respond_json(
                request,
                StatusCode(500),
                &serde_json::json!({ "error": err.to_string() }),
            );
        }
    }
}

fn respond_json<T: Serialize>(request: Request, status: StatusCode, body: &T) {
    let json = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let header =
        Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).expect("valid header");
    let response = Response::from_string(json)
        .with_status_code(status)
        .with_header(header);
    let _ = request.respond(response);
}

pub fn extract_fim_parts(prompt: &str, suffix: &str) -> (String, String) {
    if !suffix.is_empty() {
        return (prompt.to_string(), suffix.to_string());
    }

    const TAG_SETS: [(&str, &str, &str); 2] = [
        ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
        ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
    ];

    for (p_tag, s_tag, m_tag) in TAG_SETS {
        if let Some(p_idx) = prompt.find(p_tag) {
            let repo_header = &prompt[..p_idx];
            let after_p = &prompt[p_idx + p_tag.len()..];
            if let Some(s_idx) = after_p.find(s_tag) {
                let prefix_body = &after_p[..s_idx];
                let after_s = &after_p[s_idx + s_tag.len()..];
                let suffix_body = after_s.split(m_tag).next().unwrap_or(after_s);

                let clean_header = repo_header
                    .replace("<|repo_name|>", "// repo: ")
                    .replace("<|file_sep|>", "\n// file: ");
                let full_prefix = if clean_header.trim().is_empty() {
                    prefix_body.to_string()
                } else {
                    format!("{clean_header}\n{prefix_body}")
                };
                return (full_prefix, suffix_body.to_string());
            }
        }
    }

    (prompt.to_string(), String::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwraps_zed_qwen_fim_prompt_tags() {
        let prompt = "<|fim_prefix|>fn add(a: i32) {\n    <|fim_suffix|>\n}\n<|fim_middle|>";
        let (prefix, suffix) = extract_fim_parts(prompt, "");
        assert_eq!(prefix, "fn add(a: i32) {\n    ");
        assert_eq!(suffix, "\n}\n");
    }

    #[test]
    fn preserves_explicit_suffix_when_provided() {
        let (prefix, suffix) = extract_fim_parts("let x = ", ";\n");
        assert_eq!(prefix, "let x = ");
        assert_eq!(suffix, ";\n");
    }

    #[test]
    fn response_cache_evicts_lru_and_zeroes_elapsed() {
        let mut cache = ResponseCache::new(2);
        let mk = |text: &str| CompletionResponse {
            text: text.to_string(),
            prompt_tokens: 10,
            cached_prefix_tokens: 8,
            completion_tokens: 2,
            elapsed_ms: 42.0,
            finish_reason: FinishReason::Eos,
            avg_logprob: Some(-0.5),
        };
        let k1 = CacheKey::new("a", "", CompletionMode::Auto, 64);
        let k2 = CacheKey::new("b", "", CompletionMode::Auto, 64);
        let k3 = CacheKey::new("c", "", CompletionMode::Auto, 64);

        cache.insert(k1.clone(), mk("one"));
        cache.insert(k2.clone(), mk("two"));
        let hit = cache.get(&k1).expect("k1 hit");
        assert_eq!(hit.text, "one");
        assert_eq!(hit.elapsed_ms, 0.0);

        cache.insert(k3.clone(), mk("three"));
        assert!(cache.get(&k2).is_none(), "k2 should have been evicted");
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());
    }
}
