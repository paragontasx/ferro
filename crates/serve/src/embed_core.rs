#![forbid(unsafe_code)]
//! Serving core for EmbeddingGemma 2 (`embedding_gemma2`): lazy load + idle unload via
//! [`LazyModelHost`], serialized Metal forward passes on Tokio's blocking pool, prompt formatting,
//! Matryoshka truncation, pure-Rust RFC-4648 base64 encoding, and Prometheus metrics.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use gpu_rt::MetalBackend;
use model_embeddinggemma2::{
    AdmitOptions, DEFAULT_MAX_SEQ_LEN, Eg2Config, EmbeddingGemma2Engine, PromptRegistry, admit_dir,
    validate_matryoshka_dims,
};
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinHandle;

use crate::lazy_host::{LazyHostConfig, LazyHostStatus, LazyModelHost};

/// Maximum sequences evaluated in a single GPU batch before chunking.
const MAX_GPU_BATCH_SEQS: usize = 32;

/// Maximum padded token elements (`batch * max_len`) evaluated in a single GPU pass before chunking.
const MAX_GPU_BATCH_TOKENS: usize = 16_384;

/// Configuration for [`EmbedCore`].
#[derive(Clone, Debug)]
pub struct EmbedConfig {
    pub model_dir: PathBuf,
    pub served_id: String,
    pub default_dimensions: usize,
    pub disable_vision: bool,
    pub disable_audio: bool,
    pub lazy: LazyHostConfig,
}

/// Validated input batch for an embedding request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedInput {
    /// Raw text strings to format (if `prompt_name`/`title` given) and tokenize.
    Texts(Vec<String>),
    /// Pre-tokenized sequences of token IDs.
    TokenBatches(Vec<Vec<u32>>),
}

/// Embedding request parameters passed into [`EmbedCore::embed`].
#[derive(Clone, Debug)]
pub struct EmbedRequest {
    pub input: EmbedInput,
    pub dimensions: Option<usize>,
    pub prompt_name: Option<String>,
    pub title: Option<String>,
}

/// Output of a completed embedding batch.
#[derive(Clone, Debug)]
pub struct EmbedOutput {
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
    pub dimensions: usize,
}

/// Errors produced by [`EmbedCore`], mapped cleanly to HTTP status codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedError {
    /// Client supplied invalid input, dimensions, prompt name, or token IDs (HTTP 400).
    InvalidInput(String),
    /// Server is shutting down and rejecting new embedding requests (HTTP 503).
    ShuttingDown,
    /// Model loading or Metal execution failed (HTTP 500).
    Engine(String),
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => f.write_str(msg),
            Self::ShuttingDown => f.write_str("server is shutting down"),
            Self::Engine(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for EmbedError {}

/// Atomic Prometheus counters for the embeddings server.
#[derive(Debug, Default)]
pub struct EmbedMetrics {
    requests_total: AtomicU64,
    tokens_total: AtomicU64,
}

impl EmbedMetrics {
    pub fn record_request(&self, prompt_tokens: usize) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.tokens_total
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
    }

    pub fn requests_total(&self) -> u64 {
        self.requests_total.load(Ordering::Relaxed)
    }

    pub fn tokens_total(&self) -> u64 {
        self.tokens_total.load(Ordering::Relaxed)
    }

    /// Render Prometheus text exposition (`text/plain; version=0.0.4`).
    pub fn render_prometheus(&self, loaded: bool) -> String {
        let mut out = String::with_capacity(512);
        let reqs = self.requests_total();
        let toks = self.tokens_total();
        let loaded_v = u8::from(loaded);
        let mem_mb = crate::mem::footprint().map_or(0.0, |b| b as f64 / (1024.0 * 1024.0));

        let _ = writeln!(
            out,
            "# HELP embed_requests_total Completed embedding requests."
        );
        let _ = writeln!(out, "# TYPE embed_requests_total counter");
        let _ = writeln!(out, "embed_requests_total {reqs}");

        let _ = writeln!(
            out,
            "# HELP embed_tokens_total Total prompt tokens embedded."
        );
        let _ = writeln!(out, "# TYPE embed_tokens_total counter");
        let _ = writeln!(out, "embed_tokens_total {toks}");

        let _ = writeln!(
            out,
            "# HELP embed_loaded Whether the embedding model weights are currently resident on GPU (0 or 1)."
        );
        let _ = writeln!(out, "# TYPE embed_loaded gauge");
        let _ = writeln!(out, "embed_loaded {loaded_v}");

        let _ = writeln!(
            out,
            "# HELP hivengine:memory_mb Resident memory reported by the engine in MiB."
        );
        let _ = writeln!(out, "# TYPE hivengine:memory_mb gauge");
        let _ = writeln!(out, "hivengine:memory_mb {mem_mb:.2}");

        out
    }
}

/// Lifecycle-managed EmbeddingGemma 2 serving core.
pub struct EmbedCore {
    served_id: String,
    default_dimensions: usize,
    model_embedding_dim: usize,
    vocab_size: u32,
    max_seq_len: usize,
    prompts: PromptRegistry,
    host: Arc<LazyModelHost<EmbeddingGemma2Engine<MetalBackend>>>,
    /// Serializes Metal forward passes across concurrent HTTP callers so command buffers and
    /// pooled scratch buffers never race.
    gpu_gate: Arc<Semaphore>,
    metrics: Arc<EmbedMetrics>,
    stopping: std::sync::atomic::AtomicBool,
}

impl EmbedCore {
    /// Validate pack headers (`config.json` + safetensors headers) and construct a lazy/eager
    /// [`EmbedCore`] without loading weights yet.
    pub fn from_config(cfg: EmbedConfig) -> Result<Self, String> {
        let eg2_cfg = Eg2Config::from_dir(&cfg.model_dir)
            .map_err(|e| format!("failed to parse EmbeddingGemma 2 config: {e}"))?;
        let model_embedding_dim = eg2_cfg.text_config.embedding_dim as usize;
        validate_matryoshka_dims(cfg.default_dimensions, model_embedding_dim)
            .map_err(|e| format!("invalid --dimensions: {e}"))?;

        let admit_opts = AdmitOptions {
            disable_vision: cfg.disable_vision,
            disable_audio: cfg.disable_audio,
        };
        admit_dir(&cfg.model_dir, admit_opts)
            .map_err(|e| format!("EmbeddingGemma 2 pack refused: {e}"))?;

        let prompts = PromptRegistry::from_dir_or_default(&cfg.model_dir)
            .map_err(|e| format!("failed to load prompt registry: {e}"))?;

        let vocab_size = eg2_cfg.text_config.vocab_size;
        let max_seq_len =
            (eg2_cfg.text_config.max_position_embeddings as usize).clamp(1, DEFAULT_MAX_SEQ_LEN);

        let load_dir = cfg.model_dir.clone();
        let host = Arc::new(LazyModelHost::new_blocking(cfg.lazy, move || {
            let backend = gpu_rt::metal().map_err(|e| format!("Metal backend init failed: {e}"))?;
            EmbeddingGemma2Engine::load_text_only(&load_dir, Arc::new(backend))
                .map_err(|e| format!("EmbeddingGemma 2 load failed: {e}"))
        }));

        Ok(Self {
            served_id: cfg.served_id,
            default_dimensions: cfg.default_dimensions,
            model_embedding_dim,
            vocab_size,
            max_seq_len,
            prompts,
            host,
            gpu_gate: Arc::new(Semaphore::new(1)),
            metrics: Arc::new(EmbedMetrics::default()),
            stopping: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub fn served_id(&self) -> &str {
        &self.served_id
    }

    pub fn default_dimensions(&self) -> usize {
        self.default_dimensions
    }

    pub fn model_embedding_dim(&self) -> usize {
        self.model_embedding_dim
    }

    pub fn prompts(&self) -> &PromptRegistry {
        &self.prompts
    }

    pub fn host(&self) -> &Arc<LazyModelHost<EmbeddingGemma2Engine<MetalBackend>>> {
        &self.host
    }

    pub fn metrics(&self) -> &Arc<EmbedMetrics> {
        &self.metrics
    }

    pub fn status(&self) -> LazyHostStatus {
        self.host.status()
    }

    /// Preload weights when `lazy == false`; no-op when `lazy == true`.
    pub async fn warm_if_eager(&self) -> Result<(), String> {
        self.host.warm_if_eager().await
    }

    /// Spawn the background idle-unload reaper when `idle_unload` is configured.
    pub fn spawn_reaper(
        &self,
        poll_interval: Duration,
        shutdown_rx: watch::Receiver<bool>,
    ) -> JoinHandle<()> {
        self.host.spawn_reaper(poll_interval, shutdown_rx)
    }

    /// Mark the core as shutting down (new requests fail with `503`).
    pub fn set_stopping(&self) {
        self.stopping.store(true, Ordering::Release);
    }

    pub fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    /// Force-unload resident weights if no leases are active.
    pub fn force_unload(&self) -> bool {
        self.host.force_unload()
    }

    /// Render Prometheus metrics for `GET /metrics`.
    pub fn render_prometheus(&self) -> String {
        let loaded = self.host.status().loaded;
        self.metrics.render_prometheus(loaded)
    }

    /// Validate, lazily load if needed, and compute Matryoshka L2-normalized embeddings.
    pub async fn embed(&self, req: EmbedRequest) -> Result<EmbedOutput, EmbedError> {
        if self.is_stopping() {
            return Err(EmbedError::ShuttingDown);
        }

        let dims = req.dimensions.unwrap_or(self.default_dimensions);
        validate_matryoshka_dims(dims, self.model_embedding_dim)
            .map_err(|e| EmbedError::InvalidInput(e.to_string()))?;

        // Validate and format inputs before acquiring/loading the model so bad requests never
        // trigger a cold load.
        let prepared = match req.input {
            EmbedInput::Texts(texts) => {
                if texts.is_empty() {
                    return Err(EmbedError::InvalidInput(
                        "input must not be empty".to_owned(),
                    ));
                }
                let formatted = if req.prompt_name.is_none() && req.title.is_none() {
                    for (i, text) in texts.iter().enumerate() {
                        if text.is_empty() {
                            return Err(EmbedError::InvalidInput(format!(
                                "input[{i}] must not be empty"
                            )));
                        }
                    }
                    texts
                } else {
                    format_texts(
                        &self.prompts,
                        &texts,
                        req.prompt_name.as_deref(),
                        req.title.as_deref(),
                    )?
                };
                PreparedInput::Texts(formatted)
            }
            EmbedInput::TokenBatches(batches) => {
                if req.prompt_name.is_some() || req.title.is_some() {
                    return Err(EmbedError::InvalidInput(
                        "prompt_name and title are only supported for text inputs".to_owned(),
                    ));
                }
                if batches.is_empty() {
                    return Err(EmbedError::InvalidInput(
                        "input must not be empty".to_owned(),
                    ));
                }
                for (i, seq) in batches.iter().enumerate() {
                    if seq.is_empty() {
                        return Err(EmbedError::InvalidInput(format!(
                            "input[{i}] token sequence must not be empty"
                        )));
                    }
                    if seq.len() > self.max_seq_len {
                        return Err(EmbedError::InvalidInput(format!(
                            "input[{i}] length {} exceeds max_seq_len {}",
                            seq.len(),
                            self.max_seq_len
                        )));
                    }
                    for &tok in seq {
                        if tok >= self.vocab_size {
                            return Err(EmbedError::InvalidInput(format!(
                                "input[{i}] token id {tok} out of range 0..{}",
                                self.vocab_size
                            )));
                        }
                    }
                }
                PreparedInput::TokenBatches(batches)
            }
        };

        // Acquire RAII lease (coalesces concurrent cold loads and pins weights while in flight).
        let lease = self.host.acquire().await.map_err(EmbedError::Engine)?;

        // Serialize Metal execution cleanly across concurrent HTTP callers.
        let _permit = self
            .gpu_gate
            .acquire()
            .await
            .map_err(|_| EmbedError::ShuttingDown)?;

        let result =
            tokio::task::spawn_blocking(move || -> Result<(Vec<Vec<f32>>, usize), EmbedError> {
                let engine = lease.get();
                let batch_ids = match prepared {
                    PreparedInput::Texts(texts) => {
                        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
                        engine
                            .tokenize(&refs)
                            .map_err(|e| EmbedError::Engine(format!("tokenization failed: {e}")))?
                    }
                    PreparedInput::TokenBatches(batches) => batches,
                };

                let prompt_tokens: usize = batch_ids.iter().map(Vec::len).sum();
                let embeddings = embed_chunked(engine, &batch_ids, dims)?;
                Ok((embeddings, prompt_tokens))
            })
            .await
            .map_err(|e| EmbedError::Engine(format!("embedding worker task failed: {e}")))??;

        let (embeddings, prompt_tokens) = result;
        self.metrics.record_request(prompt_tokens);

        Ok(EmbedOutput {
            embeddings,
            prompt_tokens,
            dimensions: dims,
        })
    }
}

enum PreparedInput {
    Texts(Vec<String>),
    TokenBatches(Vec<Vec<u32>>),
}

fn format_texts(
    prompts: &PromptRegistry,
    texts: &[String],
    prompt_name: Option<&str>,
    title: Option<&str>,
) -> Result<Vec<String>, EmbedError> {
    if let Some(name) = prompt_name
        && prompts.get(name).is_none()
    {
        return Err(EmbedError::InvalidInput(format!(
            "unknown prompt_name `{name}`"
        )));
    }

    let is_doc_prompt = prompt_name.is_some_and(|name| {
        prompts
            .get(name)
            .is_some_and(|p| p.starts_with("title: none | text: "))
    });

    let mut out = Vec::with_capacity(texts.len());
    for (i, text) in texts.iter().enumerate() {
        if text.is_empty() {
            return Err(EmbedError::InvalidInput(format!(
                "input[{i}] must not be empty"
            )));
        }
        let formatted = match (prompt_name, title) {
            (Some(_), Some(t)) if is_doc_prompt => PromptRegistry::format_document(Some(t), text),
            (Some(name), _) => prompts
                .format(name, text)
                .map_err(|e| EmbedError::InvalidInput(e.to_string()))?,
            (None, Some(t)) => PromptRegistry::format_document(Some(t), text),
            (None, None) => text.clone(),
        };
        out.push(formatted);
    }
    Ok(out)
}

/// Evaluates `batch_ids` on `engine`, splitting very large batches into sub-batches that fit
/// comfortably within the billed ephemeral scratch budget while preserving input ordering.
fn embed_chunked(
    engine: &EmbeddingGemma2Engine<MetalBackend>,
    batch_ids: &[Vec<u32>],
    dims: usize,
) -> Result<Vec<Vec<f32>>, EmbedError> {
    let mut out = Vec::with_capacity(batch_ids.len());
    let mut start = 0usize;
    while start < batch_ids.len() {
        let mut end = start;
        let mut max_len = 0usize;
        while end < batch_ids.len() {
            let candidate_max = max_len.max(batch_ids[end].len());
            let candidate_count = end - start + 1;
            if candidate_count > 1
                && (candidate_count > MAX_GPU_BATCH_SEQS
                    || candidate_count.saturating_mul(candidate_max) > MAX_GPU_BATCH_TOKENS)
            {
                break;
            }
            max_len = candidate_max;
            end += 1;
        }
        let chunk_embs = engine
            .embed_tokens(&batch_ids[start..end], dims)
            .map_err(|e| EmbedError::Engine(format!("embedding forward failed: {e}")))?;
        out.extend(chunk_embs);
        start = end;
    }
    Ok(out)
}

/// Standard RFC-4648 base64 encoder (zero-dependency, `#![forbid(unsafe_code)]`).
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let (chunks, remainder) = bytes.as_chunks::<3>();
    for c in chunks {
        let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    match remainder {
        [a] => {
            let n = u32::from(*a) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = (u32::from(*a) << 16) | (u32::from(*b) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Encodes an FP32 vector as IEEE-754 little-endian bytes wrapped in standard RFC-4648 base64.
pub fn encode_f32_le_base64(values: &[f32]) -> String {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    encode_base64(&raw)
}

/// Standard RFC-4648 base64 decoder (zero-dependency, `#![forbid(unsafe_code)]`).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err("base64 length must be a multiple of 4".to_owned());
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for (ci, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = (ci + 1) * 4 == bytes.len();
        let a = val(chunk[0]).ok_or_else(|| "invalid base64 byte".to_owned())?;
        let b = val(chunk[1]).ok_or_else(|| "invalid base64 byte".to_owned())?;
        match (chunk[2], chunk[3]) {
            (b'=', b'=') if is_last => {
                out.push((a << 2) | (b >> 4));
            }
            (c_ch, b'=') if is_last => {
                let c = val(c_ch).ok_or_else(|| "invalid base64 byte".to_owned())?;
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
            }
            (c_ch, d_ch) => {
                let c = val(c_ch).ok_or_else(|| "invalid base64 byte".to_owned())?;
                let d = val(d_ch).ok_or_else(|| "invalid base64 byte".to_owned())?;
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

/// Decodes a base64 string of IEEE-754 little-endian `f32` values back to `Vec<f32>`.
pub fn decode_f32_le_base64(input: &str) -> Result<Vec<f32>, String> {
    let raw = decode_base64(input)?;
    if !raw.len().is_multiple_of(4) {
        return Err("base64 float payload byte length is not divisible by 4".to_owned());
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_rfc4648_vectors_and_f32_roundtrip() {
        let vectors = [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ];
        for (plain, want) in vectors {
            let enc = encode_base64(plain.as_bytes());
            assert_eq!(enc, want);
            let dec = decode_base64(&enc).expect("decode");
            assert_eq!(dec, plain.as_bytes());
        }

        let vals = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.1234567,
            -42.5,
            std::f32::consts::PI,
        ];
        let b64 = encode_f32_le_base64(&vals);
        let back = decode_f32_le_base64(&b64).expect("decode f32");
        assert_eq!(back.len(), vals.len());
        for (a, b) in vals.iter().zip(back.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn prompt_formatting_handles_query_document_and_title() {
        let reg = PromptRegistry::official_defaults();
        assert_eq!(
            format_texts(&reg, &["hello".to_owned()], None, None).unwrap(),
            vec!["hello"]
        );
        assert_eq!(
            format_texts(&reg, &["hello".to_owned()], Some("SearchQuery"), None).unwrap(),
            vec!["task: search result | query: hello"]
        );
        assert_eq!(
            format_texts(&reg, &["body".to_owned()], Some("Document"), None).unwrap(),
            vec!["title: none | text: body"]
        );
        assert_eq!(
            format_texts(
                &reg,
                &["body".to_owned()],
                Some("Document"),
                Some("Architecture Notes")
            )
            .unwrap(),
            vec!["title: Architecture Notes | text: body"]
        );
        assert_eq!(
            format_texts(&reg, &["body".to_owned()], None, Some("Spec")).unwrap(),
            vec!["title: Spec | text: body"]
        );
        assert!(format_texts(&reg, &["hello".to_owned()], Some("NoSuchPrompt"), None).is_err());
    }
}
