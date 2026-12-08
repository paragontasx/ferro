//! Shared types for the `chat` crate.

use std::ops::Range;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Reasoning effort level passed to the Inkling 2 chat template (one of its effort words or a
/// number in `0..=0.99`, or `Null` to use the template's default `0.9`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffortLevel {
    /// What the template receives as `reasoning_effort` (the caller's word, number, or `Null`).
    pub value: Value,
    /// What the `x-hivengine-effort` response header and request log print (`high (0.9)`, `0.5`).
    pub label: String,
}

impl Default for EffortLevel {
    fn default() -> Self {
        Self {
            value: Value::Null,
            label: "0.9".to_owned(),
        }
    }
}

/// A request's effort settings as its family resolved them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestEffort {
    pub level: EffortLevel,
    /// Optional family-specific `preserve_thinking` flag (`None` when unused by the family).
    pub preserve_thinking: Option<bool>,
}

/// OpenAI-shaped HTTP error returned by validation, template, scheduler, and HTTP layers (§6.6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub error_type: &'static str,
    pub code: &'static str,
    pub message: String,
    pub param: Option<String>,
    pub retry_after: Option<u32>,
}

impl ApiError {
    pub fn new(
        status: u16,
        error_type: &'static str,
        code: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Self {
            status,
            error_type,
            code,
            message: message.into(),
            param: None,
            retry_after: None,
        }
    }

    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    pub fn with_retry_after(mut self, seconds: u32) -> Self {
        self.retry_after = Some(seconds);
        self
    }

    pub fn invalid_json(msg: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", "invalid_json", msg)
    }

    pub fn invalid_value(param: impl Into<String>, msg: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", "invalid_value", msg).with_param(param)
    }

    pub fn unsupported_parameter(param: impl Into<String>, msg: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", "unsupported_parameter", msg).with_param(param)
    }

    pub fn unsupported_content(param: impl Into<String>, msg: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", "unsupported_content", msg).with_param(param)
    }

    pub fn empty_prompt(msg: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", "empty_prompt", msg)
    }

    pub fn context_length_exceeded(prompt_tokens: u64, ctx_size: u64) -> Self {
        Self::new(
            400,
            "invalid_request_error",
            "context_length_exceeded",
            format!(
                "prompt length ({prompt_tokens} tokens) exceeds context window ({ctx_size} tokens)"
            ),
        )
    }

    /// A conversation whose render ran past the engine's bounds: too many template steps or too
    /// many bytes. 400 `context_length_exceeded`: it cannot be a prompt.
    pub fn render_too_large(msg: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", "context_length_exceeded", msg)
    }

    pub fn template_error(msg: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", "template_error", msg)
    }

    pub fn invalid_api_key() -> Self {
        Self::new(
            401,
            "invalid_request_error",
            "invalid_api_key",
            "missing or invalid API key",
        )
    }

    pub fn model_not_found(model: &str) -> Self {
        Self::new(
            404,
            "invalid_request_error",
            "model_not_found",
            format!("model `{model}` not found"),
        )
        .with_param("model")
    }

    pub fn not_found(path: &str) -> Self {
        Self::new(
            404,
            "invalid_request_error",
            "not_found",
            format!("unknown route `{path}`"),
        )
    }

    pub fn method_not_allowed(method: &str) -> Self {
        Self::new(
            405,
            "invalid_request_error",
            "method_not_allowed",
            format!("method `{method}` not allowed"),
        )
    }

    pub fn request_too_large(limit_bytes: usize) -> Self {
        Self::new(
            413,
            "invalid_request_error",
            "request_too_large",
            format!("request body exceeds limit of {limit_bytes} bytes"),
        )
    }

    pub fn queue_full(depth: usize) -> Self {
        Self::new(
            429,
            "rate_limit_error",
            "queue_full",
            format!("server queue is full ({depth} requests waiting)"),
        )
        .with_retry_after(1)
    }

    pub fn engine_error(msg: impl Into<String>) -> Self {
        Self::new(500, "server_error", "engine_error", msg)
    }

    pub fn model_loading() -> Self {
        Self::new(
            503,
            "server_error",
            "model_loading",
            "model is still loading",
        )
        .with_retry_after(2)
    }

    pub fn queue_timeout(wait_secs: u64) -> Self {
        Self::new(
            503,
            "server_error",
            "queue_timeout",
            format!("request timed out waiting for a slot after {wait_secs}s"),
        )
        .with_retry_after(5)
    }

    pub fn shutting_down() -> Self {
        Self::new(
            503,
            "server_error",
            "shutting_down",
            "server is shutting down",
        )
    }

    /// OpenAI-shaped JSON body (§6.6): `{"error": {"message", "type", "code", ["param"]}}`.
    pub fn body(&self) -> Value {
        let mut inner = Map::new();
        inner.insert("message".into(), Value::String(self.message.clone()));
        inner.insert("type".into(), Value::String(self.error_type.to_owned()));
        inner.insert("code".into(), Value::String(self.code.to_owned()));
        if let Some(p) = &self.param {
            inner.insert("param".into(), Value::String(p.clone()));
        }
        json!({ "error": Value::Object(inner) })
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}: {}", self.status, self.code, self.message)
    }
}

impl std::error::Error for ApiError {}

/// Server-wide limits and model defaults passed into `api::check_*` (§6.5).
#[derive(Clone, Debug, PartialEq)]
pub struct Limits {
    pub ctx_size: u64,
    pub default_max_tokens: Option<u32>,
    /// Defined vocabulary size (ids `0..defined_vocab` are legal in `logit_bias`, §6.5).
    pub defined_vocab: u32,
    pub default_temperature: f32,
    pub default_top_p: f32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            ctx_size: 32_768,
            default_max_tokens: None,
            defined_vocab: 200_058,
            default_temperature: 1.0,
            default_top_p: 0.95,
        }
    }
}

/// Validated `tool_choice`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

/// One validated OpenAI function tool declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolDef {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<Value>,
    pub strict: Option<bool>,
}

impl ToolDef {
    /// The tool as the template receives it: built by the server, never the caller's raw object.
    /// `{"type":"function","function":{"name","description"?,"parameters"?}}`; `strict` is omitted.
    /// The template prints these values through `tojson` only.
    pub fn template_value(&self) -> Value {
        let mut f = Map::new();
        f.insert("name".to_owned(), Value::String(self.name.clone()));
        if let Some(d) = &self.description {
            f.insert("description".to_owned(), Value::String(d.clone()));
        }
        if let Some(p) = &self.parameters {
            f.insert("parameters".to_owned(), p.clone());
        }
        json!({"type": "function", "function": Value::Object(f)})
    }
}

/// Sampling parameters (§9.1–§9.2).
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
            logit_bias: Vec::new(),
        }
    }
}

impl Params {
    /// True iff the request takes E3's plain GPU argmax path (§9.1, E4-D9).
    pub fn plain_greedy(&self) -> bool {
        let greedy = self.temperature == 0.0 || self.top_k == 1 || self.top_p == 0.0;
        let rep_off = self.repetition_penalty == 0.0 || self.repetition_penalty == 1.0;
        let no_penalties = rep_off && self.presence_penalty == 0.0 && self.frequency_penalty == 0.0;
        greedy && no_penalties && self.logit_bias.is_empty()
    }
}

/// Prompt input accepted by `/v1/completions` (§6.5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptInput {
    Text(String),
    Tokens(Vec<u32>),
}

/// Validated `/v1/chat/completions` request.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub tools: Vec<ToolDef>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: Option<u32>,
    pub params: Params,
    pub stop: Vec<String>,
    /// Resolved reasoning effort for the model template.
    pub effort_level: EffortLevel,
    /// Resolved `preserve_thinking` flag for families that support it (`None` = family default).
    pub preserve_thinking: Option<bool>,
    /// Per-request drafter switch (`enable_drafter` in JSON; `None` = absent → default true;
    /// `Some(false)` = plain decode).
    pub enable_drafter: Option<bool>,
    /// Optional per-request reasoning token budget (`None` = omitted/null; `Some(0)` = explicitly
    /// disabled/unlimited; `Some(n >= 64)` = active soft thinking landing budget).
    pub thinking_budget: Option<u32>,
    /// Optional per-request reasoning loop-guard override (`None` = follow server `--loop-guard`
    /// default; `Some(true)` = force enable; `Some(false)` = force disable).
    pub loop_guard: Option<bool>,
    /// Optional per-request hysteresis prefix-preserving context compaction override (`None` =
    /// follow server `--context-compact` default; `Some(true)` = force enable; `Some(false)` =
    /// force disable).
    pub context_compact: Option<bool>,
    /// Whether to return per-token log probabilities (`logprobs`, default `false`).
    pub logprobs: bool,
    /// Number of top alternative tokens to return per position (`0..=20`, default `0`).
    pub top_logprobs: u8,
    pub ignored_warnings: Vec<String>,
}

impl ChatRequest {
    /// Value of the `x-hivengine-effort` response header.
    pub fn effort_header(&self) -> String {
        self.effort_level.label.clone()
    }

    /// The effort the request log prints.
    pub fn effort_log(&self) -> String {
        self.effort_level.label.clone()
    }
}

/// Validated `/v1/completions` request.
#[derive(Clone, Debug, PartialEq)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: PromptInput,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: Option<u32>,
    pub params: Params,
    pub stop: Vec<String>,
    /// Per-request drafter switch (`enable_drafter` in JSON; `None` = absent → default true;
    /// `Some(false)` = plain decode).
    pub enable_drafter: Option<bool>,
    /// Legacy OpenAI `/v1/completions` logprobs depth (`None` = disabled, `Some(0..=5)` = enabled).
    pub logprobs: Option<u8>,
    pub ignored_warnings: Vec<String>,
}

/// Result of `api::check_chat` / `api::check_completion`.
#[derive(Clone, Debug, PartialEq)]
pub enum Checked {
    Chat(Box<ChatRequest>),
    Completion(Box<CompletionRequest>),
}

/// Rendered chat prompt plus byte ranges that came from caller text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    /// Non-overlapping sorted byte ranges inside `text` written by the caller (never tokenized as tags).
    pub caller_spans: Vec<Range<usize>>,
}

/// Tag and stop token IDs resolved by text from the loaded tokenizer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Specials {
    /// Defined vocabulary size (ids `>= defined_vocab` are undefined head rows).
    pub defined_vocab: u32,
    /// EOS ids from `generation_config.json` (used for `/v1/completions`).
    pub eos_ids: Vec<u32>,
    /// End-of-turn special ids for chat mode.
    pub chat_stop_ids: Vec<u32>,
    /// Added special tokens masked to `-inf` by the host sampler.
    pub masked_special_ids: Vec<u32>,
    /// All added tokens (spelling, id) for segmented encoding and spelling recovery.
    pub added_tokens: Vec<(String, u32)>,
}

/// OpenAI `finish_reason` (§6.2, §8.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Finish {
    Stop,
    Length,
    ToolCalls,
}

impl Finish {
    pub fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

/// Instruction from `Output::next()` to the engine thread (§8.1, §8.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// Model chooses the next token freely.
    Free,
    /// Engine thread feeds this exact token id instead of choosing (`tool_choice` enforcement).
    Force(u32),
    /// Turn has ended (stop string, end-of-turn id, or `parallel_tool_calls: false`).
    End,
}

/// One incremental output event emitted by `Output::push` / `Output::finish` (§6.2, §8.1–§8.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: usize,
        fragment: String,
    },
    End(Finish),
}

/// Which output channel the most recently pushed token belonged to (for `logprobs` and
/// [`ReasoningConfidence`] attribution).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenChannel {
    /// Structural/control tag, tool-call markup, turn terminator, or stop-stripped token.
    Other,
    /// Model reasoning text inside the thinking channel.
    Reasoning,
    /// Visible assistant content text (or raw `/v1/completions` text).
    Content,
}

/// Raw per-token log probability output from the sampler (raw `T = 1.0` model distribution,
/// before resolving token IDs to UTF-8 text and raw bytes via [`crate::detok::ByteTable`]).
#[derive(Clone, Debug, PartialEq)]
pub struct RawTokenLogprob {
    pub id: u32,
    pub logprob: f32,
    /// Top alternative `(token_id, logprob)` pairs ordered by `(logit descending, id ascending)`.
    pub top_logprobs: Vec<(u32, f32)>,
}

impl RawTokenLogprob {
    /// Resolve token IDs into UTF-8 display strings and exact raw bytes using `table`.
    pub fn resolve(&self, table: &crate::detok::ByteTable) -> TokenLogprob {
        let resolve_id = |id: u32| -> (String, Vec<u8>) {
            let bytes = table.get(id).map(<[u8]>::to_vec).unwrap_or_default();
            let token = String::from_utf8_lossy(&bytes).into_owned();
            (token, bytes)
        };
        let (token, bytes) = resolve_id(self.id);
        let top_logprobs = self
            .top_logprobs
            .iter()
            .map(|&(id, logprob)| {
                let (t_str, t_bytes) = resolve_id(id);
                TopLogprob {
                    id,
                    token: t_str,
                    bytes: t_bytes,
                    logprob,
                }
            })
            .collect();
        TokenLogprob {
            id: self.id,
            token,
            bytes,
            logprob: self.logprob,
            top_logprobs,
        }
    }
}

/// One alternative token log probability entry in OpenAI `logprobs` format.
#[derive(Clone, Debug, PartialEq)]
pub struct TopLogprob {
    pub id: u32,
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
}

/// Resolved per-token log probability entry in OpenAI `logprobs` format.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub id: u32,
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprob>,
}

impl TokenLogprob {
    /// Serialize into one OpenAI Chat Completions `choices[0].logprobs.content[i]` element.
    pub fn to_chat_json(&self) -> Value {
        let top: Vec<Value> = self
            .top_logprobs
            .iter()
            .map(|t| {
                json!({
                    "token": t.token,
                    "logprob": t.logprob,
                    "bytes": t.bytes,
                })
            })
            .collect();
        json!({
            "token": self.token,
            "logprob": self.logprob,
            "bytes": self.bytes,
            "top_logprobs": top,
        })
    }

    /// Serialize `top_logprobs` entry for legacy `/v1/completions` (`{token: logprob, ...}`).
    pub fn to_completion_top_map(&self, include_chosen_if_missing: bool) -> Map<String, Value> {
        let mut m = Map::with_capacity(self.top_logprobs.len() + 1);
        for t in &self.top_logprobs {
            m.entry(t.token.clone()).or_insert_with(|| json!(t.logprob));
        }
        if include_chosen_if_missing {
            m.entry(self.token.clone())
                .or_insert_with(|| json!(self.logprob));
        }
        m
    }
}

/// Incremental reasoning-channel confidence statistics computed over model-generated reasoning
/// tokens (`T = 1.0` raw model logprobs, excluding forced tokens).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReasoningConfidence {
    pub count: u64,
    pub mean_logprob: f32,
    pub tail512_mean_logprob: f32,
    pub min_window64_logprob: f32,
}
