//! HTTP: routes, the key, readiness, the life of a request.
//!
//! `axum` on `tokio`, HTTP/1.1. One fallback handler routes by hand so the key is checked before
//! anything else, an unknown path is 404 `not_found`, and a known path with another method is 405
//! with `Allow` (§6.6). Bodies are read with a configurable limit (default 256 MiB, 413
//! `request_too_large`; any other failure to read the body is 400 `invalid_json`).

pub mod auth;
pub mod chat;
pub mod compact;
pub mod completions;
pub mod dashboard;
pub mod embeddings;
pub mod error;
pub mod iq;
pub mod models;
pub mod responses;
pub mod speech;
pub mod sse;
pub mod stats;
pub mod ws_voice;

use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ::chat::detok::ByteTable;
use ::chat::encode::PromptEncoder;
use ::chat::family::{ChatFamily, FamilyOutput, Inkling2};
use ::chat::loop_guard::{LOOP_BREAK_CUE, LoopGuardConfig};
use ::chat::output::{THINK_WARN1_CUE, THINK_WARN2_CUE, ThinkBudgetConfig};
use ::chat::sampler::{Sampler, random_seed_root, splitmix64};
use ::chat::template::ChatTemplate;
use ::chat::types::{
    ApiError, ChatRequest, Event, Finish, Limits, Next, Params, Specials, TokenChannel,
    TokenLogprob,
};
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderName, HeaderValue, Method, Response, StatusCode, header};
use serde_json::Value;

use crate::cli::ApiKey;
use crate::metrics::{Metrics, PROMETHEUS_CONTENT_TYPE};
use crate::sched::{JobRequest, Scheduler, SlotGrant};
use crate::tokenizer::ServeEncoder;
use crate::turn::{OutputMachine, SamplerChooser, TurnEvent, TurnTimings};

/// Default request body limit in bytes (`256 MiB`, §6).
pub const BODY_LIMIT: usize = 256 << 20;

/// Seconds of byte silence before a stream sends `: keepalive` (S14).
pub const KEEPALIVE_SECS: u64 = 5;

/// Readiness (§5.3, X2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServeState {
    Loading = 0,
    Ready = 1,
    Stopping = 2,
    Paused = 3,
}

impl ServeState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Stopping => "stopping",
            Self::Paused => "paused",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Loading,
            1 => Self::Ready,
            3 => Self::Paused,
            _ => Self::Stopping,
        }
    }
}

/// Server-wide defaults for two-stage soft thinking landing (`T1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkLandingConfig {
    /// Default per-request reasoning token budget (`0` = off; `>= 64` = active).
    pub default_thinking_budget: u32,
    /// Cap on Stage 1 (`warn1`) trigger threshold (default `32_768`).
    pub warn1_cap: u32,
    /// Tokens reserved inside `granted` for the final answer or tool call (default `2_048`).
    pub reserve_answer: u32,
    /// Auto-derive a thinking budget from `granted` when the caller omits `thinking_budget`
    /// and `granted >= 4096` (`--soft-think-landing`).
    pub auto_landing: bool,
}

impl Default for ThinkLandingConfig {
    fn default() -> Self {
        Self {
            default_thinking_budget: crate::cli::DEFAULT_THINKING_BUDGET,
            warn1_cap: crate::cli::DEFAULT_THINK_WARN1_CAP,
            reserve_answer: crate::cli::DEFAULT_THINK_RESERVE_ANSWER,
            auto_landing: false,
        }
    }
}

/// Pre-tokenized Stage 1 / Stage 2 wrap-up cues and optional Qwen4 newline id for one request.
#[derive(Clone, Debug)]
pub(crate) struct ThinkCueTokens {
    pub warn1_ids: Vec<u32>,
    pub warn2_ids: Vec<u32>,
    pub newline_id: Option<u32>,
}

/// Resolve the effective reasoning token budget for one chat request given the caller's optional
/// `thinking_budget`, the granted output budget `granted`, and server defaults.
pub fn resolve_effective_thinking_budget(
    req_tb: Option<u32>,
    granted: u32,
    cfg: ThinkLandingConfig,
) -> Option<u32> {
    let raw_tb = match req_tb {
        Some(0) => return None,
        Some(tb) => tb,
        None if cfg.default_thinking_budget >= crate::cli::MIN_THINKING_BUDGET => {
            cfg.default_thinking_budget
        }
        None if cfg.auto_landing && granted >= 4096 => {
            let derived = if granted >= 8192 {
                granted.saturating_sub(cfg.reserve_answer.min(granted / 2))
            } else if cfg.reserve_answer >= granted / 4 {
                ((u64::from(granted) * 3) / 4) as u32
            } else {
                granted.saturating_sub(cfg.reserve_answer)
            };
            return Some(derived.max(crate::cli::MIN_THINKING_BUDGET));
        }
        None => return None,
    };
    if granted >= 128 {
        let reserve = cfg.reserve_answer.min(granted / 4);
        let cap = granted
            .saturating_sub(reserve)
            .max(crate::cli::MIN_THINKING_BUDGET);
        Some(raw_tb.min(cap))
    } else {
        Some(raw_tb)
    }
}

pub(crate) fn maybe_encode_think_cues(
    serving: &Serving,
    req: &ChatRequest,
) -> Result<Option<ThinkCueTokens>, ApiError> {
    let might_activate = match req.thinking_budget {
        Some(0) => false,
        Some(_) => true,
        None => {
            serving.think_landing.default_thinking_budget >= crate::cli::MIN_THINKING_BUDGET
                || serving.think_landing.auto_landing
        }
    };
    if !might_activate {
        return Ok(None);
    }
    let warn1_ids = serving.encoder.encode_text_no_added(THINK_WARN1_CUE)?;
    let warn2_ids = serving.encoder.encode_text_no_added(THINK_WARN2_CUE)?;
    let nl_ids = serving.encoder.encode_text_no_added("\n")?;
    let newline_id = if nl_ids.len() == 1 {
        Some(nl_ids[0])
    } else {
        None
    };
    Ok(Some(ThinkCueTokens {
        warn1_ids,
        warn2_ids,
        newline_id,
    }))
}

pub(crate) fn build_think_budget_config(
    req: &ChatRequest,
    granted: u32,
    cfg: ThinkLandingConfig,
    cues: Option<ThinkCueTokens>,
) -> Option<ThinkBudgetConfig> {
    let budget = resolve_effective_thinking_budget(req.thinking_budget, granted, cfg)?;
    let cues = cues?;
    Some(ThinkBudgetConfig {
        budget,
        warn1_cap: cfg.warn1_cap,
        warn1_ids: cues.warn1_ids,
        warn2_ids: cues.warn2_ids,
        newline_id: cues.newline_id,
    })
}

/// Resolve whether in-engine reasoning loop-guard is active for one chat request.
///
/// Per-request `Some(false)` disables even when `--loop-guard` is set; `Some(true)` enables even
/// when `--loop-guard` is off; `None` inherits `server_default`.
pub const fn resolve_loop_guard_enabled(req_flag: Option<bool>, server_default: bool) -> bool {
    match req_flag {
        Some(v) => v,
        None => server_default,
    }
}

/// Resolve whether hysteresis prefix-preserving context compaction is active for one chat request.
///
/// Per-request `Some(false)` disables even when `--context-compact` is set; `Some(true)` enables
/// even when `--context-compact` is off; `None` inherits `server_default`.
pub const fn resolve_context_compact_enabled(req_flag: Option<bool>, server_default: bool) -> bool {
    match req_flag {
        Some(v) => v,
        None => server_default,
    }
}

pub(crate) fn maybe_encode_loop_guard(
    serving: &Serving,
    req: &ChatRequest,
) -> Result<Option<LoopGuardConfig>, ApiError> {
    if !resolve_loop_guard_enabled(req.loop_guard, serving.loop_guard) {
        return Ok(None);
    }
    let cue_ids = serving.encoder.encode_text_no_added(LOOP_BREAK_CUE)?;
    let nl_ids = serving.encoder.encode_text_no_added("\n")?;
    let newline_id = if nl_ids.len() == 1 {
        Some(nl_ids[0])
    } else {
        None
    };
    Ok(Some(LoopGuardConfig {
        cue_ids,
        newline_id,
    }))
}

/// What serving a request needs once the model is ready.
pub struct Serving {
    /// The chat behaviour of the served model's family.
    pub family: &'static dyn ChatFamily,
    pub template: ChatTemplate,
    pub encoder: ServeEncoder,
    pub specials: Arc<Specials>,
    pub table: Arc<ByteTable>,
    pub limits: Limits,
    pub media_spec: crate::media::MediaSpec,
    pub think_landing: ThinkLandingConfig,
    pub loop_guard: bool,
    pub context_compact: bool,
    pub iq: iq::IqConfig,
    pub scheduler: Scheduler,
}

/// The pieces of a pack the prompt side reads (§7.1, §8.1), before the scheduler exists.
pub struct PromptKit {
    pub family: &'static dyn ChatFamily,
    pub template: ChatTemplate,
    pub encoder: ServeEncoder,
    pub specials: Arc<Specials>,
    pub table: Arc<ByteTable>,
    pub limits: Limits,
    pub media_spec: crate::media::MediaSpec,
    pub think_landing: ThinkLandingConfig,
    pub loop_guard: bool,
    pub context_compact: bool,
    pub iq: iq::IqConfig,
}

/// A pack's prompt side could not be read (the pack is refused, exit 78).
#[derive(Debug)]
pub struct KitError(pub String);

impl std::fmt::Display for KitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl PromptKit {
    /// Read the tokenizer, the stop ids, the generation defaults and the template of `dir`, and
    /// run the template's self-test for an Inkling 2 pack.
    pub fn from_pack_dir(
        dir: &Path,
        ctx_size: u64,
        default_max_tokens: Option<u32>,
    ) -> Result<Self, KitError> {
        Self::from_pack_dir_for(dir, ctx_size, default_max_tokens, &Inkling2)
    }

    /// [`Self::from_pack_dir`] for an explicit [`ChatFamily`].
    /// preparation and self-test.
    pub fn from_pack_dir_for(
        dir: &Path,
        ctx_size: u64,
        default_max_tokens: Option<u32>,
        family: &'static dyn ChatFamily,
    ) -> Result<Self, KitError> {
        let is_qwen4 = family.model_type() == ::chat::family::qwen4::MODEL_TYPE;
        let (encoder, specials, table) = if is_qwen4 {
            let eos = match crate::tokenizer::stop_ids_from_dir_optional(dir)
                .map_err(|e| KitError(format!("generation_config.json: {e}")))?
            {
                Some(ids) => ids,
                None => crate::tokenizer::stop_ids_from_config_json(dir).unwrap_or_default(),
            };
            let tik_path = dir.join("tiktoken.model");
            let root_tok = dir.join("tokenizer.json");
            let compat_tok = dir.join("tokenizer-compat").join("tokenizer.json");
            if tik_path.is_file() {
                let tik = crate::tokenizer::load_qwen4_tiktoken(dir)
                    .map_err(|e| KitError(format!("tiktoken.model: {e}")))?;
                let specials = tik
                    .to_specials(eos)
                    .map_err(|e| KitError(format!("tiktoken tokenizer: {e}")))?;
                let table = tik.to_byte_table();
                (ServeEncoder::Qwen4Tiktoken(Box::new(tik)), specials, table)
            } else if root_tok.is_file() || compat_tok.is_file() {
                let tok_path = if root_tok.is_file() {
                    root_tok
                } else {
                    compat_tok
                };
                let enc =
                    PromptEncoder::from_file(&tok_path).map_err(|e| KitError(e.message.clone()))?;
                let tok = enc.full_tokenizer();
                let specials = family
                    .specials(tok, eos)
                    .map_err(|e| KitError(format!("tokenizer: {e}")))?;
                let table = ByteTable::from_tokenizer(tok);
                (ServeEncoder::Hf(Box::new(enc)), specials, table)
            } else {
                return Err(KitError(format!(
                    "{}: missing Qwen4 tokenizer (expected tiktoken.model, tokenizer.json, or tokenizer-compat/tokenizer.json)",
                    dir.display()
                )));
            }
        } else {
            let tok_path = dir.join("tokenizer.json");
            let enc =
                PromptEncoder::from_file(&tok_path).map_err(|e| KitError(e.message.clone()))?;
            let tok = enc.full_tokenizer();
            let eos = crate::tokenizer::stop_ids_from_dir(dir)
                .map_err(|e| KitError(format!("generation_config.json: {e}")))?;
            let specials = family
                .specials(tok, eos)
                .map_err(|e| KitError(format!("tokenizer: {e}")))?;
            let table = ByteTable::from_tokenizer(tok);
            (ServeEncoder::Hf(Box::new(enc)), specials, table)
        };
        let template = if is_qwen4
            && !dir.join("chat_template.jinja").is_file()
            && dir
                .join("tokenizer-compat")
                .join("chat_template.jinja")
                .is_file()
        {
            ChatTemplate::load_for_family(&dir.join("tokenizer-compat"), family)
                .map_err(|e| KitError(e.to_string()))?
        } else {
            ChatTemplate::load_for_family(dir, family).map_err(|e| KitError(e.to_string()))?
        };
        let (temperature, top_p) = generation_defaults(dir);
        let limits = Limits {
            ctx_size,
            default_max_tokens,
            defined_vocab: specials.defined_vocab,
            default_temperature: temperature,
            default_top_p: top_p,
        };
        let media_spec = if is_qwen4 {
            let vc = model_qwen4::Qwen4Config::from_dir(dir).ok().and_then(|c| {
                (!c.language_model_only)
                    .then_some(c.vision_config)
                    .flatten()
            });
            crate::media::MediaSpec::Qwen4(vc)
        } else {
            crate::media::MediaSpec::Inkling2
        };
        Ok(Self {
            family,
            template,
            encoder,
            specials: Arc::new(specials),
            table: Arc::new(table),
            limits,
            media_spec,
            think_landing: ThinkLandingConfig::default(),
            loop_guard: false,
            context_compact: false,
            iq: iq::IqConfig::default(),
        })
    }

    pub fn with_think_landing(mut self, think_landing: ThinkLandingConfig) -> Self {
        self.think_landing = think_landing;
        self
    }

    pub fn with_loop_guard(mut self, enabled: bool) -> Self {
        self.loop_guard = enabled;
        self
    }

    pub fn with_context_compact(mut self, enabled: bool) -> Self {
        self.context_compact = enabled;
        self
    }

    pub fn with_iq(mut self, iq: iq::IqConfig) -> Self {
        self.iq = iq;
        self
    }

    pub fn into_serving(self, scheduler: Scheduler) -> Serving {
        Serving {
            family: self.family,
            template: self.template,
            encoder: self.encoder,
            specials: self.specials,
            table: self.table,
            limits: self.limits,
            media_spec: self.media_spec,
            think_landing: self.think_landing,
            loop_guard: self.loop_guard,
            context_compact: self.context_compact,
            iq: self.iq,
            scheduler,
        }
    }
}

/// `temperature` and `top_p` from `generation_config.json`, else 1.0 and 1.0 (§6.5).
fn generation_defaults(dir: &Path) -> (f32, f32) {
    let parsed: Option<Value> = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let get = |k: &str| {
        parsed
            .as_ref()
            .and_then(|v| v.get(k))
            .and_then(Value::as_f64)
            .map(|x| x as f32)
    };
    (
        get("temperature").unwrap_or(1.0),
        get("top_p").unwrap_or(1.0),
    )
}

/// Server-wide HTTP settings (`keepalive` and `max_body_bytes`; tests override either).
#[derive(Clone, Copy, Debug)]
pub struct HttpConfig {
    pub keepalive: Duration,
    pub max_body_bytes: usize,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            keepalive: Duration::from_secs(KEEPALIVE_SECS),
            max_body_bytes: BODY_LIMIT,
        }
    }
}

/// Shared by every handler.
pub struct AppState {
    served_id: RwLock<String>,
    pub key: Option<ApiKey>,
    pub metrics: Arc<Metrics>,
    pub fingerprint: String,
    pub config: HttpConfig,
    /// Finished and failed requests for `/stats` (numbers only), fed by [`RequestLog`].
    pub recent: Arc<stats::Recent>,
    /// One sample a second for `/stats`, fed by [`stats::sample`].
    pub history: stats::History,
    run_info: RwLock<Option<stats::RunInfo>>,
    /// What the load resolved, set once per load cycle (cleared on pause/reload).
    boot_info: RwLock<Option<stats::BootInfo>>,
    last_error: RwLock<Option<String>>,
    started: Instant,
    state: AtomicU8,
    serving: RwLock<Option<Arc<Serving>>>,
}

impl AppState {
    pub fn new(served_id: String, key: Option<ApiKey>, metrics: Arc<Metrics>) -> Self {
        Self {
            served_id: RwLock::new(served_id),
            key,
            metrics,
            fingerprint: format!(
                "hivengine-{}-{}",
                env!("CARGO_PKG_VERSION"),
                env!("HIVENGINE_GIT_HASH")
            ),
            config: HttpConfig::default(),
            recent: Arc::new(stats::Recent::default()),
            history: stats::History::default(),
            run_info: RwLock::new(None),
            boot_info: RwLock::new(None),
            last_error: RwLock::new(None),
            started: Instant::now(),
            state: AtomicU8::new(ServeState::Loading as u8),
            serving: RwLock::new(None),
        }
    }

    pub fn served_id(&self) -> String {
        self.served_id
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn with_config(mut self, config: HttpConfig) -> Self {
        self.config = config;
        self
    }

    /// The run's flags for `/stats` (absent in tests that build the state by hand).
    pub fn with_run_info(self, info: stats::RunInfo) -> Self {
        *self.run_info.write().unwrap_or_else(|e| e.into_inner()) = Some(info);
        self
    }

    pub fn run_info(&self) -> Option<stats::RunInfo> {
        self.run_info
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Record what the load resolved (the state is shared by then); only the first call per load counts.
    pub fn set_boot_info(&self, info: stats::BootInfo) {
        let mut g = self.boot_info.write().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(info);
        }
    }

    pub fn boot_info(&self) -> Option<stats::BootInfo> {
        self.boot_info
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_last_error(&self, err: Option<String>) {
        *self.last_error.write().unwrap_or_else(|e| e.into_inner()) = err;
    }

    /// Time since this state was built (the process start, in `--serve`).
    pub fn uptime(&self) -> Duration {
        self.started.elapsed()
    }

    /// `ready` turns `stopping` once the engine thread has failed: the
    /// process is exiting and the contract has no other word for it.
    pub fn state(&self) -> ServeState {
        let s = ServeState::from_u8(self.state.load(Ordering::Acquire));
        if s == ServeState::Ready && self.engine_failed() {
            ServeState::Stopping
        } else {
            s
        }
    }

    /// True once the engine thread has failed (S3).
    pub fn engine_failed(&self) -> bool {
        self.serving
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|s| s.scheduler.is_failed())
    }

    /// Turn ready: completions are served from now on.
    pub fn set_ready(&self, serving: Serving) {
        *self.serving.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(serving));
        *self.last_error.write().unwrap_or_else(|e| e.into_inner()) = None;
        let _ = self.state.compare_exchange(
            ServeState::Loading as u8,
            ServeState::Ready as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Drop the active serving handle prior to draining and unloading the engine.
    pub fn clear_serving(&self) {
        *self.serving.write().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Transition to `paused` after model weights are unloaded (0 GPU RAM).
    pub fn set_paused(&self, error: Option<String>) {
        *self.serving.write().unwrap_or_else(|e| e.into_inner()) = None;
        *self.boot_info.write().unwrap_or_else(|e| e.into_inner()) = None;
        self.metrics.clear_prefix_disk();
        *self.last_error.write().unwrap_or_else(|e| e.into_inner()) = error;
        self.state
            .store(ServeState::Paused as u8, Ordering::Release);
    }

    /// Prepare shared HTTP state for loading a new model/configuration in-process.
    pub fn begin_reload(&self, args: &crate::cli::ServeArgs) {
        *self.serving.write().unwrap_or_else(|e| e.into_inner()) = None;
        *self.boot_info.write().unwrap_or_else(|e| e.into_inner()) = None;
        *self.last_error.write().unwrap_or_else(|e| e.into_inner()) = None;
        *self.served_id.write().unwrap_or_else(|e| e.into_inner()) = args.served_id.clone();
        *self.run_info.write().unwrap_or_else(|e| e.into_inner()) =
            Some(stats::RunInfo::from_args(args));
        self.metrics.clear_prefix_disk();
        self.metrics.reconfigure(args.ctx_size, args.max_concurrent);
        self.state
            .store(ServeState::Loading as u8, Ordering::Release);
    }

    /// `SIGTERM`: state `stopping` (§5.6).
    pub fn set_stopping(&self) {
        self.state
            .store(ServeState::Stopping as u8, Ordering::Release);
    }

    pub fn serving(&self) -> Option<Arc<Serving>> {
        self.serving
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// The serving side, or the 503 a completion route answers now.
    fn ready(&self) -> Result<Arc<Serving>, ApiError> {
        if self.engine_failed() {
            return Err(crate::sched::engine_failed());
        }
        match self.state() {
            ServeState::Loading => Err(ApiError::model_loading()),
            ServeState::Stopping => Err(ApiError::shutting_down()),
            ServeState::Paused => Err(ApiError::new(
                503,
                "server_error",
                "model_paused",
                "model is paused (unloaded from memory)",
            )),
            ServeState::Ready => self.serving().ok_or_else(ApiError::model_loading),
        }
    }
}

/// The router: every path goes through [`dispatch`].
pub fn router(state: Arc<AppState>) -> Router {
    Router::new().fallback(dispatch).with_state(state)
}

/// The one exception to "every route needs the key": `GET /dashboard`, exact path.
///
/// A browser cannot add an `Authorization` header to a page navigation, so the dashboard shell is
/// answered without it. The shell is a constant string with no engine data in it (no model id,
/// fingerprint, version or counter); everything it shows comes from `/stats`, which needs the key.
/// Any other method on `/dashboard` goes through the key check like every other route.
fn is_public_dashboard_shell(method: &Method, path: &str) -> bool {
    method == Method::GET && path == dashboard::PATH
}

async fn dispatch(State(state): State<Arc<AppState>>, req: Request) -> Response<Body> {
    if is_public_dashboard_shell(req.method(), req.uri().path()) {
        return dashboard::page();
    }
    if !auth::authorized(state.key.as_ref(), req.headers()) {
        let mut resp = error::response(&ApiError::invalid_api_key());
        if *req.method() == Method::HEAD {
            *resp.body_mut() = Body::empty();
        }
        return resp;
    }
    let path = req.uri().path().to_owned();
    let method = req.method().clone();
    let (allow, route) = match path.as_str() {
        "/v1/chat/completions" => ("POST", Route::Chat),
        "/v1/completions" => ("POST", Route::Completions),
        "/v1/responses" => ("POST, HEAD", Route::Responses),
        "/v1/models" => ("GET", Route::Models),
        "/health" => ("GET", Route::Health),
        "/metrics" => ("GET", Route::Metrics),
        "/stats" => ("GET", Route::Stats),
        dashboard::PATH => ("GET", Route::Dashboard),
        p if p.starts_with("/v1/models/") && p.len() > "/v1/models/".len() => {
            ("GET", Route::Model(p["/v1/models/".len()..].to_owned()))
        }
        _ => return error::response(&ApiError::not_found(&path)),
    };
    let method_ok = match route {
        Route::Responses => matches!(method, Method::POST | Method::HEAD),
        _ => method.as_str() == allow,
    };
    if !method_ok {
        return error::method_not_allowed(method.as_str(), allow);
    }
    match route {
        Route::Responses if method == Method::HEAD => responses::head(&state),
        Route::Chat | Route::Completions | Route::Responses => {
            let headers = req.headers().clone();
            let limit = state.config.max_body_bytes;
            let body = match axum::body::to_bytes(req.into_body(), limit).await {
                Ok(b) => b,
                Err(e) => {
                    state.metrics.on_request_rejected();
                    return error::response(&body_read_error(&e, limit));
                }
            };
            match route {
                Route::Chat => chat::handle(state, headers, body).await,
                Route::Completions => completions::handle(state, headers, body).await,
                Route::Responses => responses::handle(state, headers, body).await,
                _ => unreachable!(),
            }
        }
        Route::Models => {
            let sid = state.served_id();
            json_response(200, &models::list(&sid, state.state()))
        }
        Route::Model(id) => {
            let sid = state.served_id();
            if id == sid {
                json_response(200, &models::row(&sid, state.state()))
            } else {
                error::response(&ApiError::model_not_found(&id))
            }
        }
        Route::Health => {
            let (status, body) = models::health(state.state());
            json_response(status, &body)
        }
        Route::Metrics => {
            let page = state.metrics.render_prometheus();
            let mut resp = Response::new(Body::from(page));
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
            );
            resp
        }
        Route::Stats => {
            let mut resp = json_response(200, &stats::body(&state));
            resp.headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            resp
        }
        // Reached only by a keyed request whose method was already checked; GET is served above.
        Route::Dashboard => dashboard::page(),
    }
}

/// 413 only for a body over `limit`; any other read failure (a connection closed mid-body,
/// a broken chunked encoding) is a 400.
pub(crate) fn body_read_error(e: &axum::Error, limit: usize) -> ApiError {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(e);
    while let Some(err) = cur {
        if err.is::<http_body_util::LengthLimitError>() {
            return ApiError::request_too_large(limit);
        }
        cur = err.source();
    }
    ApiError::invalid_json(format!("the request body could not be read: {e}"))
}

enum Route {
    Chat,
    Completions,
    Responses,
    Models,
    Model(String),
    Health,
    Metrics,
    Stats,
    Dashboard,
}

/// A JSON response with `status`.
pub fn json_response(status: u16, v: &Value) -> Response<Body> {
    let mut resp = Response::new(Body::from(serde_json::to_vec(v).expect("JSON serializes")));
    *resp.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}

/// 24 alphanumeric characters from the system's randomness.
pub fn random_id() -> String {
    const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let mut x = random_seed_root();
    let mut s = String::with_capacity(24);
    for i in 0..24 {
        if i % 10 == 0 {
            x = splitmix64(x ^ random_seed_root());
        }
        s.push(ALPHABET[(x % 62) as usize] as char);
        x /= 62;
    }
    s
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The output machine as the engine thread drives it (T8's seam over T6's machine).
pub struct ChatOutput {
    inner: Box<dyn FamilyOutput>,
    req_id: String,
    noted: bool,
}

impl ChatOutput {
    pub fn new(inner: Box<dyn FamilyOutput>, req_id: String) -> Self {
        Self {
            inner,
            req_id,
            noted: false,
        }
    }

    fn note(&mut self) {
        if self.noted || self.inner.ended().is_none() {
            return;
        }
        self.noted = true;
        if self.inner.cut_tool_markup() {
            crate::exit::log_line(&format!(
                "req {} tool markup without tools: cut",
                self.req_id
            ));
        }
        if self.inner.cut_call_name() {
            crate::exit::log_line(&format!(
                "req {} tool call name cut by the end of generation: call dropped",
                self.req_id
            ));
        }
        if self.inner.undefined_seen() {
            crate::exit::log_line(&format!(
                "req {} generated an id with no token: turn ended",
                self.req_id
            ));
        }
    }
}

impl OutputMachine for ChatOutput {
    fn next(&self) -> Next {
        self.inner.next()
    }

    fn push(&mut self, id: u32) -> Vec<Event> {
        let ev = self.inner.push(id);
        self.note();
        ev
    }

    fn finish(&mut self, finish: Finish) -> Vec<Event> {
        let ev = self.inner.finish(finish);
        self.note();
        ev
    }

    fn completion_tokens(&self) -> u64 {
        self.inner.completion_tokens()
    }

    fn reasoning_tokens(&self) -> u64 {
        self.inner.reasoning_tokens()
    }

    fn think_landing_stage(&self) -> Option<&'static str> {
        self.inner.think_landing_stage()
    }

    fn loop_guard_tripped(&self) -> bool {
        self.inner.loop_guard_tripped()
    }

    fn last_token_channel(&self) -> Option<TokenChannel> {
        self.inner.last_token_channel()
    }
}

/// The chooser of a request (§9.1): the GPU argmax on the plain greedy path, the host rule
/// otherwise; the seed is the request's, or 64 random bits. Unseeded stochastic requests enable
/// lossless speculative rejection sampling; explicitly seeded requests remain 0-ULP seed-exact.
pub fn chooser(params: &Params, specials: &Specials) -> SamplerChooser {
    chooser_with_logprobs(params, specials, false, 0)
}

/// [`chooser`] with explicit wire `logprobs` and `top_logprobs` configuration (`T2`).
pub fn chooser_with_logprobs(
    params: &Params,
    specials: &Specials,
    want_logprobs: bool,
    top_logprobs: u8,
) -> SamplerChooser {
    let root = params.seed.unwrap_or_else(random_seed_root);
    SamplerChooser::new(
        Sampler::new(
            params.clone(),
            root,
            specials.defined_vocab,
            specials.masked_special_ids.clone(),
        )
        .with_lossless_spec(params.seed.is_none()),
    )
    .with_logprobs(want_logprobs, top_logprobs)
}

/// Everything the request line of §5.5 prints.
pub struct RequestLog {
    pub id: String,
    pub route: &'static str,
    pub stream: bool,
    pub effort: Option<String>,
    /// Context compaction summary (`"<count> msgs (<before> -> <after> tok)"`), when active.
    pub compacted: Option<String>,
    /// IQ Quorum-2 / consensus summary (`"n1_fast"`, `"quorum2_hit(2/4)"`, etc.), when active.
    pub iq: Option<String>,
    /// Where the outcome goes for `/stats` (numbers only, never text).
    pub recent: Arc<stats::Recent>,
}

impl RequestLog {
    /// Format the completion log line for §5.5 (without the `hivengine: ` prefix).
    pub fn format_done(&self, finish: Finish, t: &TurnTimings) -> String {
        let decode_s = t.predicted_ms / 1000.0;
        let tps = if decode_s > 0.0 {
            t.predicted_n as f64 / decode_s
        } else {
            0.0
        };
        let mut line = format!(
            "req {} {} {} slot={} prompt={} cached={} gen={} (think={}) finish={} wait={:.2}s prefill={:.1}s decode={:.1}s ({:.1} tok/s)",
            self.id,
            self.route,
            if self.stream { "stream" } else { "plain" },
            t.slot_id,
            t.prompt_n,
            t.cached_n,
            t.predicted_n,
            t.reasoning_tokens,
            finish.as_str(),
            t.wait_ms / 1000.0,
            t.prompt_ms / 1000.0,
            decode_s,
            tps,
        );
        if let Some(e) = &self.effort {
            line.push_str(&format!(" effort={e}"));
        }
        if t.forced_tokens > 0 {
            line.push_str(&format!(" forced={}", t.forced_tokens));
        }
        if let Some(stage) = t.think_landing_stage {
            line.push_str(&format!(" think_landing={stage}"));
        }
        if t.loop_guard_tripped {
            line.push_str(" loop_guard=tripped");
        }
        if let Some(c) = &self.compacted {
            line.push_str(&format!(" compacted={c}"));
        }
        if let Some(iq) = &self.iq {
            line.push_str(&format!(" iq={iq}"));
        }
        line
    }

    pub fn done(&self, finish: Finish, t: &TurnTimings) {
        crate::exit::log_line(&self.format_done(finish, t));
        self.recent.push(stats::RecentRow::done(self, finish, t));
    }

    pub fn failed(&self, err: &ApiError) {
        crate::exit::log_line(&format!(
            "req {} {} {} error={}",
            self.id,
            self.route,
            if self.stream { "stream" } else { "plain" },
            err.code
        ));
        self.recent.push(stats::RecentRow::failed(self, err));
    }
}

/// The prepared request: ids, budget and the headers that go with the answer.
pub struct Prepared {
    pub prompt: Vec<u32>,
    pub budget: u32,
    pub headers: Vec<(HeaderName, HeaderValue)>,
}

/// §6.1 step 3's length checks and step 4's budget.
pub fn budget(
    prompt_len: usize,
    asked: Option<u32>,
    ctx: u64,
) -> Result<(u32, Option<(u64, u64)>), ApiError> {
    if prompt_len == 0 {
        return Err(ApiError::empty_prompt("the prompt has no tokens"));
    }
    let p = prompt_len as u64;
    if p >= ctx {
        return Err(ApiError::context_length_exceeded(p, ctx));
    }
    let room = ctx - p;
    match asked {
        Some(a) if u64::from(a) > room => Ok((room as u32, Some((u64::from(a), room)))),
        Some(a) => Ok((a, None)),
        None => Ok((room.min(u64::from(u32::MAX)) as u32, None)),
    }
}

/// How one answer goes out: its chunk fields, streamed or not, usage chunk, headers, log line.
pub struct Answer {
    pub ctx: sse::ChunkCtx,
    pub stream: bool,
    pub include_usage: bool,
    pub headers: Vec<(HeaderName, HeaderValue)>,
    pub log: RequestLog,
}

/// Submit, then answer streamed or plain (§6.1 steps 5–7).
pub async fn run(
    state: Arc<AppState>,
    serving: Arc<Serving>,
    job: JobRequest,
    answer: Answer,
) -> Response<Body> {
    let Answer {
        ctx,
        stream,
        include_usage,
        mut headers,
        log,
    } = answer;
    let grant = match serving.scheduler.submit(job).await {
        Ok(g) => g,
        // The scheduler counted the rejection.
        Err(e) => return error::response(&e),
    };
    let table = (ctx.logprobs != sse::LogprobsWire::Off).then(|| Arc::clone(&serving.table));
    if stream {
        let (_slot, rx, guard) = grant.into_parts();
        let mut body =
            sse::SseBody::new(ctx, rx, guard, include_usage, state.config.keepalive, log);
        if let Some(t) = table {
            body = body.with_byte_table(t);
        }
        let mut resp = Response::new(Body::from_stream(body));
        headers.push((
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        ));
        headers.push((header::CACHE_CONTROL, HeaderValue::from_static("no-cache")));
        for (k, v) in headers {
            resp.headers_mut().insert(k, v);
        }
        return resp;
    }
    plain(grant, ctx, headers, log, table).await
}

async fn plain(
    mut grant: SlotGrant,
    ctx: sse::ChunkCtx,
    headers: Vec<(HeaderName, HeaderValue)>,
    log: RequestLog,
    table: Option<Arc<ByteTable>>,
) -> Response<Body> {
    let mut folded = ::chat::fold::Folded::default();
    loop {
        match grant.recv().await {
            Some(TurnEvent::Output(e)) => folded.push(&e),
            Some(TurnEvent::OutputLogprobs { event, logprobs }) => {
                let resolved: Vec<TokenLogprob> = match &table {
                    Some(t) => logprobs.iter().map(|r| r.resolve(t)).collect(),
                    None => Vec::new(),
                };
                folded.push_with_logprobs(&event, &resolved);
            }
            Some(TurnEvent::Done { finish, timings }) => {
                grant.disarm();
                log.done(finish, &timings);
                let choice = match (ctx.kind, ctx.logprobs) {
                    (sse::Kind::Chat, sse::LogprobsWire::Off) => serde_json::json!({
                        "index": 0, "message": folded.chat_message(), "finish_reason": finish.as_str()
                    }),
                    (sse::Kind::Chat, _) => serde_json::json!({
                        "index": 0,
                        "message": folded.chat_message(),
                        "logprobs": folded.chat_logprobs(),
                        "finish_reason": finish.as_str(),
                    }),
                    (sse::Kind::Completion, sse::LogprobsWire::Off) => serde_json::json!({
                        "index": 0, "text": folded.content, "logprobs": Value::Null,
                        "finish_reason": finish.as_str()
                    }),
                    (
                        sse::Kind::Completion,
                        sse::LogprobsWire::Completion {
                            include_chosen_in_top,
                        },
                    ) => serde_json::json!({
                        "index": 0,
                        "text": folded.content,
                        "logprobs": folded.completion_logprobs(include_chosen_in_top),
                        "finish_reason": finish.as_str(),
                    }),
                    (sse::Kind::Completion, sse::LogprobsWire::Chat) => serde_json::json!({
                        "index": 0, "text": folded.content, "logprobs": Value::Null,
                        "finish_reason": finish.as_str()
                    }),
                };
                let object = match ctx.kind {
                    sse::Kind::Chat => "chat.completion",
                    sse::Kind::Completion => "text_completion",
                };
                let body = serde_json::json!({
                    "id": ctx.id, "object": object, "created": ctx.created, "model": ctx.model,
                    "system_fingerprint": ctx.fingerprint, "choices": [choice],
                    "usage": sse::usage(&timings),
                });
                let mut resp = json_response(200, &body);
                for (k, v) in headers {
                    resp.headers_mut().insert(k, v);
                }
                if let Some(stage) = timings.think_landing_stage {
                    resp.headers_mut().insert(
                        HeaderName::from_static("x-hivengine-think-landing"),
                        HeaderValue::from_static(stage),
                    );
                }
                if timings.loop_guard_tripped {
                    resp.headers_mut().insert(
                        HeaderName::from_static("x-hivengine-loop-guard"),
                        HeaderValue::from_static("tripped"),
                    );
                }
                return resp;
            }
            Some(TurnEvent::Error(e)) => {
                grant.disarm();
                log.failed(&e);
                return error::response(&e);
            }
            None => {
                grant.disarm();
                let e = ApiError::engine_error("the engine dropped the request");
                log.failed(&e);
                return error::response(&e);
            }
        }
    }
}

/// The `model` field: the served id or absent (X9), else 404.
pub fn check_model(state: &AppState, model: Option<&str>) -> Result<(), ApiError> {
    let sid = state.served_id();
    match model {
        None => Ok(()),
        Some(m) if m == sid => Ok(()),
        Some(m) => Err(ApiError::model_not_found(m)),
    }
}

/// Model validation + IQ suffix routing for `/v1/chat/completions` (`T5`).
pub fn check_chat_model(
    state: &AppState,
    model: Option<&str>,
    iq_default: bool,
) -> Result<iq::IqRoute, ApiError> {
    let sid = state.served_id();
    iq::resolve_route(&sid, model, iq_default)
}

/// A rejected request on a completion route: counted, answered (§6.8).
pub fn reject(state: &AppState, err: &ApiError) -> Response<Body> {
    state.metrics.on_request_rejected();
    error::response(err)
}

/// Common headers: ignored fields and the budget cut (§6.1, §6.5).
pub fn common_headers(
    req_id: &str,
    ignored: &[String],
    cut: Option<(u64, u64)>,
) -> Vec<(HeaderName, HeaderValue)> {
    let mut h = Vec::new();
    if !ignored.is_empty() {
        let names = ignored.join(", ");
        crate::exit::log_line(&format!("req {req_id} ignored: {names}"));
        if let Ok(v) = HeaderValue::from_str(&names) {
            h.push((HeaderName::from_static("x-hivengine-ignored"), v));
        }
    }
    if let Some((asked, granted)) = cut
        && let Ok(v) = HeaderValue::from_str(&format!("{asked} -> {granted}"))
    {
        h.push((HeaderName::from_static("x-hivengine-max-tokens"), v));
    }
    h
}

fn chunk_ctx(
    state: &AppState,
    id: String,
    kind: sse::Kind,
    logprobs: sse::LogprobsWire,
) -> sse::ChunkCtx {
    sse::ChunkCtx {
        id,
        created: unix_now(),
        model: state.served_id(),
        fingerprint: state.fingerprint.clone(),
        kind,
        logprobs,
    }
}

/// Parse a JSON body (400 `invalid_json`).
fn parse_body(body: &Bytes) -> Result<Value, ApiError> {
    serde_json::from_slice(body).map_err(|e| ApiError::invalid_json(format!("invalid JSON: {e}")))
}
