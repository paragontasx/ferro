//! In-process uncertainty-gated Quorum-2 (tool calls) and confidence-weighted consensus
//! (non-tool reasoning) for `/v1/chat/completions` (Wave 4 `T5`).
//!
//! Built clean-room over Ferro's existing [`Scheduler::submit`], `C-Cache-2` shared-prefix KV,
//! incremental [`ReasoningConfidence`], and synchronous [`CancelGuard`] straggler drop:
//! - Bare `<model>` requests keep zero-overhead single-pass serving unless `--iq-default` is set.
//! - `<model>:quorum` activates IQ routing; `<model>:direct` forces raw single-pass `N=1`.
//! - Deterministic requests (`effective_lanes < 2`, explicit `seed`, or greedy decoding) bypass
//!   escalation cleanly (`x-hivengine-iq: n1_deterministic`).
//! - Lane 0 runs first and drops its [`SlotGrant`] before any sibling escalation launches, so
//!   launching `effective_lanes - 1` parallel sibling lanes can never deadlock the scheduler.
//! - On Quorum-2 (Mode A) or strict-majority (Mode B) agreement among clean lanes, or on client
//!   disconnect during SSE streaming, all remaining sibling futures (and their [`CancelGuard`]s)
//!   are dropped synchronously to cancel straggler slots on the very next engine tick.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::future::Future;
use std::hash::Hash;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{HeaderName, HeaderValue, Response, header};
use chat::detok::ByteTable;
use chat::fold::Folded;
use chat::loop_guard::LoopGuardConfig;
use chat::output::{Mode, OutputConfig, ThinkBudgetConfig};
use chat::sampler::{Sampler, random_seed_root};
use chat::types::{ApiError, ChatRequest, Finish, Params, TokenLogprob, ToolChoice, ToolDef};
use futures_core::Stream;
use serde_json::{Value, json};
use tokio::time::{Instant, Sleep};

use super::{Answer, AppState, ChatOutput, RequestLog, Serving, error, json_response, run, sse};
use crate::cli::{
    DEFAULT_IQ_BETA, DEFAULT_IQ_CONF_MEAN, DEFAULT_IQ_CONF_TAIL, DEFAULT_IQ_MAX_LANES,
    DEFAULT_IQ_TOOL_RTOK,
};
use crate::sched::{JobRequest, SlotGrant};
use crate::seam::MediaItem;
use crate::turn::{SamplerChooser, TurnEvent, TurnTimings};

/// Response header reporting the IQ routing/consensus decision (`T5`).
pub const HEADER_IQ: &str = "x-hivengine-iq";

/// Quality down-weighting multiplier applied to unclean candidates (loop-guard trip, Stage-3
/// forced thinking close, `finish_reason=length`, or invalid/missing required tool JSON).
pub const UNCLEAN_WEIGHT_MULTIPLIER: f64 = 0.25;

/// Fallback confidence (`c_i`) used in weighted voting when a candidate produced no reasoning
/// logprob samples.
pub const DEFAULT_FALLBACK_CONFIDENCE: f32 = -1.0;

/// Server-wide configuration for adaptive IQ Quorum-2 / consensus routing (`T5`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IqConfig {
    /// Whether bare `<model>` (or omitted `model`) uses IQ routing by default (`--iq-default`).
    pub default_enabled: bool,
    /// Maximum total lanes (Lane 0 + siblings) for IQ escalation (`--iq-max-lanes`, `2..=16`).
    pub max_lanes: usize,
    /// Reasoning-token fast-path threshold (`--iq-tool-rtok`, default `6000`).
    pub tool_rtok: u64,
    /// Minimum mean reasoning logprob for Lane 0 fast accept (`--iq-conf-mean`, default `-0.95`).
    pub conf_mean: f32,
    /// Minimum tail-512 reasoning logprob for Lane 0 fast accept (`--iq-conf-tail`, default `-1.15`).
    pub conf_tail: f32,
    /// Inverse-temperature scale for confidence-weighted voting (`--iq-beta`, default `4.0`).
    pub beta: f32,
}

impl Default for IqConfig {
    fn default() -> Self {
        Self {
            default_enabled: false,
            max_lanes: DEFAULT_IQ_MAX_LANES,
            tool_rtok: DEFAULT_IQ_TOOL_RTOK,
            conf_mean: DEFAULT_IQ_CONF_MEAN,
            conf_tail: DEFAULT_IQ_CONF_TAIL,
            beta: DEFAULT_IQ_BETA,
        }
    }
}

impl IqConfig {
    /// Clamp `max_lanes` to the live slot count (`>= 1`) so escalation never deadlocks or queues
    /// behind its own sibling lanes.
    pub fn effective_lanes(&self, runtime_slots: usize) -> usize {
        self.max_lanes.min(runtime_slots.max(1))
    }
}

/// Model-name routing decision for `/v1/chat/completions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqRoute {
    /// Standard raw single-pass `N=1` path (zero IQ overhead).
    Direct,
    /// Adaptive IQ Quorum-2 / confidence-weighted consensus path.
    Quorum,
}

/// Validate the caller's optional `model` field and resolve whether IQ routing is active.
///
/// - `None` or exact `<served_id>` -> follows `iq_default`.
/// - `<served_id>:quorum` -> forces [`IqRoute::Quorum`] even when `iq_default` is `false`.
/// - `<served_id>:direct` -> forces [`IqRoute::Direct`] even when `iq_default` is `true`.
/// - Any other model id (including `other:quorum` or `<served_id>:unknown`) -> `404 model_not_found`.
pub fn resolve_route(
    served_id: &str,
    model: Option<&str>,
    iq_default: bool,
) -> Result<IqRoute, ApiError> {
    match model {
        None => Ok(if iq_default {
            IqRoute::Quorum
        } else {
            IqRoute::Direct
        }),
        Some(m) if m == served_id => Ok(if iq_default {
            IqRoute::Quorum
        } else {
            IqRoute::Direct
        }),
        Some(m) if m.strip_suffix(":quorum") == Some(served_id) => Ok(IqRoute::Quorum),
        Some(m) if m.strip_suffix(":direct") == Some(served_id) => Ok(IqRoute::Direct),
        Some(m) => Err(ApiError::model_not_found(m)),
    }
}

/// True when escalation would be redundant or impossible, so IQ runs a single `N=1` pass with
/// `x-hivengine-iq: n1_deterministic`.
pub fn should_bypass_deterministic(params: &Params, effective_lanes: usize) -> bool {
    effective_lanes < 2
        || params.seed.is_some()
        || params.plain_greedy()
        || params.temperature == 0.0
        || params.top_k == 1
        || params.top_p == 0.0
}

/// Recursively serialize a JSON [`Value`] with lexicographically sorted object keys and zero
/// insignificant whitespace so equivalent tool payloads hash identically.
pub fn canonical_json(val: &Value) -> String {
    let mut out = String::new();
    write_canonical_json(val, &mut out);
    out
}

fn write_canonical_json(val: &Value, out: &mut String) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).expect("JSON string serializes"));
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&str, &Value)> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).expect("JSON key serializes"));
                out.push(':');
                write_canonical_json(v, out);
            }
            out.push('}');
        }
    }
}

/// Trim and collapse internal whitespace runs into single spaces.
pub fn normalize_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (i, part) in s.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

/// Extract the contents of the final balanced `\boxed{...}` expression in `content`, handling
/// arbitrary nested braces and escaped `\{` / `\}` cleanly.
pub fn extract_last_boxed(content: &str) -> Option<String> {
    const CMD: &str = "\\boxed";
    let bytes = content.as_bytes();
    let mut search_from = 0usize;
    let mut last_match: Option<String> = None;

    while let Some(rel) = content[search_from..].find(CMD) {
        let cmd_end = search_from + rel + CMD.len();
        search_from = cmd_end;

        let mut open = cmd_end;
        while open < bytes.len() && matches!(bytes[open], b' ' | b'\t') {
            open += 1;
        }
        if open >= bytes.len() || bytes[open] != b'{' {
            continue;
        }

        let inner_start = open + 1;
        let mut depth = 1usize;
        let mut backslashes = 0usize;
        let mut i = inner_start;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\\' {
                backslashes += 1;
            } else {
                let escaped = backslashes % 2 == 1;
                backslashes = 0;
                if !escaped {
                    if b == b'{' {
                        depth += 1;
                    } else if b == b'}' {
                        depth -= 1;
                        if depth == 0 {
                            let inner = normalize_whitespace(&content[inner_start..i]);
                            if !inner.is_empty() {
                                last_match = Some(inner);
                            }
                            break;
                        }
                    }
                }
            }
            i += 1;
        }
    }

    last_match
}

fn clean_answer_fragment(s: &str) -> String {
    let trimmed = s.trim().trim_matches(['*', '_', '`']).trim();
    normalize_whitespace(trimmed)
}

fn extract_final_answer_line(content: &str) -> Option<String> {
    let lines: Vec<&str> = content.lines().collect();
    for idx in (0..lines.len()).rev() {
        let stripped = lines[idx]
            .trim()
            .trim_start_matches(['#', '>', '-', '*', '_', ' ', '\t']);
        let kw_len = if stripped.len() >= 12
            && stripped.is_char_boundary(12)
            && stripped[..12].eq_ignore_ascii_case("final answer")
        {
            Some(12)
        } else if stripped.len() >= 6
            && stripped.is_char_boundary(6)
            && stripped[..6].eq_ignore_ascii_case("answer")
        {
            Some(6)
        } else {
            None
        };
        let Some(kw_len) = kw_len else {
            continue;
        };
        let after_kw = stripped[kw_len..].trim_start_matches(['*', '_', ' ', '\t']);
        let Some(after_colon) = after_kw.strip_prefix(':') else {
            continue;
        };
        let cleaned = clean_answer_fragment(after_colon);
        if !cleaned.is_empty() {
            return Some(cleaned);
        }
        // Handle multi-line `Final Answer:\n<value>` format.
        for next_line in &lines[idx + 1..] {
            let next_clean = clean_answer_fragment(next_line);
            if !next_clean.is_empty() {
                return Some(next_clean);
            }
        }
    }
    None
}

/// Deterministic clean-room answer-key extractor for Mode B (non-tool consensus):
/// 1. Final balanced `\boxed{...}` (with nested brace support).
/// 2. Final `Final Answer:` / `Answer:` line.
/// 3. Normalized trimmed last non-empty line.
pub fn extract_answer_key(content: &str) -> String {
    if let Some(boxed) = extract_last_boxed(content)
        && !boxed.is_empty()
    {
        return boxed;
    }
    if let Some(ans) = extract_final_answer_line(content)
        && !ans.is_empty()
    {
        return ans;
    }
    for line in content.lines().rev() {
        let norm = normalize_whitespace(line);
        if !norm.is_empty() {
            return norm;
        }
    }
    String::new()
}

/// Canonical action key for Mode A (tool-enabled turns).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ActionKey {
    /// One or more tool calls with `(function_name, canonical_json_args)`.
    ToolCalls(Vec<(String, String)>),
    /// Text-only reply (valid when `tool_choice == ToolChoice::Auto`).
    Text(String),
    /// Unparseable JSON in a tool call argument (isolated per lane so broken calls never agree).
    InvalidTool { lane_idx: usize },
}

/// Extract the canonical Mode A action key from a folded candidate.
pub fn extract_tool_action_key(folded: &Folded, lane_idx: usize) -> ActionKey {
    if !folded.tool_calls.is_empty() {
        let mut parsed = Vec::with_capacity(folded.tool_calls.len());
        for call in &folded.tool_calls {
            match serde_json::from_str::<Value>(&call.arguments) {
                Ok(v) => parsed.push((call.name.clone(), canonical_json(&v))),
                Err(_) => return ActionKey::InvalidTool { lane_idx },
            }
        }
        ActionKey::ToolCalls(parsed)
    } else {
        ActionKey::Text(normalize_whitespace(&folded.content))
    }
}

/// Completed execution output of one IQ lane.
#[derive(Clone, Debug)]
pub struct LaneResult {
    pub lane_idx: usize,
    /// Exact sequence of output events (`Output` / `OutputLogprobs`) for lossless SSE replay.
    pub events: Vec<TurnEvent>,
    /// Folded message, tool calls, and optional logprobs for scoring and plain JSON delivery.
    pub folded: Folded,
    pub finish: Finish,
    pub timings: TurnTimings,
}

/// Validate tool calls on a candidate when `tools_active` (`!tools.is_empty()`).
pub fn tool_calls_valid(folded: &Folded, tools_active: bool, tool_choice: &ToolChoice) -> bool {
    if !tools_active {
        return true;
    }
    if matches!(tool_choice, ToolChoice::Required | ToolChoice::Named(_))
        && folded.tool_calls.is_empty()
    {
        return false;
    }
    if let ToolChoice::Named(expected) = tool_choice
        && !folded.tool_calls.iter().any(|c| c.name == *expected)
    {
        return false;
    }
    folded
        .tool_calls
        .iter()
        .all(|c| serde_json::from_str::<Value>(&c.arguments).is_ok())
}

/// True iff `cand` is clean / quorum-eligible:
/// - `finish` is `Stop` or `ToolCalls` (not `Length`),
/// - `!loop_guard_tripped` and `think_landing_stage != Some("closed")`,
/// - valid JSON on all emitted tool calls (and non-empty matching call when `Required`/`Named`).
pub fn is_clean_candidate(cand: &LaneResult, tools_active: bool, tool_choice: &ToolChoice) -> bool {
    matches!(cand.finish, Finish::Stop | Finish::ToolCalls)
        && !cand.timings.loop_guard_tripped
        && cand.timings.think_landing_stage != Some("closed")
        && tool_calls_valid(&cand.folded, tools_active, tool_choice)
}

/// True iff Lane 0 passes the uncertainty fast-path gate (`x-hivengine-iq: n1_fast`).
pub fn passes_n1_fast_gate(
    cand: &LaneResult,
    tools_active: bool,
    tool_choice: &ToolChoice,
    cfg: &IqConfig,
) -> bool {
    if !is_clean_candidate(cand, tools_active, tool_choice) {
        return false;
    }
    if cand.timings.reasoning_tokens >= cfg.tool_rtok {
        return false;
    }
    if let Some(rc) = cand.timings.reasoning_conf
        && rc.count > 0
        && !(rc.mean_logprob >= cfg.conf_mean && rc.tail512_mean_logprob >= cfg.conf_tail)
    {
        return false;
    }
    true
}

/// Extract scalar confidence `c_i` from `TurnTimings`: prefers `tail512_mean_logprob`, falls back
/// to `mean_logprob`, else [`DEFAULT_FALLBACK_CONFIDENCE`].
pub fn candidate_confidence(timings: &TurnTimings) -> f32 {
    if let Some(rc) = timings.reasoning_conf
        && rc.count > 0
    {
        if rc.tail512_mean_logprob.is_finite() {
            return rc.tail512_mean_logprob;
        }
        if rc.mean_logprob.is_finite() {
            return rc.mean_logprob;
        }
    }
    DEFAULT_FALLBACK_CONFIDENCE
}

/// Pick the best candidate index inside an agreed clean group: higher confidence first, breaking
/// ties by lower `lane_idx`.
fn best_index_in_clean_group(candidates: &[LaneResult], indices: &[usize]) -> usize {
    *indices
        .iter()
        .max_by(|&&a, &&b| {
            let ca = candidate_confidence(&candidates[a].timings);
            let cb = candidate_confidence(&candidates[b].timings);
            ca.total_cmp(&cb)
                .then_with(|| candidates[b].lane_idx.cmp(&candidates[a].lane_idx))
        })
        .expect("non-empty group")
}

/// Confidence-weighted group vote across all completed candidates.
///
/// For each candidate `i`:
/// - `c_i = candidate_confidence(&cand.timings)`
/// - `w_i = 1.0` if clean else `0.25`
/// - `weight_i = w_i * exp(beta * (c_i - c_max))`
///
/// Returns the index into `candidates` of the winning candidate from the highest-scoring group.
pub fn select_weighted_winner<K: Eq + Hash>(
    candidates: &[LaneResult],
    key_fn: impl Fn(&LaneResult) -> K,
    tools_active: bool,
    tool_choice: &ToolChoice,
    beta: f32,
) -> usize {
    assert!(
        !candidates.is_empty(),
        "cannot select winner from empty list"
    );
    let confs: Vec<f64> = candidates
        .iter()
        .map(|c| f64::from(candidate_confidence(&c.timings)))
        .collect();
    let c_max = confs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let beta_f64 = f64::from(beta);

    struct GroupAcc {
        score: f64,
        clean_count: usize,
        max_weight: f64,
        min_lane: usize,
        members: Vec<(usize, bool, f64)>,
    }

    let mut groups: HashMap<K, GroupAcc> = HashMap::new();
    for (idx, cand) in candidates.iter().enumerate() {
        let clean = is_clean_candidate(cand, tools_active, tool_choice);
        let w = if clean {
            1.0_f64
        } else {
            UNCLEAN_WEIGHT_MULTIPLIER
        };
        let weight = w * (beta_f64 * (confs[idx] - c_max)).exp();
        let key = key_fn(cand);
        let entry = groups.entry(key).or_insert_with(|| GroupAcc {
            score: 0.0,
            clean_count: 0,
            max_weight: f64::NEG_INFINITY,
            min_lane: usize::MAX,
            members: Vec::new(),
        });
        entry.score += weight;
        if clean {
            entry.clean_count += 1;
        }
        if weight > entry.max_weight {
            entry.max_weight = weight;
        }
        if cand.lane_idx < entry.min_lane {
            entry.min_lane = cand.lane_idx;
        }
        entry.members.push((idx, clean, weight));
    }

    let best_group = groups
        .into_values()
        .max_by(|a, b| {
            a.score
                .total_cmp(&b.score)
                .then_with(|| a.clean_count.cmp(&b.clean_count))
                .then_with(|| a.max_weight.total_cmp(&b.max_weight))
                .then_with(|| b.min_lane.cmp(&a.min_lane))
        })
        .expect("at least one group");

    best_group
        .members
        .into_iter()
        .max_by(|&(idx_a, clean_a, w_a), &(idx_b, clean_b, w_b)| {
            clean_a
                .cmp(&clean_b)
                .then_with(|| w_a.total_cmp(&w_b))
                .then_with(|| candidates[idx_b].lane_idx.cmp(&candidates[idx_a].lane_idx))
        })
        .map(|(idx, _, _)| idx)
        .expect("winning group is non-empty")
}

/// Outcome category for `x-hivengine-iq` and `RequestLog`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqDecision {
    N1Deterministic,
    N1Fast,
    Quorum2Hit { completed: usize, launched: usize },
    Vote { completed: usize, launched: usize },
    Consensus { completed: usize, launched: usize },
}

impl IqDecision {
    pub fn header_value(self) -> String {
        match self {
            Self::N1Deterministic => "n1_deterministic".to_owned(),
            Self::N1Fast => "n1_fast".to_owned(),
            Self::Quorum2Hit {
                completed,
                launched,
            } => format!("quorum2_hit({completed}/{launched})"),
            Self::Vote {
                completed,
                launched,
            } => format!("vote({completed}/{launched})"),
            Self::Consensus {
                completed,
                launched,
            } => format!("consensus({completed}/{launched})"),
        }
    }
}

struct IqOutcome {
    winner: LaneResult,
    decision: IqDecision,
}

/// Immutable per-request blueprint used to construct Lane 0 and escalated sibling [`JobRequest`]s.
pub(crate) struct IqRequest {
    pub id: String,
    pub prompt: Vec<u32>,
    pub name_ids: Vec<u32>,
    pub media: Vec<MediaItem>,
    pub granted: u32,
    pub req: Arc<ChatRequest>,
    pub tools: Vec<ToolDef>,
    pub think_budget: Option<ThinkBudgetConfig>,
    pub loop_guard: Option<LoopGuardConfig>,
    pub answer: Answer,
}

struct LaneBuilder {
    id: String,
    prompt: Vec<u32>,
    name_ids: Vec<u32>,
    media: Vec<MediaItem>,
    granted: u32,
    req: Arc<ChatRequest>,
    tools: Vec<ToolDef>,
    think_budget: Option<ThinkBudgetConfig>,
    loop_guard: Option<LoopGuardConfig>,
    serving: Arc<Serving>,
    table: Option<Arc<ByteTable>>,
}

impl LaneBuilder {
    fn build_job(&self, lane_idx: usize, collect_confidence: bool) -> JobRequest {
        let lane_id = if lane_idx == 0 {
            self.id.clone()
        } else {
            format!("{}-iq{lane_idx}", self.id)
        };
        let cfg = OutputConfig {
            mode: Mode::Chat,
            tools: self.tools.clone(),
            tool_choice: self.req.tool_choice.clone(),
            parallel_tool_calls: self.req.parallel_tool_calls,
            stop: self.req.stop.clone(),
            forced_name_ids: self.name_ids.clone(),
            call_id_seed: random_seed_root(),
            think_budget: self.think_budget.clone(),
            loop_guard: self.loop_guard.clone(),
        };
        let output = self.serving.family.output_for_request(
            Arc::clone(&self.serving.specials),
            Arc::clone(&self.serving.table),
            cfg,
            &self.req,
        );
        let seed_root = self.req.params.seed.unwrap_or_else(random_seed_root);
        let chooser = SamplerChooser::new(
            Sampler::new(
                self.req.params.clone(),
                seed_root,
                self.serving.specials.defined_vocab,
                self.serving.specials.masked_special_ids.clone(),
            )
            .with_lossless_spec(self.req.params.seed.is_none()),
        )
        .with_logprobs(self.req.logprobs, self.req.top_logprobs);

        JobRequest {
            id: lane_id.clone(),
            prompt: self.prompt.clone(),
            media: self.media.clone(),
            budget: self.granted,
            chooser: Box::new(chooser),
            output: Box::new(ChatOutput::new(output, lane_id)),
            enable_drafter: self.req.enable_drafter.unwrap_or(true),
            collect_confidence,
        }
    }
}

/// Drain a granted slot to completion. Dropping the returned future before completion drops
/// `grant`, firing [`CancelGuard::drop`] immediately on the engine thread.
async fn collect_lane(
    lane_idx: usize,
    mut grant: SlotGrant,
    table: Option<Arc<ByteTable>>,
) -> Result<LaneResult, ApiError> {
    let mut events = Vec::new();
    let mut folded = Folded::default();
    loop {
        match grant.recv().await {
            Some(TurnEvent::Output(e)) => {
                folded.push(&e);
                events.push(TurnEvent::Output(e));
            }
            Some(TurnEvent::OutputLogprobs { event, logprobs }) => {
                let resolved: Vec<TokenLogprob> = match &table {
                    Some(t) => logprobs.iter().map(|r| r.resolve(t)).collect(),
                    None => Vec::new(),
                };
                folded.push_with_logprobs(&event, &resolved);
                events.push(TurnEvent::OutputLogprobs { event, logprobs });
            }
            Some(TurnEvent::Done { finish, timings }) => {
                grant.disarm();
                drop(grant);
                return Ok(LaneResult {
                    lane_idx,
                    events,
                    folded,
                    finish,
                    timings,
                });
            }
            Some(TurnEvent::Error(err)) => {
                grant.disarm();
                drop(grant);
                return Err(err);
            }
            None => {
                grant.disarm();
                drop(grant);
                return Err(ApiError::engine_error("the engine dropped the request"));
            }
        }
    }
}

type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;

/// In-task concurrent future pool with synchronous drop cancellation (zero spawned tasks).
///
/// On its first poll, every sibling future is polled once so all siblings enqueue simultaneously
/// onto the scheduler (riding `C-Cache-2` shared-prefix KV and batched decode). Calling
/// [`Self::cancel_all`] or dropping the pool synchronously drops every remaining future and its
/// [`SlotGrant`] / [`CancelGuard`].
struct SiblingPool<T> {
    pending: Vec<BoxFuture<T>>,
    ready: VecDeque<T>,
    bootstrapped: bool,
    cursor: usize,
}

impl<T> SiblingPool<T> {
    fn new(pending: Vec<BoxFuture<T>>) -> Self {
        Self {
            pending,
            ready: VecDeque::new(),
            bootstrapped: false,
            cursor: 0,
        }
    }

    fn cancel_all(&mut self) {
        self.pending.clear();
        self.ready.clear();
    }

    async fn next(&mut self) -> Option<T> {
        if let Some(val) = self.ready.pop_front() {
            return Some(val);
        }
        if self.pending.is_empty() {
            return None;
        }
        std::future::poll_fn(|cx| {
            if let Some(val) = self.ready.pop_front() {
                return Poll::Ready(Some(val));
            }
            if !self.bootstrapped {
                self.bootstrapped = true;
                let mut i = 0;
                while i < self.pending.len() {
                    match self.pending[i].as_mut().poll(cx) {
                        Poll::Ready(val) => {
                            drop(self.pending.swap_remove(i));
                            self.ready.push_back(val);
                        }
                        Poll::Pending => {
                            i += 1;
                        }
                    }
                }
                if let Some(val) = self.ready.pop_front() {
                    return Poll::Ready(Some(val));
                }
                if self.pending.is_empty() {
                    return Poll::Ready(None);
                }
                return Poll::Pending;
            }
            let len = self.pending.len();
            if len == 0 {
                return Poll::Ready(None);
            }
            let start = self.cursor % len;
            for offset in 0..len {
                let idx = (start + offset) % len;
                if let Poll::Ready(val) = self.pending[idx].as_mut().poll(cx) {
                    drop(self.pending.swap_remove(idx));
                    self.cursor = if self.pending.is_empty() {
                        0
                    } else {
                        idx % self.pending.len()
                    };
                    return Poll::Ready(Some(val));
                }
            }
            Poll::Pending
        })
        .await
    }
}

/// Core IQ orchestration: run Lane 0, check fast gate, escalate to `effective_lanes - 1`
/// concurrent siblings with instant early-quorum cancellation, and select the winner.
async fn execute_iq(
    builder: LaneBuilder,
    grant0: SlotGrant,
    effective_lanes: usize,
) -> Result<IqOutcome, ApiError> {
    let tools_active = !builder.tools.is_empty();
    let iq_cfg = builder.serving.iq;

    // 1. Run Lane 0 to completion; `collect_lane` drops `grant0` before returning so Slot 0 is
    //    already free before any sibling submits (deadlock-free by construction).
    let mut candidates: Vec<LaneResult> = Vec::with_capacity(effective_lanes);
    let mut last_err: Option<ApiError> = None;

    match collect_lane(0, grant0, builder.table.clone()).await {
        Ok(cand0) => {
            if passes_n1_fast_gate(&cand0, tools_active, &builder.req.tool_choice, &iq_cfg) {
                return Ok(IqOutcome {
                    winner: cand0,
                    decision: IqDecision::N1Fast,
                });
            }
            candidates.push(cand0);
        }
        Err(err) => {
            if err.code == "shutting_down" || builder.serving.scheduler.is_failed() {
                return Err(err);
            }
            last_err = Some(err);
        }
    }

    // 2. Escalate to `effective_lanes - 1` parallel sibling lanes.
    let siblings = effective_lanes.saturating_sub(1);
    let launched = 1 + siblings;
    let mut completed = candidates.len();

    let mut clean_tool_groups: HashMap<ActionKey, Vec<usize>> = HashMap::new();
    let mut clean_text_groups: HashMap<String, Vec<usize>> = HashMap::new();
    let majority = (effective_lanes / 2) + 1;

    // Seed clean-group counters with Lane 0 if Lane 0 was clean.
    if let Some(cand0) = candidates.first()
        && is_clean_candidate(cand0, tools_active, &builder.req.tool_choice)
    {
        if tools_active {
            let key = extract_tool_action_key(&cand0.folded, cand0.lane_idx);
            let eligible = !matches!(key, ActionKey::InvalidTool { .. })
                && !matches!(&key, ActionKey::Text(s) if s.is_empty());
            if eligible {
                clean_tool_groups.entry(key).or_default().push(0);
            }
        } else {
            let key = extract_answer_key(&cand0.folded.content);
            if !key.is_empty() {
                clean_text_groups.entry(key).or_default().push(0);
            }
        }
    }

    let mut pending: Vec<BoxFuture<Result<LaneResult, ApiError>>> = Vec::with_capacity(siblings);
    for lane_idx in 1..=siblings {
        let job = builder.build_job(lane_idx, true);
        let scheduler = builder.serving.scheduler.clone();
        let table = builder.table.clone();
        pending.push(Box::pin(async move {
            let grant = scheduler.submit(job).await?;
            collect_lane(lane_idx, grant, table).await
        }));
    }
    let mut pool = SiblingPool::new(pending);

    while let Some(res) = pool.next().await {
        match res {
            Ok(cand) => {
                let idx = candidates.len();
                let clean = is_clean_candidate(&cand, tools_active, &builder.req.tool_choice);
                candidates.push(cand);
                completed += 1;

                if clean {
                    if tools_active {
                        let key = extract_tool_action_key(
                            &candidates[idx].folded,
                            candidates[idx].lane_idx,
                        );
                        let eligible = !matches!(key, ActionKey::InvalidTool { .. })
                            && !matches!(&key, ActionKey::Text(s) if s.is_empty());
                        if eligible {
                            let group = clean_tool_groups.entry(key).or_default();
                            group.push(idx);
                            if group.len() >= 2 {
                                // Quorum-2 hit: synchronously drop every remaining sibling SlotGrant!
                                pool.cancel_all();
                                let winner_idx = best_index_in_clean_group(&candidates, group);
                                return Ok(IqOutcome {
                                    winner: candidates.swap_remove(winner_idx),
                                    decision: IqDecision::Quorum2Hit {
                                        completed,
                                        launched,
                                    },
                                });
                            }
                        }
                    } else {
                        let key = extract_answer_key(&candidates[idx].folded.content);
                        if !key.is_empty() {
                            let group = clean_text_groups.entry(key).or_default();
                            group.push(idx);
                            if group.len() >= majority {
                                // Strict-majority early consensus: cancel straggler lanes now!
                                pool.cancel_all();
                                let winner_idx = best_index_in_clean_group(&candidates, group);
                                return Ok(IqOutcome {
                                    winner: candidates.swap_remove(winner_idx),
                                    decision: IqDecision::Consensus {
                                        completed,
                                        launched,
                                    },
                                });
                            }
                        }
                    }
                }
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }

    // 3. Fallback: score all completed candidates with confidence-weighted voting.
    if candidates.is_empty() {
        return Err(last_err.unwrap_or_else(|| ApiError::engine_error("all IQ lanes failed")));
    }

    let (winner_idx, decision) = if tools_active {
        let idx = select_weighted_winner(
            &candidates,
            |c| extract_tool_action_key(&c.folded, c.lane_idx),
            true,
            &builder.req.tool_choice,
            iq_cfg.beta,
        );
        (
            idx,
            IqDecision::Vote {
                completed,
                launched,
            },
        )
    } else {
        let idx = select_weighted_winner(
            &candidates,
            |c| extract_answer_key(&c.folded.content),
            false,
            &builder.req.tool_choice,
            iq_cfg.beta,
        );
        (
            idx,
            IqDecision::Consensus {
                completed,
                launched,
            },
        )
    };

    Ok(IqOutcome {
        winner: candidates.swap_remove(winner_idx),
        decision,
    })
}

fn sse_data(v: &Value) -> Bytes {
    Bytes::from(format!("data: {v}\n\n"))
}

enum IqSseState {
    Running(BoxFuture<Result<IqOutcome, ApiError>>),
    Draining,
}

/// SSE response stream for IQ mode (`stream=true`): emits `: keepalive\n\n` comments on
/// `keepalive` while Lane 0 / Quorum-2 runs (zero pollution of `reasoning_content`), then replays
/// the winning candidate's exact OpenAI SSE events. Dropping this stream on client disconnect
/// synchronously drops the orchestration future and cancels all in-flight lanes immediately.
struct IqSseBody {
    ctx: sse::ChunkCtx,
    state: IqSseState,
    include_usage: bool,
    pending: VecDeque<Bytes>,
    keepalive: Duration,
    timer: Pin<Box<Sleep>>,
    log: Option<RequestLog>,
    table: Option<Arc<ByteTable>>,
    completion_offset: usize,
}

impl IqSseBody {
    fn new(
        ctx: sse::ChunkCtx,
        fut: BoxFuture<Result<IqOutcome, ApiError>>,
        include_usage: bool,
        keepalive: Duration,
        log: RequestLog,
        table: Option<Arc<ByteTable>>,
    ) -> Self {
        Self {
            ctx,
            state: IqSseState::Running(fut),
            include_usage,
            pending: VecDeque::new(),
            keepalive,
            timer: Box::pin(tokio::time::sleep(keepalive)),
            log: Some(log),
            table,
            completion_offset: 0,
        }
    }

    fn enqueue_winner(&mut self, outcome: IqOutcome) {
        self.pending.push_back(sse_data(&self.ctx.role()));
        for ev in outcome.winner.events {
            match ev {
                TurnEvent::Output(e) => {
                    if let Some(v) = self.ctx.event(&e) {
                        self.pending.push_back(sse_data(&v));
                    }
                }
                TurnEvent::OutputLogprobs { event, logprobs } => {
                    let resolved: Vec<TokenLogprob> = match &self.table {
                        Some(t) => logprobs.iter().map(|r| r.resolve(t)).collect(),
                        None => Vec::new(),
                    };
                    if let Some(v) =
                        self.ctx
                            .event_with_logprobs(&event, &resolved, &mut self.completion_offset)
                    {
                        self.pending.push_back(sse_data(&v));
                    }
                }
                TurnEvent::Done { .. } | TurnEvent::Error(_) => {}
            }
        }
        self.pending
            .push_back(sse_data(&self.ctx.finish(outcome.winner.finish)));
        if self.include_usage {
            self.pending
                .push_back(sse_data(&self.ctx.usage(&outcome.winner.timings)));
        }
        self.pending
            .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
        if let Some(mut log) = self.log.take() {
            log.iq = Some(outcome.decision.header_value());
            log.done(outcome.winner.finish, &outcome.winner.timings);
        }
    }

    fn enqueue_error(&mut self, err: &ApiError) {
        self.pending.push_back(Bytes::from(error::sse_event(err)));
        if let Some(log) = self.log.take() {
            log.failed(err);
        }
    }
}

impl Stream for IqSseBody {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            if let Some(b) = this.pending.pop_front() {
                let next = Instant::now() + this.keepalive;
                this.timer.as_mut().reset(next);
                return Poll::Ready(Some(Ok(b)));
            }
            match &mut this.state {
                IqSseState::Running(fut) => match fut.as_mut().poll(cx) {
                    Poll::Ready(Ok(outcome)) => {
                        this.state = IqSseState::Draining;
                        this.enqueue_winner(outcome);
                    }
                    Poll::Ready(Err(err)) => {
                        this.state = IqSseState::Draining;
                        this.enqueue_error(&err);
                    }
                    Poll::Pending => {
                        if this.timer.as_mut().poll(cx).is_ready() {
                            let next = Instant::now() + this.keepalive;
                            this.timer.as_mut().reset(next);
                            return Poll::Ready(Some(Ok(Bytes::from_static(b": keepalive\n\n"))));
                        }
                        return Poll::Pending;
                    }
                },
                IqSseState::Draining => return Poll::Ready(None),
            }
        }
    }
}

/// Entry point called by `http/chat.rs` when [`IqRoute::Quorum`] is selected.
pub(crate) async fn run_chat(
    state: Arc<AppState>,
    serving: Arc<Serving>,
    iq_req: IqRequest,
) -> Response<Body> {
    let runtime_slots = serving.scheduler.metrics().snapshot().slots;
    let effective_lanes = serving.iq.effective_lanes(runtime_slots);
    let table =
        (iq_req.answer.ctx.logprobs != sse::LogprobsWire::Off).then(|| Arc::clone(&serving.table));

    let IqRequest {
        id,
        prompt,
        name_ids,
        media,
        granted,
        req,
        tools,
        think_budget,
        loop_guard,
        mut answer,
    } = iq_req;

    let builder = LaneBuilder {
        id,
        prompt,
        name_ids,
        media,
        granted,
        req: Arc::clone(&req),
        tools,
        think_budget,
        loop_guard,
        serving: Arc::clone(&serving),
        table: table.clone(),
    };

    // Deterministic bypass: single-pass `N=1` with zero escalation overhead.
    if should_bypass_deterministic(&req.params, effective_lanes) {
        let label = IqDecision::N1Deterministic.header_value();
        answer.headers.push((
            HeaderName::from_static(HEADER_IQ),
            HeaderValue::from_static("n1_deterministic"),
        ));
        answer.log.iq = Some(label);
        let job = builder.build_job(0, false);
        return run(state, serving, job, answer).await;
    }

    // Submit Lane 0 before sending HTTP headers so queue rejections (429 / 503 / 500) still return
    // standard JSON errors before opening an SSE stream.
    let job0 = builder.build_job(0, true);
    let grant0 = match serving.scheduler.submit(job0).await {
        Ok(g) => g,
        Err(e) => return error::response(&e),
    };

    let Answer {
        ctx,
        stream,
        include_usage,
        mut headers,
        mut log,
    } = answer;

    if stream {
        let fut = Box::pin(execute_iq(builder, grant0, effective_lanes));
        let body = IqSseBody::new(ctx, fut, include_usage, state.config.keepalive, log, table);
        let mut resp = Response::new(Body::from_stream(body));
        headers.push((
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        ));
        headers.push((header::CACHE_CONTROL, HeaderValue::from_static("no-cache")));
        headers.push((
            HeaderName::from_static(HEADER_IQ),
            HeaderValue::from_static("stream"),
        ));
        for (k, v) in headers {
            resp.headers_mut().insert(k, v);
        }
        return resp;
    }

    // Plain (non-streaming) response.
    let outcome = match execute_iq(builder, grant0, effective_lanes).await {
        Ok(o) => o,
        Err(e) => {
            log.failed(&e);
            return error::response(&e);
        }
    };
    let iq_header = outcome.decision.header_value();
    log.iq = Some(iq_header.clone());
    log.done(outcome.winner.finish, &outcome.winner.timings);

    let choice = match ctx.logprobs {
        sse::LogprobsWire::Off => json!({
            "index": 0,
            "message": outcome.winner.folded.chat_message(),
            "finish_reason": outcome.winner.finish.as_str(),
        }),
        _ => json!({
            "index": 0,
            "message": outcome.winner.folded.chat_message(),
            "logprobs": outcome.winner.folded.chat_logprobs(),
            "finish_reason": outcome.winner.finish.as_str(),
        }),
    };
    let body = json!({
        "id": ctx.id,
        "object": "chat.completion",
        "created": ctx.created,
        "model": ctx.model,
        "system_fingerprint": ctx.fingerprint,
        "choices": [choice],
        "usage": sse::usage(&outcome.winner.timings),
    });
    let mut resp = json_response(200, &body);
    for (k, v) in headers {
        resp.headers_mut().insert(k, v);
    }
    if let Ok(v) = HeaderValue::from_str(&iq_header) {
        resp.headers_mut()
            .insert(HeaderName::from_static(HEADER_IQ), v);
    }
    if let Some(stage) = outcome.winner.timings.think_landing_stage {
        resp.headers_mut().insert(
            HeaderName::from_static("x-hivengine-think-landing"),
            HeaderValue::from_static(stage),
        );
    }
    if outcome.winner.timings.loop_guard_tripped {
        resp.headers_mut().insert(
            HeaderName::from_static("x-hivengine-loop-guard"),
            HeaderValue::from_static("tripped"),
        );
    }
    resp
}
