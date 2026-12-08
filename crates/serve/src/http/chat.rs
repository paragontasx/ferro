//! `POST /v1/chat/completions`.

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Response};
use chat::api::check_chat_for;
use chat::loop_guard::LoopGuardConfig;
use chat::output::{Mode, OutputConfig};
use chat::sampler::random_seed_root;
use chat::types::{ApiError, ChatRequest, ToolChoice};

use super::{
    Answer, AppState, ChatOutput, RequestLog, Serving, ThinkCueTokens, budget,
    build_think_budget_config, check_chat_model, chooser_with_logprobs, chunk_ctx, common_headers,
    compact, iq, maybe_encode_loop_guard, maybe_encode_think_cues, parse_body, random_id, reject,
    run, sse,
};
use crate::sched::JobRequest;
use crate::seam::MediaItem;

struct PreparedChat {
    prompt: Vec<u32>,
    name_ids: Vec<u32>,
    media: Vec<MediaItem>,
    think_cues: Option<ThinkCueTokens>,
    loop_guard: Option<LoopGuardConfig>,
    compaction: Option<compact::CompactionReport>,
}

/// Render, encode, decode any images, expand placeholders, and run optional context compaction on
/// a blocking thread.
fn prepare(serving: &Serving, req: &ChatRequest) -> Result<PreparedChat, ApiError> {
    let compact::PreparedPrompt {
        prompt,
        media,
        compaction,
    } = compact::prepare_prompt(serving, req)?;
    let name_ids = match &req.tool_choice {
        ToolChoice::Named(name) => serving.encoder.encode_text_no_added(name)?,
        _ => Vec::new(),
    };
    let think_cues = maybe_encode_think_cues(serving, req)?;
    let loop_guard = maybe_encode_loop_guard(serving, req)?;
    Ok(PreparedChat {
        prompt,
        name_ids,
        media,
        think_cues,
        loop_guard,
        compaction,
    })
}

pub async fn handle(state: Arc<AppState>, _headers: HeaderMap, body: Bytes) -> Response<Body> {
    let serving = match state.ready() {
        Ok(s) => s,
        Err(e) => return reject(&state, &e),
    };
    let value = match parse_body(&body) {
        Ok(v) => v,
        Err(e) => return reject(&state, &e),
    };
    let req = match check_chat_for(&value, &serving.limits, serving.family) {
        Ok(r) => r,
        Err(e) => return reject(&state, &e),
    };
    let iq_route = match check_chat_model(&state, req.model.as_deref(), serving.iq.default_enabled)
    {
        Ok(r) => r,
        Err(e) => return reject(&state, &e),
    };
    let req = Arc::new(req);
    let PreparedChat {
        prompt,
        name_ids,
        media,
        think_cues,
        loop_guard,
        compaction,
    } = {
        let serving = Arc::clone(&serving);
        let req = Arc::clone(&req);
        match tokio::task::spawn_blocking(move || prepare(&serving, &req)).await {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => return reject(&state, &e),
            Err(_) => {
                return reject(&state, &ApiError::engine_error("prompt preparation failed"));
            }
        }
    };
    let (granted, cut) = match budget(prompt.len(), req.max_tokens, serving.limits.ctx_size) {
        Ok(b) => b,
        Err(e) => return reject(&state, &e),
    };
    let id = format!("chatcmpl-{}", random_id());
    let mut ignored = req.ignored_warnings.clone();
    if req.enable_drafter.is_some() && !serving.scheduler.has_drafter() {
        ignored.push("enable_drafter".to_owned());
    }
    let mut headers = common_headers(&id, &ignored, cut);
    let effort = req.effort_header();
    if let Ok(v) = HeaderValue::from_str(&effort) {
        headers.push((HeaderName::from_static("x-hivengine-effort"), v));
    }
    let compacted_log = compaction.map(compact::CompactionReport::header_value);
    if let Some(ref val) = compacted_log
        && let Ok(v) = HeaderValue::from_str(val)
    {
        headers.push((HeaderName::from_static(compact::HEADER_COMPACTED), v));
    }
    let tools = if req.tool_choice == ToolChoice::None {
        Vec::new()
    } else {
        req.tools.clone()
    };
    let think_budget = build_think_budget_config(&req, granted, serving.think_landing, think_cues);
    let log = RequestLog {
        id: id.clone(),
        route: "chat",
        stream: req.stream,
        effort: Some(req.effort_log()),
        compacted: compacted_log,
        iq: None,
        recent: Arc::clone(&state.recent),
    };
    let lp_wire = if req.logprobs {
        sse::LogprobsWire::Chat
    } else {
        sse::LogprobsWire::Off
    };
    let ctx = chunk_ctx(&state, id.clone(), sse::Kind::Chat, lp_wire);
    let answer = Answer {
        ctx,
        stream: req.stream,
        include_usage: req.include_usage,
        headers,
        log,
    };
    if iq_route == iq::IqRoute::Quorum {
        return iq::run_chat(
            Arc::clone(&state),
            serving,
            iq::IqRequest {
                id,
                prompt,
                name_ids,
                media,
                granted,
                req,
                tools,
                think_budget,
                loop_guard,
                answer,
            },
        )
        .await;
    }
    let cfg = OutputConfig {
        mode: Mode::Chat,
        tools,
        tool_choice: req.tool_choice.clone(),
        parallel_tool_calls: req.parallel_tool_calls,
        stop: req.stop.clone(),
        forced_name_ids: name_ids,
        call_id_seed: random_seed_root(),
        think_budget,
        loop_guard,
    };
    let output = serving.family.output_for_request(
        Arc::clone(&serving.specials),
        Arc::clone(&serving.table),
        cfg,
        &req,
    );
    let job = JobRequest {
        id: id.clone(),
        prompt,
        media,
        budget: granted,
        chooser: Box::new(chooser_with_logprobs(
            &req.params,
            &serving.specials,
            req.logprobs,
            req.top_logprobs,
        )),
        output: Box::new(ChatOutput::new(output, id)),
        enable_drafter: req.enable_drafter.unwrap_or(true),
        collect_confidence: false,
    };
    run(Arc::clone(&state), serving, job, answer).await
}
