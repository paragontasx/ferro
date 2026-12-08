//! `POST /v1/completions`. The prompt is encoded as given, tag
//! spellings read as tags (the caller writes its own template); nothing is added.

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, Response};
use chat::api::check_completion;
use chat::output::OutputConfig;
use chat::types::{ApiError, PromptInput};

use super::{
    Answer, AppState, ChatOutput, RequestLog, budget, check_model, chooser_with_logprobs,
    chunk_ctx, common_headers, parse_body, random_id, reject, run, sse,
};
use crate::sched::JobRequest;

pub async fn handle(state: Arc<AppState>, _headers: HeaderMap, body: Bytes) -> Response<Body> {
    let serving = match state.ready() {
        Ok(s) => s,
        Err(e) => return reject(&state, &e),
    };
    let value = match parse_body(&body) {
        Ok(v) => v,
        Err(e) => return reject(&state, &e),
    };
    let req = match check_completion(&value, &serving.limits) {
        Ok(r) => r,
        Err(e) => return reject(&state, &e),
    };
    if let Err(e) = check_model(&state, req.model.as_deref()) {
        return reject(&state, &e);
    }
    let prompt = match &req.prompt {
        PromptInput::Tokens(ids) => {
            if let Some(bad) = ids.iter().find(|&&i| i >= serving.limits.defined_vocab) {
                return reject(
                    &state,
                    &ApiError::invalid_value(
                        "prompt",
                        format!(
                            "token id {bad} is outside the vocabulary 0..{}",
                            serving.limits.defined_vocab
                        ),
                    ),
                );
            }
            ids.clone()
        }
        PromptInput::Text(text) => {
            let serving = Arc::clone(&serving);
            let text = text.clone();
            match tokio::task::spawn_blocking(move || serving.encoder.encode_plain(&text)).await {
                Ok(Ok(ids)) => ids,
                Ok(Err(e)) => return reject(&state, &e),
                Err(_) => {
                    return reject(&state, &ApiError::engine_error("prompt encoding failed"));
                }
            }
        }
    };
    let (granted, cut) = match budget(prompt.len(), req.max_tokens, serving.limits.ctx_size) {
        Ok(b) => b,
        Err(e) => return reject(&state, &e),
    };
    let id = format!("cmpl-{}", random_id());
    let mut ignored = req.ignored_warnings.clone();
    if req.enable_drafter.is_some() && !serving.scheduler.has_drafter() {
        ignored.push("enable_drafter".to_owned());
    }
    let headers = common_headers(&id, &ignored, cut);
    let cfg = OutputConfig {
        stop: req.stop.clone(),
        ..OutputConfig::completion()
    };
    let output = serving.family.output(
        Arc::clone(&serving.specials),
        Arc::clone(&serving.table),
        cfg,
    );
    let (want_lp, top_k, lp_wire) = match req.logprobs {
        Some(k) => (
            true,
            k,
            sse::LogprobsWire::Completion {
                include_chosen_in_top: k > 0,
            },
        ),
        None => (false, 0, sse::LogprobsWire::Off),
    };
    let job = JobRequest {
        id: id.clone(),
        prompt,
        media: Vec::new(),
        budget: granted,
        chooser: Box::new(chooser_with_logprobs(
            &req.params,
            &serving.specials,
            want_lp,
            top_k,
        )),
        output: Box::new(ChatOutput::new(output, id.clone())),
        enable_drafter: req.enable_drafter.unwrap_or(true),
        collect_confidence: false,
    };
    let log = RequestLog {
        id: id.clone(),
        route: "completions",
        stream: req.stream,
        effort: None,
        compacted: None,
        iq: None,
        recent: Arc::clone(&state.recent),
    };
    let ctx = chunk_ctx(&state, id, sse::Kind::Completion, lp_wire);
    let answer = Answer {
        ctx,
        stream: req.stream,
        include_usage: req.include_usage,
        headers,
        log,
    };
    run(Arc::clone(&state), serving, job, answer).await
}
