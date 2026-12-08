//! `HEAD /v1/responses` and `POST /v1/responses` (OpenAI Responses API).
//!
//! Clean-room adapter over [`chat::api::check_chat_for`] and [`crate::sched::Scheduler`]:
//! - Translates Responses items (`instructions`, `input` string or item list, `reasoning` skipped,
//!   consecutive `function_call` / `custom_tool_call` merged into one assistant `tool_calls` turn,
//!   `function_call_output` / `custom_tool_call_output`, multimodal `input_image` `data:` URLs),
//!   `tools` (`function` flat/nested and Codex `custom` freeform tools wrapped as `{"input": str}`),
//!   `reasoning.effort` (`ultra` → `max`), `max_output_tokens`, `tool_choice`, and sampling knobs.
//! - Streams `event: <type>\ndata: <json>\n\n` with monotonic `sequence_number`, keep-alive
//!   comments, and [`CancelGuard`] cancellation on client disconnect, forwarding incremental
//!   `Event::ToolCallArgs` deltas live as `response.function_call_arguments.delta` or unwrapped
//!   `response.custom_tool_call_input.delta`.
//! - Never logs prompt text, output text, tool arguments, image bytes, or API keys.

use std::collections::{HashSet, VecDeque};
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Response, header};
use chat::api::check_chat_for;
use chat::loop_guard::LoopGuardConfig;
use chat::output::{Mode, OutputConfig};
use chat::sampler::random_seed_root;
use chat::types::{ApiError, ChatRequest, Event, Finish, ToolChoice};
use futures_core::Stream;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::{Instant, Sleep};

use super::{
    AppState, ChatOutput, RequestLog, Serving, ThinkCueTokens, budget, build_think_budget_config,
    check_model, chooser, common_headers, compact, error, json_response, maybe_encode_loop_guard,
    maybe_encode_think_cues, parse_body, random_id, reject, unix_now,
};
use crate::sched::{CancelGuard, JobRequest, SlotGrant};
use crate::seam::MediaItem;
use crate::turn::{TurnEvent, TurnTimings};

/// Standard Responses API keys accepted and silently ignored (never 400, never warned).
const RESPONSES_SILENT_KEYS: &[&str] = &[
    "previous_response_id",
    "store",
    "include",
    "client_metadata",
    "service_tier",
    "codex_output_schema",
    "stream_options",
    "prompt_cache_key",
    "text",
    "truncation",
    "metadata",
    "safety_identifier",
    "context_management",
    "prompt_cache_retention",
    "user",
];

/// Keys explicitly translated from a Responses API request into Chat Completions shape.
const RESPONSES_KNOWN_KEYS: &[&str] = &[
    "model",
    "instructions",
    "input",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "reasoning_effort",
    "max_output_tokens",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "stop",
    "seed",
    "stream",
    "enable_drafter",
    "thinking_budget",
    "loop_guard",
    "context_compact",
    "logit_bias",
];

/// Translated Responses request ready for [`check_chat_for`].
#[derive(Clone, Debug)]
pub struct TranslatedRequest {
    pub chat_body: Value,
    pub custom_names: HashSet<String>,
    pub extra_ignored: Vec<String>,
    pub meta: ResponseRequestMeta,
}

/// Echoed request metadata carried on the returned `response` object (never logged).
#[derive(Clone, Debug)]
pub struct ResponseRequestMeta {
    pub instructions: Value,
    pub max_output_tokens: Value,
    pub reasoning: Value,
    pub tools: Value,
    pub tool_choice: Value,
    pub text: Value,
    pub truncation: Value,
    pub metadata: Value,
    pub store: bool,
    pub previous_response_id: Value,
}

/// Static envelope fields shared across every event of one `/v1/responses` turn.
#[derive(Clone, Debug)]
struct ResponseCtx {
    id: String,
    created_at: u64,
    model: String,
    parallel_tool_calls: bool,
    temperature: f32,
    top_p: f32,
    meta: ResponseRequestMeta,
    custom_names: HashSet<String>,
}

impl ResponseCtx {
    fn envelope(
        &self,
        status: &str,
        output: Vec<Value>,
        usage: Value,
        error_obj: Value,
        incomplete_details: Value,
    ) -> Value {
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "error": error_obj,
            "incomplete_details": incomplete_details,
            "instructions": self.meta.instructions,
            "max_output_tokens": self.meta.max_output_tokens,
            "model": self.model,
            "output": output,
            "parallel_tool_calls": self.parallel_tool_calls,
            "previous_response_id": self.meta.previous_response_id,
            "reasoning": self.meta.reasoning,
            "store": self.meta.store,
            "temperature": round_f32(self.temperature),
            "text": self.meta.text,
            "tool_choice": self.meta.tool_choice,
            "tools": self.meta.tools,
            "top_p": round_f32(self.top_p),
            "truncation": self.meta.truncation,
            "usage": usage,
            "metadata": self.meta.metadata,
        })
    }
}

fn round_f32(v: f32) -> f64 {
    (f64::from(v) * 1_000_000.0).round() / 1_000_000.0
}

/// `HEAD /v1/responses`: 200 OK with empty body when ready, 503/500 with empty body otherwise.
pub fn head(state: &AppState) -> Response<Body> {
    match state.ready() {
        Ok(_) => Response::new(Body::empty()),
        Err(e) => {
            let mut resp = error::response(&e);
            *resp.body_mut() = Body::empty();
            resp
        }
    }
}

/// Translate an OpenAI Responses API JSON body into a Chat Completions JSON body plus metadata.
pub fn responses_to_chat_value(body: &Value) -> Result<TranslatedRequest, ApiError> {
    let obj = body
        .as_object()
        .ok_or_else(|| ApiError::invalid_json("request body must be a JSON object"))?;

    let mut chat = Map::new();

    if let Some(v) = obj.get("model") {
        chat.insert("model".to_owned(), v.clone());
    }

    let mut messages: Vec<Value> = Vec::new();
    let instructions_echo = match obj.get("instructions") {
        None | Some(Value::Null) => Value::Null,
        Some(Value::String(s)) => {
            if !s.is_empty() {
                messages.push(json!({"role": "system", "content": s}));
            }
            Value::String(s.clone())
        }
        Some(_) => {
            return Err(ApiError::invalid_value(
                "instructions",
                "instructions must be a string",
            ));
        }
    };

    translate_input(obj.get("input"), &mut messages)?;
    if messages.is_empty() {
        return Err(ApiError::invalid_value(
            "input",
            "input must produce at least one message",
        ));
    }
    chat.insert("messages".to_owned(), Value::Array(messages));

    let (chat_tools, custom_names, raw_tools_echo) = translate_tools(obj.get("tools"))?;
    if let Some(tools_val) = chat_tools {
        chat.insert("tools".to_owned(), tools_val);
    }

    let (chat_tool_choice, raw_tool_choice_echo) = translate_tool_choice(obj.get("tool_choice"))?;
    if let Some(tc_val) = chat_tool_choice {
        chat.insert("tool_choice".to_owned(), tc_val);
    }

    let (effort_val, reasoning_echo) =
        translate_reasoning(obj.get("reasoning"), obj.get("reasoning_effort"))?;
    if let Some(eff) = effort_val {
        chat.insert("reasoning_effort".to_owned(), eff);
    }

    let max_output_tokens_echo = match obj.get("max_output_tokens") {
        Some(v) if !v.is_null() => {
            chat.insert("max_tokens".to_owned(), v.clone());
            v.clone()
        }
        _ => {
            if let Some(v) = obj.get("max_tokens")
                && !v.is_null()
            {
                chat.insert("max_tokens".to_owned(), v.clone());
                v.clone()
            } else {
                Value::Null
            }
        }
    };

    for key in [
        "parallel_tool_calls",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "repeat_penalty",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "seed",
        "stream",
        "enable_drafter",
        "thinking_budget",
        "loop_guard",
        "context_compact",
        "logit_bias",
    ] {
        if let Some(v) = obj.get(key) {
            chat.insert(key.to_owned(), v.clone());
        }
    }

    let mut extra_ignored = Vec::new();
    for key in obj.keys() {
        let k = key.as_str();
        if !RESPONSES_KNOWN_KEYS.contains(&k) && !RESPONSES_SILENT_KEYS.contains(&k) {
            extra_ignored.push(key.clone());
        }
    }

    let store = obj.get("store").and_then(Value::as_bool).unwrap_or(false);
    let text = obj
        .get("text")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({"format": {"type": "text"}}));
    let truncation = obj
        .get("truncation")
        .filter(|v| v.is_string())
        .cloned()
        .unwrap_or_else(|| Value::String("disabled".to_owned()));
    let metadata = obj
        .get("metadata")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let previous_response_id = obj
        .get("previous_response_id")
        .filter(|v| v.is_string())
        .cloned()
        .unwrap_or(Value::Null);

    Ok(TranslatedRequest {
        chat_body: Value::Object(chat),
        custom_names,
        extra_ignored,
        meta: ResponseRequestMeta {
            instructions: instructions_echo,
            max_output_tokens: max_output_tokens_echo,
            reasoning: reasoning_echo,
            tools: raw_tools_echo,
            tool_choice: raw_tool_choice_echo,
            text,
            truncation,
            metadata,
            store,
            previous_response_id,
        },
    })
}

fn translate_input(raw: Option<&Value>, messages: &mut Vec<Value>) -> Result<(), ApiError> {
    let Some(val) = raw else {
        return Err(ApiError::invalid_value("input", "input is required"));
    };
    match val {
        Value::String(s) => {
            messages.push(json!({"role": "user", "content": s}));
            Ok(())
        }
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                translate_input_item(item, idx, messages)?;
            }
            Ok(())
        }
        _ => Err(ApiError::invalid_value(
            "input",
            "input must be a string or an array of input items",
        )),
    }
}

fn translate_input_item(
    item: &Value,
    idx: usize,
    messages: &mut Vec<Value>,
) -> Result<(), ApiError> {
    let param = format!("input[{idx}]");
    let Some(obj) = item.as_object() else {
        return Err(ApiError::invalid_value(
            &param,
            format!("{param} must be an object"),
        ));
    };

    let item_type = match obj.get("type") {
        None | Some(Value::Null) => {
            if obj.contains_key("role") {
                "message"
            } else {
                return Err(ApiError::invalid_value(
                    format!("{param}.type"),
                    format!("{param} must specify a string `type` or `role`"),
                ));
            }
        }
        Some(Value::String(t)) => t.as_str(),
        Some(_) => {
            return Err(ApiError::invalid_value(
                format!("{param}.type"),
                format!("{param}.type must be a string"),
            ));
        }
    };

    match item_type {
        "reasoning" => Ok(()),
        "message" => {
            let role = obj.get("role").and_then(Value::as_str).ok_or_else(|| {
                ApiError::invalid_value(
                    format!("{param}.role"),
                    format!("{param}.role must be a string"),
                )
            })?;
            let content =
                translate_message_content(obj.get("content"), &format!("{param}.content"))?;
            let mut msg = Map::new();
            msg.insert("role".to_owned(), Value::String(role.to_owned()));
            msg.insert("content".to_owned(), content);
            if let Some(name) = obj.get("name")
                && !name.is_null()
            {
                msg.insert("name".to_owned(), name.clone());
            }
            messages.push(Value::Object(msg));
            Ok(())
        }
        "function_call" => {
            let call_id = extract_call_id(obj, &param)?;
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ApiError::invalid_value(
                        format!("{param}.name"),
                        format!("{param}.name must be a non-empty string"),
                    )
                })?;
            let arguments = match obj.get("arguments") {
                None | Some(Value::Null) => "{}".to_owned(),
                Some(Value::String(s)) if s.trim().is_empty() => "{}".to_owned(),
                Some(Value::String(s)) => s.clone(),
                Some(v @ Value::Object(_)) => {
                    serde_json::to_string(v).expect("JSON object serializes")
                }
                Some(_) => {
                    return Err(ApiError::invalid_value(
                        format!("{param}.arguments"),
                        format!("{param}.arguments must be a JSON string or object"),
                    ));
                }
            };
            push_assistant_tool_call(
                messages,
                json!({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    },
                }),
            );
            Ok(())
        }
        "custom_tool_call" => {
            let call_id = extract_call_id(obj, &param)?;
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ApiError::invalid_value(
                        format!("{param}.name"),
                        format!("{param}.name must be a non-empty string"),
                    )
                })?;
            let raw_input = match obj.get("input") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(other) => serde_json::to_string(other).expect("JSON value serializes"),
            };
            let wrapped =
                serde_json::to_string(&json!({"input": raw_input})).expect("JSON serializes");
            push_assistant_tool_call(
                messages,
                json!({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": wrapped,
                    },
                }),
            );
            Ok(())
        }
        "function_call_output" | "custom_tool_call_output" => {
            let mut msg = Map::new();
            msg.insert("role".to_owned(), Value::String("tool".to_owned()));
            if let Some(cid) = obj.get("call_id").and_then(Value::as_str)
                && !cid.is_empty()
            {
                msg.insert("tool_call_id".to_owned(), Value::String(cid.to_owned()));
            }
            if let Some(name) = obj.get("name").and_then(Value::as_str)
                && !name.is_empty()
            {
                msg.insert("name".to_owned(), Value::String(name.to_owned()));
            }
            let content = translate_tool_output(obj.get("output"), &format!("{param}.output"))?;
            msg.insert("content".to_owned(), content);
            messages.push(Value::Object(msg));
            Ok(())
        }
        other => Err(ApiError::invalid_value(
            format!("{param}.type"),
            format!("unsupported input item type `{other}`"),
        )),
    }
}

fn extract_call_id(obj: &Map<String, Value>, param: &str) -> Result<String, ApiError> {
    if let Some(s) = obj
        .get("call_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return Ok(s.to_owned());
    }
    if let Some(s) = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return Ok(s.to_owned());
    }
    Err(ApiError::invalid_value(
        format!("{param}.call_id"),
        format!("{param} requires a non-empty string `call_id`"),
    ))
}

/// Merge consecutive tool-call items (or tool calls immediately following an unnamed assistant
/// message in the same turn) into a single assistant message with `tool_calls`.
fn push_assistant_tool_call(messages: &mut Vec<Value>, call: Value) {
    if let Some(Value::Object(last)) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some("assistant")
        && last.get("name").is_none_or(Value::is_null)
    {
        if let Some(Value::Array(arr)) = last.get_mut("tool_calls") {
            arr.push(call);
            return;
        }
        last.insert("tool_calls".to_owned(), Value::Array(vec![call]));
        return;
    }
    messages.push(json!({
        "role": "assistant",
        "content": Value::Null,
        "tool_calls": [call],
    }));
}

fn translate_message_content(raw: Option<&Value>, param: &str) -> Result<Value, ApiError> {
    match raw {
        None | Some(Value::Null) => Ok(Value::String(String::new())),
        Some(Value::String(s)) => Ok(Value::String(s.clone())),
        Some(Value::Array(parts)) => translate_content_parts(parts, param),
        Some(_) => Err(ApiError::invalid_value(
            param,
            format!("{param} must be a string, array, or null"),
        )),
    }
}

fn translate_tool_output(raw: Option<&Value>, param: &str) -> Result<Value, ApiError> {
    match raw {
        None | Some(Value::Null) => Ok(Value::String(String::new())),
        Some(Value::String(s)) => Ok(Value::String(s.clone())),
        Some(Value::Array(parts)) => {
            if parts.is_empty() {
                return Ok(Value::String(String::new()));
            }
            let looks_like_parts = parts
                .iter()
                .all(|p| p.is_string() || p.get("type").is_some_and(Value::is_string));
            if looks_like_parts {
                translate_content_parts(parts, param)
            } else {
                Ok(Value::String(
                    serde_json::to_string(parts).expect("JSON array serializes"),
                ))
            }
        }
        Some(other) => Ok(Value::String(
            serde_json::to_string(other).expect("JSON value serializes"),
        )),
    }
}

fn translate_content_parts(parts: &[Value], param: &str) -> Result<Value, ApiError> {
    let mut out = Vec::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
        let pparam = format!("{param}[{i}]");
        match part {
            Value::String(s) => out.push(json!({"type": "text", "text": s})),
            Value::Object(pobj) => {
                let ty = match pobj.get("type") {
                    Some(Value::String(t)) => t.as_str(),
                    None => {
                        if let Some(Value::String(s)) = pobj.get("text") {
                            out.push(json!({"type": "text", "text": s}));
                            continue;
                        }
                        return Err(ApiError::invalid_value(
                            &pparam,
                            format!("{pparam} must have a string `type`"),
                        ));
                    }
                    Some(_) => {
                        return Err(ApiError::invalid_value(
                            format!("{pparam}.type"),
                            format!("{pparam}.type must be a string"),
                        ));
                    }
                };
                match ty {
                    "text" | "input_text" | "output_text" => {
                        let text = pobj.get("text").and_then(Value::as_str).ok_or_else(|| {
                            ApiError::invalid_value(
                                format!("{pparam}.text"),
                                format!("{pparam}.text must be a string"),
                            )
                        })?;
                        out.push(json!({"type": "text", "text": text}));
                    }
                    "refusal" => {
                        let text = pobj.get("refusal").and_then(Value::as_str).unwrap_or("");
                        out.push(json!({"type": "text", "text": text}));
                    }
                    "input_image" | "image_url" => {
                        let iu = extract_image_url_object(pobj, &pparam)?;
                        out.push(json!({"type": "image_url", "image_url": iu}));
                    }
                    other => {
                        return Err(ApiError::unsupported_content(
                            &pparam,
                            format!("unsupported content part type `{other}`"),
                        ));
                    }
                }
            }
            _ => {
                return Err(ApiError::invalid_value(
                    &pparam,
                    format!("{pparam} must be a string or object"),
                ));
            }
        }
    }
    if out.is_empty() {
        return Ok(Value::String(String::new()));
    }
    if out.len() == 1
        && out[0].get("type").and_then(Value::as_str) == Some("text")
        && let Some(text) = out[0].get("text").and_then(Value::as_str)
    {
        return Ok(Value::String(text.to_owned()));
    }
    Ok(Value::Array(out))
}

/// Extract an OpenAI `image_url` object (`{"url": ..., ["detail": ...]}`) from a Responses
/// `input_image` or Chat `image_url` part without ever echoing URL bytes in error messages.
fn extract_image_url_object(pobj: &Map<String, Value>, pparam: &str) -> Result<Value, ApiError> {
    if let Some(iu) = pobj.get("image_url") {
        match iu {
            Value::String(url) => {
                let mut m = Map::new();
                m.insert("url".to_owned(), Value::String(url.clone()));
                if let Some(detail) = pobj.get("detail")
                    && !detail.is_null()
                {
                    m.insert("detail".to_owned(), detail.clone());
                }
                return Ok(Value::Object(m));
            }
            Value::Object(m) => return Ok(Value::Object(m.clone())),
            _ => {
                return Err(ApiError::invalid_value(
                    format!("{pparam}.image_url"),
                    format!("{pparam}.image_url must be a data: URL string or object"),
                ));
            }
        }
    }
    if let Some(Value::String(url)) = pobj.get("url") {
        let mut m = Map::new();
        m.insert("url".to_owned(), Value::String(url.clone()));
        if let Some(detail) = pobj.get("detail")
            && !detail.is_null()
        {
            m.insert("detail".to_owned(), detail.clone());
        }
        return Ok(Value::Object(m));
    }
    Err(ApiError::invalid_value(
        format!("{pparam}.image_url"),
        format!("{pparam}.image_url is required and must be a data: URL string"),
    ))
}

fn translate_tools(
    raw: Option<&Value>,
) -> Result<(Option<Value>, HashSet<String>, Value), ApiError> {
    let Some(val) = raw else {
        return Ok((None, HashSet::new(), Value::Array(Vec::new())));
    };
    if val.is_null() {
        return Ok((None, HashSet::new(), Value::Array(Vec::new())));
    }
    let Some(arr) = val.as_array() else {
        return Err(ApiError::invalid_value("tools", "tools must be an array"));
    };

    let mut chat_tools = Vec::with_capacity(arr.len());
    let mut custom_names = HashSet::new();

    for (idx, item) in arr.iter().enumerate() {
        let param = format!("tools[{idx}]");
        let Some(tobj) = item.as_object() else {
            return Err(ApiError::invalid_value(
                &param,
                format!("{param} must be an object"),
            ));
        };
        let ty = tobj.get("type").and_then(Value::as_str).ok_or_else(|| {
            ApiError::invalid_value(
                format!("{param}.type"),
                format!("{param}.type must be \"function\" or \"custom\""),
            )
        })?;

        match ty {
            "function" => {
                let func_src = match tobj.get("function") {
                    Some(Value::Object(f)) => f,
                    Some(_) => {
                        return Err(ApiError::invalid_value(
                            format!("{param}.function"),
                            format!("{param}.function must be an object"),
                        ));
                    }
                    None => tobj,
                };
                let name = func_src
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        ApiError::invalid_value(
                            format!("{param}.name"),
                            format!("{param} function name must be a non-empty string"),
                        )
                    })?;
                let mut f = Map::new();
                f.insert("name".to_owned(), Value::String(name.to_owned()));
                if let Some(desc) = func_src.get("description")
                    && !desc.is_null()
                {
                    f.insert("description".to_owned(), desc.clone());
                }
                if let Some(params) = func_src.get("parameters")
                    && !params.is_null()
                {
                    f.insert("parameters".to_owned(), params.clone());
                }
                if let Some(strict) = func_src.get("strict")
                    && !strict.is_null()
                {
                    f.insert("strict".to_owned(), strict.clone());
                }
                chat_tools.push(json!({"type": "function", "function": Value::Object(f)}));
            }
            "custom" => {
                let name = tobj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        ApiError::invalid_value(
                            format!("{param}.name"),
                            format!("{param}.name must be a non-empty string"),
                        )
                    })?;
                let mut f = Map::new();
                f.insert("name".to_owned(), Value::String(name.to_owned()));
                if let Some(desc) = tobj.get("description")
                    && !desc.is_null()
                {
                    f.insert("description".to_owned(), desc.clone());
                }
                f.insert(
                    "parameters".to_owned(),
                    json!({
                        "type": "object",
                        "properties": {
                            "input": {
                                "type": "string",
                                "description": "Raw input payload for the custom tool."
                            }
                        },
                        "required": ["input"],
                        "additionalProperties": false
                    }),
                );
                custom_names.insert(name.to_owned());
                chat_tools.push(json!({"type": "function", "function": Value::Object(f)}));
            }
            other => {
                return Err(ApiError::invalid_value(
                    format!("{param}.type"),
                    format!("unsupported tool type `{other}`; expected \"function\" or \"custom\""),
                ));
            }
        }
    }

    Ok((Some(Value::Array(chat_tools)), custom_names, val.clone()))
}

fn translate_tool_choice(raw: Option<&Value>) -> Result<(Option<Value>, Value), ApiError> {
    let Some(val) = raw else {
        return Ok((None, Value::String("auto".to_owned())));
    };
    if val.is_null() {
        return Ok((None, Value::String("auto".to_owned())));
    }
    match val {
        Value::String(s) => Ok((Some(Value::String(s.clone())), val.clone())),
        Value::Object(tc) => {
            let ty = tc.get("type").and_then(Value::as_str).ok_or_else(|| {
                ApiError::invalid_value(
                    "tool_choice",
                    "tool_choice object must have type \"function\" or \"custom\"",
                )
            })?;
            match ty {
                "function" | "custom" => {
                    let name = tc
                        .get("name")
                        .and_then(Value::as_str)
                        .or_else(|| {
                            tc.get("function")
                                .and_then(Value::as_object)
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                        })
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            ApiError::invalid_value(
                                "tool_choice",
                                "tool_choice object must specify a non-empty `name`",
                            )
                        })?;
                    Ok((
                        Some(json!({"type": "function", "function": {"name": name}})),
                        val.clone(),
                    ))
                }
                other => Err(ApiError::invalid_value(
                    "tool_choice",
                    format!(
                        "unsupported tool_choice type `{other}`; expected \"function\" or \"custom\""
                    ),
                )),
            }
        }
        _ => Err(ApiError::invalid_value(
            "tool_choice",
            "tool_choice must be \"auto\", \"none\", \"required\", or a tool object",
        )),
    }
}

fn map_effort_value(v: &Value, param: &str) -> Result<Option<Value>, ApiError> {
    match v {
        Value::Null => Ok(None),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.eq_ignore_ascii_case("ultra") {
                Ok(Some(Value::String("max".to_owned())))
            } else {
                Ok(Some(Value::String(trimmed.to_owned())))
            }
        }
        Value::Number(_) => Ok(Some(v.clone())),
        _ => Err(ApiError::invalid_value(
            param,
            format!("{param} must be a string or a number"),
        )),
    }
}

fn translate_reasoning(
    reasoning: Option<&Value>,
    top_effort: Option<&Value>,
) -> Result<(Option<Value>, Value), ApiError> {
    let mut summary = Value::Null;
    let effort = match reasoning {
        None | Some(Value::Null) => match top_effort {
            Some(v) => map_effort_value(v, "reasoning_effort")?,
            None => None,
        },
        Some(Value::Object(obj)) => {
            if let Some(s) = obj.get("summary") {
                summary = s.clone();
            }
            match obj.get("effort") {
                Some(v) => map_effort_value(v, "reasoning.effort")?,
                None => match top_effort {
                    Some(v) => map_effort_value(v, "reasoning_effort")?,
                    None => None,
                },
            }
        }
        Some(_) => {
            return Err(ApiError::invalid_value(
                "reasoning",
                "reasoning must be an object",
            ));
        }
    };
    let echo = json!({
        "effort": effort.clone().unwrap_or(Value::Null),
        "summary": summary,
    });
    Ok((effort, echo))
}

/// Incremental unwrapper for Codex `custom` tool arguments (`{"input": "..."}` → raw string).
///
/// Streams unescaped characters live on every fragment while buffering the small prefix before
/// `"input":"` so non-standard or reordered JSON falls back cleanly on completion.
#[derive(Clone, Debug)]
struct CustomInputUnwrapper {
    phase: UnwrapPhase,
    raw_buf: String,
    key_buf: String,
    in_escape: bool,
    unicode_buf: Option<String>,
    pending_hi: Option<u16>,
    completed_cleanly: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnwrapPhase {
    ExpectOpenBrace,
    ExpectKeyQuote,
    ReadKey { escape: bool },
    ExpectColon,
    ExpectValueQuote,
    StreamingString,
    Done,
    Fallback,
}

impl CustomInputUnwrapper {
    fn new() -> Self {
        Self {
            phase: UnwrapPhase::ExpectOpenBrace,
            raw_buf: String::new(),
            key_buf: String::new(),
            in_escape: false,
            unicode_buf: None,
            pending_hi: None,
            completed_cleanly: false,
        }
    }

    fn enter_fallback(&mut self) {
        self.key_buf.clear();
        self.phase = UnwrapPhase::Fallback;
    }

    fn flush_pending_hi(&mut self, out: &mut String) {
        if self.pending_hi.take().is_some() {
            out.push('\u{FFFD}');
        }
    }

    fn push_unicode_unit(&mut self, unit: u16, out: &mut String) {
        if (0xD800..=0xDBFF).contains(&unit) {
            self.flush_pending_hi(out);
            self.pending_hi = Some(unit);
        } else if (0xDC00..=0xDFFF).contains(&unit) {
            if let Some(hi) = self.pending_hi.take() {
                let cp = 0x10000 + (((u32::from(hi) - 0xD800) << 10) | (u32::from(unit) - 0xDC00));
                out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
            } else {
                out.push('\u{FFFD}');
            }
        } else {
            self.flush_pending_hi(out);
            out.push(char::from_u32(u32::from(unit)).unwrap_or('\u{FFFD}'));
        }
    }

    fn push(&mut self, fragment: &str) -> String {
        if fragment.is_empty() {
            return String::new();
        }
        match self.phase {
            UnwrapPhase::Done => return String::new(),
            UnwrapPhase::Fallback => {
                self.raw_buf.push_str(fragment);
                return String::new();
            }
            UnwrapPhase::StreamingString => {}
            _ => {
                self.raw_buf.push_str(fragment);
            }
        }

        let mut delta = String::new();
        for ch in fragment.chars() {
            match self.phase {
                UnwrapPhase::Done | UnwrapPhase::Fallback => break,
                UnwrapPhase::ExpectOpenBrace => {
                    if ch.is_ascii_whitespace() {
                        continue;
                    }
                    if ch == '{' {
                        self.phase = UnwrapPhase::ExpectKeyQuote;
                    } else {
                        self.enter_fallback();
                    }
                }
                UnwrapPhase::ExpectKeyQuote => {
                    if ch.is_ascii_whitespace() {
                        continue;
                    }
                    if ch == '"' {
                        self.key_buf.clear();
                        self.phase = UnwrapPhase::ReadKey { escape: false };
                    } else {
                        self.enter_fallback();
                    }
                }
                UnwrapPhase::ReadKey { escape } => {
                    if escape {
                        self.key_buf.push(ch);
                        self.phase = UnwrapPhase::ReadKey { escape: false };
                    } else if ch == '\\' {
                        self.key_buf.push(ch);
                        self.phase = UnwrapPhase::ReadKey { escape: true };
                    } else if ch == '"' {
                        if self.key_buf == "input" {
                            self.key_buf.clear();
                            self.phase = UnwrapPhase::ExpectColon;
                        } else {
                            self.enter_fallback();
                        }
                    } else if self.key_buf.len() > 32 {
                        self.enter_fallback();
                    } else {
                        self.key_buf.push(ch);
                    }
                }
                UnwrapPhase::ExpectColon => {
                    if ch.is_ascii_whitespace() {
                        continue;
                    }
                    if ch == ':' {
                        self.phase = UnwrapPhase::ExpectValueQuote;
                    } else {
                        self.enter_fallback();
                    }
                }
                UnwrapPhase::ExpectValueQuote => {
                    if ch.is_ascii_whitespace() {
                        continue;
                    }
                    if ch == '"' {
                        self.raw_buf.clear();
                        self.phase = UnwrapPhase::StreamingString;
                    } else {
                        self.enter_fallback();
                    }
                }
                UnwrapPhase::StreamingString => {
                    if let Some(ref mut ubuf) = self.unicode_buf {
                        ubuf.push(ch);
                        if ubuf.len() == 4 {
                            let hex = self.unicode_buf.take().expect("unicode_buf set");
                            if let Ok(unit) = u16::from_str_radix(&hex, 16) {
                                self.push_unicode_unit(unit, &mut delta);
                            } else {
                                self.flush_pending_hi(&mut delta);
                                delta.push('\u{FFFD}');
                            }
                        }
                        continue;
                    }
                    if self.in_escape {
                        self.in_escape = false;
                        if ch == 'u' {
                            self.unicode_buf = Some(String::with_capacity(4));
                            continue;
                        }
                        self.flush_pending_hi(&mut delta);
                        match ch {
                            '"' => delta.push('"'),
                            '\\' => delta.push('\\'),
                            '/' => delta.push('/'),
                            'b' => delta.push('\u{0008}'),
                            'f' => delta.push('\u{000C}'),
                            'n' => delta.push('\n'),
                            'r' => delta.push('\r'),
                            't' => delta.push('\t'),
                            other => delta.push(other),
                        }
                        continue;
                    }
                    if ch == '\\' {
                        self.in_escape = true;
                    } else if ch == '"' {
                        self.flush_pending_hi(&mut delta);
                        self.completed_cleanly = true;
                        self.phase = UnwrapPhase::Done;
                    } else {
                        self.flush_pending_hi(&mut delta);
                        delta.push(ch);
                    }
                }
            }
        }
        delta
    }

    fn finish(&mut self) -> String {
        let mut tail = String::new();
        match self.phase {
            UnwrapPhase::Done => {}
            UnwrapPhase::StreamingString => {
                self.flush_pending_hi(&mut tail);
                self.unicode_buf = None;
                self.in_escape = false;
            }
            UnwrapPhase::Fallback => {
                let raw = std::mem::take(&mut self.raw_buf);
                if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
                    self.completed_cleanly = true;
                    match parsed {
                        Value::Object(mut m) => {
                            if let Some(v) = m.remove("input") {
                                match v {
                                    Value::String(s) => tail.push_str(&s),
                                    other => tail.push_str(
                                        &serde_json::to_string(&other)
                                            .expect("JSON value serializes"),
                                    ),
                                }
                            } else {
                                tail.push_str(&raw);
                            }
                        }
                        Value::String(s) => tail.push_str(&s),
                        _ => tail.push_str(&raw),
                    }
                } else {
                    tail.push_str(&raw);
                }
            }
            _ => {
                // Still before `"input":"` when truncated; flush raw prefix if any.
                let raw = std::mem::take(&mut self.raw_buf);
                if !raw.is_empty()
                    && let Ok(Value::Object(mut m)) = serde_json::from_str::<Value>(&raw)
                    && let Some(Value::String(s)) = m.remove("input")
                {
                    self.completed_cleanly = true;
                    tail.push_str(&s);
                }
            }
        }
        tail
    }

    fn is_complete(&self) -> bool {
        self.completed_cleanly
    }
}

/// Active output item currently receiving streamed deltas.
enum ActiveItem {
    Reasoning {
        output_index: usize,
        item_id: String,
        text: String,
    },
    Message {
        output_index: usize,
        item_id: String,
        text: String,
    },
    FunctionCall {
        output_index: usize,
        tool_index: usize,
        item_id: String,
        call_id: String,
        name: String,
        arguments: String,
    },
    CustomToolCall {
        output_index: usize,
        tool_index: usize,
        item_id: String,
        call_id: String,
        name: String,
        input: String,
        unwrapper: CustomInputUnwrapper,
    },
}

/// Shared state machine driving BOTH streaming SSE and plain JSON `/v1/responses` output.
struct ResponseAssembler {
    ctx: ResponseCtx,
    seq: u64,
    next_output_index: usize,
    active: Option<ActiveItem>,
    completed_output: Vec<Value>,
    completed_tool_calls: usize,
}

impl ResponseAssembler {
    fn new(ctx: ResponseCtx) -> Self {
        Self {
            ctx,
            seq: 0,
            next_output_index: 0,
            active: None,
            completed_output: Vec::new(),
            completed_tool_calls: 0,
        }
    }

    fn emit(&mut self, event_type: &str, mut payload: Map<String, Value>, out: &mut Vec<Bytes>) {
        payload.insert("type".to_owned(), Value::String(event_type.to_owned()));
        payload.insert("sequence_number".to_owned(), json!(self.seq));
        self.seq += 1;
        let v = Value::Object(payload);
        out.push(Bytes::from(format!("event: {event_type}\ndata: {v}\n\n")));
    }

    /// Initial `response.created` and `response.in_progress` frames emitted once the slot starts.
    fn start_frames(&mut self) -> Vec<Bytes> {
        let mut out = Vec::with_capacity(2);
        let resp = self.ctx.envelope(
            "in_progress",
            Vec::new(),
            Value::Null,
            Value::Null,
            Value::Null,
        );
        let mut p1 = Map::new();
        p1.insert("response".to_owned(), resp.clone());
        self.emit("response.created", p1, &mut out);

        let mut p2 = Map::new();
        p2.insert("response".to_owned(), resp);
        self.emit("response.in_progress", p2, &mut out);
        out
    }

    fn on_output(&mut self, ev: &Event, out: &mut Vec<Bytes>) {
        match ev {
            Event::Reasoning(delta) => {
                if delta.is_empty() {
                    return;
                }
                if !matches!(self.active, Some(ActiveItem::Reasoning { .. })) {
                    self.close_active(false, out);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("rs_{}", random_id());
                    let item = json!({
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": [],
                    });
                    let mut p = Map::new();
                    p.insert("output_index".to_owned(), json!(output_index));
                    p.insert("item".to_owned(), item);
                    self.emit("response.output_item.added", p, out);
                    self.active = Some(ActiveItem::Reasoning {
                        output_index,
                        item_id,
                        text: String::new(),
                    });
                }
                let (item_id, output_index) = match self.active.as_mut() {
                    Some(ActiveItem::Reasoning {
                        output_index,
                        item_id,
                        text,
                    }) => {
                        text.push_str(delta);
                        (item_id.clone(), *output_index)
                    }
                    _ => unreachable!(),
                };
                let mut p = Map::new();
                p.insert("item_id".to_owned(), Value::String(item_id));
                p.insert("output_index".to_owned(), json!(output_index));
                p.insert("summary_index".to_owned(), json!(0));
                p.insert("delta".to_owned(), Value::String(delta.clone()));
                self.emit("response.reasoning_summary_text.delta", p, out);
            }
            Event::Content(delta) => {
                if delta.is_empty() {
                    return;
                }
                if !matches!(self.active, Some(ActiveItem::Message { .. })) {
                    self.close_active(false, out);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("msg_{}", random_id());
                    let item = json!({
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    });
                    let mut p1 = Map::new();
                    p1.insert("output_index".to_owned(), json!(output_index));
                    p1.insert("item".to_owned(), item);
                    self.emit("response.output_item.added", p1, out);

                    let mut p2 = Map::new();
                    p2.insert("item_id".to_owned(), Value::String(item_id.clone()));
                    p2.insert("output_index".to_owned(), json!(output_index));
                    p2.insert("content_index".to_owned(), json!(0));
                    p2.insert(
                        "part".to_owned(),
                        json!({"type": "output_text", "text": "", "annotations": []}),
                    );
                    self.emit("response.content_part.added", p2, out);

                    self.active = Some(ActiveItem::Message {
                        output_index,
                        item_id,
                        text: String::new(),
                    });
                }
                let (item_id, output_index) = match self.active.as_mut() {
                    Some(ActiveItem::Message {
                        output_index,
                        item_id,
                        text,
                    }) => {
                        text.push_str(delta);
                        (item_id.clone(), *output_index)
                    }
                    _ => unreachable!(),
                };
                let mut p = Map::new();
                p.insert("item_id".to_owned(), Value::String(item_id));
                p.insert("output_index".to_owned(), json!(output_index));
                p.insert("content_index".to_owned(), json!(0));
                p.insert("delta".to_owned(), Value::String(delta.clone()));
                self.emit("response.output_text.delta", p, out);
            }
            Event::ToolCallStart { index, id, name } => {
                self.close_active(false, out);
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                if self.ctx.custom_names.contains(name) {
                    let item_id = format!("ctc_{}", random_id());
                    let item = json!({
                        "id": item_id,
                        "type": "custom_tool_call",
                        "status": "in_progress",
                        "call_id": id,
                        "name": name,
                        "input": "",
                    });
                    let mut p = Map::new();
                    p.insert("output_index".to_owned(), json!(output_index));
                    p.insert("item".to_owned(), item);
                    self.emit("response.output_item.added", p, out);
                    self.active = Some(ActiveItem::CustomToolCall {
                        output_index,
                        tool_index: *index,
                        item_id,
                        call_id: id.clone(),
                        name: name.clone(),
                        input: String::new(),
                        unwrapper: CustomInputUnwrapper::new(),
                    });
                } else {
                    let item_id = format!("fc_{}", random_id());
                    let item = json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": id,
                        "name": name,
                        "arguments": "",
                    });
                    let mut p = Map::new();
                    p.insert("output_index".to_owned(), json!(output_index));
                    p.insert("item".to_owned(), item);
                    self.emit("response.output_item.added", p, out);
                    self.active = Some(ActiveItem::FunctionCall {
                        output_index,
                        tool_index: *index,
                        item_id,
                        call_id: id.clone(),
                        name: name.clone(),
                        arguments: String::new(),
                    });
                }
            }
            Event::ToolCallArgs { index, fragment } => {
                if fragment.is_empty() {
                    return;
                }
                match self.active.as_mut() {
                    Some(ActiveItem::FunctionCall {
                        output_index,
                        tool_index,
                        item_id,
                        arguments,
                        ..
                    }) if *tool_index == *index => {
                        arguments.push_str(fragment);
                        let item_id = item_id.clone();
                        let output_index = *output_index;
                        let mut p = Map::new();
                        p.insert("item_id".to_owned(), Value::String(item_id));
                        p.insert("output_index".to_owned(), json!(output_index));
                        p.insert("delta".to_owned(), Value::String(fragment.clone()));
                        self.emit("response.function_call_arguments.delta", p, out);
                    }
                    Some(ActiveItem::CustomToolCall {
                        output_index,
                        tool_index,
                        item_id,
                        input,
                        unwrapper,
                        ..
                    }) if *tool_index == *index => {
                        let delta = unwrapper.push(fragment);
                        if !delta.is_empty() {
                            input.push_str(&delta);
                            let item_id = item_id.clone();
                            let output_index = *output_index;
                            let mut p = Map::new();
                            p.insert("item_id".to_owned(), Value::String(item_id));
                            p.insert("output_index".to_owned(), json!(output_index));
                            p.insert("delta".to_owned(), Value::String(delta));
                            self.emit("response.custom_tool_call_input.delta", p, out);
                        }
                    }
                    _ => {}
                }
            }
            Event::End(_) => {}
        }
    }

    fn close_active(&mut self, length_cut: bool, out: &mut Vec<Bytes>) {
        let Some(active) = self.active.take() else {
            return;
        };
        match active {
            ActiveItem::Reasoning {
                output_index,
                item_id,
                text,
            } => {
                let mut p1 = Map::new();
                p1.insert("item_id".to_owned(), Value::String(item_id.clone()));
                p1.insert("output_index".to_owned(), json!(output_index));
                p1.insert("summary_index".to_owned(), json!(0));
                p1.insert("text".to_owned(), Value::String(text.clone()));
                self.emit("response.reasoning_summary_text.done", p1, out);

                let status = if length_cut {
                    "incomplete"
                } else {
                    "completed"
                };
                let item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": status,
                    "summary": [{"type": "summary_text", "text": text}],
                });
                let mut p2 = Map::new();
                p2.insert("output_index".to_owned(), json!(output_index));
                p2.insert("item".to_owned(), item.clone());
                self.emit("response.output_item.done", p2, out);
                self.completed_output.push(item);
            }
            ActiveItem::Message {
                output_index,
                item_id,
                text,
            } => {
                let mut p1 = Map::new();
                p1.insert("item_id".to_owned(), Value::String(item_id.clone()));
                p1.insert("output_index".to_owned(), json!(output_index));
                p1.insert("content_index".to_owned(), json!(0));
                p1.insert("text".to_owned(), Value::String(text.clone()));
                self.emit("response.output_text.done", p1, out);

                let part = json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                });
                let mut p2 = Map::new();
                p2.insert("item_id".to_owned(), Value::String(item_id.clone()));
                p2.insert("output_index".to_owned(), json!(output_index));
                p2.insert("content_index".to_owned(), json!(0));
                p2.insert("part".to_owned(), part.clone());
                self.emit("response.content_part.done", p2, out);

                let status = if length_cut {
                    "incomplete"
                } else {
                    "completed"
                };
                let item = json!({
                    "id": item_id,
                    "type": "message",
                    "status": status,
                    "role": "assistant",
                    "content": [part],
                });
                let mut p3 = Map::new();
                p3.insert("output_index".to_owned(), json!(output_index));
                p3.insert("item".to_owned(), item.clone());
                self.emit("response.output_item.done", p3, out);
                self.completed_output.push(item);
            }
            ActiveItem::FunctionCall {
                output_index,
                item_id,
                call_id,
                name,
                arguments,
                ..
            } => {
                let is_complete = if length_cut {
                    !arguments.trim().is_empty()
                        && serde_json::from_str::<Value>(&arguments).is_ok()
                } else {
                    true
                };
                if is_complete {
                    self.completed_tool_calls += 1;
                }
                let mut p1 = Map::new();
                p1.insert("item_id".to_owned(), Value::String(item_id.clone()));
                p1.insert("output_index".to_owned(), json!(output_index));
                p1.insert("name".to_owned(), Value::String(name.clone()));
                p1.insert("arguments".to_owned(), Value::String(arguments.clone()));
                self.emit("response.function_call_arguments.done", p1, out);

                let status = if is_complete {
                    "completed"
                } else {
                    "incomplete"
                };
                let item = json!({
                    "id": item_id,
                    "type": "function_call",
                    "status": status,
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                });
                let mut p2 = Map::new();
                p2.insert("output_index".to_owned(), json!(output_index));
                p2.insert("item".to_owned(), item.clone());
                self.emit("response.output_item.done", p2, out);
                self.completed_output.push(item);
            }
            ActiveItem::CustomToolCall {
                output_index,
                item_id,
                call_id,
                name,
                mut input,
                mut unwrapper,
                ..
            } => {
                let tail = unwrapper.finish();
                if !tail.is_empty() {
                    input.push_str(&tail);
                    let mut pd = Map::new();
                    pd.insert("item_id".to_owned(), Value::String(item_id.clone()));
                    pd.insert("output_index".to_owned(), json!(output_index));
                    pd.insert("delta".to_owned(), Value::String(tail));
                    self.emit("response.custom_tool_call_input.delta", pd, out);
                }
                let is_complete = if length_cut {
                    unwrapper.is_complete()
                } else {
                    true
                };
                if is_complete {
                    self.completed_tool_calls += 1;
                }
                let mut p1 = Map::new();
                p1.insert("item_id".to_owned(), Value::String(item_id.clone()));
                p1.insert("output_index".to_owned(), json!(output_index));
                p1.insert("input".to_owned(), Value::String(input.clone()));
                self.emit("response.custom_tool_call_input.done", p1, out);

                let status = if is_complete {
                    "completed"
                } else {
                    "incomplete"
                };
                let item = json!({
                    "id": item_id,
                    "type": "custom_tool_call",
                    "status": status,
                    "call_id": call_id,
                    "name": name,
                    "input": input,
                });
                let mut p2 = Map::new();
                p2.insert("output_index".to_owned(), json!(output_index));
                p2.insert("item".to_owned(), item.clone());
                self.emit("response.output_item.done", p2, out);
                self.completed_output.push(item);
            }
        }
    }

    fn finish_done(
        &mut self,
        finish: Finish,
        timings: &TurnTimings,
        out: &mut Vec<Bytes>,
    ) -> Value {
        let length_cut = finish == Finish::Length;
        self.close_active(length_cut, out);
        let incomplete = length_cut && self.completed_tool_calls == 0;
        let (status, event_type, incomplete_details) = if incomplete {
            (
                "incomplete",
                "response.incomplete",
                json!({"reason": "max_output_tokens"}),
            )
        } else {
            ("completed", "response.completed", Value::Null)
        };
        let resp = self.ctx.envelope(
            status,
            self.completed_output.clone(),
            responses_usage(timings),
            Value::Null,
            incomplete_details,
        );
        let mut p = Map::new();
        p.insert("response".to_owned(), resp.clone());
        self.emit(event_type, p, out);
        resp
    }

    fn finish_error(&mut self, err: &ApiError, out: &mut Vec<Bytes>) {
        let resp = self.ctx.envelope(
            "failed",
            self.completed_output.clone(),
            Value::Null,
            json!({
                "code": err.code,
                "message": err.message,
            }),
            Value::Null,
        );
        let mut p = Map::new();
        p.insert("response".to_owned(), resp);
        self.emit("response.failed", p, out);
    }
}

fn responses_usage(t: &TurnTimings) -> Value {
    json!({
        "input_tokens": t.prompt_n,
        "input_tokens_details": {
            "cached_tokens": t.cached_n,
        },
        "output_tokens": t.predicted_n,
        "output_tokens_details": {
            "reasoning_tokens": t.reasoning_tokens,
        },
        "total_tokens": t.prompt_n + t.predicted_n,
    })
}

/// Streamed SSE body for `POST /v1/responses` with keep-alives and disconnect cancellation.
struct ResponsesSseBody {
    assembler: ResponseAssembler,
    rx: UnboundedReceiver<TurnEvent>,
    guard: Option<CancelGuard>,
    pending: VecDeque<Bytes>,
    keepalive: Duration,
    timer: Pin<Box<Sleep>>,
    done: bool,
    log: Option<RequestLog>,
}

impl ResponsesSseBody {
    fn new(
        ctx: ResponseCtx,
        rx: UnboundedReceiver<TurnEvent>,
        guard: CancelGuard,
        keepalive: Duration,
        log: RequestLog,
    ) -> Self {
        let mut assembler = ResponseAssembler::new(ctx);
        let pending = VecDeque::from(assembler.start_frames());
        Self {
            assembler,
            rx,
            guard: Some(guard),
            pending,
            keepalive,
            timer: Box::pin(tokio::time::sleep(keepalive)),
            done: false,
            log: Some(log),
        }
    }

    fn on_event(&mut self, ev: TurnEvent) {
        let mut frames = Vec::new();
        match ev {
            TurnEvent::Output(e) | TurnEvent::OutputLogprobs { event: e, .. } => {
                self.assembler.on_output(&e, &mut frames);
                self.pending.extend(frames);
            }
            TurnEvent::Done { finish, timings } => {
                let _ = self.assembler.finish_done(finish, &timings, &mut frames);
                self.pending.extend(frames);
                if let Some(mut g) = self.guard.take() {
                    g.disarm();
                }
                if let Some(log) = self.log.take() {
                    log.done(finish, &timings);
                }
                self.done = true;
            }
            TurnEvent::Error(err) => self.finish_err(&err),
        }
    }

    fn finish_err(&mut self, err: &ApiError) {
        let mut frames = Vec::new();
        self.assembler.finish_error(err, &mut frames);
        self.pending.extend(frames);
        if let Some(mut g) = self.guard.take() {
            g.disarm();
        }
        if let Some(log) = self.log.take() {
            log.failed(err);
        }
        self.done = true;
    }
}

impl Stream for ResponsesSseBody {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            if let Some(b) = this.pending.pop_front() {
                let next = Instant::now() + this.keepalive;
                this.timer.as_mut().reset(next);
                return Poll::Ready(Some(Ok(b)));
            }
            if this.done {
                return Poll::Ready(None);
            }
            match this.rx.poll_recv(cx) {
                Poll::Ready(Some(ev)) => this.on_event(ev),
                Poll::Ready(None) => {
                    this.finish_err(&ApiError::engine_error("the engine dropped the request"));
                }
                Poll::Pending => {
                    if this.timer.as_mut().poll(cx).is_ready() {
                        let next = Instant::now() + this.keepalive;
                        this.timer.as_mut().reset(next);
                        return Poll::Ready(Some(Ok(Bytes::from_static(b": keepalive\n\n"))));
                    }
                    return Poll::Pending;
                }
            }
        }
    }
}

struct PreparedPrompt {
    prompt: Vec<u32>,
    name_ids: Vec<u32>,
    media: Vec<MediaItem>,
    think_cues: Option<ThinkCueTokens>,
    loop_guard: Option<LoopGuardConfig>,
    compaction: Option<compact::CompactionReport>,
}

fn prepare(serving: &Serving, req: &ChatRequest) -> Result<PreparedPrompt, ApiError> {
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
    Ok(PreparedPrompt {
        prompt,
        name_ids,
        media,
        think_cues,
        loop_guard,
        compaction,
    })
}

/// `POST /v1/responses`: streaming SSE or plain JSON.
pub async fn handle(state: Arc<AppState>, _headers: HeaderMap, body: Bytes) -> Response<Body> {
    let serving = match state.ready() {
        Ok(s) => s,
        Err(e) => return reject(&state, &e),
    };
    let value = match parse_body(&body) {
        Ok(v) => v,
        Err(e) => return reject(&state, &e),
    };
    let translated = match responses_to_chat_value(&value) {
        Ok(t) => t,
        Err(e) => return reject(&state, &e),
    };
    let req = match check_chat_for(&translated.chat_body, &serving.limits, serving.family) {
        Ok(r) => r,
        Err(e) => return reject(&state, &e),
    };
    if let Err(e) = check_model(&state, req.model.as_deref()) {
        return reject(&state, &e);
    }
    let req = Arc::new(req);
    let PreparedPrompt {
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
    let id = format!("resp_{}", random_id());
    let mut ignored = req.ignored_warnings.clone();
    for k in translated.extra_ignored {
        if !ignored.iter().any(|existing| existing == &k) {
            ignored.push(k);
        }
    }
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
        chooser: Box::new(chooser(&req.params, &serving.specials)),
        output: Box::new(ChatOutput::new(output, id.clone())),
        enable_drafter: req.enable_drafter.unwrap_or(true),
        collect_confidence: false,
    };
    let log = RequestLog {
        id: id.clone(),
        route: "responses",
        stream: req.stream,
        effort: Some(req.effort_log()),
        compacted: compacted_log,
        iq: None,
        recent: Arc::clone(&state.recent),
    };
    let ctx = ResponseCtx {
        id,
        created_at: unix_now(),
        model: state.served_id(),
        parallel_tool_calls: req.parallel_tool_calls,
        temperature: req.params.temperature,
        top_p: req.params.top_p,
        meta: translated.meta,
        custom_names: translated.custom_names,
    };

    let grant = match serving.scheduler.submit(job).await {
        Ok(g) => g,
        Err(e) => return error::response(&e),
    };
    if req.stream {
        let (_slot, rx, guard) = grant.into_parts();
        let sse_body = ResponsesSseBody::new(ctx, rx, guard, state.config.keepalive, log);
        let mut resp = Response::new(Body::from_stream(sse_body));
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
    plain(grant, ctx, headers, log).await
}

async fn plain(
    mut grant: SlotGrant,
    ctx: ResponseCtx,
    headers: Vec<(HeaderName, HeaderValue)>,
    log: RequestLog,
) -> Response<Body> {
    let mut assembler = ResponseAssembler::new(ctx);
    let mut scratch = Vec::new();
    loop {
        match grant.recv().await {
            Some(TurnEvent::Output(e) | TurnEvent::OutputLogprobs { event: e, .. }) => {
                scratch.clear();
                assembler.on_output(&e, &mut scratch);
            }
            Some(TurnEvent::Done { finish, timings }) => {
                grant.disarm();
                log.done(finish, &timings);
                scratch.clear();
                let body = assembler.finish_done(finish, &timings, &mut scratch);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_unwrapper_streams_escapes_and_surrogates_across_chunks() {
        let mut u = CustomInputUnwrapper::new();
        let pieces = [
            "{\"in",
            "put\": \"line1\\",
            "nline2\\t\\\"q\\\"\\\\",
            "\\u0041\\uD83D",
            "\\uDE00",
            " end\"}",
        ];
        let mut out = String::new();
        let mut live_chunks = 0usize;
        for p in pieces {
            let d = u.push(p);
            if !d.is_empty() {
                live_chunks += 1;
                out.push_str(&d);
            }
        }
        out.push_str(&u.finish());
        assert!(u.is_complete());
        assert!(
            live_chunks >= 4,
            "expected live streaming deltas, got {live_chunks}"
        );
        assert_eq!(out, "line1\nline2\t\"q\"\\A😀 end");
    }

    #[test]
    fn custom_unwrapper_falls_back_on_reordered_keys_or_raw_text() {
        let mut u = CustomInputUnwrapper::new();
        assert_eq!(u.push("{\"meta\":1,\"input\":\"hello\"}"), "");
        assert_eq!(u.finish(), "hello");
        assert!(u.is_complete());

        let mut u2 = CustomInputUnwrapper::new();
        assert_eq!(u2.push("raw non-json text"), "");
        assert_eq!(u2.finish(), "raw non-json text");
        assert!(!u2.is_complete());
    }

    #[test]
    fn custom_unwrapper_tracks_truncation() {
        let mut u = CustomInputUnwrapper::new();
        let d1 = u.push("{\"input\":\"partial ");
        let d2 = u.push("patch");
        let tail = u.finish();
        assert_eq!(format!("{d1}{d2}{tail}"), "partial patch");
        assert!(!u.is_complete());
    }

    #[test]
    fn translates_merges_consecutive_calls_and_maps_ultra_effort() {
        let body = json!({
            "instructions": "Be terse.",
            "reasoning": {"effort": "ultra", "summary": "auto"},
            "max_output_tokens": 512,
            "previous_response_id": "resp_prev",
            "store": false,
            "include": ["reasoning.encrypted_content"],
            "client_metadata": {"app": "codex"},
            "service_tier": "default",
            "codex_output_schema": {"type": "object"},
            "stream_options": {"include_obfuscation": false},
            "prompt_cache_key": "k1",
            "text": {"verbosity": "low"},
            "truncation": "auto",
            "metadata": {"session": "s1"},
            "safety_identifier": "u1",
            "context_management": [],
            "prompt_cache_retention": "24h",
            "user": "tester",
            "tools": [
                {"type": "function", "name": "get_weather", "description": "Weather", "parameters": {"type": "object"}},
                {"type": "custom", "name": "apply_patch", "description": "Patch files", "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"}}
            ],
            "tool_choice": {"type": "custom", "name": "apply_patch"},
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix it"}]},
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "skip me"}]},
                {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "custom_tool_call", "call_id": "c2", "name": "apply_patch", "input": "*** Begin Patch\n*** End Patch"},
                {"type": "function_call_output", "call_id": "c1", "output": "21C"},
                {"type": "custom_tool_call_output", "call_id": "c2", "output": "Applied"}
            ]
        });
        let tr = responses_to_chat_value(&body).unwrap();
        assert!(tr.extra_ignored.is_empty(), "{:?}", tr.extra_ignored);
        assert!(tr.custom_names.contains("apply_patch"));
        assert!(!tr.custom_names.contains("get_weather"));
        assert_eq!(tr.chat_body["reasoning_effort"], "max");
        assert_eq!(tr.chat_body["max_tokens"], 512);
        assert_eq!(
            tr.chat_body["tool_choice"],
            json!({"type": "function", "function": {"name": "apply_patch"}})
        );
        let msgs = tr.chat_body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0], json!({"role": "system", "content": "Be terse."}));
        assert_eq!(msgs[1], json!({"role": "user", "content": "Fix it"}));
        assert_eq!(msgs[2]["role"], "assistant");
        let tcs = msgs[2]["tool_calls"].as_array().unwrap();
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0]["id"], "c1");
        assert_eq!(tcs[0]["function"]["name"], "get_weather");
        assert_eq!(tcs[1]["id"], "c2");
        assert_eq!(tcs[1]["function"]["name"], "apply_patch");
        let wrapped: Value =
            serde_json::from_str(tcs[1]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(wrapped, json!({"input": "*** Begin Patch\n*** End Patch"}));
        assert_eq!(
            msgs[3],
            json!({"role": "tool", "tool_call_id": "c1", "content": "21C"})
        );
        assert_eq!(
            msgs[4],
            json!({"role": "tool", "tool_call_id": "c2", "content": "Applied"})
        );
    }
}
