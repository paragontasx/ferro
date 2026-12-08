//! Request parsing and validation for `/v1/chat/completions` and `/v1/completions`.

use std::collections::HashSet;

use serde_json::{Map, Value};

use crate::family::ChatFamily;
use crate::types::{
    ApiError, ChatRequest, CompletionRequest, Limits, Params, PromptInput, RequestEffort,
    ToolChoice, ToolDef,
};

const MAX_STOP_STRINGS: usize = 16;
const MAX_STOP_BYTES: usize = 256;
const MAX_TOP_K: u32 = 1_000;
/// Minimum active `thinking_budget` (tokens); `0` explicitly disables soft thinking landing.
pub const MIN_THINKING_BUDGET: u32 = 64;
/// Maximum `top_logprobs` accepted by `/v1/chat/completions` (OpenAI spec: `0..=20`).
pub const MAX_CHAT_TOP_LOGPROBS: u8 = 20;
/// Maximum `logprobs` depth accepted by `/v1/completions` (OpenAI legacy spec: `0..=5`).
pub const MAX_COMPLETION_LOGPROBS: u8 = 5;

const ALLOWED_ROLES: &[&str] = &[
    "system",
    "developer",
    "user",
    "assistant",
    "tool",
    "function",
];

const UNSUPPORTED_CONTENT_TYPES: &[&str] = &[
    "image_url",
    "image",
    "input_image",
    "input_audio",
    "audio",
    "audio_url",
    "video_url",
    "video",
    "file",
    "input_file",
];

const SILENTLY_IGNORED_KEYS: &[&str] = &[
    "user",
    "store",
    "metadata",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
];

const CHAT_KNOWN_KEYS: &[&str] = &[
    "model",
    "messages",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
    "logit_bias",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
    "enable_thinking",
    "enable_drafter",
    "thinking_budget",
    "loop_guard",
    "context_compact",
    "chat_template_kwargs",
    "response_format",
    "n",
    "logprobs",
    "top_logprobs",
    "functions",
    "function_call",
    "continue_final_message",
    "ignore_eos",
    "echo",
    "suffix",
    "best_of",
    "modalities",
    "user",
    "store",
    "metadata",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
];

const COMPLETION_KNOWN_KEYS: &[&str] = &[
    "model",
    "prompt",
    "stream",
    "stream_options",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
    "logit_bias",
    "enable_drafter",
    "n",
    "logprobs",
    "top_logprobs",
    "continue_final_message",
    "ignore_eos",
    "echo",
    "suffix",
    "best_of",
    "modalities",
    "user",
    "store",
    "metadata",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
];

/// Validate a `/v1/chat/completions` JSON request body using the default Inkling 2 family.
pub fn check_chat(body: &Value, limits: &Limits) -> Result<ChatRequest, ApiError> {
    check_chat_for(body, limits, &crate::family::Inkling2)
}

/// [`check_chat`] for the model family being served: the family checks the messages its renderer
/// can mark and resolves the effort settings.
pub fn check_chat_for(
    body: &Value,
    limits: &Limits,
    family: &dyn ChatFamily,
) -> Result<ChatRequest, ApiError> {
    let obj = body
        .as_object()
        .ok_or_else(|| ApiError::invalid_json("request body must be a JSON object"))?;

    let mut ignored_warnings = Vec::new();

    let model = parse_model(obj)?;
    let messages = parse_messages(obj, family)?;
    let (stream, include_usage) = parse_stream(obj)?;

    let raw_max_tokens = match obj.get("max_tokens") {
        Some(v) => parse_optional_max_tokens(v, "max_tokens")?,
        None => None,
    };
    let raw_max_completion_tokens = match obj.get("max_completion_tokens") {
        Some(v) => parse_optional_max_tokens(v, "max_completion_tokens")?,
        None => None,
    };
    let max_tokens = raw_max_completion_tokens
        .or(raw_max_tokens)
        .or(limits.default_max_tokens);

    let params = parse_params(obj, limits)?;
    let stop = parse_stop(obj)?;

    check_legacy_functions(obj)?;
    let parsed_tools = parse_tools(obj)?;
    let tool_choice = parse_tool_choice(obj, &parsed_tools.names)?;
    let parallel_tool_calls = parse_optional_bool(obj, "parallel_tool_calls", true)?;
    let enable_drafter = parse_tri_bool(obj, "enable_drafter")?;
    let thinking_budget = parse_thinking_budget(obj)?;
    let loop_guard = parse_tri_bool(obj, "loop_guard")?;
    let context_compact = parse_tri_bool(obj, "context_compact")?;
    let (logprobs, top_logprobs) = parse_chat_logprobs(obj)?;

    let RequestEffort {
        level: effort_level,
        preserve_thinking,
    } = family.request_effort(obj, &mut ignored_warnings)?;

    check_response_format(obj, &mut ignored_warnings)?;
    check_common_restrictions(obj)?;

    let extra_known = family.extra_known_top_level_keys();
    for key in obj.keys() {
        if !CHAT_KNOWN_KEYS.contains(&key.as_str()) && !extra_known.contains(&key.as_str()) {
            push_unique(&mut ignored_warnings, key);
        }
    }

    Ok(ChatRequest {
        model,
        messages,
        tools: parsed_tools.defs,
        tool_choice,
        parallel_tool_calls,
        stream,
        include_usage,
        max_tokens,
        params,
        stop,
        effort_level,
        preserve_thinking,
        enable_drafter,
        thinking_budget,
        loop_guard,
        context_compact,
        logprobs,
        top_logprobs,
        ignored_warnings,
    })
}

/// Validate a `/v1/completions` JSON request body against §6.5.
pub fn check_completion(body: &Value, limits: &Limits) -> Result<CompletionRequest, ApiError> {
    let obj = body
        .as_object()
        .ok_or_else(|| ApiError::invalid_json("request body must be a JSON object"))?;

    let mut ignored_warnings = Vec::new();

    let model = parse_model(obj)?;
    let prompt = parse_prompt(obj)?;
    let (stream, include_usage) = parse_stream(obj)?;

    let raw_max_tokens = match obj.get("max_tokens") {
        Some(v) => parse_optional_max_tokens(v, "max_tokens")?,
        None => None,
    };
    let max_tokens = raw_max_tokens.or(limits.default_max_tokens);

    let params = parse_params(obj, limits)?;
    let stop = parse_stop(obj)?;
    let enable_drafter = parse_tri_bool(obj, "enable_drafter")?;
    let logprobs = parse_completion_logprobs(obj)?;
    check_completion_top_logprobs(obj)?;

    check_common_restrictions(obj)?;

    for key in obj.keys() {
        if !COMPLETION_KNOWN_KEYS.contains(&key.as_str()) {
            push_unique(&mut ignored_warnings, key);
        }
    }

    Ok(CompletionRequest {
        model,
        prompt,
        stream,
        include_usage,
        max_tokens,
        params,
        stop,
        enable_drafter,
        logprobs,
        ignored_warnings,
    })
}

pub(crate) fn push_unique(list: &mut Vec<String>, name: &str) {
    if !list.iter().any(|existing| existing == name) {
        list.push(name.to_owned());
    }
}

fn parse_model(obj: &Map<String, Value>) -> Result<Option<String>, ApiError> {
    match obj.get("model") {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ApiError::invalid_value("model", "model must be a string")),
    }
}

fn parse_messages(
    obj: &Map<String, Value>,
    family: &dyn ChatFamily,
) -> Result<Vec<Value>, ApiError> {
    let raw = obj
        .get("messages")
        .ok_or_else(|| ApiError::invalid_value("messages", "messages is required"))?;
    let arr = raw
        .as_array()
        .ok_or_else(|| ApiError::invalid_value("messages", "messages must be a non-empty array"))?;
    if arr.is_empty() {
        return Err(ApiError::invalid_value(
            "messages",
            "messages must not be empty",
        ));
    }

    for (idx, msg) in arr.iter().enumerate() {
        let mobj = msg.as_object().ok_or_else(|| {
            ApiError::invalid_value(
                format!("messages[{idx}]"),
                format!("messages[{idx}] must be an object"),
            )
        })?;

        let role = mobj.get("role").and_then(Value::as_str).ok_or_else(|| {
            ApiError::invalid_value(
                format!("messages[{idx}].role"),
                format!(
                    "messages[{idx}].role must be one of: {}",
                    ALLOWED_ROLES.join(", ")
                ),
            )
        })?;
        if !ALLOWED_ROLES.contains(&role) {
            return Err(ApiError::invalid_value(
                format!("messages[{idx}].role"),
                format!(
                    "unsupported role `{role}` in messages[{idx}]; allowed roles: {}",
                    ALLOWED_ROLES.join(", ")
                ),
            ));
        }

        if let Some(content) = mobj.get("content") {
            validate_message_content(content, idx, family.supports_images())?;
        }
    }

    // Every shape left must be one the marker models: history call names and ids are strings,
    // parts are typed, and so on; else a 400 naming the field.
    family.check_messages(arr)?;

    Ok(arr.clone())
}

fn validate_message_content(
    content: &Value,
    msg_idx: usize,
    allow_image_url: bool,
) -> Result<(), ApiError> {
    match content {
        Value::Null | Value::String(_) => Ok(()),
        Value::Array(parts) => validate_content_parts(parts, msg_idx, allow_image_url),
        _ => Err(ApiError::invalid_value(
            format!("messages[{msg_idx}].content"),
            format!("messages[{msg_idx}].content must be a string, array, or null"),
        )),
    }
}

fn validate_content_parts(
    parts: &[Value],
    msg_idx: usize,
    allow_image_url: bool,
) -> Result<(), ApiError> {
    let param = format!("messages[{msg_idx}].content");
    for part in parts {
        match part {
            Value::String(_) => {}
            Value::Object(pobj) => {
                if let Some(ty_val) = pobj.get("type") {
                    let ty = ty_val.as_str().ok_or_else(|| {
                        ApiError::invalid_value(
                            &param,
                            format!("content part `type` in message {msg_idx} must be a string"),
                        )
                    })?;
                    if allow_image_url && ty == "image_url" {
                        // Validated in detail by the family's message check (EI-D13).
                        continue;
                    }
                    if UNSUPPORTED_CONTENT_TYPES.contains(&ty) {
                        return Err(ApiError::unsupported_content(
                            &param,
                            format!("unsupported content part type `{ty}` in message {msg_idx}"),
                        ));
                    }
                    if ty == "text" || ty == "input_text" {
                        match pobj.get("text") {
                            Some(Value::String(_)) => {}
                            _ => {
                                return Err(ApiError::invalid_value(
                                    &param,
                                    format!(
                                        "text content part in message {msg_idx} must have a string `text` field"
                                    ),
                                ));
                            }
                        }
                    } else {
                        return Err(ApiError::unsupported_content(
                            &param,
                            format!("unsupported content part type `{ty}` in message {msg_idx}"),
                        ));
                    }
                    validate_output(pobj.get("output"), msg_idx)?;
                } else if pobj.contains_key("output") {
                    validate_output(pobj.get("output"), msg_idx)?;
                } else {
                    return Err(ApiError::invalid_value(
                        &param,
                        format!("content part object in message {msg_idx} must have a `type`"),
                    ));
                }
            }
            _ => {
                return Err(ApiError::invalid_value(
                    &param,
                    format!("content parts in message {msg_idx} must be strings or objects"),
                ));
            }
        }
    }
    Ok(())
}

/// True iff every item is a string or an object with a string `type`.
fn is_content_part_list(items: &[Value]) -> bool {
    items
        .iter()
        .all(|v| v.is_string() || v.get("type").is_some_and(Value::is_string))
}

/// A tool result's `output` may be any JSON value; an array of content parts is checked as parts
/// (an image part in it is refused like any other), any other array is a value.
fn validate_output(output: Option<&Value>, msg_idx: usize) -> Result<(), ApiError> {
    if let Some(Value::Array(nested)) = output
        && is_content_part_list(nested)
    {
        validate_content_parts(nested, msg_idx, false)?;
    }
    Ok(())
}

fn parse_prompt(obj: &Map<String, Value>) -> Result<PromptInput, ApiError> {
    let raw = obj
        .get("prompt")
        .ok_or_else(|| ApiError::invalid_value("prompt", "prompt is required"))?;

    match raw {
        Value::String(s) => Ok(PromptInput::Text(s.clone())),
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err(ApiError::invalid_value(
                    "prompt",
                    "prompt array must not be empty",
                ));
            }
            if arr[0].is_string() {
                if arr.len() > 1 {
                    return Err(ApiError::invalid_value(
                        "prompt",
                        "multiple prompts are not supported; pass a single string",
                    ));
                }
                return Ok(PromptInput::Text(arr[0].as_str().unwrap().to_owned()));
            }
            if arr[0].is_array() {
                return Err(ApiError::invalid_value(
                    "prompt",
                    "multiple prompts are not supported; pass a single string or flat token-id array",
                ));
            }
            let mut ids = Vec::with_capacity(arr.len());
            for elem in arr {
                let id = parse_exact_u32(
                    elem,
                    "prompt",
                    "prompt token ids must be integers in 0..=4294967295",
                )?;
                ids.push(id);
            }
            Ok(PromptInput::Tokens(ids))
        }
        _ => Err(ApiError::invalid_value(
            "prompt",
            "prompt must be a string, a 1-element string array, or a non-empty array of token ids",
        )),
    }
}

fn parse_stream(obj: &Map<String, Value>) -> Result<(bool, bool), ApiError> {
    let stream = parse_optional_bool(obj, "stream", false)?;
    if !stream {
        // §6.5: stream_options without stream is ignored.
        return Ok((false, false));
    }

    let include_usage = match obj.get("stream_options") {
        None | Some(Value::Null) => false,
        Some(Value::Object(so)) => {
            parse_optional_bool(so, "include_usage", false).map_err(|_| {
                ApiError::invalid_value(
                    "stream_options.include_usage",
                    "stream_options.include_usage must be a boolean",
                )
            })?
        }
        Some(_) => {
            return Err(ApiError::invalid_value(
                "stream_options",
                "stream_options must be an object",
            ));
        }
    };

    Ok((true, include_usage))
}

fn parse_optional_bool(
    obj: &Map<String, Value>,
    key: &str,
    default: bool,
) -> Result<bool, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(ApiError::invalid_value(
            key,
            format!("{key} must be a boolean"),
        )),
    }
}

fn parse_tri_bool(obj: &Map<String, Value>, key: &str) -> Result<Option<bool>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ApiError::invalid_value(
            key,
            format!("{key} must be a boolean"),
        )),
    }
}

fn parse_whole_u32(val: &Value, param: &str, max: u32) -> Result<u32, ApiError> {
    let err = || ApiError::invalid_value(param, format!("{param} must be an integer in 0..={max}"));
    let Value::Number(n) = val else {
        return Err(err());
    };
    if let Some(u) = n.as_u64() {
        if u <= max as u64 {
            return Ok(u as u32);
        }
        return Err(err());
    }
    if n.as_i64().is_some() {
        // Since as_u64() was None, the integer is negative.
        return Err(err());
    }
    let Some(f) = n.as_f64() else {
        return Err(err());
    };
    if !f.is_finite() || f < 0.0 || f > max as f64 || f.fract() != 0.0 {
        return Err(err());
    }
    Ok(f as u32)
}

fn parse_exact_u32(val: &Value, param: &str, msg: &str) -> Result<u32, ApiError> {
    let Value::Number(n) = val else {
        return Err(ApiError::invalid_value(param, msg));
    };
    match n.as_u64() {
        Some(u) if u <= u32::MAX as u64 => Ok(u as u32),
        _ => Err(ApiError::invalid_value(param, msg)),
    }
}

fn parse_optional_max_tokens(val: &Value, param: &str) -> Result<Option<u32>, ApiError> {
    if val.is_null() {
        return Ok(None);
    }
    let v = parse_whole_u32(val, param, u32::MAX)?;
    if v == 0 { Ok(None) } else { Ok(Some(v)) }
}

fn parse_thinking_budget(obj: &Map<String, Value>) -> Result<Option<u32>, ApiError> {
    match obj.get("thinking_budget") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = parse_whole_u32(v, "thinking_budget", u32::MAX)?;
            if n > 0 && n < MIN_THINKING_BUDGET {
                return Err(ApiError::invalid_value(
                    "thinking_budget",
                    format!("thinking_budget must be 0 (disabled) or >= {MIN_THINKING_BUDGET}"),
                ));
            }
            Ok(Some(n))
        }
    }
}

fn parse_f64_in_range(val: &Value, param: &str, min: f64, max: f64) -> Result<f32, ApiError> {
    let err = || ApiError::invalid_value(param, format!("{param} must be in {min}..={max}"));
    let Value::Number(n) = val else {
        return Err(err());
    };
    let Some(f) = n.as_f64() else {
        return Err(err());
    };
    if !f.is_finite() || f < min || f > max {
        return Err(err());
    }
    Ok(f as f32)
}

fn parse_optional_f32_in_range(
    obj: &Map<String, Value>,
    param: &str,
    min: f64,
    max: f64,
) -> Result<Option<f32>, ApiError> {
    match obj.get(param) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => parse_f64_in_range(v, param, min, max).map(Some),
    }
}

fn parse_params(obj: &Map<String, Value>, limits: &Limits) -> Result<Params, ApiError> {
    let temperature = parse_optional_f32_in_range(obj, "temperature", 0.0, 2.0)?
        .unwrap_or(limits.default_temperature);
    let top_p =
        parse_optional_f32_in_range(obj, "top_p", 0.0, 1.0)?.unwrap_or(limits.default_top_p);
    let top_k = match obj.get("top_k") {
        None | Some(Value::Null) => 0,
        Some(v) => parse_whole_u32(v, "top_k", MAX_TOP_K)?,
    };
    let min_p = parse_optional_f32_in_range(obj, "min_p", 0.0, 1.0)?.unwrap_or(0.0);

    let rep_primary = parse_optional_f32_in_range(obj, "repetition_penalty", 0.0, 10.0)?;
    let rep_alias = parse_optional_f32_in_range(obj, "repeat_penalty", 0.0, 10.0)?;
    let repetition_penalty = rep_primary.or(rep_alias).unwrap_or(1.0);

    let presence_penalty =
        parse_optional_f32_in_range(obj, "presence_penalty", -2.0, 2.0)?.unwrap_or(0.0);
    let frequency_penalty =
        parse_optional_f32_in_range(obj, "frequency_penalty", -2.0, 2.0)?.unwrap_or(0.0);

    let seed = parse_seed(obj)?;
    let logit_bias = parse_logit_bias(obj, limits)?;

    Ok(Params {
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        presence_penalty,
        frequency_penalty,
        seed,
        logit_bias,
    })
}

fn parse_seed(obj: &Map<String, Value>) -> Result<Option<u64>, ApiError> {
    match obj.get("seed") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => match n.as_i64() {
            Some(v) if v < 0 => Ok(None),
            Some(v) => Ok(Some(v as u64)),
            None => Err(ApiError::invalid_value(
                "seed",
                "seed must be a signed 64-bit integer",
            )),
        },
        Some(_) => Err(ApiError::invalid_value(
            "seed",
            "seed must be a signed 64-bit integer",
        )),
    }
}

fn parse_stop(obj: &Map<String, Value>) -> Result<Vec<String>, ApiError> {
    match obj.get("stop") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            validate_stop_string(s)?;
            Ok(vec![s.clone()])
        }
        Some(Value::Array(arr)) => {
            if arr.len() > MAX_STOP_STRINGS {
                return Err(ApiError::invalid_value(
                    "stop",
                    format!("stop may contain at most {MAX_STOP_STRINGS} strings"),
                ));
            }
            let mut out = Vec::with_capacity(arr.len());
            for elem in arr {
                let s = elem.as_str().ok_or_else(|| {
                    ApiError::invalid_value("stop", "stop entries must be strings")
                })?;
                validate_stop_string(s)?;
                out.push(s.to_owned());
            }
            Ok(out)
        }
        Some(_) => Err(ApiError::invalid_value(
            "stop",
            "stop must be a string or an array of up to 16 non-empty strings",
        )),
    }
}

fn validate_stop_string(s: &str) -> Result<(), ApiError> {
    if s.is_empty() {
        return Err(ApiError::invalid_value(
            "stop",
            "stop strings must not be empty",
        ));
    }
    if s.len() > MAX_STOP_BYTES {
        return Err(ApiError::invalid_value(
            "stop",
            format!("stop string length exceeds maximum of {MAX_STOP_BYTES} bytes"),
        ));
    }
    Ok(())
}

fn parse_logit_bias(
    obj: &Map<String, Value>,
    limits: &Limits,
) -> Result<Vec<(u32, f32)>, ApiError> {
    let map = match obj.get("logit_bias") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Object(m)) => m,
        Some(_) => {
            return Err(ApiError::invalid_value(
                "logit_bias",
                "logit_bias must be an object mapping token ids to biases in -100..=100",
            ));
        }
    };

    let mut out = Vec::with_capacity(map.len());
    for (k, v) in map {
        if k.is_empty() || !k.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ApiError::invalid_value(
                "logit_bias",
                format!(
                    "invalid token id `{k}` in logit_bias; expected integer in 0..{}",
                    limits.defined_vocab
                ),
            ));
        }
        let id = k.parse::<u32>().map_err(|_| {
            ApiError::invalid_value(
                "logit_bias",
                format!(
                    "token id `{k}` out of range; expected integer in 0..{}",
                    limits.defined_vocab
                ),
            )
        })?;
        if id >= limits.defined_vocab {
            return Err(ApiError::invalid_value(
                "logit_bias",
                format!(
                    "token id {id} outside defined vocabulary 0..{}",
                    limits.defined_vocab
                ),
            ));
        }
        let bias = parse_f64_in_range(v, "logit_bias", -100.0, 100.0)?;
        out.push((id, bias));
    }
    Ok(out)
}

fn check_legacy_functions(obj: &Map<String, Value>) -> Result<(), ApiError> {
    if let Some(v) = obj.get("functions")
        && !v.is_null()
    {
        return Err(ApiError::unsupported_parameter(
            "functions",
            "legacy `functions` parameter is not supported; use `tools`",
        ));
    }
    if let Some(v) = obj.get("function_call")
        && !v.is_null()
    {
        return Err(ApiError::unsupported_parameter(
            "function_call",
            "legacy `function_call` parameter is not supported; use `tool_choice`",
        ));
    }
    Ok(())
}

struct ParsedTools {
    defs: Vec<ToolDef>,
    names: HashSet<String>,
}

fn parse_tools(obj: &Map<String, Value>) -> Result<ParsedTools, ApiError> {
    let arr = match obj.get("tools") {
        None | Some(Value::Null) => {
            return Ok(ParsedTools {
                defs: Vec::new(),
                names: HashSet::new(),
            });
        }
        Some(Value::Array(a)) => a,
        Some(_) => {
            return Err(ApiError::invalid_value("tools", "tools must be an array"));
        }
    };

    let mut defs = Vec::with_capacity(arr.len());
    let mut names = HashSet::with_capacity(arr.len());

    for (idx, item) in arr.iter().enumerate() {
        let tobj = item.as_object().ok_or_else(|| {
            ApiError::invalid_value(
                format!("tools[{idx}]"),
                format!("tools[{idx}] must be an object"),
            )
        })?;

        match tobj.get("type").and_then(Value::as_str) {
            Some("function") => {}
            _ => {
                return Err(ApiError::invalid_value(
                    format!("tools[{idx}].type"),
                    format!("tools[{idx}].type must be \"function\""),
                ));
            }
        }

        let func = tobj
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                ApiError::invalid_value(
                    format!("tools[{idx}].function"),
                    format!("tools[{idx}].function must be an object"),
                )
            })?;

        let name_param = format!("tools[{idx}].function.name");
        let name = func.get("name").and_then(Value::as_str).ok_or_else(|| {
            ApiError::invalid_value(&name_param, "tool function name must be a string")
        })?;
        validate_tool_name(name, &name_param)?;
        if !names.insert(name.to_owned()) {
            return Err(ApiError::invalid_value(
                &name_param,
                format!("duplicate tool name `{name}`"),
            ));
        }

        let description = match func.get("description") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(ApiError::invalid_value(
                    format!("tools[{idx}].function.description"),
                    "tool description must be a string",
                ));
            }
        };

        let parameters = match func.get("parameters") {
            None | Some(Value::Null) => None,
            Some(v @ Value::Object(_)) => Some(v.clone()),
            Some(_) => {
                return Err(ApiError::invalid_value(
                    format!("tools[{idx}].function.parameters"),
                    "tool parameters must be a JSON schema object",
                ));
            }
        };

        let strict = match func.get("strict") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => {
                return Err(ApiError::invalid_value(
                    format!("tools[{idx}].function.strict"),
                    "tool strict must be a boolean",
                ));
            }
        };

        defs.push(ToolDef {
            name: name.to_owned(),
            description,
            parameters,
            strict,
        });
    }

    Ok(ParsedTools { defs, names })
}

fn validate_tool_name(name: &str, param: &str) -> Result<(), ApiError> {
    if name.is_empty() {
        return Err(ApiError::invalid_value(
            param,
            "tool name must not be empty",
        ));
    }
    if name
        .chars()
        .any(|c| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>'))
    {
        return Err(ApiError::invalid_value(
            param,
            format!("tool name `{name}` must not contain whitespace, quotes, `<`, or `>`"),
        ));
    }
    Ok(())
}

fn parse_tool_choice(
    obj: &Map<String, Value>,
    declared_tools: &HashSet<String>,
) -> Result<ToolChoice, ApiError> {
    match obj.get("tool_choice") {
        None | Some(Value::Null) => Ok(ToolChoice::Auto),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            _ => Err(ApiError::invalid_value(
                "tool_choice",
                "tool_choice must be \"auto\", \"none\", \"required\", or a function object",
            )),
        },
        Some(Value::Object(tc)) => {
            if tc.get("type").and_then(Value::as_str) != Some("function") {
                return Err(ApiError::invalid_value(
                    "tool_choice",
                    "tool_choice object must have type \"function\"",
                ));
            }
            let name = tc
                .get("function")
                .and_then(Value::as_object)
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ApiError::invalid_value(
                        "tool_choice",
                        "tool_choice function object must specify a non-empty `name`",
                    )
                })?;
            if !declared_tools.contains(name) {
                return Err(ApiError::invalid_value(
                    "tool_choice",
                    format!("tool_choice names undeclared function `{name}`"),
                ));
            }
            Ok(ToolChoice::Named(name.to_owned()))
        }
        Some(_) => Err(ApiError::invalid_value(
            "tool_choice",
            "tool_choice must be \"auto\", \"none\", \"required\", or a function object",
        )),
    }
}

fn check_response_format(
    obj: &Map<String, Value>,
    ignored_warnings: &mut Vec<String>,
) -> Result<(), ApiError> {
    let rf = match obj.get("response_format") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Object(m)) => m,
        Some(_) => {
            return Err(ApiError::invalid_value(
                "response_format",
                "response_format must be an object",
            ));
        }
    };

    let ty = rf.get("type").and_then(Value::as_str).ok_or_else(|| {
        ApiError::invalid_value(
            "response_format.type",
            "response_format.type must be \"text\", \"json_object\", or \"json_schema\"",
        )
    })?;

    match ty {
        "text" => Ok(()),
        "json_object" => {
            push_unique(ignored_warnings, "response_format");
            Ok(())
        }
        "json_schema" => {
            let nested_strict = match rf.get("json_schema") {
                None | Some(Value::Null) => None,
                Some(Value::Object(js)) => match js.get("strict") {
                    None | Some(Value::Null) => None,
                    Some(Value::Bool(b)) => Some(*b),
                    Some(_) => {
                        return Err(ApiError::invalid_value(
                            "response_format.json_schema.strict",
                            "response_format.json_schema.strict must be a boolean",
                        ));
                    }
                },
                Some(_) => {
                    return Err(ApiError::invalid_value(
                        "response_format.json_schema",
                        "response_format.json_schema must be an object",
                    ));
                }
            };
            let top_strict = match rf.get("strict") {
                None | Some(Value::Null) => None,
                Some(Value::Bool(b)) => Some(*b),
                Some(_) => {
                    return Err(ApiError::invalid_value(
                        "response_format.strict",
                        "response_format.strict must be a boolean",
                    ));
                }
            };

            if nested_strict == Some(true) || top_strict == Some(true) {
                return Err(ApiError::unsupported_parameter(
                    "response_format",
                    "response_format json_schema with strict: true is not supported",
                ));
            }
            push_unique(ignored_warnings, "response_format");
            Ok(())
        }
        _ => Err(ApiError::invalid_value(
            "response_format.type",
            format!("unsupported response_format type `{ty}`"),
        )),
    }
}

fn check_common_restrictions(obj: &Map<String, Value>) -> Result<(), ApiError> {
    // n: 1 or absent; else 400
    if let Some(v) = obj.get("n")
        && !v.is_null()
    {
        let n = parse_whole_u32(v, "n", u32::MAX)?;
        if n != 1 {
            return Err(ApiError::invalid_value("n", "n must be 1"));
        }
    }

    // continue_final_message, ignore_eos, echo: false/null/absent; true -> 400 unsupported_parameter
    for flag in ["continue_final_message", "ignore_eos", "echo"] {
        if parse_optional_bool(obj, flag, false)? {
            return Err(ApiError::unsupported_parameter(
                flag,
                format!("{flag}: true is not supported"),
            ));
        }
    }

    // suffix: absent, null, or empty string; non-empty -> 400 unsupported_parameter
    if let Some(v) = obj.get("suffix")
        && !v.is_null()
    {
        let s = v
            .as_str()
            .ok_or_else(|| ApiError::invalid_value("suffix", "suffix must be a string"))?;
        if !s.is_empty() {
            return Err(ApiError::unsupported_parameter(
                "suffix",
                "non-empty suffix is not supported",
            ));
        }
    }

    // best_of: absent, null, or 1; > 1 -> 400 unsupported_parameter
    if let Some(v) = obj.get("best_of")
        && !v.is_null()
    {
        let best_of = parse_whole_u32(v, "best_of", u32::MAX)?;
        if best_of == 0 {
            return Err(ApiError::invalid_value("best_of", "best_of must be >= 1"));
        }
        if best_of > 1 {
            return Err(ApiError::unsupported_parameter(
                "best_of",
                "best_of > 1 is not supported",
            ));
        }
    }

    // modalities: ["text"] silently ignored; non-text modalities refused
    if let Some(v) = obj.get("modalities")
        && !v.is_null()
    {
        let arr = v.as_array().ok_or_else(|| {
            ApiError::invalid_value("modalities", "modalities must be an array of strings")
        })?;
        if arr.is_empty() {
            return Err(ApiError::invalid_value(
                "modalities",
                "modalities must not be empty",
            ));
        }
        for elem in arr {
            let m = elem.as_str().ok_or_else(|| {
                ApiError::invalid_value("modalities", "modalities entries must be strings")
            })?;
            if m != "text" {
                return Err(ApiError::unsupported_parameter(
                    "modalities",
                    format!("modality `{m}` is not supported; only `text` is supported"),
                ));
            }
        }
    }

    // Silently ignored keys (referenced here to keep SILENTLY_IGNORED_KEYS live and documented).
    let _ = SILENTLY_IGNORED_KEYS;

    Ok(())
}

fn parse_chat_logprobs(obj: &Map<String, Value>) -> Result<(bool, u8), ApiError> {
    let logprobs = parse_optional_bool(obj, "logprobs", false)?;
    let top_logprobs = match obj.get("top_logprobs") {
        None | Some(Value::Null) => 0u8,
        Some(v) => parse_whole_u32(v, "top_logprobs", u32::from(MAX_CHAT_TOP_LOGPROBS))? as u8,
    };
    if top_logprobs > 0 && !logprobs {
        return Err(ApiError::invalid_value(
            "top_logprobs",
            "top_logprobs requires logprobs: true",
        ));
    }
    Ok((logprobs, top_logprobs))
}

fn parse_completion_logprobs(obj: &Map<String, Value>) -> Result<Option<u8>, ApiError> {
    match obj.get("logprobs") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Err(ApiError::invalid_value(
            "logprobs",
            format!("logprobs must be an integer in 0..={MAX_COMPLETION_LOGPROBS} or null"),
        )),
        Some(v) => {
            let n = parse_whole_u32(v, "logprobs", u32::from(MAX_COMPLETION_LOGPROBS))? as u8;
            Ok(Some(n))
        }
    }
}

fn check_completion_top_logprobs(obj: &Map<String, Value>) -> Result<(), ApiError> {
    match obj.get("top_logprobs") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(()),
        Some(Value::Number(n)) if n.as_u64() == Some(0) || n.as_f64() == Some(0.0) => Ok(()),
        Some(Value::Bool(true)) | Some(Value::Number(_)) => Err(ApiError::unsupported_parameter(
            "top_logprobs",
            "top_logprobs is only supported on /v1/chat/completions; use integer logprobs (0..=5)",
        )),
        Some(_) => Err(ApiError::invalid_value(
            "top_logprobs",
            "top_logprobs is not supported on /v1/completions",
        )),
    }
}
