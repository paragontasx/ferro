//! Hysteresis prefix-preserving context compaction (`T4`).
//!
//! Opt-in via `--context-compact` or per-request `"context_compact": true|false`. When disabled,
//! requests take the exact unmodified rendering and media path with zero overhead.
//!
//! When enabled and a prepared chat prompt reaches the high-water trigger (`prompt_tokens >=
//! ctx_size` or `prompt_tokens > ctx_size * 88 / 100`), deterministically compacts the oldest
//! eligible middle messages (`1..len.saturating_sub(8)`) down to the hysteresis low-water target
//! (`<= 70%` of `ctx_size`, also capped at `ctx_size - 4096` when `ctx_size > 8192`). This leaves
//! `>= 18%` of `ctx_size` as clean KV-reuse runway so subsequent turns do not re-trigger
//! compaction.
//!
//! Strict immutability invariants:
//! 1. `messages[0]` (system / developer prompt) and `tools` are 100% untouched.
//! 2. The last [`KEEP_TAIL`] (`8`) messages are 100% untouched.
//! 3. Messages under [`MIN_TOOL_CHARS`] (`1200`) chars (Priority 1) or [`MIN_TEXT_CHARS`] (`2400`)
//!    chars (Priority 2) are untouched.
//! 4. Image and non-text content parts are 100% untouched.
//! 5. All string slicing operates strictly on UTF-8 character boundaries.

use chat::family::inkling2::TOK_IMAGE_PLACEHOLDER;
use chat::family::qwen4::TOK_IMAGE_PAD;
use chat::types::{ApiError, ChatRequest, Specials};
use serde_json::Value;

use super::Serving;
use crate::media::{DecodedImage, MediaSpec, expand_placeholders, extract_and_decode_for};
use crate::seam::MediaItem;

/// HTTP response header emitted whenever compaction modified `>= 1` message.
pub const HEADER_COMPACTED: &str = "x-hivengine-compacted";

/// Hysteresis high-water trigger percentage (`prompt_tokens > ctx_size * 88 / 100`).
pub const TRIGGER_PCT: u64 = 88;

/// Hysteresis low-water target percentage (`prompt_tokens <= ctx_size * 70 / 100`).
pub const TARGET_PCT: u64 = 70;

/// Context sizes strictly above this threshold also reserve [`LARGE_CTX_HEADROOM`] output tokens.
pub const LARGE_CTX_THRESHOLD: u64 = 8_192;

/// Reserved headroom above target when `ctx_size > LARGE_CTX_THRESHOLD`.
pub const LARGE_CTX_HEADROOM: u64 = 4_096;

/// Trailing message count always preserved byte-for-byte.
pub const KEEP_TAIL: usize = 8;

/// Priority 1 (`role == "tool"` / `"function"`): minimum char count eligible for elision.
pub const MIN_TOOL_CHARS: usize = 1_200;
/// Priority 1 leading characters kept verbatim.
pub const TOOL_HEAD_CHARS: usize = 400;
/// Priority 1 trailing characters kept verbatim.
pub const TOOL_TAIL_CHARS: usize = 400;

/// Priority 2 (`role == "user"` / `"assistant"`): minimum char count eligible for elision.
pub const MIN_TEXT_CHARS: usize = 2_400;
/// Priority 2 leading characters kept verbatim.
pub const TEXT_HEAD_CHARS: usize = 600;
/// Priority 2 trailing characters kept verbatim.
pub const TEXT_TAIL_CHARS: usize = 600;

/// True iff hysteresis compaction should trigger for `prompt_tokens` against `ctx_size`.
pub const fn should_trigger(prompt_tokens: u64, ctx_size: u64) -> bool {
    prompt_tokens >= ctx_size || prompt_tokens > ctx_size.saturating_mul(TRIGGER_PCT) / 100
}

/// Low-water hysteresis target token ceiling after compaction for `ctx_size`.
pub const fn target_tokens(ctx_size: u64) -> u64 {
    let pct = ctx_size.saturating_mul(TARGET_PCT) / 100;
    if ctx_size > LARGE_CTX_THRESHOLD {
        let reserve = ctx_size.saturating_sub(LARGE_CTX_HEADROOM);
        if pct < reserve { pct } else { reserve }
    } else {
        pct
    }
}

/// Summary recorded when compaction modified at least one message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactionReport {
    /// Number of distinct messages compacted (`>= 1`).
    pub compacted_messages: usize,
    /// Prompt token count before compaction (exact when initial render succeeded; conservative
    /// lower-bound estimate when rescuing a pre-render `render_too_large` overflow).
    pub before_tokens: u64,
    /// Exact re-tokenized prompt token count after compaction.
    pub after_tokens: u64,
}

impl CompactionReport {
    /// Wire value for `x-hivengine-compacted` and `RequestLog`:
    /// `<count> msgs (<before> -> <after> tok)`.
    pub fn header_value(self) -> String {
        format!(
            "{} msgs ({} -> {} tok)",
            self.compacted_messages, self.before_tokens, self.after_tokens
        )
    }
}

/// Prompt token IDs, decoded media items, and optional compaction summary produced before budget
/// and scheduling.
pub struct PreparedPrompt {
    pub prompt: Vec<u32>,
    pub media: Vec<MediaItem>,
    pub compaction: Option<CompactionReport>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Priority {
    /// Priority 1: middle `tool` (or legacy `function`) outputs (`> 1,200` chars).
    Tool,
    /// Priority 2: middle `user` / `assistant` text blocks (`> 2,400` chars).
    Text,
}

impl Priority {
    const fn min_chars(self) -> usize {
        match self {
            Self::Tool => MIN_TOOL_CHARS,
            Self::Text => MIN_TEXT_CHARS,
        }
    }

    const fn head_chars(self) -> usize {
        match self {
            Self::Tool => TOOL_HEAD_CHARS,
            Self::Text => TEXT_HEAD_CHARS,
        }
    }

    const fn tail_chars(self) -> usize {
        match self {
            Self::Tool => TOOL_TAIL_CHARS,
            Self::Text => TEXT_TAIL_CHARS,
        }
    }

    const fn kind_label(self) -> &'static str {
        match self {
            Self::Tool => "earlier tool output",
            Self::Text => "earlier message",
        }
    }

    fn matches_role(self, role: &str) -> bool {
        match self {
            Self::Tool => matches!(role, "tool" | "function"),
            Self::Text => matches!(role, "user" | "assistant"),
        }
    }
}

/// UTF-8 character-boundary safe head+tail elision of a single text string.
///
/// Returns `Some((compacted, elided_chars))` strictly when `s.chars().count() > min_chars` (and
/// strictly exceeds `head_chars + tail_chars`), leaving shorter strings untouched (`None`).
pub fn elide_text(
    s: &str,
    min_chars: usize,
    head_chars: usize,
    tail_chars: usize,
    kind_label: &str,
) -> Option<(String, usize)> {
    // Byte length is always >= Unicode scalar count; avoid walking short strings.
    if s.len() <= min_chars {
        return None;
    }
    let total_chars = s.chars().count();
    if total_chars <= min_chars {
        return None;
    }
    let keep = head_chars.saturating_add(tail_chars);
    if total_chars <= keep {
        return None;
    }
    let elided = total_chars - keep;

    let head_end = s
        .char_indices()
        .nth(head_chars)
        .map_or(s.len(), |(idx, _)| idx);
    let head = &s[..head_end];

    let tail = if tail_chars == 0 {
        ""
    } else {
        let tail_start = s
            .char_indices()
            .rev()
            .nth(tail_chars - 1)
            .map_or(s.len(), |(idx, _)| idx);
        &s[tail_start..]
    };

    let marker = format!("\n\n[ferro-compact: elided {elided} chars from {kind_label}]\n\n");
    let mut out = String::with_capacity(head.len() + marker.len() + tail.len());
    out.push_str(head);
    out.push_str(&marker);
    out.push_str(tail);
    Some((out, elided))
}

fn has_candidate_text(val: &Value, min_chars: usize) -> bool {
    match val {
        Value::String(s) => s.len() > min_chars,
        Value::Array(parts) => parts.iter().any(|part| match part {
            Value::String(s) => s.len() > min_chars,
            Value::Object(pobj) => {
                matches!(
                    pobj.get("type").and_then(Value::as_str),
                    Some("text" | "input_text")
                ) && pobj
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.len() > min_chars)
            }
            _ => false,
        }),
        _ => false,
    }
}

fn is_candidate_message(msg: &Value, priority: Priority) -> bool {
    let Some(obj) = msg.as_object() else {
        return false;
    };
    let Some(role) = obj.get("role").and_then(Value::as_str) else {
        return false;
    };
    if !priority.matches_role(role) {
        return false;
    }
    let min_chars = priority.min_chars();
    if obj
        .get("content")
        .is_some_and(|c| has_candidate_text(c, min_chars))
    {
        return true;
    }
    if priority == Priority::Text && role == "assistant" {
        let key = if obj.get("reasoning_content").is_some_and(|v| !v.is_null()) {
            "reasoning_content"
        } else {
            "reasoning"
        };
        if obj
            .get(key)
            .is_some_and(|r| has_candidate_text(r, min_chars))
        {
            return true;
        }
    }
    false
}

/// Compact string or multipart text content in place while leaving image / non-text parts
/// completely untouched.
fn compact_content_value<F>(val: &mut Value, priority: Priority, measure_savings: &F) -> Option<u64>
where
    F: Fn(&str, &str) -> Option<u64>,
{
    match val {
        Value::String(s) => {
            let (replacement, _) = elide_text(
                s,
                priority.min_chars(),
                priority.head_chars(),
                priority.tail_chars(),
                priority.kind_label(),
            )?;
            let saved = measure_savings(s, &replacement)?;
            *s = replacement;
            Some(saved)
        }
        Value::Array(parts) => {
            let mut total_saved = 0u64;
            let mut changed = false;
            for part in parts.iter_mut() {
                match part {
                    Value::String(s) => {
                        if let Some((replacement, _)) = elide_text(
                            s,
                            priority.min_chars(),
                            priority.head_chars(),
                            priority.tail_chars(),
                            priority.kind_label(),
                        ) && let Some(saved) = measure_savings(s, &replacement)
                        {
                            *s = replacement;
                            total_saved = total_saved.saturating_add(saved);
                            changed = true;
                        }
                    }
                    Value::Object(pobj) => {
                        let is_text_part = matches!(
                            pobj.get("type").and_then(Value::as_str),
                            Some("text" | "input_text")
                        );
                        if is_text_part
                            && let Some(Value::String(s)) = pobj.get_mut("text")
                            && let Some((replacement, _)) = elide_text(
                                s,
                                priority.min_chars(),
                                priority.head_chars(),
                                priority.tail_chars(),
                                priority.kind_label(),
                            )
                            && let Some(saved) = measure_savings(s, &replacement)
                        {
                            *s = replacement;
                            total_saved = total_saved.saturating_add(saved);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
            changed.then_some(total_saved)
        }
        _ => None,
    }
}

fn compact_message<F>(msg: &mut Value, priority: Priority, measure_savings: &F) -> Option<u64>
where
    F: Fn(&str, &str) -> Option<u64>,
{
    let obj = msg.as_object_mut()?;
    let role = obj.get("role").and_then(Value::as_str)?;
    if !priority.matches_role(role) {
        return None;
    }
    let is_assistant = role == "assistant";
    let mut total_saved = 0u64;
    let mut changed = false;

    if let Some(content) = obj.get_mut("content")
        && let Some(saved) = compact_content_value(content, priority, measure_savings)
    {
        total_saved = total_saved.saturating_add(saved);
        changed = true;
    }

    if priority == Priority::Text && is_assistant {
        let key = if obj.get("reasoning_content").is_some_and(|v| !v.is_null()) {
            "reasoning_content"
        } else {
            "reasoning"
        };
        if let Some(rc) = obj.get_mut(key)
            && let Some(saved) = compact_content_value(rc, priority, measure_savings)
        {
            total_saved = total_saved.saturating_add(saved);
            changed = true;
        }
    }

    changed.then_some(total_saved)
}

fn render_and_encode_raw(serving: &Serving, req: &ChatRequest) -> Result<Vec<u32>, ApiError> {
    let rendered = serving.family.render(&serving.template, req)?;
    serving.encoder.encode_rendered(&rendered)
}

fn expand_with_decoded(
    raw_ids: Vec<u32>,
    decoded: Vec<DecodedImage>,
    specials: &Specials,
    spec: &MediaSpec,
) -> Result<(Vec<u32>, Vec<MediaItem>), ApiError> {
    if decoded.is_empty() {
        return Ok((raw_ids, Vec::new()));
    }
    let placeholder_tok = match spec {
        MediaSpec::Inkling2 => TOK_IMAGE_PLACEHOLDER,
        MediaSpec::Qwen4(_) => TOK_IMAGE_PAD,
    };
    let placeholder_id = specials
        .added_tokens
        .iter()
        .find(|(s, _)| s == placeholder_tok)
        .map(|&(_, id)| id)
        .ok_or_else(|| {
            ApiError::engine_error(format!(
                "tokenizer lacks image placeholder token {placeholder_tok}"
            ))
        })?;
    expand_placeholders(raw_ids, decoded, placeholder_id)
}

/// Render, tokenize, decode/expand media, and — when enabled and triggered — run deterministic
/// oldest-first hysteresis context compaction before budget checks.
pub fn prepare_prompt(serving: &Serving, req: &ChatRequest) -> Result<PreparedPrompt, ApiError> {
    prepare_prompt_with_compacted(serving, req).map(|(prepared, _)| prepared)
}

/// Same as [`prepare_prompt`], additionally returning the compacted [`ChatRequest`] when `>= 1`
/// message was modified (so tests can verify strict immutability and multi-turn hysteresis).
pub fn prepare_prompt_with_compacted(
    serving: &Serving,
    req: &ChatRequest,
) -> Result<(PreparedPrompt, Option<ChatRequest>), ApiError> {
    prepare_prompt_inner(serving, req, chat::template::MAX_RENDER_BYTES)
}

fn content_text_bytes(val: &Value) -> usize {
    match val {
        Value::String(s) => s.len(),
        Value::Array(parts) => parts
            .iter()
            .map(|part| match part {
                Value::String(s) => s.len(),
                Value::Object(pobj) => {
                    if matches!(
                        pobj.get("type").and_then(Value::as_str),
                        Some("text" | "input_text")
                    ) {
                        pobj.get("text").and_then(Value::as_str).map_or(0, str::len)
                    } else {
                        0
                    }
                }
                _ => 0,
            })
            .sum(),
        _ => 0,
    }
}

fn total_message_text_bytes(messages: &[Value]) -> usize {
    messages
        .iter()
        .map(|msg| {
            let Some(obj) = msg.as_object() else {
                return 0;
            };
            let mut sum = obj.get("content").map_or(0, content_text_bytes);
            if obj.get("role").and_then(Value::as_str) == Some("assistant") {
                sum = sum.saturating_add(
                    obj.get("reasoning_content")
                        .or_else(|| obj.get("reasoning"))
                        .map_or(0, content_text_bytes),
                );
            }
            sum
        })
        .fold(0usize, usize::saturating_add)
}

fn prepare_prompt_inner(
    serving: &Serving,
    req: &ChatRequest,
    pre_render_byte_cap: usize,
) -> Result<(PreparedPrompt, Option<ChatRequest>), ApiError> {
    let compact_enabled =
        super::resolve_context_compact_enabled(req.context_compact, serving.context_compact);
    let ctx_size = serving.limits.ctx_size;

    // Disabled fast path: 100% identical to unmodified prompt preparation.
    if !compact_enabled {
        let raw_ids = render_and_encode_raw(serving, req)?;
        let (prompt, media) = crate::media::prepare_chat_media_for(
            &req.messages,
            raw_ids,
            &serving.specials,
            ctx_size,
            &serving.media_spec,
        )?;
        return Ok((
            PreparedPrompt {
                prompt,
                media,
                compaction: None,
            },
            None,
        ));
    }

    let middle_end = req.messages.len().saturating_sub(KEEP_TAIL);
    let mut working: Option<ChatRequest> = None;
    let mut compacted_messages = 0usize;
    let mut pre_render_elided_bytes = 0u64;
    let mut p1_cursor = 1usize;
    let mut p2_cursor = 1usize;

    // Step 1: Initial render + encode. If the uncompacted conversation exceeds `pre_render_byte_cap`
    // (128 MiB in production) OR trips the template's render byte/fuel guard (`render_too_large` ->
    // code `"context_length_exceeded"`), compact middle text first and retry rendering before
    // rejecting.
    let initial_attempt =
        if middle_end > 1 && total_message_text_bytes(&req.messages) > pre_render_byte_cap {
            Err(ApiError::render_too_large(
                "conversation text exceeds pre-render compaction threshold",
            ))
        } else {
            render_and_encode_raw(serving, req)
        };

    let mut raw_ids = match initial_attempt {
        Ok(ids) => ids,
        Err(err) if err.code == "context_length_exceeded" && middle_end > 1 => {
            let mut cloned = req.clone();
            let byte_savings = |old: &str, new: &str| {
                old.len()
                    .checked_sub(new.len())
                    .filter(|&d| d > 0)
                    .map(|d| d as u64)
            };

            let mut p1_changed = 0usize;
            for idx in 1..middle_end {
                if let Some(saved) =
                    compact_message(&mut cloned.messages[idx], Priority::Tool, &byte_savings)
                {
                    compacted_messages += 1;
                    p1_changed += 1;
                    pre_render_elided_bytes = pre_render_elided_bytes.saturating_add(saved);
                }
            }
            p1_cursor = middle_end;

            let after_p1 = if p1_changed > 0 {
                render_and_encode_raw(serving, &cloned)
            } else {
                Err(err.clone())
            };

            match after_p1 {
                Ok(ids) => {
                    working = Some(cloned);
                    ids
                }
                Err(err2) if err2.code == "context_length_exceeded" => {
                    let mut p2_changed = 0usize;
                    for idx in 1..middle_end {
                        if let Some(saved) = compact_message(
                            &mut cloned.messages[idx],
                            Priority::Text,
                            &byte_savings,
                        ) {
                            compacted_messages += 1;
                            p2_changed += 1;
                            pre_render_elided_bytes = pre_render_elided_bytes.saturating_add(saved);
                        }
                    }
                    p2_cursor = middle_end;
                    if p2_changed == 0 {
                        return Err(err2);
                    }
                    let ids = render_and_encode_raw(serving, &cloned)?;
                    working = Some(cloned);
                    ids
                }
                Err(err2) => return Err(err2),
            }
        }
        Err(err) => return Err(err),
    };

    // Step 2: Decode images once (image parts are untouched by compaction, so image-only overflow
    // or invalid image URLs still fail honestly here).
    let active_messages = working.as_ref().map_or(&req.messages, |w| &w.messages);
    let decoded = extract_and_decode_for(active_messages, ctx_size, &serving.media_spec)?;
    let image_token_delta: i64 = {
        let sum: u64 = decoded.iter().map(|d| u64::from(d.tokens)).sum();
        (sum as i64) - (decoded.len() as i64)
    };
    let expanded_len = |raw_len: usize| -> u64 {
        let v = (raw_len as i64).saturating_add(image_token_delta);
        v.max(0) as u64
    };

    let mut current_tokens = expanded_len(raw_ids.len());
    let before_tokens = if pre_render_elided_bytes > 0 {
        current_tokens.saturating_add(pre_render_elided_bytes.div_ceil(4).max(1))
    } else {
        current_tokens
    };

    // Step 3: Hysteresis trigger gate.
    if compacted_messages == 0 && !should_trigger(current_tokens, ctx_size) {
        let (prompt, media) =
            expand_with_decoded(raw_ids, decoded, &serving.specials, &serving.media_spec)?;
        return Ok((
            PreparedPrompt {
                prompt,
                media,
                compaction: None,
            },
            None,
        ));
    }

    // Step 4: Deterministic oldest-first compaction until exact re-tokenized length <= target.
    let target = target_tokens(ctx_size);
    if current_tokens > target && middle_end > 1 {
        let token_savings = |old: &str, new: &str| -> Option<u64> {
            let old_toks = serving
                .encoder
                .encode_text_no_added(old)
                .map_or_else(|_| old.len().div_ceil(4), |v| v.len());
            let new_toks = serving
                .encoder
                .encode_text_no_added(new)
                .map_or_else(|_| new.len().div_ceil(4), |v| v.len());
            old_toks
                .checked_sub(new_toks)
                .filter(|&d| d > 0)
                .map(|d| d as u64)
        };

        let run_priority = |priority: Priority,
                            cursor: &mut usize,
                            working: &mut Option<ChatRequest>,
                            raw_ids: &mut Vec<u32>,
                            current_tokens: &mut u64,
                            compacted_messages: &mut usize|
         -> Result<(), ApiError> {
            while *current_tokens > target && *cursor < middle_end {
                let mut estimated = *current_tokens;
                let mut batch_changed = 0usize;

                while *cursor < middle_end && estimated > target {
                    let idx = *cursor;
                    *cursor += 1;

                    let src_msg = working
                        .as_ref()
                        .map_or(&req.messages[idx], |w| &w.messages[idx]);
                    if !is_candidate_message(src_msg, priority) {
                        continue;
                    }
                    let w = working.get_or_insert_with(|| req.clone());
                    if let Some(saved) =
                        compact_message(&mut w.messages[idx], priority, &token_savings)
                    {
                        *compacted_messages += 1;
                        batch_changed += 1;
                        estimated = estimated.saturating_sub(saved);
                    }
                }

                if batch_changed == 0 {
                    break;
                }

                let w = working
                    .as_ref()
                    .expect("working set when batch_changed > 0");
                *raw_ids = render_and_encode_raw(serving, w)?;
                *current_tokens = expanded_len(raw_ids.len());
            }
            Ok(())
        };

        run_priority(
            Priority::Tool,
            &mut p1_cursor,
            &mut working,
            &mut raw_ids,
            &mut current_tokens,
            &mut compacted_messages,
        )?;

        if current_tokens > target {
            run_priority(
                Priority::Text,
                &mut p2_cursor,
                &mut working,
                &mut raw_ids,
                &mut current_tokens,
                &mut compacted_messages,
            )?;
        }
    }

    let (prompt, media) =
        expand_with_decoded(raw_ids, decoded, &serving.specials, &serving.media_spec)?;
    let after_tokens = prompt.len() as u64;
    let compaction = (compacted_messages >= 1).then_some(CompactionReport {
        compacted_messages,
        before_tokens,
        after_tokens,
    });
    let compacted_req = working.filter(|_| compacted_messages >= 1);

    Ok((
        PreparedPrompt {
            prompt,
            media,
            compaction,
        },
        compacted_req,
    ))
}

#[cfg(all(test, feature = "script-engine"))]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use chat::api::check_chat_for;
    use serde_json::json;
    use tokenizers::Tokenizer;

    use super::*;
    use crate::engine_thread::EngineHandle;
    use crate::http::PromptKit;
    use crate::metrics::Metrics;
    use crate::script_core::{ScriptCore, ScriptSpec};
    use crate::tokenizer::stop_ids_from_dir;

    #[test]
    fn pre_render_byte_cap_rescues_oversized_tool_output_before_rendering() {
        let pack = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packs/script");
        let ctx = 4096u64;
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).unwrap();
        let stops = stop_ids_from_dir(&pack).unwrap();
        let core = ScriptCore::from_spec(ScriptSpec::default(), tok, stops, ctx, 1);
        let metrics = Arc::new(Metrics::new(ctx, 1));
        let engine = EngineHandle::spawn_with_core(core, Default::default(), metrics);
        let serving = PromptKit::from_pack_dir(&pack, ctx, None)
            .unwrap()
            .with_context_compact(true)
            .into_serving(engine.scheduler());

        let mut msgs = vec![json!({"role": "system", "content": "SYS"})];
        msgs.push(json!({"role": "tool", "content": "R".repeat(3_500)}));
        for i in 0..8usize {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            msgs.push(json!({"role": role, "content": format!("t{i}")}));
        }
        let body = json!({"messages": msgs});
        let req = check_chat_for(&body, &serving.limits, serving.family).unwrap();

        // Trigger pre-render rescue with a 2,000-byte cap (simulating >128 MiB render_too_large).
        let (prep, creq) =
            prepare_prompt_inner(&serving, &req, 2_000).expect("pre-render rescue succeeds");
        let rep = prep.compaction.expect("compaction report present");
        let creq = creq.expect("compacted request returned");
        assert_eq!(rep.compacted_messages, 1);
        assert!(rep.before_tokens > rep.after_tokens);
        assert!(prep.prompt.len() < ctx as usize);
        assert_eq!(creq.messages[0], req.messages[0]);
        assert_eq!(
            creq.messages[creq.messages.len() - KEEP_TAIL..],
            req.messages[req.messages.len() - KEEP_TAIL..]
        );
        assert!(
            creq.messages[1]["content"]
                .as_str()
                .unwrap()
                .contains("[ferro-compact: elided 2700 chars from earlier tool output]")
        );
    }
}
