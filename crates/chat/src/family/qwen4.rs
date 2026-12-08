//! Qwen4 (`qwen4_moe`) as a [`ChatFamily`].
//!
//! Clean-room implementation of the Qwen4 chat protocol:
//! - **Template.** ChatML framing (`<|im_start|>` / `<|im_end|>`) with a leading system turn
//!   carrying `Reasoning effort is set to <effort>.` (and `# Tools` declarations in `<tools>` XML
//!   tags when tools are active), `<think>...</think>` reasoning blocks, and Qwen4's XML-ish
//!   `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
//!   assistant tool-call history.
//! - **Effort.** `reasoning_effort` ∈ `{"off", "low", "high", "xhigh"}` (default `"high"`),
//!   optional `enable_thinking` bool (with conflict checking), and `preserve_thinking` bool
//!   (default `true`), read from top-level request fields or `chat_template_kwargs`.
//! - **Caller marking.** Every caller-authored string (including message content, reasoning, tool
//!   names, and raw parameter keys/values) is sentinel-marked before template rendering so
//!   caller text containing `<think>`, `<|im_start|>`, `<tool_call>`, etc. never tokenizes as a
//!   protocol delimiter.
//! - **Output.** [`Qwen4Output`] streams `<think>...</think>` into [`Event::Reasoning`], normal
//!   text through [`StopGate`] into [`Event::Content`], and `<tool_call>...</tool_call>` into
//!   [`Event::ToolCallStart`] / [`Event::ToolCallArgs`] with schema-aware typed parameter
//!   conversion, whitespace preservation, and truncation flags (`cut_tool_markup` /
//!   `cut_call_name`).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use serde_json::{Map, Value};
use tokenizers::Tokenizer;

use super::inkling2::{added_id, strip_generation_tags};
use super::{ChatFamily, FamilyOutput};
use crate::api::push_unique;
use crate::detok::{ByteTable, Utf8Carry};
use crate::gate::StopGate;
use crate::loop_guard::LoopDetector;
use crate::output::{Mode, Output, OutputConfig, ThinkAction, ThinkBudget, call_id};
use crate::pyjson;
use crate::template::{ChatTemplate, TemplateError};
use crate::types::{
    ApiError, ChatRequest, EffortLevel, Event, Finish, Next, Rendered, RequestEffort, Specials,
    TokenChannel, ToolChoice,
};
use crate::vocab::VocabError;

/// `config.json` `model_type` of a Qwen4 MoE pack.
pub const MODEL_TYPE: &str = "qwen4_moe";

// Canonical Qwen4 control-token spellings (resolved by exact text from the tokenizer).
pub const TOK_ENDOFTEXT: &str = "<|endoftext|>";
pub const TOK_IM_START: &str = "<|im_start|>";
pub const TOK_IM_END: &str = "<|im_end|>";
pub const TOK_THINK_OPEN: &str = "<think>";
pub const TOK_THINK_CLOSE: &str = "</think>";
pub const TOK_TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOK_TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const TOK_TOOL_RESP_OPEN: &str = "<tool_response>";
pub const TOK_TOOL_RESP_CLOSE: &str = "</tool_response>";

// Optional multimodal special tokens (reserved for Wave Q5 vision).
pub const TOK_VISION_START: &str = "<|vision_start|>";
pub const TOK_VISION_END: &str = "<|vision_end|>";
pub const TOK_IMAGE_PAD: &str = "<|image_pad|>";
pub const TOK_VIDEO_PAD: &str = "<|video_pad|>";

/// Required tokens that must be present in a Qwen4 tokenizer.
pub const REQUIRED_TOKENS: [&str; 7] = [
    TOK_ENDOFTEXT,
    TOK_IM_START,
    TOK_IM_END,
    TOK_THINK_OPEN,
    TOK_THINK_CLOSE,
    TOK_TOOL_CALL_OPEN,
    TOK_TOOL_CALL_CLOSE,
];

/// Special tokens the model is allowed to generate during an assistant turn.
/// All other added special tokens (such as `<|im_start|>` and media delimiters) are masked in
/// sampling.
pub const ASSISTANT_GRAMMAR_TOKENS: [&str; 6] = [
    TOK_IM_END,
    TOK_ENDOFTEXT,
    TOK_THINK_OPEN,
    TOK_THINK_CLOSE,
    TOK_TOOL_CALL_OPEN,
    TOK_TOOL_CALL_CLOSE,
];

/// Supported Qwen4 reasoning effort levels.
pub const EFFORT_LEVELS: [&str; 4] = ["off", "low", "high", "xhigh"];

/// Default Qwen4 reasoning effort when omitted.
pub const DEFAULT_EFFORT: &str = "high";

/// Keys inside `chat_template_kwargs` that Qwen4 reads.
pub const KNOWN_TEMPLATE_KWARGS: &[&str] =
    &["reasoning_effort", "enable_thinking", "preserve_thinking"];

/// Additional top-level JSON request keys recognized by Qwen4.
pub const EXTRA_TOP_LEVEL_KEYS: &[&str] = &["preserve_thinking"];

/// Clean-room built-in Jinja chat template for Qwen4.
pub const BUILTIN_QWEN4_TEMPLATE: &str = r#"{%- macro emit_content(val) -%}
{%- if val is string -%}
{{- val -}}
{%- elif val is iterable and val is not mapping -%}
{%- for part in val -%}
{%- if part is string -%}
{{- part -}}
{%- elif part.get('type') in ('text', 'input_text') -%}
{{- part.get('text', '') | default('', true) -}}
{%- elif part.get('type') in ('image', 'image_url') -%}
{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
{%- elif part.get('type') in ('video', 'video_url') -%}
{{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
{%- else -%}
{{- raise_exception('unsupported content part type: ' ~ part.get('type')) -}}
{%- endif -%}
{%- endfor -%}
{%- elif val is not none -%}
{{- val | tojson -}}
{%- endif -%}
{%- endmacro -%}
{%- macro emit_reasoning(val) -%}
{%- if val is string -%}
{{- val -}}
{%- elif val is iterable and val is not mapping -%}
{%- for part in val -%}
{%- if part is string -%}
{{- part -}}
{%- elif part.get('type') in (none, 'text') -%}
{{- part.get('text', '') | default('', true) -}}
{%- else -%}
{{- part | tojson -}}
{%- endif -%}
{%- endfor -%}
{%- elif val is not none -%}
{{- val | tojson -}}
{%- endif -%}
{%- endmacro -%}
{%- macro emit_tools(tool_list) -%}
{{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
{%- for tool in tool_list -%}
{%- if tool is not mapping -%}
{{- raise_exception('expected tool schema object') -}}
{%- elif tool.get('type') == 'function' and 'function' in tool -%}
{{- tool | tojson -}}
{%- elif 'function' in tool -%}
{{- ({'type': 'function', 'function': tool['function']}) | tojson -}}
{%- else -%}
{{- ({'type': 'function', 'function': tool}) | tojson -}}
{%- endif -%}
{{- '\n' -}}
{%- endfor -%}
{{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}
{%- macro emit_tool_calls(calls) -%}
{%- for call in calls -%}
{%- if call.function is mapping -%}
{%- set fn_name = call.function.get('name', '') -%}
{%- set fn_args = call.function.get('arguments') -%}
{%- else -%}
{%- set fn_name = call.get('name', '') -%}
{%- set fn_args = call.get('arguments') -%}
{%- endif -%}
{{- '<tool_call>\n<function=' ~ fn_name ~ '>\n' -}}
{%- if fn_args is mapping -%}
{%- for k, v in fn_args | items -%}
{{- '<parameter=' ~ (k if k is string else k | tojson) ~ '>\n' -}}
{{- v if v is string else v | tojson -}}
{{- '\n</parameter>\n' -}}
{%- endfor -%}
{%- elif fn_args is not none and (fn_args is not string or (fn_args | trim) != '') -%}
{{- raise_exception('tool call arguments must be an object') -}}
{%- endif -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{%- endmacro -%}
{%- set et = enable_thinking | default(none) -%}
{%- if et is not none and et is not boolean -%}
{{- raise_exception('enable_thinking must be a boolean') -}}
{%- endif -%}
{%- set re = reasoning_effort | default(none) -%}
{%- if re is not none and re not in ('off', 'low', 'high', 'xhigh') -%}
{{- raise_exception('reasoning_effort must be one of: off, low, high, xhigh') -}}
{%- endif -%}
{%- if et is none -%}
{%- set effort = re if re is not none else 'high' -%}
{%- elif et -%}
{%- if re == 'off' -%}
{{- raise_exception('conflicting settings: enable_thinking=true with reasoning_effort=off') -}}
{%- endif -%}
{%- set effort = re if re is not none else 'high' -%}
{%- else -%}
{%- if re is not none and re != 'off' -%}
{{- raise_exception('conflicting settings: enable_thinking=false with reasoning_effort=' ~ re) -}}
{%- endif -%}
{%- set effort = 'off' -%}
{%- endif -%}
{%- set pt = preserve_thinking | default(true) -%}
{%- if pt is not none and pt is not boolean -%}
{{- raise_exception('preserve_thinking must be a boolean') -}}
{%- endif -%}
{%- set keep_thinking = true if pt is none else pt -%}
{{- '<|im_start|>system\nReasoning effort is set to ' ~ effort ~ '.' -}}
{%- if tools -%}
{{- '\n\n' ~ emit_tools(tools) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- set st = namespace(ordered=[], call_ids=[], run=[], unresolved=false) -%}
{%- for msg in messages + [none] -%}
{%- set is_tool = msg is not none and msg.get('role') in ('tool', 'function') -%}
{%- if not is_tool -%}
{%- if not st.unresolved -%}
{%- set st.run = st.run | sort(attribute='pos') -%}
{%- endif -%}
{%- for item in st.run -%}
{%- set st.ordered = st.ordered + [item.msg] -%}
{%- endfor -%}
{%- set st.run = [] -%}
{%- set st.unresolved = false -%}
{%- if msg is not none -%}
{%- if msg.get('role') == 'assistant' -%}
{%- set st.call_ids = [] -%}
{%- for tc in msg.get('tool_calls') or [] -%}
{%- if tc is mapping and tc.get('id') is not none -%}
{%- set st.call_ids = st.call_ids + [tc.id | string] -%}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- set st.ordered = st.ordered + [msg] -%}
{%- endif -%}
{%- else -%}
{%- set body = msg.get('content') -%}
{%- if body is iterable and body is not string and body is not mapping -%}
{%- for p in body -%}
{%- if p is not string and (p is not mapping or p.get('type') not in ('text', 'input_text')) -%}
{%- set st.unresolved = true -%}
{%- endif -%}
{%- endfor -%}
{%- elif body is not none and body is not string -%}
{%- set st.unresolved = true -%}
{%- endif -%}
{%- set cid = msg.get('tool_call_id') -%}
{%- set found = namespace(pos=none) -%}
{%- for known_id in st.call_ids -%}
{%- if cid is not none and known_id == (cid | string) and found.pos is none -%}
{%- set found.pos = loop.index0 -%}
{%- endif -%}
{%- endfor -%}
{%- if found.pos is none -%}
{%- set st.unresolved = true -%}
{%- endif -%}
{%- set st.run = st.run + [{'pos': found.pos, 'msg': msg}] -%}
{%- endif -%}
{%- endfor -%}
{%- set ordered = st.ordered -%}
{%- set turn = namespace(last_user=-1) -%}
{%- if not keep_thinking -%}
{%- for msg in ordered -%}
{%- if msg.get('role') == 'user' -%}
{%- set turn.last_user = loop.index0 -%}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- for msg in ordered -%}
{%- set raw_role = msg.get('role') -%}
{%- set role = 'system' if raw_role == 'developer' else ('tool' if raw_role == 'function' else raw_role) -%}
{%- if role in ('system', 'user') -%}
{{- '<|im_start|>' ~ role ~ '\n' ~ emit_content(msg.get('content')) ~ '<|im_end|>\n' -}}
{%- elif role == 'assistant' -%}
{%- if not keep_thinking and loop.index0 < turn.last_user -%}
{%- set thought = '' -%}
{%- elif 'reasoning_content' in msg -%}
{%- set thought = emit_reasoning(msg['reasoning_content']) | trim -%}
{%- elif 'reasoning' in msg -%}
{%- set thought = emit_reasoning(msg['reasoning']) | trim -%}
{%- else -%}
{%- set thought = '' -%}
{%- endif -%}
{%- set answer = emit_content(msg.get('content')) | trim -%}
{{- '<|im_start|>assistant\n<think>' -}}
{%- if effort == 'off' and not thought -%}
{{- '</think>' -}}
{%- else -%}
{{- thought ~ '</think>' -}}
{%- endif -%}
{{- answer -}}
{%- if msg.get('tool_calls') -%}
{{- emit_tool_calls(msg['tool_calls']) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- elif role == 'tool' -%}
{{- '<|im_start|>tool\n' ~ emit_content(msg.get('content')) ~ '\n<|im_end|>\n' -}}
{%- else -%}
{{- raise_exception('unsupported message role: ' ~ raw_role) -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n<think>' -}}
{%- if effort == 'off' -%}
{{- '</think>' -}}
{%- endif -%}
{%- endif -%}"#;

/// SHA-256 hex digest of [`BUILTIN_QWEN4_TEMPLATE`].
pub const TESTED_QWEN4_SHA256: &str =
    "e613f75baa943f002d5c00710e9042fbcf199b9be67e0f9983a26dce59cab296";

/// Exact expected render of [`Qwen4`]'s self-test conversation.
pub const SELF_TEST_EXPECTED: &str = concat!(
    "<|im_start|>system\n",
    "Reasoning effort is set to low.\n\n",
    "# Tools\n\n",
    "You may call one or more functions to assist with the user query.\n\n",
    "You are provided with function signatures within <tools></tools> XML tags:\n",
    "<tools>\n",
    r#"{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#,
    "\n</tools>\n\n",
    "If you choose to call a function, use exactly this format:\n",
    "<tool_call>\n",
    "<function={function-name}>\n",
    "<parameter={parameter-name}>\n",
    "{parameter-value}\n",
    "</parameter>\n",
    "</function>\n",
    "</tool_call><|im_end|>\n",
    "<|im_start|>system\nYou are helpful.<|im_end|>\n",
    "<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n",
    "<|im_start|>assistant\n<think>Need the weather.</think>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    "<|im_end|>\n",
    "<|im_start|>tool\nSunny, 21C\n<|im_end|>\n",
    "<|im_start|>assistant\n<think>",
);

/// Qwen4's chat behaviour.
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4;

/// Optional vision special token IDs resolved from a Qwen4 tokenizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4VisionSpecials {
    pub vision_start: Option<u32>,
    pub vision_end: Option<u32>,
    pub image_pad: Option<u32>,
    pub video_pad: Option<u32>,
}

impl Qwen4VisionSpecials {
    /// Resolve optional Qwen4 vision special token IDs from `tok`.
    pub fn from_tokenizer(tok: &Tokenizer) -> Self {
        Self {
            vision_start: tok.token_to_id(TOK_VISION_START),
            vision_end: tok.token_to_id(TOK_VISION_END),
            image_pad: tok.token_to_id(TOK_IMAGE_PAD),
            video_pad: tok.token_to_id(TOK_VIDEO_PAD),
        }
    }
}

fn need(tok: &Tokenizer, text: &'static str) -> Result<u32, VocabError> {
    tok.token_to_id(text).ok_or(VocabError::MissingTag(text))
}

fn parse_effort_word(v: &Value, param: &str) -> Result<Option<&'static str>, ApiError> {
    let accepted = "accepted values: off, low, high, xhigh";
    match v {
        Value::Null => Ok(None),
        Value::String(raw) => {
            let word = raw.trim().to_ascii_lowercase();
            match EFFORT_LEVELS.iter().find(|&&w| w == word) {
                Some(&w) => Ok(Some(w)),
                None => Err(ApiError::invalid_value(
                    param,
                    format!("invalid {param} `{raw}`; {accepted}"),
                )),
            }
        }
        _ => Err(ApiError::invalid_value(
            param,
            format!("{param} must be a string; {accepted}"),
        )),
    }
}

fn parse_optional_bool_param(v: &Value, param: &str) -> Result<Option<bool>, ApiError> {
    match v {
        Value::Null => Ok(None),
        Value::Bool(b) => Ok(Some(*b)),
        _ => Err(ApiError::invalid_value(
            param,
            format!("{param} must be a boolean"),
        )),
    }
}

fn resolve_qwen4_effort(
    obj: &Map<String, Value>,
    kwargs: Option<&Map<String, Value>>,
) -> Result<RequestEffort, ApiError> {
    let top_effort = match obj.get("reasoning_effort") {
        Some(v) => parse_effort_word(v, "reasoning_effort")?,
        None => None,
    };
    let kw_effort = match kwargs.and_then(|k| k.get("reasoning_effort")) {
        Some(v) => parse_effort_word(v, "chat_template_kwargs.reasoning_effort")?,
        None => None,
    };
    let effort_opt = top_effort.or(kw_effort);

    let top_thinking = match obj.get("enable_thinking") {
        Some(v) => parse_optional_bool_param(v, "enable_thinking")?,
        None => None,
    };
    let kw_thinking = match kwargs.and_then(|k| k.get("enable_thinking")) {
        Some(v) => parse_optional_bool_param(v, "chat_template_kwargs.enable_thinking")?,
        None => None,
    };
    let thinking_opt = top_thinking.or(kw_thinking);

    let top_preserve = match obj.get("preserve_thinking") {
        Some(v) => parse_optional_bool_param(v, "preserve_thinking")?,
        None => None,
    };
    let kw_preserve = match kwargs.and_then(|k| k.get("preserve_thinking")) {
        Some(v) => parse_optional_bool_param(v, "chat_template_kwargs.preserve_thinking")?,
        None => None,
    };
    let preserve_thinking = Some(top_preserve.or(kw_preserve).unwrap_or(true));

    let effective = match (thinking_opt, effort_opt) {
        (None, None) => DEFAULT_EFFORT,
        (None, Some(e)) => e,
        (Some(true), Some("off")) => {
            return Err(ApiError::invalid_value(
                "reasoning_effort",
                "conflicting settings: enable_thinking=true cannot be combined with reasoning_effort=\"off\"",
            ));
        }
        (Some(true), None) => DEFAULT_EFFORT,
        (Some(true), Some(e)) => e,
        (Some(false), None | Some("off")) => "off",
        (Some(false), Some(e)) => {
            return Err(ApiError::invalid_value(
                "reasoning_effort",
                format!(
                    "conflicting settings: enable_thinking=false cannot be combined with reasoning_effort=\"{e}\""
                ),
            ));
        }
    };

    Ok(RequestEffort {
        level: EffortLevel {
            value: Value::String(effective.to_owned()),
            label: effective.to_owned(),
        },
        preserve_thinking,
    })
}

impl ChatFamily for Qwen4 {
    fn model_type(&self) -> &'static str {
        MODEL_TYPE
    }

    fn matches_model_type(&self, model_type: &str) -> bool {
        matches!(
            model_type,
            "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text"
        )
    }

    fn display_name(&self) -> &'static str {
        "Qwen4"
    }

    fn builtin_template(&self) -> Option<&'static str> {
        Some(BUILTIN_QWEN4_TEMPLATE)
    }

    fn tested_template_sha256(&self) -> &'static str {
        TESTED_QWEN4_SHA256
    }

    fn self_test(&self, tmpl: &ChatTemplate) -> Result<(), TemplateError> {
        let tools: Value = serde_json::from_str(
            r#"[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#,
        )
        .expect("static self-test tools json");
        let messages: Value = serde_json::from_str(
            r#"[{"role":"system","content":"You are helpful."},{"role":"user","content":"What is the weather in Paris?"},{"role":"assistant","content":"","reasoning_content":"Need the weather.","tool_calls":[{"type":"function","id":"call_1","function":{"name":"get_weather","arguments":{"city":"Paris"}}}]},{"role":"tool","content":"Sunny, 21C","tool_call_id":"call_1"}]"#,
        )
        .expect("static self-test messages json");
        let mut extra = Map::new();
        extra.insert(
            "reasoning_effort".to_owned(),
            Value::String("low".to_owned()),
        );
        extra.insert("preserve_thinking".to_owned(), Value::Bool(true));
        let rendered = tmpl
            .render_json(&messages, Some(&tools), Some(&extra), true)
            .map_err(|err| TemplateError::SelfTestFailed {
                detail: err.to_string(),
            })?;
        if rendered != SELF_TEST_EXPECTED {
            return Err(TemplateError::SelfTestFailed {
                detail: format!(
                    "output mismatch (got {} bytes, expected {} bytes)",
                    rendered.len(),
                    SELF_TEST_EXPECTED.len()
                ),
            });
        }
        Ok(())
    }

    fn specials(&self, tok: &Tokenizer, eos_ids: Vec<u32>) -> Result<Specials, VocabError> {
        let added_map = tok.get_added_tokens_decoder();
        let max_id = tok
            .get_vocab(true)
            .values()
            .copied()
            .chain(added_map.keys().copied())
            .max()
            .ok_or(VocabError::EmptyVocab)?;
        let defined_vocab = max_id.checked_add(1).ok_or(VocabError::VocabOverflow)?;

        for t in REQUIRED_TOKENS {
            need(tok, t)?;
        }
        let im_end = need(tok, TOK_IM_END)?;
        let endoftext = need(tok, TOK_ENDOFTEXT)?;
        let _vision = Qwen4VisionSpecials::from_tokenizer(tok);

        let mut grammar = Vec::with_capacity(ASSISTANT_GRAMMAR_TOKENS.len());
        for t in ASSISTANT_GRAMMAR_TOKENS {
            grammar.push(need(tok, t)?);
        }

        let mut chat_stop_ids = vec![im_end];
        if endoftext != im_end {
            chat_stop_ids.push(endoftext);
        }

        let eos_ids = if eos_ids.is_empty() {
            chat_stop_ids.clone()
        } else {
            eos_ids
        };

        let mut masked_special_ids = Vec::new();
        let mut added_tokens = Vec::with_capacity(added_map.len());
        for (&id, added) in &added_map {
            if added.special && !grammar.contains(&id) {
                masked_special_ids.push(id);
            }
            added_tokens.push((added.content.clone(), id));
        }
        masked_special_ids.sort_unstable();
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Specials {
            defined_vocab,
            eos_ids,
            chat_stop_ids,
            masked_special_ids,
            added_tokens,
        })
    }

    fn output(
        &self,
        specials: Arc<Specials>,
        table: Arc<ByteTable>,
        cfg: OutputConfig,
    ) -> Box<dyn FamilyOutput> {
        match cfg.mode {
            Mode::Completion => Box::new(Output::new(specials, table, cfg)),
            Mode::Chat => Box::new(Qwen4Output::new(specials, table, cfg)),
        }
    }

    fn output_for_request(
        &self,
        specials: Arc<Specials>,
        table: Arc<ByteTable>,
        cfg: OutputConfig,
        req: &ChatRequest,
    ) -> Box<dyn FamilyOutput> {
        match cfg.mode {
            Mode::Completion => Box::new(Output::new(specials, table, cfg)),
            Mode::Chat => {
                let prefill_thinking = req.effort_level.value.as_str() != Some("off");
                Box::new(Qwen4Output::with_prefill_thinking(
                    specials,
                    table,
                    cfg,
                    prefill_thinking,
                ))
            }
        }
    }

    fn extra_known_top_level_keys(&self) -> &'static [&'static str] {
        EXTRA_TOP_LEVEL_KEYS
    }

    fn prepare_template_source<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        strip_generation_tags(raw)
    }

    fn tojson_ensure_ascii_default(&self) -> bool {
        false
    }

    fn check_messages(&self, messages: &[Value]) -> Result<(), ApiError> {
        marks::check_messages(messages)
    }

    fn request_effort(
        &self,
        obj: &Map<String, Value>,
        ignored: &mut Vec<String>,
    ) -> Result<RequestEffort, ApiError> {
        let kwargs = match obj.get("chat_template_kwargs") {
            None | Some(Value::Null) => None,
            Some(Value::Object(kw)) => {
                for k in kw.keys() {
                    if !KNOWN_TEMPLATE_KWARGS.contains(&k.as_str()) {
                        push_unique(ignored, &format!("chat_template_kwargs.{k}"));
                    }
                }
                Some(kw)
            }
            Some(_) => {
                push_unique(ignored, "chat_template_kwargs");
                None
            }
        };
        resolve_qwen4_effort(obj, kwargs)
    }

    fn render(&self, tmpl: &ChatTemplate, req: &ChatRequest) -> Result<Rendered, ApiError> {
        marks::render_chat_request(tmpl, req)
    }

    fn supports_images(&self) -> bool {
        true
    }
}

// ============================================================================
// Caller-text marking & message validation (clean-room for Qwen4)
// ============================================================================

pub mod marks {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    struct Sentinels {
        mark_open: char,
        mark_close: char,
        tojson_open: char,
        tojson_close: char,
    }

    fn is_pua(cp: u32) -> bool {
        (0xE000..=0xF8FF).contains(&cp)
            || (0xF0000..=0xFFFFD).contains(&cp)
            || (0x100000..=0x10FFFD).contains(&cp)
    }

    fn collect_pua(v: &Value, used: &mut HashSet<u32>) {
        match v {
            Value::String(s) => used.extend(s.chars().map(|c| c as u32).filter(|&c| is_pua(c))),
            Value::Array(a) => a.iter().for_each(|x| collect_pua(x, used)),
            Value::Object(m) => {
                for (k, x) in m {
                    used.extend(k.chars().map(|c| c as u32).filter(|&c| is_pua(c)));
                    collect_pua(x, used);
                }
            }
            _ => {}
        }
    }

    fn pick_sentinels(source: &str, values: &[&Value]) -> Result<Sentinels, ApiError> {
        let mut used: HashSet<u32> = source
            .chars()
            .map(|c| c as u32)
            .filter(|&c| is_pua(c))
            .collect();
        for v in values {
            collect_pua(v, &mut used);
        }
        let mut picked = Vec::with_capacity(4);
        'outer: for (lo, hi) in [(0xE000, 0xF8FF), (0xF0000, 0xFFFFD), (0x100000, 0x10FFFD)] {
            for cp in lo..=hi {
                if !used.contains(&cp)
                    && let Some(c) = char::from_u32(cp)
                {
                    picked.push(c);
                    if picked.len() == 4 {
                        break 'outer;
                    }
                }
            }
        }
        if picked.len() < 4 {
            return Err(ApiError::engine_error(
                "unable to allocate unused private-use sentinels for prompt marking",
            ));
        }
        Ok(Sentinels {
            mark_open: picked[0],
            mark_close: picked[1],
            tojson_open: picked[2],
            tojson_close: picked[3],
        })
    }

    struct MarkTable {
        s: Sentinels,
        index: HashMap<String, usize>,
        texts: Vec<String>,
    }

    impl MarkTable {
        fn new(s: Sentinels) -> Self {
            Self {
                s,
                index: HashMap::new(),
                texts: Vec::new(),
            }
        }

        fn mark_str(&mut self, text: &str) -> String {
            if text.is_empty() {
                return String::new();
            }
            let idx = match self.index.get(text) {
                Some(&i) => i,
                None => {
                    let i = self.texts.len();
                    self.texts.push(text.to_owned());
                    self.index.insert(text.to_owned(), i);
                    i
                }
            };
            format!("{}{idx}{}", self.s.mark_open, self.s.mark_close)
        }

        fn mark(&mut self, text: &str) -> Value {
            Value::String(self.mark_str(text))
        }
    }

    fn bad(path: &str, what: &str) -> ApiError {
        ApiError::invalid_value(path, format!("{path} {what}"))
    }

    fn check_image_url(part: &Map<String, Value>, path: &str) -> Result<(), ApiError> {
        let iu_path = format!("{path}.image_url");
        let iu = part
            .get("image_url")
            .and_then(Value::as_object)
            .ok_or_else(|| bad(&iu_path, "must be an object with a `url` field"))?;
        let url_path = format!("{iu_path}.url");
        let url = iu
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| bad(&url_path, "must be a string"))?;
        if url.is_empty() {
            return Err(bad(&url_path, "must be a non-empty data: URL"));
        }
        let has_pfx = |pfx: &str| {
            url.len() >= pfx.len()
                && url.is_char_boundary(pfx.len())
                && url[..pfx.len()].eq_ignore_ascii_case(pfx)
        };
        if has_pfx("http://") || has_pfx("https://") {
            return Err(bad(
                &url_path,
                "uses http(s): network image URLs are not supported; pass a data: URL (PNG, JPEG, or WebP)",
            ));
        }
        if !has_pfx("data:") {
            return Err(bad(&url_path, "must be a data: URL (PNG, JPEG, or WebP)"));
        }
        if let Some(detail) = iu.get("detail")
            && !detail.is_null()
            && !detail.is_string()
        {
            return Err(bad(&format!("{iu_path}.detail"), "must be a string"));
        }
        Ok(())
    }

    struct Qwen4Marker<'a> {
        table: &'a mut MarkTable,
    }

    impl Qwen4Marker<'_> {
        fn message(&mut self, msg: &Value, path: &str) -> Result<Value, ApiError> {
            let obj = msg
                .as_object()
                .ok_or_else(|| bad(path, "must be an object"))?;
            let role = match obj.get("role").and_then(Value::as_str) {
                Some("developer") => "system",
                Some("function") => "tool",
                Some(r @ ("system" | "user" | "assistant" | "tool")) => r,
                _ => {
                    return Err(bad(
                        &format!("{path}.role"),
                        "must be one of: system, developer, user, assistant, tool, function",
                    ));
                }
            };
            let mut out = Map::new();
            out.insert("role".to_owned(), Value::String(role.to_owned()));

            if let Some(c) = obj.get("content") {
                let marked = self.content(c, role, &format!("{path}.content"))?;
                out.insert("content".to_owned(), marked);
            }

            if role == "tool" {
                match obj.get("tool_call_id") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(s)) => {
                        out.insert("tool_call_id".to_owned(), self.table.mark(s));
                    }
                    Some(_) => {
                        return Err(bad(&format!("{path}.tool_call_id"), "must be a string"));
                    }
                }
            }

            if role == "assistant" {
                let reasoning = match obj.get("reasoning_content") {
                    Some(Value::String(s)) => Some(s.trim()),
                    None | Some(Value::Null) => match obj.get("reasoning") {
                        Some(Value::String(s)) => Some(s.trim()),
                        None | Some(Value::Null) => None,
                        Some(_) => {
                            return Err(bad(&format!("{path}.reasoning"), "must be a string"));
                        }
                    },
                    Some(_) => {
                        return Err(bad(
                            &format!("{path}.reasoning_content"),
                            "must be a string",
                        ));
                    }
                };
                if let Some(r) = reasoning {
                    out.insert("reasoning_content".to_owned(), self.table.mark(r));
                }

                match obj.get("tool_calls") {
                    None | Some(Value::Null) => {}
                    Some(Value::Array(calls)) => {
                        let mut marked_calls = Vec::with_capacity(calls.len());
                        for (j, call) in calls.iter().enumerate() {
                            marked_calls.push(self.call(call, &format!("{path}.tool_calls[{j}]"))?);
                        }
                        out.insert("tool_calls".to_owned(), Value::Array(marked_calls));
                    }
                    Some(_) => {
                        return Err(bad(&format!("{path}.tool_calls"), "must be an array"));
                    }
                }
            }

            Ok(Value::Object(out))
        }

        fn content(&mut self, c: &Value, role: &str, path: &str) -> Result<Value, ApiError> {
            let trim_assistant = role == "assistant";
            let allow_images = matches!(role, "user" | "tool");
            match c {
                Value::Null => Ok(Value::Null),
                Value::String(s) => {
                    let s = if trim_assistant { s.trim() } else { s.as_str() };
                    Ok(self.table.mark(s))
                }
                Value::Array(parts) => {
                    let mut joined = String::new();
                    let mut out = Vec::with_capacity(parts.len());
                    for (i, part) in parts.iter().enumerate() {
                        let ppath = format!("{path}[{i}]");
                        if let Some(pobj) = part.as_object()
                            && pobj.get("type").and_then(Value::as_str) == Some("image_url")
                        {
                            if !allow_images {
                                return Err(ApiError::unsupported_content(
                                    &ppath,
                                    format!(
                                        "{ppath}: images are only accepted in user and tool messages"
                                    ),
                                ));
                            }
                            check_image_url(pobj, &ppath)?;
                            let mut img_part = Map::new();
                            img_part
                                .insert("type".to_owned(), Value::String("image_url".to_owned()));
                            out.push(Value::Object(img_part));
                            continue;
                        }
                        let piece = self.part_text(part, &ppath)?;
                        if trim_assistant {
                            joined.push_str(&piece);
                        } else {
                            let mut pobj = Map::new();
                            pobj.insert("type".to_owned(), Value::String("text".to_owned()));
                            pobj.insert("text".to_owned(), self.table.mark(&piece));
                            out.push(Value::Object(pobj));
                        }
                    }
                    if trim_assistant {
                        Ok(self.table.mark(joined.trim()))
                    } else {
                        Ok(Value::Array(out))
                    }
                }
                _ => Err(bad(
                    path,
                    "must be a string, an array of content parts, or null",
                )),
            }
        }

        fn part_text(&self, p: &Value, path: &str) -> Result<String, ApiError> {
            match p {
                Value::String(s) => Ok(s.clone()),
                Value::Object(obj) => {
                    let ty = match obj.get("type") {
                        None => None,
                        Some(Value::String(t)) => Some(t.as_str()),
                        Some(_) => return Err(bad(&format!("{path}.type"), "must be a string")),
                    };
                    match ty {
                        None | Some("text" | "input_text") => match obj.get("text") {
                            Some(Value::String(s)) => Ok(s.clone()),
                            None | Some(Value::Null) => Ok(String::new()),
                            Some(_) => Err(bad(&format!("{path}.text"), "must be a string")),
                        },
                        Some(other) => Err(ApiError::unsupported_content(
                            path,
                            format!(
                                "{path}: unsupported content part type `{other}`; Qwen4 accepts text, input_text, image_url"
                            ),
                        )),
                    }
                }
                _ => Err(bad(path, "must be a string or an object")),
            }
        }

        fn call(&mut self, c: &Value, path: &str) -> Result<Value, ApiError> {
            let obj = c
                .as_object()
                .ok_or_else(|| bad(path, "must be an object"))?;
            let f = obj
                .get("function")
                .and_then(Value::as_object)
                .ok_or_else(|| bad(&format!("{path}.function"), "must be an object"))?;
            let mut fout = Map::new();
            let name = f
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| bad(&format!("{path}.function.name"), "must be a string"))?;
            fout.insert("name".to_owned(), self.table.mark(name));

            let ap = format!("{path}.function.arguments");
            let parsed_args = match f.get("arguments") {
                None | Some(Value::Null) => None,
                Some(Value::Object(m)) => Some(m.clone()),
                Some(Value::String(s)) if s.trim().is_empty() => None,
                Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                    Ok(Value::Object(m)) => Some(m),
                    _ => return Err(bad(&ap, "must be a JSON object (or a string holding one)")),
                },
                Some(_) => return Err(bad(&ap, "must be a JSON object (or a string holding one)")),
            };
            if let Some(arg_map) = parsed_args {
                // Qwen4 prints parameter names and string parameter values raw inside
                // `<parameter=KEY>\nVAL\n</parameter>`; non-string values go through `tojson`.
                // Mark keys and string values so no caller text can spoof control delimiters.
                let mut marked_args = Map::new();
                for (k, v) in arg_map {
                    let mk = self.table.mark_str(&k);
                    let mv = match v {
                        Value::String(s) => self.table.mark(&s),
                        other => other,
                    };
                    marked_args.insert(mk, mv);
                }
                fout.insert("arguments".to_owned(), Value::Object(marked_args));
            }

            let mut out = Map::new();
            match obj.get("id") {
                None | Some(Value::Null) => {}
                Some(Value::String(s)) => {
                    out.insert("id".to_owned(), self.table.mark(s));
                }
                Some(_) => return Err(bad(&format!("{path}.id"), "must be a string")),
            }
            out.insert("function".to_owned(), Value::Object(fout));
            Ok(Value::Object(out))
        }
    }

    /// Validate Qwen4 caller messages without rendering.
    pub fn check_messages(messages: &[Value]) -> Result<(), ApiError> {
        let mut table = MarkTable::new(Sentinels {
            mark_open: '\u{E000}',
            mark_close: '\u{E001}',
            tojson_open: '\u{E002}',
            tojson_close: '\u{E003}',
        });
        let mut marker = Qwen4Marker { table: &mut table };
        for (i, msg) in messages.iter().enumerate() {
            marker.message(msg, &format!("messages[{i}]"))?;
        }
        Ok(())
    }

    /// Render a validated Qwen4 chat request with every caller string marked and tracked in
    /// [`Rendered::caller_spans`].
    pub fn render_chat_request(
        template: &ChatTemplate,
        req: &ChatRequest,
    ) -> Result<Rendered, ApiError> {
        let tools = if req.tool_choice == ToolChoice::None || req.tools.is_empty() {
            None
        } else {
            Some(Value::Array(
                req.tools.iter().map(|t| t.template_value()).collect(),
            ))
        };
        let mut extra = Map::new();
        if !req.effort_level.value.is_null() {
            extra.insert(
                "reasoning_effort".to_owned(),
                req.effort_level.value.clone(),
            );
        }
        if let Some(preserve) = req.preserve_thinking {
            extra.insert("preserve_thinking".to_owned(), Value::Bool(preserve));
        }
        let extra_ref = (!extra.is_empty()).then_some(&extra);
        render_marked_json(
            template,
            &Value::Array(req.messages.clone()),
            tools.as_ref(),
            extra_ref,
            true,
        )
    }

    /// Render raw JSON messages/tools/extra with Qwen4 caller-text marking.
    pub fn render_marked_json(
        template: &ChatTemplate,
        messages: &Value,
        tools: Option<&Value>,
        extra: Option<&Map<String, Value>>,
        add_generation_prompt: bool,
    ) -> Result<Rendered, ApiError> {
        let Value::Array(msgs) = messages else {
            return Err(bad("messages", "must be an array"));
        };
        let mut scanned = vec![messages];
        if let Some(t) = tools {
            scanned.push(t);
        }
        let extra_v = extra.map(|e| Value::Object(e.clone()));
        if let Some(e) = &extra_v {
            scanned.push(e);
        }
        let s = pick_sentinels(template.source(), &scanned)?;
        let mut table = MarkTable::new(s);
        let marked_msgs: Vec<Value> = {
            let mut marker = Qwen4Marker { table: &mut table };
            msgs.iter()
                .enumerate()
                .map(|(i, m)| marker.message(m, &format!("messages[{i}]")))
                .collect::<Result<Vec<_>, _>>()?
        };
        let marked = Value::Array(marked_msgs);

        let mut open = [0u8; 4];
        let mut close = [0u8; 4];
        let raw = template
            .render_json_with_tojson_wrap(
                &marked,
                tools,
                extra,
                add_generation_prompt,
                s.tojson_open.encode_utf8(&mut open),
                s.tojson_close.encode_utf8(&mut close),
            )
            .map_err(|e| e.into_api_error())?;

        Ok(expand(&raw, &table))
    }

    fn expand(raw: &str, table: &MarkTable) -> Rendered {
        let s = table.s;
        let mut out = String::with_capacity(raw.len());
        let mut spans: Vec<Range<usize>> = Vec::new();
        let mut depth = 0usize;
        let mut span_start = 0usize;
        let mut i = 0usize;

        while i < raw.len() {
            let ch = raw[i..].chars().next().expect("non-empty");
            i += ch.len_utf8();
            if ch == s.tojson_open {
                if depth == 0 {
                    span_start = out.len();
                }
                depth += 1;
            } else if ch == s.tojson_close {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        push_span(&mut spans, span_start..out.len());
                    }
                }
            } else if ch == s.mark_open
                && let Some(rel) = raw[i..].find(s.mark_close)
                && let Ok(idx) = raw[i..i + rel].parse::<usize>()
                && let Some(text) = table.texts.get(idx)
            {
                i += rel + s.mark_close.len_utf8();
                let at = out.len();
                if depth > 0 {
                    let quoted = pyjson::dumps(&Value::String(text.clone()), false);
                    out.push_str(&quoted[1..quoted.len() - 1]);
                } else {
                    out.push_str(text);
                    push_span(&mut spans, at..out.len());
                }
            } else {
                out.push(ch);
            }
        }
        if depth > 0 {
            push_span(&mut spans, span_start..out.len());
        }
        Rendered {
            text: out,
            caller_spans: spans,
        }
    }

    fn push_span(spans: &mut Vec<Range<usize>>, r: Range<usize>) {
        if r.start >= r.end {
            return;
        }
        if let Some(last) = spans.last_mut()
            && r.start <= last.end
        {
            last.end = last.end.max(r.end);
            return;
        }
        spans.push(r);
    }
}

// ============================================================================
// Streaming Qwen4Output parser
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct Qwen4Ids {
    im_end: u32,
    endoftext: u32,
    think_open: u32,
    think_close: u32,
    tool_call_open: u32,
    tool_call_close: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChannelState {
    Thinking,
    Content,
    ToolCall,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ToolPhase {
    /// Reading `<function=NAME>\n` (or detecting `{` JSON fallback).
    Header,
    /// Streaming `<parameter=KEY>\nVAL\n</parameter>` entries inside `<function=NAME>`.
    Body {
        index: usize,
        tool_name: String,
        param_count: usize,
    },
    /// Saw `</function>`, waiting for `</tool_call>`.
    AfterFunction { index: usize },
    /// Fallback when the payload inside `<tool_call>...</tool_call>` starts with `{`.
    JsonFallback,
}

/// Streaming output machine for Qwen4 assistant turns.
///
/// Parses:
/// - `<think>...</think>` into [`Event::Reasoning`]
/// - Normal text (with stop-string gating) into [`Event::Content`]
/// - `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
///   (and JSON fallback) into [`Event::ToolCallStart`] and [`Event::ToolCallArgs`]
/// - Stop tokens (`<|im_end|>`, `<|endoftext|>`, masked specials, out-of-vocab IDs).
pub struct Qwen4Output {
    ids: Qwen4Ids,
    specials: Arc<Specials>,
    table: Arc<ByteTable>,
    cfg: OutputConfig,
    state: ChannelState,
    prefill_thinking: bool,
    reasoning_emitted: bool,
    carry: Utf8Carry,
    tool_carry: Utf8Carry,
    tool_buf: String,
    tool_cursor: usize,
    tool_phase: ToolPhase,
    stop: StopGate,
    delivered_calls: usize,
    forced_once: bool,
    force: Vec<u32>,
    think_budget: ThinkBudget,
    loop_detector: Option<Box<LoopDetector>>,
    ended: Option<Finish>,
    completion_tokens: u64,
    reasoning_tokens: u64,
    forced_tokens: u64,
    cut_tool_markup: bool,
    cut_call_name: bool,
    undefined_seen: bool,
    last_channel: TokenChannel,
}

impl Qwen4Output {
    /// Construct a fresh Qwen4 output machine starting in `Content` state (expects `<think>`
    /// token if the stream begins with reasoning, or directly emits content if not).
    pub fn new(specials: Arc<Specials>, table: Arc<ByteTable>, cfg: OutputConfig) -> Self {
        Self::with_prefill_thinking(specials, table, cfg, false)
    }

    /// Construct a Qwen4 output machine with explicit `prefill_thinking`:
    /// - `true` when the prompt ended with `<|im_start|>assistant\n<think>` (`effort != "off"`),
    ///   so generated tokens before `</think>` immediately stream as [`Event::Reasoning`].
    /// - `false` when the prompt ended with `<|im_start|>assistant\n<think></think>` (`effort ==
    ///   "off"`) or when parsing a full `<think>...</think>...` body.
    pub fn with_prefill_thinking(
        specials: Arc<Specials>,
        table: Arc<ByteTable>,
        cfg: OutputConfig,
        prefill_thinking: bool,
    ) -> Self {
        let ids = Qwen4Ids {
            im_end: added_id(&specials, TOK_IM_END),
            endoftext: added_id(&specials, TOK_ENDOFTEXT),
            think_open: added_id(&specials, TOK_THINK_OPEN),
            think_close: added_id(&specials, TOK_THINK_CLOSE),
            tool_call_open: added_id(&specials, TOK_TOOL_CALL_OPEN),
            tool_call_close: added_id(&specials, TOK_TOOL_CALL_CLOSE),
        };
        let stop = StopGate::new(cfg.stop.clone());
        let think_budget = ThinkBudget::new(cfg.think_budget.clone());
        let loop_detector = cfg
            .loop_guard
            .as_ref()
            .map(|_| Box::new(LoopDetector::new()));
        let state = if prefill_thinking {
            ChannelState::Thinking
        } else {
            ChannelState::Content
        };
        let mut me = Self {
            ids,
            specials,
            table,
            cfg,
            state,
            prefill_thinking,
            reasoning_emitted: false,
            carry: Utf8Carry::new(),
            tool_carry: Utf8Carry::new(),
            tool_buf: String::new(),
            tool_cursor: 0,
            tool_phase: ToolPhase::Header,
            stop,
            delivered_calls: 0,
            forced_once: false,
            force: Vec::new(),
            think_budget,
            loop_detector,
            ended: None,
            completion_tokens: 0,
            reasoning_tokens: 0,
            forced_tokens: 0,
            cut_tool_markup: false,
            cut_call_name: false,
            undefined_seen: false,
            last_channel: TokenChannel::Other,
        };
        if !prefill_thinking {
            me.maybe_arm_tool_force();
        }
        me
    }

    /// Jump straight to Stage 3 thinking close when currently inside `ChannelState::Thinking`.
    pub fn trigger_early_close(&mut self) {
        if let Some(detector) = &mut self.loop_detector {
            detector.disarm();
        }
        self.trigger_early_close_with_cue(&[]);
    }

    fn trigger_early_close_with_cue(&mut self, cue_ids: &[u32]) {
        if self.ended.is_some() || self.state != ChannelState::Thinking {
            return;
        }
        if self.think_budget.mark_closed() {
            self.enqueue_think_close_with_cue(cue_ids);
        }
    }

    /// Highest soft thinking landing stage reached (`"warn1"`, `"warn2"`, or `"closed"`).
    pub fn think_landing_stage(&self) -> Option<&'static str> {
        self.think_budget.stage_str()
    }

    /// True when the in-engine reasoning loop-guard tripped during this turn.
    pub fn loop_guard_tripped(&self) -> bool {
        self.loop_detector.as_ref().is_some_and(|d| d.is_tripped())
    }

    fn close_newline_id(&self) -> Option<u32> {
        self.think_budget
            .newline_id()
            .or_else(|| self.cfg.loop_guard.as_ref().and_then(|c| c.newline_id))
    }

    fn enqueue_think_close(&mut self) {
        self.enqueue_think_close_with_cue(&[]);
    }

    fn enqueue_think_close_with_cue(&mut self, cue_ids: &[u32]) {
        self.force.clear();
        self.force.extend_from_slice(cue_ids);
        self.force.push(self.ids.think_close);
        if let Some(nl) = self.close_newline_id() {
            self.force.push(nl);
        }
    }

    fn tools_active(&self) -> bool {
        !self.cfg.tools.is_empty() && self.cfg.tool_choice != ToolChoice::None
    }

    fn natural_finish(&self) -> Finish {
        if self.delivered_calls > 0 {
            Finish::ToolCalls
        } else {
            Finish::Stop
        }
    }

    fn is_stop_id(&self, id: u32) -> bool {
        id == self.ids.im_end
            || id == self.ids.endoftext
            || self.specials.is_chat_stop(id)
            || self.specials.is_eos(id)
    }

    fn ends_turn(&self, id: u32) -> bool {
        id >= self.specials.defined_vocab
            || self.is_stop_id(id)
            || (id == self.ids.tool_call_open && !self.tools_active())
            || self.specials.is_masked_special(id)
    }

    fn maybe_arm_tool_force(&mut self) {
        if self.forced_once || self.delivered_calls > 0 || !self.tools_active() {
            return;
        }
        if matches!(
            self.cfg.tool_choice,
            ToolChoice::Required | ToolChoice::Named(_)
        ) && self.ids.tool_call_open != u32::MAX
        {
            self.force.push(self.ids.tool_call_open);
            self.forced_once = true;
        }
    }

    fn push_impl(&mut self, id: u32, ev: &mut Vec<Event>) {
        let i = self.ids;
        if id >= self.specials.defined_vocab {
            self.undefined_seen = true;
            self.end(Finish::Stop, ev);
            return;
        }
        if self.is_stop_id(id) {
            self.end(Finish::Stop, ev);
            return;
        }
        if self.specials.is_masked_special(id) {
            self.end(Finish::Stop, ev);
            return;
        }

        if id == i.think_open {
            match self.state {
                ChannelState::Thinking => {
                    // Ignore a redundant leading `<think>` when prompt already prefilled it.
                    if self.prefill_thinking && !self.reasoning_emitted {
                        return;
                    }
                }
                ChannelState::Content => {
                    let tail = self.carry.finish();
                    self.emit_content(&tail, ev);
                    if self.ended.is_some() {
                        return;
                    }
                    self.state = ChannelState::Thinking;
                    if self.think_budget.is_closed() {
                        self.enqueue_think_close();
                    }
                    return;
                }
                ChannelState::ToolCall => {
                    // Treat unexpected `<think>` inside a tool call as literal text.
                    self.feed_tool_bytes(TOK_THINK_OPEN.as_bytes(), ev);
                    return;
                }
            }
            return;
        }

        if id == i.think_close {
            if self.state == ChannelState::Thinking {
                let tail = self.carry.finish();
                self.emit_reasoning(&tail, ev);
                if let Some(detector) = &mut self.loop_detector {
                    detector.reset_window();
                }
                self.state = ChannelState::Content;
                self.maybe_arm_tool_force();
            }
            return;
        }

        if id == i.tool_call_open {
            if self.state == ChannelState::Thinking {
                let tail = self.carry.finish();
                self.emit_reasoning(&tail, ev);
                if let Some(detector) = &mut self.loop_detector {
                    detector.reset_window();
                }
            } else if self.state == ChannelState::Content {
                let tail = self.carry.finish();
                self.emit_content(&tail, ev);
                if self.ended.is_some() {
                    return;
                }
            } else if self.state == ChannelState::ToolCall {
                self.finalize_cut_tool_call();
            }

            if !self.tools_active() {
                self.cut_tool_markup = true;
                self.end(Finish::Stop, ev);
                return;
            }

            self.tool_carry.clear();
            self.tool_buf.clear();
            self.tool_cursor = 0;
            self.tool_phase = ToolPhase::Header;
            self.state = ChannelState::ToolCall;
            return;
        }

        if id == i.tool_call_close {
            if self.state == ChannelState::ToolCall {
                self.close_tool_call(ev);
                if !self.cfg.parallel_tool_calls && self.delivered_calls > 0 {
                    self.end(Finish::ToolCalls, ev);
                }
            }
            return;
        }

        let bytes = self.table.get(id).map(<[u8]>::to_vec).unwrap_or_default();
        match self.state {
            ChannelState::Thinking => {
                let text = self.carry.push(&bytes);
                self.emit_reasoning(&text, ev);
                self.last_channel = TokenChannel::Reasoning;
            }
            ChannelState::Content => {
                let text = self.carry.push(&bytes);
                self.emit_content(&text, ev);
                if !self.stop.is_matched() || ev.iter().any(|e| matches!(e, Event::Content(_))) {
                    self.last_channel = TokenChannel::Content;
                }
            }
            ChannelState::ToolCall => {
                self.feed_tool_bytes(&bytes, ev);
            }
        }
    }

    fn emit_reasoning(&mut self, text: &str, ev: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        self.reasoning_emitted = true;
        push_merge(ev, Event::Reasoning(text.to_owned()));
    }

    fn emit_content(&mut self, text: &str, ev: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        let out = self.stop.push(text);
        if !out.emit.is_empty() {
            push_merge(ev, Event::Content(out.emit));
        }
        if out.matched {
            self.end(Finish::Stop, ev);
        }
    }

    fn feed_tool_bytes(&mut self, bytes: &[u8], ev: &mut Vec<Event>) {
        let decoded = self.tool_carry.push(bytes);
        if decoded.is_empty() {
            return;
        }
        self.tool_buf.push_str(&decoded);
        self.advance_tool_parser(ev);
    }

    fn advance_tool_parser(&mut self, ev: &mut Vec<Event>) {
        loop {
            match self.tool_phase.clone() {
                ToolPhase::Header => {
                    let rest = &self.tool_buf[self.tool_cursor..];
                    let trimmed_off = skip_leading_newlines(rest);
                    let after_nl = &rest[trimmed_off..];
                    if after_nl.is_empty() {
                        break;
                    }
                    if after_nl.starts_with('{') {
                        self.tool_cursor += trimmed_off;
                        self.tool_phase = ToolPhase::JsonFallback;
                        break;
                    }
                    const FUNC_PREFIX: &str = "<function=";
                    if after_nl.len() < FUNC_PREFIX.len() {
                        if FUNC_PREFIX.starts_with(after_nl) {
                            break;
                        }
                        // Unrecognized non-JSON non-`<function=` prefix; keep buffering until close.
                        break;
                    }
                    if !after_nl.starts_with(FUNC_PREFIX) {
                        break;
                    }
                    let name_part = &after_nl[FUNC_PREFIX.len()..];
                    let Some(gt_rel) = name_part.find('>') else {
                        break;
                    };
                    let after_gt = &name_part[gt_rel + 1..];
                    // Wait for newline after `>` (or immediate `</function>`) so we don't split `\r\n`.
                    let nl_len = if after_gt.starts_with("\r\n") {
                        2
                    } else if after_gt.starts_with('\n') {
                        1
                    } else if after_gt.starts_with("</function>") {
                        0
                    } else if after_gt.is_empty() || after_gt == "\r" {
                        break;
                    } else {
                        0
                    };

                    let tool_name = name_part[..gt_rel].to_owned();
                    let advance = trimmed_off + FUNC_PREFIX.len() + gt_rel + 1 + nl_len;
                    self.tool_cursor += advance;

                    if tool_name.is_empty() {
                        self.cut_call_name = true;
                        self.cut_tool_markup = true;
                        break;
                    }

                    let index = self.delivered_calls;
                    self.delivered_calls += 1;
                    ev.push(Event::ToolCallStart {
                        index,
                        id: call_id(self.cfg.call_id_seed, index),
                        name: tool_name.clone(),
                    });
                    ev.push(Event::ToolCallArgs {
                        index,
                        fragment: "{".to_owned(),
                    });
                    self.tool_phase = ToolPhase::Body {
                        index,
                        tool_name,
                        param_count: 0,
                    };
                }
                ToolPhase::Body {
                    index,
                    tool_name,
                    mut param_count,
                } => {
                    let rest = &self.tool_buf[self.tool_cursor..];
                    let nl_off = skip_leading_newlines(rest);
                    let s = &rest[nl_off..];
                    if s.is_empty() {
                        break;
                    }
                    const END_FUNC: &str = "</function>";
                    const PARAM_PREFIX: &str = "<parameter=";
                    if s.starts_with(END_FUNC) {
                        self.tool_cursor += nl_off + END_FUNC.len();
                        self.tool_phase = ToolPhase::AfterFunction { index };
                        continue;
                    }
                    if let Some(after_prefix) = s.strip_prefix(PARAM_PREFIX) {
                        let Some(gt_rel) = after_prefix.find('>') else {
                            break;
                        };
                        let key = after_prefix[..gt_rel].to_owned();
                        let after_gt = &after_prefix[gt_rel + 1..];
                        let open_nl = if after_gt.starts_with("\r\n") {
                            2
                        } else if after_gt.starts_with('\n') {
                            1
                        } else {
                            // Need newline after `<parameter=KEY>`
                            break;
                        };
                        let val_start_slice = &after_gt[open_nl..];
                        let Some((raw_val, close_consumed)) = find_parameter_close(val_start_slice)
                        else {
                            break;
                        };
                        let typed = convert_param_value(&self.cfg, &tool_name, &key, raw_val);
                        let key_json =
                            serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".into());
                        let val_json =
                            serde_json::to_string(&typed).unwrap_or_else(|_| "null".into());
                        let mut frag = String::with_capacity(key_json.len() + val_json.len() + 2);
                        if param_count > 0 {
                            frag.push(',');
                        }
                        frag.push_str(&key_json);
                        frag.push(':');
                        frag.push_str(&val_json);
                        ev.push(Event::ToolCallArgs {
                            index,
                            fragment: frag,
                        });
                        param_count += 1;
                        self.tool_cursor +=
                            nl_off + PARAM_PREFIX.len() + gt_rel + 1 + open_nl + close_consumed;
                        self.tool_phase = ToolPhase::Body {
                            index,
                            tool_name,
                            param_count,
                        };
                        continue;
                    }
                    // Could be a partial prefix of `<parameter=` or `</function>`, wait for more.
                    break;
                }
                ToolPhase::AfterFunction { .. } | ToolPhase::JsonFallback => break,
            }
        }
    }

    fn close_tool_call(&mut self, ev: &mut Vec<Event>) {
        let tail = self.tool_carry.finish();
        if !tail.is_empty() {
            self.tool_buf.push_str(&tail);
        }
        self.advance_tool_parser(ev);

        match self.tool_phase.clone() {
            ToolPhase::AfterFunction { index } => {
                ev.push(Event::ToolCallArgs {
                    index,
                    fragment: "}".to_owned(),
                });
            }
            ToolPhase::Body { index, .. } => {
                let rem = self.tool_buf[self.tool_cursor..].trim();
                if rem.is_empty() {
                    ev.push(Event::ToolCallArgs {
                        index,
                        fragment: "}".to_owned(),
                    });
                } else {
                    self.cut_tool_markup = true;
                }
            }
            ToolPhase::Header => {
                // Check if the entire block was `<function=NAME>` with no trailing newline before `</tool_call>`.
                let rem = self.tool_buf[self.tool_cursor..].trim();
                if let Some(inner) = rem.strip_prefix("<function=")
                    && let Some(gt) = inner.find('>')
                {
                    let name = &inner[..gt];
                    if !name.is_empty() {
                        let index = self.delivered_calls;
                        self.delivered_calls += 1;
                        ev.push(Event::ToolCallStart {
                            index,
                            id: call_id(self.cfg.call_id_seed, index),
                            name: name.to_owned(),
                        });
                        ev.push(Event::ToolCallArgs {
                            index,
                            fragment: "{}".to_owned(),
                        });
                    } else {
                        self.cut_call_name = true;
                        self.cut_tool_markup = true;
                    }
                } else {
                    self.cut_call_name = true;
                    self.cut_tool_markup = true;
                }
            }
            ToolPhase::JsonFallback => {
                let raw = self.tool_buf[self.tool_cursor..].trim();
                match serde_json::from_str::<Value>(raw) {
                    Ok(Value::Object(mut map)) => {
                        let name = map.remove("name").and_then(|v| match v {
                            Value::String(s) if !s.is_empty() => Some(s),
                            _ => None,
                        });
                        if let Some(name) = name {
                            let args =
                                match map.remove("arguments").or_else(|| map.remove("args")) {
                                    None | Some(Value::Null) => "{}".to_owned(),
                                    Some(Value::String(s)) => s,
                                    Some(v) => serde_json::to_string(&v)
                                        .unwrap_or_else(|_| "{}".to_owned()),
                                };
                            let index = self.delivered_calls;
                            self.delivered_calls += 1;
                            ev.push(Event::ToolCallStart {
                                index,
                                id: call_id(self.cfg.call_id_seed, index),
                                name,
                            });
                            ev.push(Event::ToolCallArgs {
                                index,
                                fragment: args,
                            });
                        } else {
                            self.cut_call_name = true;
                            self.cut_tool_markup = true;
                        }
                    }
                    _ => {
                        self.cut_call_name = true;
                        self.cut_tool_markup = true;
                    }
                }
            }
        }

        self.tool_buf.clear();
        self.tool_cursor = 0;
        self.tool_phase = ToolPhase::Header;
        self.state = ChannelState::Content;
    }

    fn finalize_cut_tool_call(&mut self) {
        self.cut_tool_markup = true;
        if matches!(self.tool_phase, ToolPhase::Header | ToolPhase::JsonFallback) {
            self.cut_call_name = true;
        }
        self.tool_carry.clear();
        self.tool_buf.clear();
        self.tool_cursor = 0;
        self.tool_phase = ToolPhase::Header;
    }

    fn end(&mut self, why: Finish, ev: &mut Vec<Event>) {
        if self.ended.is_some() {
            return;
        }
        self.force.clear();
        match self.state {
            ChannelState::Thinking => {
                let tail = self.carry.finish();
                self.emit_reasoning(&tail, ev);
            }
            ChannelState::Content if !self.stop.is_matched() => {
                let tail = self.carry.finish();
                let out = self.stop.push(&tail);
                let mut text = out.emit;
                if !out.matched {
                    text.push_str(&self.stop.finish());
                }
                if !text.is_empty() {
                    push_merge(ev, Event::Content(text));
                }
            }
            ChannelState::ToolCall => {
                self.finalize_cut_tool_call();
            }
            ChannelState::Content => {}
        }
        let finish = match why {
            Finish::Length => Finish::Length,
            _ => self.natural_finish(),
        };
        self.ended = Some(finish);
        ev.push(Event::End(finish));
    }
}

impl FamilyOutput for Qwen4Output {
    fn next(&self) -> Next {
        if self.ended.is_some() {
            Next::End
        } else if let Some(&id) = self.force.first() {
            Next::Force(id)
        } else {
            Next::Free
        }
    }

    fn push(&mut self, id: u32) -> Vec<Event> {
        let mut ev = Vec::new();
        self.last_channel = TokenChannel::Other;
        if self.ended.is_some() {
            return ev;
        }
        let was_forced = self.force.first() == Some(&id);
        if was_forced {
            self.force.remove(0);
            self.forced_tokens += 1;
        }
        if !self.ends_turn(id) {
            self.completion_tokens += 1;
            if self.state == ChannelState::Thinking && id != self.ids.think_close {
                self.reasoning_tokens += 1;
            }
        }
        self.push_impl(id, &mut ev);
        if !was_forced
            && self.ended.is_none()
            && self.state == ChannelState::Thinking
            && self.force.is_empty()
        {
            if self.last_channel == TokenChannel::Reasoning
                && let Some(detector) = &mut self.loop_detector
                && detector.observe(id).is_some()
            {
                let cue_ids = self
                    .cfg
                    .loop_guard
                    .as_ref()
                    .map(|c| c.cue_ids.clone())
                    .unwrap_or_default();
                self.trigger_early_close_with_cue(&cue_ids);
            } else {
                match self.think_budget.check(self.reasoning_tokens) {
                    ThinkAction::None => {}
                    ThinkAction::Cue(ids) => {
                        self.force.extend_from_slice(ids);
                    }
                    ThinkAction::Close => {
                        if let Some(detector) = &mut self.loop_detector {
                            detector.disarm();
                        }
                        self.enqueue_think_close();
                    }
                }
            }
        }
        ev
    }

    fn finish(&mut self, why: Finish) -> Vec<Event> {
        let mut ev = Vec::new();
        self.end(why, &mut ev);
        ev
    }

    fn completion_tokens(&self) -> u64 {
        self.completion_tokens
    }

    fn reasoning_tokens(&self) -> u64 {
        self.reasoning_tokens
    }

    fn forced_tokens(&self) -> u64 {
        self.forced_tokens
    }

    fn ended(&self) -> Option<Finish> {
        self.ended
    }

    fn cut_tool_markup(&self) -> bool {
        self.cut_tool_markup
    }

    fn cut_call_name(&self) -> bool {
        self.cut_call_name
    }

    fn undefined_seen(&self) -> bool {
        self.undefined_seen
    }

    fn trigger_early_close(&mut self) {
        Qwen4Output::trigger_early_close(self);
    }

    fn think_landing_stage(&self) -> Option<&'static str> {
        Qwen4Output::think_landing_stage(self)
    }

    fn loop_guard_tripped(&self) -> bool {
        Qwen4Output::loop_guard_tripped(self)
    }

    fn in_thinking(&self) -> bool {
        self.state == ChannelState::Thinking
    }

    fn last_token_channel(&self) -> Option<TokenChannel> {
        Some(self.last_channel)
    }
}

fn skip_leading_newlines(s: &str) -> usize {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
            i += 2;
        } else if bytes[i] == b'\n' {
            i += 1;
        } else {
            break;
        }
    }
    i
}

/// Find the closing `</parameter>` tag inside `val_slice` (which starts immediately after
/// `<parameter=KEY>\r?\n`). Returns `(raw_value, bytes_consumed_including_closing_tag)`.
fn find_parameter_close(val_slice: &str) -> Option<(&str, usize)> {
    const CLOSE: &str = "</parameter>";
    if val_slice.starts_with(CLOSE) {
        return Some(("", CLOSE.len()));
    }
    let pos = val_slice.find(CLOSE)?;
    let val_end = if pos >= 2 && &val_slice.as_bytes()[pos - 2..pos] == b"\r\n" {
        pos - 2
    } else if pos >= 1 && val_slice.as_bytes()[pos - 1] == b'\n' {
        pos - 1
    } else {
        pos
    };
    Some((&val_slice[..val_end], pos + CLOSE.len()))
}

/// Convert a raw `<parameter=KEY>` body string into a JSON [`Value`] honoring tool schema types
/// while preserving whitespace and JSON-looking strings (e.g. `"75001"`).
fn convert_param_value(cfg: &OutputConfig, tool_name: &str, key: &str, raw: &str) -> Value {
    let schema_type = cfg
        .tools
        .iter()
        .find(|t| t.name == tool_name)
        .and_then(|t| t.parameters.as_ref())
        .and_then(|p| p.get("properties"))
        .and_then(|props| props.get(key))
        .and_then(|prop| prop.get("type"));

    if let Some(ty) = schema_type {
        let wants = |name: &str| match ty {
            Value::String(s) => s == name,
            Value::Array(arr) => arr.iter().any(|x| x.as_str() == Some(name)),
            _ => false,
        };
        if wants("string")
            && !wants("integer")
            && !wants("number")
            && !wants("boolean")
            && !wants("array")
            && !wants("object")
        {
            return Value::String(raw.to_owned());
        }
        let trimmed = raw.trim();
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            let matches_schema = (wants("integer") && (parsed.is_i64() || parsed.is_u64()))
                || (wants("number") && parsed.is_number())
                || (wants("boolean") && parsed.is_boolean())
                || (wants("array") && parsed.is_array())
                || (wants("object") && parsed.is_object())
                || (wants("null") && parsed.is_null());
            if matches_schema {
                return parsed;
            }
        }
        return Value::String(raw.to_owned());
    }

    // No schema type for this parameter: preserve whitespace-padded strings verbatim; otherwise
    // attempt JSON parse (matching Qwen4's native response parser) falling back to raw string.
    if raw == raw.trim()
        && !raw.is_empty()
        && let Ok(parsed) = serde_json::from_str::<Value>(raw)
    {
        return parsed;
    }
    Value::String(raw.to_owned())
}

fn push_merge(ev: &mut Vec<Event>, e: Event) {
    match (ev.last_mut(), e) {
        (Some(Event::Reasoning(a)), Event::Reasoning(b)) => a.push_str(&b),
        (Some(Event::Content(a)), Event::Content(b)) => a.push_str(&b),
        (_, e) => ev.push(e),
    }
}
