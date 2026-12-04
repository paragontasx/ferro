//! Inkling 2 (`inkling2_loop`) as a [`ChatFamily`].
//!
//! - **Template.** The pack's own `chat_template.jinja`, compiled by minijinja with its
//!   `{% generation %}` / `{% endgeneration %}` tags turned into an always-true `if` block (the same
//!   text, the same whitespace control: transformers' extension only records where the block's output
//!   starts and ends). There is no generation prompt: the model writes `<|message_model|>` itself.
//!   Every caller string the template prints is marked ([`marks`]); tool-call `arguments` given as a
//!   JSON string are parsed to an object first (the template raises on a string).
//! - **Effort.** `reasoning_effort` is one of the template's words (`none, minimal, low, medium, high,
//!   xhigh, max`) or a number in `0..=0.99`, from the request or `chat_template_kwargs`; absent, the
//!   template's default 0.9. `enable_thinking: false` serves `none`. Anything else is a 400 by name.
//! - **Tokens.** Resolved by exact text. Only `<|content_model_end_sampling|>` ends a turn;
//!   `<|end_message|>` closes one message of several.
//! - **Output.** [`output::InklingOutput`]: `<|message_model|>[name]<channel>…<|end_message|>` messages
//!   into reasoning, content and tool calls.

pub mod marks;
pub mod output;

use std::borrow::Cow;
use std::sync::Arc;

use serde_json::{Map, Value};
use tokenizers::Tokenizer;

use super::{ChatFamily, FamilyOutput};
use crate::api::push_unique;
use crate::detok::ByteTable;
use crate::output::{Mode, Output, OutputConfig};
use crate::template::{ChatTemplate, TemplateError};
use crate::types::{ApiError, ChatRequest, EffortLevel, Rendered, RequestEffort, Specials};
use crate::vocab::VocabError;

/// `config.json` `model_type` of an Inkling 2 pack.
pub const MODEL_TYPE: &str = "inkling2_loop";

/// Built-in copy of the pack's template (`fixtures/chat/inkling2_chat_template.jinja`, Apache-2.0).
pub const BUILTIN_INKLING2_TEMPLATE: &str =
    include_str!("../../../../fixtures/chat/inkling2_chat_template.jinja");

/// SHA-256 of the tested Inkling 2 chat template.
pub const TESTED_INKLING2_SHA256: &str =
    "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc";

// Token spellings (resolved by exact text from the tokenizer).
pub const TOK_MESSAGE_USER: &str = "<|message_user|>";
pub const TOK_MESSAGE_MODEL: &str = "<|message_model|>";
pub const TOK_MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const TOK_MESSAGE_TOOL: &str = "<|message_tool|>";
pub const TOK_CONTENT_TEXT: &str = "<|content_text|>";
pub const TOK_CONTENT_IMAGE: &str = "<|content_image|>";
pub const TOK_END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub const TOK_CONTENT_THINKING: &str = "<|content_thinking|>";
pub const TOK_END_MESSAGE: &str = "<|end_message|>";
pub const TOK_CONTENT_XML: &str = "<|content_xml|>";
pub const TOK_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const TOK_IMAGE_PLACEHOLDER: &str = "<|unused_200054|>";
pub const TOK_DRAFT_MASK: &str = "<|unused_200056|>";
pub const TOK_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";

/// The special tokens a model turn is written with; every other special token is masked in
/// sampling and, if one is generated anyway (plain greedy), ends the turn.
pub const GRAMMAR_TOKENS: [&str; 6] = [
    TOK_MESSAGE_MODEL,
    TOK_CONTENT_THINKING,
    TOK_CONTENT_TEXT,
    TOK_INVOKE_TOOL_JSON,
    TOK_END_MESSAGE,
    TOK_END_SAMPLING,
];

/// The template's effort words and the level each stands for (its `effort_map`).
pub const EFFORT_WORDS: [(&str, &str); 7] = [
    ("none", "0"),
    ("minimal", "0.1"),
    ("low", "0.2"),
    ("medium", "0.7"),
    ("high", "0.9"),
    ("xhigh", "0.99"),
    ("max", "0.99"),
];

/// The template's default level, when no effort is given.
pub const DEFAULT_LEVEL: &str = "0.9";

/// The highest level the template accepts.
pub const MAX_LEVEL: f64 = 0.99;

/// Exact expected render of the self-test conversation (system, tools, a thought, a call, its
/// result by id, effort `low`). Made by `tools/inkling_template_oracle.py`'s reference path.
pub const SELF_TEST_EXPECTED: &str = concat!(
    "<|message_system|>tool_declare<|content_xml|>",
    r#"[{"description":"Get weather","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]"#,
    "<|end_message|>",
    "<|message_system|><|content_text|>You are helpful.<|end_message|>",
    "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>",
    "<|message_user|><|content_text|>What is the weather in Paris?<|end_message|>",
    "<|message_model|><|content_thinking|>Need the weather.<|end_message|>",
    "<|message_model|>get_weather<|content_invoke_tool_json|>",
    r#"{"name":"get_weather","args":{"city":"Paris"}}"#,
    "<|end_message|><|content_model_end_sampling|>",
    "<|message_tool|>get_weather<|content_text|>Sunny, 21C<|end_message|>",
);

/// Inkling 2's chat behaviour.
#[derive(Clone, Copy, Debug, Default)]
pub struct Inkling2;

/// Replace the `generation` block tags by an always-true `if` with the same whitespace control.
pub fn strip_generation_tags(raw: &str) -> Cow<'_, str> {
    if !raw.contains("generation") {
        return Cow::Borrowed(raw);
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("{%") {
        out.push_str(&rest[..start]);
        let tail = &rest[start..];
        let Some(close) = tail.find("%}") else {
            out.push_str(tail);
            return Cow::Owned(out);
        };
        let tag = &tail[..close + 2];
        let inner = &tag[2..tag.len() - 2];
        let lead = inner
            .strip_prefix(['-', '+'])
            .map(|_| &inner[..1])
            .unwrap_or("");
        let trail = inner
            .strip_suffix(['-', '+'])
            .map(|_| &inner[inner.len() - 1..])
            .unwrap_or("");
        let word = inner[lead.len()..inner.len() - trail.len()].trim();
        match word {
            "generation" => out.push_str(&format!("{{%{lead} if true {trail}%}}")),
            "endgeneration" => out.push_str(&format!("{{%{lead} endif {trail}%}}")),
            _ => out.push_str(tag),
        }
        rest = &tail[close + 2..];
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// The effort of one source (`reasoning_effort` at the top level or in `chat_template_kwargs`).
fn parse_level(v: &Value, param: &str) -> Result<Option<EffortLevel>, ApiError> {
    let accepted =
        "accepted values: none, minimal, low, medium, high, xhigh, max, or a number from 0 to 0.99";
    match v {
        Value::Null => Ok(None),
        Value::String(raw) => {
            let word = raw.trim().to_ascii_lowercase();
            match EFFORT_WORDS.iter().find(|(w, _)| *w == word) {
                Some((w, level)) => Ok(Some(EffortLevel {
                    value: Value::String((*w).to_owned()),
                    label: format!("{w} ({level})"),
                })),
                None => Err(ApiError::invalid_value(
                    param,
                    format!("invalid {param} `{raw}`; {accepted}"),
                )),
            }
        }
        Value::Number(n) => {
            let x = n.as_f64().filter(|x| x.is_finite());
            match x {
                Some(x) if (0.0..=MAX_LEVEL).contains(&x) => Ok(Some(EffortLevel {
                    value: v.clone(),
                    label: n.to_string(),
                })),
                _ => Err(ApiError::invalid_value(
                    param,
                    format!("{param} {n} is out of range; {accepted}"),
                )),
            }
        }
        _ => Err(ApiError::invalid_value(
            param,
            format!("{param} must be a string or a number; {accepted}"),
        )),
    }
}

fn parse_thinking(v: &Value, param: &str) -> Result<Option<bool>, ApiError> {
    match v {
        Value::Null => Ok(None),
        Value::Bool(b) => Ok(Some(*b)),
        _ => Err(ApiError::invalid_value(
            param,
            format!("{param} must be a boolean"),
        )),
    }
}

/// Resolve Inkling's effort from the three places it may be given. Precedence: the top level, then
/// `chat_template_kwargs`; `enable_thinking: false` (either place) serves `none`.
fn resolve_level(
    top_effort: Option<&Value>,
    top_thinking: Option<&Value>,
    kwargs: Option<&Map<String, Value>>,
) -> Result<EffortLevel, ApiError> {
    let top = match top_effort {
        Some(v) => parse_level(v, "reasoning_effort")?,
        None => None,
    };
    let kw = match kwargs.and_then(|k| k.get("reasoning_effort")) {
        Some(v) => parse_level(v, "chat_template_kwargs.reasoning_effort")?,
        None => None,
    };
    let thinking_top = match top_thinking {
        Some(v) => parse_thinking(v, "enable_thinking")?,
        None => None,
    };
    let thinking_kw = match kwargs.and_then(|k| k.get("enable_thinking")) {
        Some(v) => parse_thinking(v, "chat_template_kwargs.enable_thinking")?,
        None => None,
    };
    if thinking_top.or(thinking_kw) == Some(false) {
        return Ok(EffortLevel {
            value: Value::String("none".to_owned()),
            label: "none (0) (asked off)".to_owned(),
        });
    }
    Ok(top.or(kw).unwrap_or_else(|| EffortLevel {
        value: Value::Null,
        label: DEFAULT_LEVEL.to_owned(),
    }))
}

/// The keys of `chat_template_kwargs` this family reads.
pub const KNOWN_TEMPLATE_KWARGS: &[&str] = &["reasoning_effort", "enable_thinking"];

/// Resolve by text, or name the missing token.
fn need(tok: &Tokenizer, text: &'static str) -> Result<u32, VocabError> {
    tok.token_to_id(text).ok_or(VocabError::MissingTag(text))
}

/// The id of `text` among `specials.added_tokens` (`u32::MAX`: absent, never generated).
pub(crate) fn added_id(specials: &Specials, text: &str) -> u32 {
    specials
        .added_tokens
        .iter()
        .find(|(s, _)| s == text)
        .map_or(u32::MAX, |&(_, id)| id)
}

impl ChatFamily for Inkling2 {
    fn model_type(&self) -> &'static str {
        MODEL_TYPE
    }

    fn display_name(&self) -> &'static str {
        "Inkling 2"
    }

    fn builtin_template(&self) -> Option<&'static str> {
        Some(BUILTIN_INKLING2_TEMPLATE)
    }

    fn tested_template_sha256(&self) -> &'static str {
        TESTED_INKLING2_SHA256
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
        let rendered = tmpl
            .render_json(&messages, Some(&tools), Some(&extra), false)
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

    /// The turn grammar's ids by text. `chat_stop_ids` is the end of sampling alone; every special
    /// token outside [`GRAMMAR_TOKENS`] is masked.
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
        let mut grammar = Vec::with_capacity(GRAMMAR_TOKENS.len());
        for t in GRAMMAR_TOKENS {
            grammar.push(need(tok, t)?);
        }
        let end_sampling = need(tok, TOK_END_SAMPLING)?;
        need(tok, TOK_IMAGE_PLACEHOLDER)?;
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
            chat_stop_ids: vec![end_sampling],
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
            // Raw text and the end-of-sequence ids only: the generic machine.
            Mode::Completion => Box::new(Output::new(specials, table, cfg)),
            Mode::Chat => Box::new(output::InklingOutput::new(specials, table, cfg)),
        }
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
        let level = resolve_level(
            obj.get("reasoning_effort"),
            obj.get("enable_thinking"),
            kwargs,
        )?;
        Ok(RequestEffort {
            level,
            preserve_thinking: None,
        })
    }

    fn render(&self, tmpl: &ChatTemplate, req: &ChatRequest) -> Result<Rendered, ApiError> {
        marks::render_chat_request(tmpl, req)
    }

    fn supports_images(&self) -> bool {
        true
    }
}
