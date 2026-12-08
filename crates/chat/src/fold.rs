//! The fold of the streamed events into one answer.
//!
//! A non-streamed answer is built from exactly the events a stream would carry, so the two are
//! the same bytes by construction.

use serde_json::{Map, Value, json};

use crate::types::{Event, Finish, TokenLogprob};

/// One tool call as folded from its events.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FoldedCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    /// The concatenated argument fragments (valid JSON once the call closed).
    pub arguments: String,
}

/// Everything a stream carried, joined.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Folded {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<FoldedCall>,
    pub finish: Option<Finish>,
    pub content_logprobs: Vec<TokenLogprob>,
    pub reasoning_logprobs: Vec<TokenLogprob>,
}

impl Folded {
    /// Add one event.
    pub fn push(&mut self, ev: &Event) {
        match ev {
            Event::Reasoning(t) => self.reasoning.push_str(t),
            Event::Content(t) => self.content.push_str(t),
            Event::ToolCallStart { index, id, name } => self.tool_calls.push(FoldedCall {
                index: *index,
                id: id.clone(),
                name: name.clone(),
                arguments: String::new(),
            }),
            Event::ToolCallArgs { index, fragment } => {
                if let Some(c) = self.tool_calls.iter_mut().find(|c| c.index == *index) {
                    c.arguments.push_str(fragment);
                }
            }
            Event::End(f) => self.finish = Some(*f),
        }
    }

    /// Add one event along with the resolved per-token log probabilities that produced it.
    pub fn push_with_logprobs(&mut self, ev: &Event, logprobs: &[TokenLogprob]) {
        self.push(ev);
        if logprobs.is_empty() {
            return;
        }
        match ev {
            Event::Content(_) => self.content_logprobs.extend_from_slice(logprobs),
            Event::Reasoning(_) => self.reasoning_logprobs.extend_from_slice(logprobs),
            _ => {}
        }
    }

    /// OpenAI Chat Completions `choices[0].logprobs` JSON object.
    pub fn chat_logprobs(&self) -> Value {
        let mut m = Map::new();
        let content: Vec<Value> = self
            .content_logprobs
            .iter()
            .map(TokenLogprob::to_chat_json)
            .collect();
        m.insert("content".into(), Value::Array(content));
        if !self.reasoning_logprobs.is_empty() {
            let reasoning: Vec<Value> = self
                .reasoning_logprobs
                .iter()
                .map(TokenLogprob::to_chat_json)
                .collect();
            m.insert("reasoning_content".into(), Value::Array(reasoning));
        }
        Value::Object(m)
    }

    /// OpenAI legacy `/v1/completions` `choices[0].logprobs` JSON object.
    pub fn completion_logprobs(&self, include_chosen_in_top: bool) -> Value {
        completion_logprobs_json(&self.content_logprobs, 0, include_chosen_in_top).0
    }

    /// The chat `choices[0].message` of §6.3: `content` is null when there are calls and no text;
    /// `reasoning_content` and `tool_calls` are omitted when empty.
    pub fn chat_message(&self) -> Value {
        let mut m = Map::new();
        m.insert("role".into(), json!("assistant"));
        let content = if self.content.is_empty() && !self.tool_calls.is_empty() {
            Value::Null
        } else {
            Value::String(self.content.clone())
        };
        m.insert("content".into(), content);
        if !self.reasoning.is_empty() {
            m.insert("reasoning_content".into(), json!(self.reasoning));
        }
        if !self.tool_calls.is_empty() {
            let calls: Vec<Value> = self
                .tool_calls
                .iter()
                .map(|c| {
                    json!({
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    })
                })
                .collect();
            m.insert("tool_calls".into(), Value::Array(calls));
        }
        Value::Object(m)
    }
}

/// Build OpenAI legacy `/v1/completions` `choices[0].logprobs` JSON object for a slice of tokens
/// starting at `base_offset`, returning `(json_value, next_offset)`.
pub fn completion_logprobs_json(
    items: &[TokenLogprob],
    base_offset: usize,
    include_chosen_in_top: bool,
) -> (Value, usize) {
    let mut tokens = Vec::with_capacity(items.len());
    let mut token_logprobs = Vec::with_capacity(items.len());
    let mut top_logprobs = Vec::with_capacity(items.len());
    let mut text_offset = Vec::with_capacity(items.len());
    let mut offset = base_offset;
    for lp in items {
        tokens.push(Value::String(lp.token.clone()));
        token_logprobs.push(json!(lp.logprob));
        top_logprobs.push(Value::Object(
            lp.to_completion_top_map(include_chosen_in_top),
        ));
        text_offset.push(json!(offset));
        offset += lp.token.chars().count();
    }
    let obj = json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    });
    (obj, offset)
}

/// Fold a whole event list.
pub fn fold<'a>(events: impl IntoIterator<Item = &'a Event>) -> Folded {
    let mut f = Folded::default();
    for ev in events {
        f.push(ev);
    }
    f
}
