//! The fold of the streamed events into one answer.
//!
//! A non-streamed answer is built from exactly the events a stream would carry, so the two are
//! the same bytes by construction.

use serde_json::{Map, Value, json};

use crate::types::{Event, Finish};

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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Folded {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<FoldedCall>,
    pub finish: Option<Finish>,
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

/// Fold a whole event list.
pub fn fold<'a>(events: impl IntoIterator<Item = &'a Event>) -> Folded {
    let mut f = Folded::default();
    for ev in events {
        f.push(ev);
    }
    f
}
