//! Inkling 2's output machine: generated ids in, channel events out.
//!
//! A model turn is a sequence of messages, `<|message_model|>[name]<channel>…<|end_message|>`, closed
//! by `<|content_model_end_sampling|>`:
//! - `<|content_thinking|>` → `reasoning_content`; `<|content_text|>` → `content`. Two messages of
//!   the same kind are joined with `"\n\n"`. Text is delivered exactly (no trimming: the template
//!   prints it exactly).
//! - `NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}` → one tool call, delivered when its
//!   message closes: the header's name (else the JSON's), and `arguments` = the `args` object
//!   re-serialised as compact JSON. Text that is not such an object is delivered as the arguments
//!   string, unchanged.
//! - Only `<|content_model_end_sampling|>` ends the turn (`tool_calls` when a call was delivered,
//!   else `stop`); `<|end_message|>` ends a message. Any other special token (all are masked in
//!   sampling) or an id outside the vocabulary ends the turn too. The image placeholder is dropped.
//! - Stop strings apply to the content only. The budget cut (`finish(Length)`) delivers what is
//!   complete and drops a call whose message did not close.
//! - `tool_choice` `"required"` or a named function: once the turn's first message has closed and
//!   no call was made, `<|message_model|>` is forced, then (named) the name's ids and
//!   `<|content_invoke_tool_json|>`. A message is never cut short to force a call, so a turn that
//!   ends inside its first message makes none.

use std::sync::Arc;

use serde_json::Value;

use super::{
    TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_END_SAMPLING,
    TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON, TOK_MESSAGE_MODEL, added_id,
};
use crate::detok::{ByteTable, Utf8Carry};
use crate::family::FamilyOutput;
use crate::gate::StopGate;
use crate::output::{OutputConfig, call_id};
use crate::types::{Event, Finish, Next, Specials, ToolChoice};

/// The grammar's ids, resolved by text.
#[derive(Clone, Copy, Debug)]
struct Ids {
    message_model: u32,
    content_text: u32,
    content_thinking: u32,
    invoke_json: u32,
    end_message: u32,
    end_sampling: u32,
    image: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Between messages.
    Idle,
    /// After `<|message_model|>`, reading the name up to the channel token.
    Header,
    Thinking,
    Text,
    Call,
}

/// The output machine for one chat request.
pub struct InklingOutput {
    ids: Ids,
    specials: Arc<Specials>,
    table: Arc<ByteTable>,
    cfg: OutputConfig,
    state: State,
    header: Vec<u8>,
    call_name: String,
    call_buf: Vec<u8>,
    carry: Utf8Carry,
    reasoning_started: bool,
    reasoning_sep: bool,
    content_started: bool,
    content_sep: bool,
    stop: StopGate,
    messages_closed: usize,
    delivered_calls: usize,
    forced_once: bool,
    force: Vec<u32>,
    ended: Option<Finish>,
    completion_tokens: u64,
    reasoning_tokens: u64,
    forced_tokens: u64,
    cut_tool_markup: bool,
    undefined_seen: bool,
}

impl InklingOutput {
    pub fn new(specials: Arc<Specials>, table: Arc<ByteTable>, cfg: OutputConfig) -> Self {
        let ids = Ids {
            message_model: added_id(&specials, TOK_MESSAGE_MODEL),
            content_text: added_id(&specials, TOK_CONTENT_TEXT),
            content_thinking: added_id(&specials, TOK_CONTENT_THINKING),
            invoke_json: added_id(&specials, TOK_INVOKE_TOOL_JSON),
            end_message: added_id(&specials, TOK_END_MESSAGE),
            end_sampling: added_id(&specials, TOK_END_SAMPLING),
            image: added_id(&specials, TOK_IMAGE_PLACEHOLDER),
        };
        let stop = StopGate::new(cfg.stop.clone());
        Self {
            ids,
            specials,
            table,
            cfg,
            state: State::Idle,
            header: Vec::new(),
            call_name: String::new(),
            call_buf: Vec::new(),
            carry: Utf8Carry::new(),
            reasoning_started: false,
            reasoning_sep: false,
            content_started: false,
            content_sep: false,
            stop,
            messages_closed: 0,
            delivered_calls: 0,
            forced_once: false,
            force: Vec::new(),
            ended: None,
            completion_tokens: 0,
            reasoning_tokens: 0,
            forced_tokens: 0,
            cut_tool_markup: false,
            undefined_seen: false,
        }
    }

    /// Calls delivered so far.
    pub fn calls(&self) -> usize {
        self.delivered_calls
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

    /// True for an id that ends the turn when generated, before it is counted.
    fn ends_turn(&self, id: u32) -> bool {
        id >= self.specials.defined_vocab
            || id == self.ids.end_sampling
            || (id == self.ids.invoke_json && !self.tools_active())
            || (id != self.ids.image && self.is_other_special(id))
    }

    /// A special token outside the turn grammar (masked in sampling).
    fn is_other_special(&self, id: u32) -> bool {
        self.specials.is_masked_special(id)
    }

    fn push_impl(&mut self, id: u32, ev: &mut Vec<Event>) {
        let i = self.ids;
        if id >= self.specials.defined_vocab {
            self.undefined_seen = true;
            return self.end(Finish::Stop, ev);
        }
        if id == i.end_sampling {
            return self.end(Finish::Stop, ev);
        }
        if id == i.image {
            // Never delivered.
            return;
        }
        if id == i.message_model {
            self.close_message(ev);
            if self.ended.is_none() {
                self.header.clear();
                self.state = State::Header;
            }
            return;
        }
        if id == i.end_message {
            self.close_message(ev);
            return;
        }
        if id == i.content_thinking || id == i.content_text || id == i.invoke_json {
            // A channel token: opens the channel of the header read so far (or of no header).
            if self.state != State::Header {
                self.close_message(ev);
                if self.ended.is_some() {
                    return;
                }
                self.header.clear();
            }
            if id == i.content_thinking {
                self.state = State::Thinking;
                self.reasoning_sep = self.reasoning_started;
            } else if id == i.content_text {
                self.state = State::Text;
                self.content_sep = self.content_started;
            } else if !self.tools_active() {
                self.cut_tool_markup = true;
                return self.end(Finish::Stop, ev);
            } else {
                self.call_name = String::from_utf8_lossy(&self.header).trim().to_owned();
                self.call_buf.clear();
                self.state = State::Call;
            }
            return;
        }
        if self.is_other_special(id) {
            return self.end(Finish::Stop, ev);
        }
        let bytes = self.table.get(id).map(<[u8]>::to_vec).unwrap_or_default();
        match self.state {
            State::Header => self.header.extend_from_slice(&bytes),
            State::Call => self.call_buf.extend_from_slice(&bytes),
            State::Thinking => {
                let text = self.carry.push(&bytes);
                self.reasoning(&text, ev);
            }
            // Text outside a message is answer text.
            State::Text | State::Idle => {
                let text = self.carry.push(&bytes);
                self.content(&text, ev);
            }
        }
    }

    fn reasoning(&mut self, text: &str, ev: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        let text = if std::mem::take(&mut self.reasoning_sep) {
            format!("\n\n{text}")
        } else {
            text.to_owned()
        };
        self.reasoning_started = true;
        push_merge(ev, Event::Reasoning(text));
    }

    fn content(&mut self, text: &str, ev: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        let text = if std::mem::take(&mut self.content_sep) {
            format!("\n\n{text}")
        } else {
            text.to_owned()
        };
        self.content_started = true;
        let out = self.stop.push(&text);
        if !out.emit.is_empty() {
            push_merge(ev, Event::Content(out.emit));
        }
        if out.matched {
            self.end(Finish::Stop, ev);
        }
    }

    /// Close the message being read (if any) and go back to between messages.
    fn close_message(&mut self, ev: &mut Vec<Event>) {
        match self.state {
            State::Idle => {
                let tail = self.carry.finish();
                self.content(&tail, ev);
                return;
            }
            State::Header => {}
            State::Thinking => {
                let tail = self.carry.finish();
                self.reasoning(&tail, ev);
                self.reasoning_sep = false;
            }
            State::Text => {
                let tail = self.carry.finish();
                self.content(&tail, ev);
                self.content_sep = false;
                if self.ended.is_some() {
                    return;
                }
            }
            State::Call => {
                self.deliver_call(ev);
                if self.ended.is_some() {
                    return;
                }
            }
        }
        self.state = State::Idle;
        self.messages_closed += 1;
        if !self.cfg.parallel_tool_calls && self.delivered_calls > 0 {
            return self.end(Finish::ToolCalls, ev);
        }
        self.arm_force();
    }

    /// The call whose message just closed: one start event and one arguments event.
    fn deliver_call(&mut self, ev: &mut Vec<Event>) {
        let raw = String::from_utf8_lossy(&std::mem::take(&mut self.call_buf)).into_owned();
        let (json_name, args) = match serde_json::from_str::<Value>(raw.trim()) {
            Ok(Value::Object(mut m)) => {
                let name = match m.remove("name") {
                    Some(Value::String(n)) => Some(n),
                    _ => None,
                };
                let args = match m.remove("args") {
                    None | Some(Value::Null) => "{}".to_owned(),
                    Some(v) => serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_owned()),
                };
                (name, args)
            }
            _ => (None, raw.trim().to_owned()),
        };
        let header = std::mem::take(&mut self.call_name);
        let name = if header.is_empty() {
            json_name.unwrap_or_default()
        } else {
            header
        };
        if name.is_empty() {
            // Nothing to call: dropped.
            return;
        }
        let index = self.delivered_calls;
        ev.push(Event::ToolCallStart {
            index,
            id: call_id(self.cfg.call_id_seed, index),
            name,
        });
        ev.push(Event::ToolCallArgs {
            index,
            fragment: args,
        });
        self.delivered_calls += 1;
    }

    fn arm_force(&mut self) {
        if self.forced_once
            || self.delivered_calls > 0
            || self.messages_closed == 0
            || !self.tools_active()
        {
            return;
        }
        match &self.cfg.tool_choice {
            ToolChoice::Required => {
                self.force = vec![self.ids.message_model];
                self.forced_once = true;
            }
            ToolChoice::Named(_) => {
                self.force = vec![self.ids.message_model];
                self.force.extend_from_slice(&self.cfg.forced_name_ids);
                self.force.push(self.ids.invoke_json);
                self.forced_once = true;
            }
            _ => {}
        }
    }

    fn end(&mut self, why: Finish, ev: &mut Vec<Event>) {
        if self.ended.is_some() {
            return;
        }
        self.force.clear();
        match self.state {
            State::Thinking => {
                let tail = self.carry.finish();
                self.reasoning(&tail, ev);
            }
            State::Text | State::Idle if !self.stop.is_matched() => {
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
            // A call whose message did not close is dropped; a header with no channel is nothing.
            _ => {}
        }
        let finish = match why {
            Finish::Length => Finish::Length,
            _ => self.natural_finish(),
        };
        self.ended = Some(finish);
        ev.push(Event::End(finish));
    }
}

impl FamilyOutput for InklingOutput {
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
        if self.ended.is_some() {
            return ev;
        }
        if self.force.first() == Some(&id) {
            self.force.remove(0);
            self.forced_tokens += 1;
        }
        if !self.ends_turn(id) {
            self.completion_tokens += 1;
            let thinking = self.state == State::Thinking
                || (id == self.ids.content_thinking && self.state == State::Header);
            if thinking {
                self.reasoning_tokens += 1;
            }
        }
        self.push_impl(id, &mut ev);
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
        false
    }

    fn undefined_seen(&self) -> bool {
        self.undefined_seen
    }
}

/// Append `e`, merging it into the previous event of the same text kind.
fn push_merge(ev: &mut Vec<Event>, e: Event) {
    match (ev.last_mut(), e) {
        (Some(Event::Reasoning(a)), Event::Reasoning(b)) => a.push_str(&b),
        (Some(Event::Content(a)), Event::Content(b)) => a.push_str(&b),
        (_, e) => ev.push(e),
    }
}
