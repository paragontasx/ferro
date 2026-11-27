//! Raw completion output machine and shared output configuration / tool-call ID generator.
//!
//! For chat requests, [`crate::family::inkling2::output::InklingOutput`] parses Inkling 2's
//! `<|message_model|>` channel messages. For `/v1/completions` (`Mode::Completion`), [`Output`]
//! streams raw token bytes through UTF-8 carry and stop-string gating until an EOS id, an
//! undefined id, a stop string, or the token budget ends the turn.

use std::sync::Arc;

use crate::detok::{ByteTable, Utf8Carry};
use crate::family::FamilyOutput;
use crate::gate::StopGate;
use crate::sampler::splitmix64;
use crate::types::{Event, Finish, Next, Specials, ToolChoice, ToolDef};

/// Which route the request came through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Chat,
    Completion,
}

/// Per-request settings of the output machine.
#[derive(Clone, Debug)]
pub struct OutputConfig {
    pub mode: Mode,
    /// The request's tools (empty for none).
    pub tools: Vec<ToolDef>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
    /// Stop strings: matched in the answer only for chat, in all text for completions.
    pub stop: Vec<String>,
    /// Token ids of a named `tool_choice`'s function name (plain tokenizer without added tokens).
    pub forced_name_ids: Vec<u32>,
    /// Seed for the `call_<24 chars>` ids.
    pub call_id_seed: u64,
}

impl OutputConfig {
    /// A chat request with no tools and no stop strings.
    pub fn chat() -> Self {
        Self {
            mode: Mode::Chat,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            parallel_tool_calls: true,
            stop: Vec::new(),
            forced_name_ids: Vec::new(),
            call_id_seed: 0,
        }
    }

    /// A completion request with no stop strings.
    pub fn completion() -> Self {
        Self {
            mode: Mode::Completion,
            ..Self::chat()
        }
    }
}

/// A `call_` id of 24 alphanumeric characters, a pure function of the seed and the call's index.
pub fn call_id(seed: u64, index: usize) -> String {
    const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let mut s = String::with_capacity(29);
    s.push_str("call_");
    let mut x = splitmix64(seed ^ splitmix64(index as u64 + 1));
    for i in 0..24 {
        if i % 10 == 0 && i > 0 {
            x = splitmix64(x);
        }
        s.push(ALPHABET[(x % 62) as usize] as char);
        x /= 62;
    }
    s
}

/// Raw completion output state machine: streams raw decoded text to EOS / stop string / budget.
pub struct Output {
    specials: Arc<Specials>,
    table: Arc<ByteTable>,
    stop: StopGate,
    raw_carry: Utf8Carry,
    ended: Option<Finish>,
    completion_tokens: u64,
    undefined_seen: bool,
}

impl Output {
    pub fn new(specials: Arc<Specials>, table: Arc<ByteTable>, cfg: OutputConfig) -> Self {
        let stop = StopGate::new(cfg.stop);
        Self {
            specials,
            table,
            stop,
            raw_carry: Utf8Carry::new(),
            ended: None,
            completion_tokens: 0,
            undefined_seen: false,
        }
    }

    pub fn next(&self) -> Next {
        if self.ended.is_some() {
            Next::End
        } else {
            Next::Free
        }
    }

    pub fn completion_tokens(&self) -> u64 {
        self.completion_tokens
    }

    pub fn reasoning_tokens(&self) -> u64 {
        0
    }

    pub fn forced_tokens(&self) -> u64 {
        0
    }

    pub fn cut_tool_markup(&self) -> bool {
        false
    }

    pub fn cut_call_name(&self) -> bool {
        false
    }

    pub fn undefined_seen(&self) -> bool {
        self.undefined_seen
    }

    pub fn ended(&self) -> Option<Finish> {
        self.ended
    }

    pub fn push(&mut self, id: u32) -> Vec<Event> {
        let mut ev = Vec::new();
        if self.ended.is_some() {
            return ev;
        }
        if id >= self.specials.defined_vocab {
            self.undefined_seen = true;
            self.end(Finish::Stop, &mut ev);
            return ev;
        }
        if self.specials.is_eos(id) {
            self.end(Finish::Stop, &mut ev);
            return ev;
        }
        self.completion_tokens += 1;
        let bytes = self.table.get(id).unwrap_or(&[]);
        let text = self.raw_carry.push(bytes);
        let out = self.stop.push(&text);
        if !out.emit.is_empty() {
            ev.push(Event::Content(out.emit));
        }
        if out.matched {
            self.end(Finish::Stop, &mut ev);
        }
        ev
    }

    pub fn finish(&mut self, why: Finish) -> Vec<Event> {
        let mut ev = Vec::new();
        if self.ended.is_some() {
            return ev;
        }
        self.end(why, &mut ev);
        ev
    }

    fn end(&mut self, why: Finish, ev: &mut Vec<Event>) {
        if self.ended.is_some() {
            return;
        }
        let tail = self.raw_carry.finish();
        if !self.stop.is_matched() {
            let out = self.stop.push(&tail);
            let mut text = out.emit;
            if !out.matched {
                text.push_str(&self.stop.finish());
            }
            if !text.is_empty() {
                ev.push(Event::Content(text));
            }
        }
        let finish = match why {
            Finish::Length => Finish::Length,
            _ => Finish::Stop,
        };
        self.ended = Some(finish);
        ev.push(Event::End(finish));
    }
}

impl FamilyOutput for Output {
    fn next(&self) -> Next {
        Output::next(self)
    }
    fn push(&mut self, id: u32) -> Vec<Event> {
        Output::push(self, id)
    }
    fn finish(&mut self, why: Finish) -> Vec<Event> {
        Output::finish(self, why)
    }
    fn completion_tokens(&self) -> u64 {
        Output::completion_tokens(self)
    }
    fn reasoning_tokens(&self) -> u64 {
        Output::reasoning_tokens(self)
    }
    fn forced_tokens(&self) -> u64 {
        Output::forced_tokens(self)
    }
    fn ended(&self) -> Option<Finish> {
        Output::ended(self)
    }
    fn cut_tool_markup(&self) -> bool {
        Output::cut_tool_markup(self)
    }
    fn cut_call_name(&self) -> bool {
        Output::cut_call_name(self)
    }
    fn undefined_seen(&self) -> bool {
        Output::undefined_seen(self)
    }
}
