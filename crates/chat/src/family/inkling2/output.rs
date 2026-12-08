//! Inkling 2's output machine: generated ids in, channel events out.
//!
//! A model turn is a sequence of messages, `<|message_model|>[name]<channel>…<|end_message|>`, closed
//! by `<|content_model_end_sampling|>`:
//! - `<|content_thinking|>` → `reasoning_content`; `<|content_text|>` → `content`. Two messages of
//!   the same kind are joined with `"\n\n"`. Text is delivered exactly (no trimming: the template
//!   prints it exactly). A header exceeding [`MAX_HEADER_BYTES`] without a channel token flushes
//!   into content text so runaway generation cannot buffer silently without bound.
//! - `NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}` → one tool call, streamed
//!   incrementally as soon as `"args"` begins and a tool name is known (header name, else JSON
//!   `"name"`): `ToolCallStart` followed by `ToolCallArgs` fragments for the `"args"` JSON value
//!   (`"args": null` emits `"{}"`). Payloads that do not match the wrapper fall back to buffering
//!   until `<|end_message|>` and deliver the arguments string unchanged.
//! - Only `<|content_model_end_sampling|>` ends the turn (`tool_calls` when a call was delivered,
//!   else `stop`); `<|end_message|>` ends a message. Any other special token (all are masked in
//!   sampling) or an id outside the vocabulary ends the turn too. The image placeholder is dropped.
//! - Stop strings apply to the content only. The budget cut (`finish(Length)`) preserves any
//!   already-streamed tool-call prefix, drops an unstarted call, and always ends with `Length`.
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
use crate::loop_guard::LoopDetector;
use crate::output::{OutputConfig, ThinkAction, ThinkBudget, call_id};
use crate::types::{Event, Finish, Next, Specials, TokenChannel, ToolChoice};

/// Maximum bytes buffered silently in `State::Header` before flushing as content text.
pub const MAX_HEADER_BYTES: usize = 256;

/// Maximum JSON key literal length scanned inside the outer call envelope before falling back.
const MAX_ENVELOPE_KEY_BYTES: usize = 256;

/// Maximum JSON `"name"` literal length scanned inside the outer call envelope before falling back.
const MAX_ENVELOPE_NAME_BYTES: usize = 1024;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnvelopeKey {
    Name,
    Args,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeekState {
    ExpectOpenBrace,
    ExpectKeyOrClose,
    ExpectKey,
    ReadKey {
        escape: bool,
        has_escape: bool,
    },
    ExpectColon(EnvelopeKey),
    ExpectNameValue,
    ReadNameString {
        escape: bool,
    },
    SkipValueStart,
    SkipContainer {
        depth: usize,
        in_string: bool,
        escape: bool,
    },
    SkipString {
        escape: bool,
    },
    SkipPrimitive,
    ExpectCommaOrClose,
    ExpectArgsValue,
    MatchNull {
        matched: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArgsKind {
    Container {
        depth: usize,
        in_string: bool,
        escape: bool,
    },
    String {
        escape: bool,
    },
    Primitive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallPhase {
    SeekingArgs(SeekState),
    StreamingArgs { index: usize, kind: ArgsKind },
    Done,
    Fallback,
}

/// Incremental JSON envelope parser for `State::Call`.
///
/// Recognizes `{"name":"...","args": <ARGS_JSON> }` on the fly so `Event::ToolCallStart` and
/// `Event::ToolCallArgs` stream token-by-token as soon as `"args"` begins, while falling back to
/// full-buffer delivery for non-wrapper, malformed, or `"args"`-before-`"name"` payloads.
struct CallStreamParser {
    header_name: String,
    json_name: Option<String>,
    raw_buf: Vec<u8>,
    scratch: Vec<u8>,
    args_carry: Utf8Carry,
    phase: CallPhase,
}

impl CallStreamParser {
    fn new() -> Self {
        Self {
            header_name: String::new(),
            json_name: None,
            raw_buf: Vec::new(),
            scratch: Vec::new(),
            args_carry: Utf8Carry::new(),
            phase: CallPhase::SeekingArgs(SeekState::ExpectOpenBrace),
        }
    }

    fn reset(&mut self, header_name: String) {
        self.header_name = header_name;
        self.json_name = None;
        self.raw_buf.clear();
        self.scratch.clear();
        self.args_carry.clear();
        self.phase = CallPhase::SeekingArgs(SeekState::ExpectOpenBrace);
    }

    fn effective_name(&self) -> Option<&str> {
        if !self.header_name.is_empty() {
            Some(self.header_name.as_str())
        } else {
            self.json_name.as_deref().filter(|s| !s.is_empty())
        }
    }

    fn enter_fallback(&mut self) {
        self.scratch.clear();
        self.phase = CallPhase::Fallback;
    }

    fn emit_start(
        &mut self,
        name: String,
        call_id_seed: u64,
        delivered_calls: &mut usize,
        ev: &mut Vec<Event>,
    ) -> usize {
        let index = *delivered_calls;
        *delivered_calls += 1;
        self.raw_buf.clear();
        self.scratch.clear();
        ev.push(Event::ToolCallStart {
            index,
            id: call_id(call_id_seed, index),
            name,
        });
        index
    }

    fn push(
        &mut self,
        bytes: &[u8],
        call_id_seed: u64,
        delivered_calls: &mut usize,
        ev: &mut Vec<Event>,
    ) {
        if bytes.is_empty() {
            return;
        }
        match self.phase {
            CallPhase::Done => return,
            CallPhase::Fallback => {
                self.raw_buf.extend_from_slice(bytes);
                return;
            }
            CallPhase::SeekingArgs(_) => {
                // Keep every prefix byte until streaming commits so fallback is exact.
                self.raw_buf.extend_from_slice(bytes);
            }
            CallPhase::StreamingArgs { .. } => {}
        }

        let mut stream_index: Option<usize> = match self.phase {
            CallPhase::StreamingArgs { index, .. } => Some(index),
            _ => None,
        };
        let mut stream_start: usize = 0;
        let mut stream_end: usize = 0;
        let mut closed_primitive = false;

        for (i, &b) in bytes.iter().enumerate() {
            match self.phase {
                CallPhase::Done | CallPhase::Fallback => break,
                CallPhase::StreamingArgs { index, mut kind } => {
                    let mut closed = false;
                    let mut include_byte = true;
                    match &mut kind {
                        ArgsKind::Container {
                            depth,
                            in_string,
                            escape,
                        } => {
                            if *in_string {
                                if *escape {
                                    *escape = false;
                                } else if b == b'\\' {
                                    *escape = true;
                                } else if b == b'"' {
                                    *in_string = false;
                                }
                            } else if b == b'"' {
                                *in_string = true;
                            } else if b == b'{' || b == b'[' {
                                *depth = depth.saturating_add(1);
                            } else if b == b'}' || b == b']' {
                                *depth = depth.saturating_sub(1);
                                if *depth == 0 {
                                    closed = true;
                                }
                            }
                        }
                        ArgsKind::String { escape } => {
                            if *escape {
                                *escape = false;
                            } else if b == b'\\' {
                                *escape = true;
                            } else if b == b'"' {
                                closed = true;
                            }
                        }
                        ArgsKind::Primitive => {
                            if is_json_ws(b) || b == b',' || b == b'}' {
                                include_byte = false;
                                closed = true;
                                closed_primitive = true;
                            }
                        }
                    }
                    if include_byte {
                        stream_end = i + 1;
                    }
                    if closed {
                        self.phase = CallPhase::Done;
                        break;
                    }
                    self.phase = CallPhase::StreamingArgs { index, kind };
                }
                CallPhase::SeekingArgs(state) => {
                    if let Some((index, kind)) =
                        self.step_seeking(state, b, call_id_seed, delivered_calls, ev)
                    {
                        stream_index = Some(index);
                        stream_start = i;
                        stream_end = i + 1;
                        self.phase = CallPhase::StreamingArgs { index, kind };
                    }
                }
            }
        }

        if let Some(index) = stream_index {
            let mut fragment = if stream_end > stream_start {
                self.args_carry.push(&bytes[stream_start..stream_end])
            } else {
                String::new()
            };
            if closed_primitive {
                fragment.push_str(&self.args_carry.finish());
            }
            if !fragment.is_empty() {
                ev.push(Event::ToolCallArgs { index, fragment });
            }
        }
    }

    fn step_seeking(
        &mut self,
        state: SeekState,
        b: u8,
        call_id_seed: u64,
        delivered_calls: &mut usize,
        ev: &mut Vec<Event>,
    ) -> Option<(usize, ArgsKind)> {
        match state {
            SeekState::ExpectOpenBrace => {
                if is_json_ws(b) {
                    return None;
                }
                if b == b'{' {
                    self.phase = CallPhase::SeekingArgs(SeekState::ExpectKeyOrClose);
                } else {
                    self.enter_fallback();
                }
            }
            SeekState::ExpectKeyOrClose | SeekState::ExpectKey => {
                if is_json_ws(b) {
                    return None;
                }
                if b == b'"' {
                    self.scratch.clear();
                    self.scratch.push(b'"');
                    self.phase = CallPhase::SeekingArgs(SeekState::ReadKey {
                        escape: false,
                        has_escape: false,
                    });
                } else {
                    // Includes '}' (no "args" key) and any non-key byte.
                    self.enter_fallback();
                }
            }
            SeekState::ReadKey { escape, has_escape } => {
                if self.scratch.len() >= MAX_ENVELOPE_KEY_BYTES {
                    self.enter_fallback();
                    return None;
                }
                if escape {
                    self.scratch.push(b);
                    self.phase = CallPhase::SeekingArgs(SeekState::ReadKey {
                        escape: false,
                        has_escape,
                    });
                } else if b == b'\\' {
                    self.scratch.push(b);
                    self.phase = CallPhase::SeekingArgs(SeekState::ReadKey {
                        escape: true,
                        has_escape: true,
                    });
                } else if b == b'"' {
                    self.scratch.push(b'"');
                    let key = if !has_escape {
                        match &self.scratch[1..self.scratch.len() - 1] {
                            b"name" => Some(EnvelopeKey::Name),
                            b"args" => Some(EnvelopeKey::Args),
                            inner => std::str::from_utf8(inner).ok().map(|_| EnvelopeKey::Other),
                        }
                    } else {
                        serde_json::from_slice::<String>(&self.scratch)
                            .ok()
                            .map(|s| match s.as_str() {
                                "name" => EnvelopeKey::Name,
                                "args" => EnvelopeKey::Args,
                                _ => EnvelopeKey::Other,
                            })
                    };
                    self.scratch.clear();
                    if let Some(k) = key {
                        self.phase = CallPhase::SeekingArgs(SeekState::ExpectColon(k));
                    } else {
                        self.enter_fallback();
                    }
                } else if b < 0x20 {
                    self.enter_fallback();
                } else {
                    self.scratch.push(b);
                }
            }
            SeekState::ExpectColon(key) => {
                if is_json_ws(b) {
                    return None;
                }
                if b == b':' {
                    let next = match key {
                        EnvelopeKey::Name => SeekState::ExpectNameValue,
                        EnvelopeKey::Args => SeekState::ExpectArgsValue,
                        EnvelopeKey::Other => SeekState::SkipValueStart,
                    };
                    self.phase = CallPhase::SeekingArgs(next);
                } else {
                    self.enter_fallback();
                }
            }
            SeekState::ExpectNameValue => {
                if is_json_ws(b) {
                    return None;
                }
                if b == b'"' {
                    self.scratch.clear();
                    self.scratch.push(b'"');
                    self.phase =
                        CallPhase::SeekingArgs(SeekState::ReadNameString { escape: false });
                } else {
                    self.step_skip_value_start(b);
                }
            }
            SeekState::ReadNameString { escape } => {
                if self.scratch.len() >= MAX_ENVELOPE_NAME_BYTES {
                    self.enter_fallback();
                    return None;
                }
                if escape {
                    self.scratch.push(b);
                    self.phase =
                        CallPhase::SeekingArgs(SeekState::ReadNameString { escape: false });
                } else if b == b'\\' {
                    self.scratch.push(b);
                    self.phase = CallPhase::SeekingArgs(SeekState::ReadNameString { escape: true });
                } else if b == b'"' {
                    self.scratch.push(b'"');
                    let parsed = serde_json::from_slice::<String>(&self.scratch);
                    self.scratch.clear();
                    match parsed {
                        Ok(name) => {
                            self.json_name = Some(name);
                            self.phase = CallPhase::SeekingArgs(SeekState::ExpectCommaOrClose);
                        }
                        Err(_) => self.enter_fallback(),
                    }
                } else if b < 0x20 {
                    self.enter_fallback();
                } else {
                    self.scratch.push(b);
                }
            }
            SeekState::SkipValueStart => {
                if is_json_ws(b) {
                    return None;
                }
                self.step_skip_value_start(b);
            }
            SeekState::SkipContainer {
                mut depth,
                mut in_string,
                mut escape,
            } => {
                if in_string {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_string = false;
                    }
                } else if b == b'"' {
                    in_string = true;
                } else if b == b'{' || b == b'[' {
                    depth = depth.saturating_add(1);
                } else if b == b'}' || b == b']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        self.phase = CallPhase::SeekingArgs(SeekState::ExpectCommaOrClose);
                        return None;
                    }
                }
                self.phase = CallPhase::SeekingArgs(SeekState::SkipContainer {
                    depth,
                    in_string,
                    escape,
                });
            }
            SeekState::SkipString { escape } => {
                if escape {
                    self.phase = CallPhase::SeekingArgs(SeekState::SkipString { escape: false });
                } else if b == b'\\' {
                    self.phase = CallPhase::SeekingArgs(SeekState::SkipString { escape: true });
                } else if b == b'"' {
                    self.phase = CallPhase::SeekingArgs(SeekState::ExpectCommaOrClose);
                } else if b < 0x20 {
                    self.enter_fallback();
                }
            }
            SeekState::SkipPrimitive => {
                if is_json_ws(b) {
                    self.phase = CallPhase::SeekingArgs(SeekState::ExpectCommaOrClose);
                } else if b == b',' {
                    self.phase = CallPhase::SeekingArgs(SeekState::ExpectKey);
                } else if b == b'}' {
                    self.enter_fallback();
                } else if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.') {
                    // Continue skipping primitive literal.
                } else {
                    self.enter_fallback();
                }
            }
            SeekState::ExpectCommaOrClose => {
                if is_json_ws(b) {
                    return None;
                }
                if b == b',' {
                    self.phase = CallPhase::SeekingArgs(SeekState::ExpectKey);
                } else {
                    // Includes '}' (outer object closed without "args") and invalid bytes.
                    self.enter_fallback();
                }
            }
            SeekState::ExpectArgsValue => {
                if is_json_ws(b) {
                    return None;
                }
                let Some(name) = self.effective_name().map(str::to_owned) else {
                    self.enter_fallback();
                    return None;
                };
                match b {
                    b'{' | b'[' => {
                        let index = self.emit_start(name, call_id_seed, delivered_calls, ev);
                        return Some((
                            index,
                            ArgsKind::Container {
                                depth: 1,
                                in_string: false,
                                escape: false,
                            },
                        ));
                    }
                    b'"' => {
                        let index = self.emit_start(name, call_id_seed, delivered_calls, ev);
                        return Some((index, ArgsKind::String { escape: false }));
                    }
                    b'n' => {
                        self.phase = CallPhase::SeekingArgs(SeekState::MatchNull { matched: 1 });
                    }
                    b't' | b'f' | b'-' | b'0'..=b'9' => {
                        let index = self.emit_start(name, call_id_seed, delivered_calls, ev);
                        return Some((index, ArgsKind::Primitive));
                    }
                    _ => self.enter_fallback(),
                }
            }
            SeekState::MatchNull { matched } => {
                const NULL_BYTES: &[u8; 4] = b"null";
                if matched < 4 {
                    if b == NULL_BYTES[matched] {
                        self.phase = CallPhase::SeekingArgs(SeekState::MatchNull {
                            matched: matched + 1,
                        });
                    } else {
                        self.enter_fallback();
                    }
                } else if is_json_ws(b) || b == b',' || b == b'}' {
                    let Some(name) = self.effective_name().map(str::to_owned) else {
                        self.enter_fallback();
                        return None;
                    };
                    let index = self.emit_start(name, call_id_seed, delivered_calls, ev);
                    ev.push(Event::ToolCallArgs {
                        index,
                        fragment: "{}".to_owned(),
                    });
                    self.phase = CallPhase::Done;
                } else {
                    self.enter_fallback();
                }
            }
        }
        None
    }

    fn step_skip_value_start(&mut self, b: u8) {
        match b {
            b'{' | b'[' => {
                self.phase = CallPhase::SeekingArgs(SeekState::SkipContainer {
                    depth: 1,
                    in_string: false,
                    escape: false,
                });
            }
            b'"' => {
                self.phase = CallPhase::SeekingArgs(SeekState::SkipString { escape: false });
            }
            b't' | b'f' | b'n' | b'-' | b'0'..=b'9' => {
                self.phase = CallPhase::SeekingArgs(SeekState::SkipPrimitive);
            }
            _ => self.enter_fallback(),
        }
    }
}

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// The output machine for one chat request.
pub struct InklingOutput {
    ids: Ids,
    specials: Arc<Specials>,
    table: Arc<ByteTable>,
    cfg: OutputConfig,
    state: State,
    header: Vec<u8>,
    call: CallStreamParser,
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
    think_budget: ThinkBudget,
    loop_detector: Option<Box<LoopDetector>>,
    ended: Option<Finish>,
    completion_tokens: u64,
    reasoning_tokens: u64,
    forced_tokens: u64,
    cut_tool_markup: bool,
    undefined_seen: bool,
    last_channel: TokenChannel,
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
        let think_budget = ThinkBudget::new(cfg.think_budget.clone());
        let loop_detector = cfg
            .loop_guard
            .as_ref()
            .map(|_| Box::new(LoopDetector::new()));
        Self {
            ids,
            specials,
            table,
            cfg,
            state: State::Idle,
            header: Vec::new(),
            call: CallStreamParser::new(),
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
            think_budget,
            loop_detector,
            ended: None,
            completion_tokens: 0,
            reasoning_tokens: 0,
            forced_tokens: 0,
            cut_tool_markup: false,
            undefined_seen: false,
            last_channel: TokenChannel::Other,
        }
    }

    /// Calls delivered so far.
    pub fn calls(&self) -> usize {
        self.delivered_calls
    }

    /// Jump straight to Stage 3 thinking close when currently inside `State::Thinking`.
    pub fn trigger_early_close(&mut self) {
        if let Some(detector) = &mut self.loop_detector {
            detector.disarm();
        }
        self.trigger_early_close_with_cue(&[]);
    }

    fn trigger_early_close_with_cue(&mut self, cue_ids: &[u32]) {
        if self.ended.is_some() || self.state != State::Thinking {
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

    fn enqueue_think_close(&mut self) {
        self.enqueue_think_close_with_cue(&[]);
    }

    fn enqueue_think_close_with_cue(&mut self, cue_ids: &[u32]) {
        self.force.clear();
        self.force.extend_from_slice(cue_ids);
        self.force.push(self.ids.end_message);
        self.force.push(self.ids.message_model);
        if !self.tools_active() {
            self.force.push(self.ids.content_text);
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
                self.header.clear();
                self.state = State::Thinking;
                self.reasoning_sep = self.reasoning_started;
                if self.think_budget.is_closed() {
                    self.force.clear();
                    self.force
                        .extend_from_slice(&[i.end_message, i.message_model, i.content_text]);
                }
            } else if id == i.content_text {
                self.header.clear();
                self.state = State::Text;
                self.content_sep = self.content_started;
            } else if !self.tools_active() {
                self.header.clear();
                self.cut_tool_markup = true;
                return self.end(Finish::Stop, ev);
            } else {
                let call_name = String::from_utf8_lossy(&self.header).trim().to_owned();
                self.header.clear();
                self.call.reset(call_name);
                self.state = State::Call;
            }
            return;
        }
        if self.is_other_special(id) {
            return self.end(Finish::Stop, ev);
        }
        let bytes = self.table.get(id).map(<[u8]>::to_vec).unwrap_or_default();
        match self.state {
            State::Header => {
                self.header.extend_from_slice(&bytes);
                if self.header.len() > MAX_HEADER_BYTES {
                    let buffered = std::mem::take(&mut self.header);
                    self.state = State::Text;
                    self.content_sep = self.content_started;
                    let text = self.carry.push(&buffered);
                    self.content(&text, ev);
                    if !self.stop.is_matched() || ev.iter().any(|e| matches!(e, Event::Content(_)))
                    {
                        self.last_channel = TokenChannel::Content;
                    }
                }
            }
            State::Call => {
                self.call
                    .push(&bytes, self.cfg.call_id_seed, &mut self.delivered_calls, ev);
            }
            State::Thinking => {
                let text = self.carry.push(&bytes);
                self.reasoning(&text, ev);
                self.last_channel = TokenChannel::Reasoning;
            }
            // Text outside a message is answer text.
            State::Text | State::Idle => {
                let text = self.carry.push(&bytes);
                self.content(&text, ev);
                if !self.stop.is_matched() || ev.iter().any(|e| matches!(e, Event::Content(_))) {
                    self.last_channel = TokenChannel::Content;
                }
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
            State::Header => {
                self.header.clear();
            }
            State::Thinking => {
                let tail = self.carry.finish();
                self.reasoning(&tail, ev);
                self.reasoning_sep = false;
                if let Some(detector) = &mut self.loop_detector {
                    detector.reset_window();
                }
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
                self.finish_call_message(ev);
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

    /// Finish a `State::Call` message on `<|end_message|>` (or a new message start).
    fn finish_call_message(&mut self, ev: &mut Vec<Event>) {
        match self.call.phase {
            CallPhase::StreamingArgs { index, .. } => {
                let tail = self.call.args_carry.finish();
                if !tail.is_empty() {
                    ev.push(Event::ToolCallArgs {
                        index,
                        fragment: tail,
                    });
                }
                self.call.reset(String::new());
            }
            CallPhase::Done => {
                self.call.reset(String::new());
            }
            CallPhase::SeekingArgs(_) | CallPhase::Fallback => {
                self.deliver_call(ev);
                self.call.reset(String::new());
            }
        }
    }

    /// Fallback call delivery when the incremental parser did not start streaming.
    fn deliver_call(&mut self, ev: &mut Vec<Event>) {
        let raw = String::from_utf8_lossy(&std::mem::take(&mut self.call.raw_buf)).into_owned();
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
        let header = std::mem::take(&mut self.call.header_name);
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
            State::Call => match self.call.phase {
                CallPhase::StreamingArgs { index, .. } => {
                    let tail = if why == Finish::Length {
                        let valid = self.call.args_carry.push(&[]);
                        self.call.args_carry.clear();
                        valid
                    } else {
                        self.call.args_carry.finish()
                    };
                    if !tail.is_empty() {
                        ev.push(Event::ToolCallArgs {
                            index,
                            fragment: tail,
                        });
                    }
                }
                // An unstarted call (SeekingArgs / Fallback) is dropped; Done has no carry left.
                CallPhase::SeekingArgs(_) | CallPhase::Fallback | CallPhase::Done => {}
            },
            // A header with no channel is nothing; a stop-matched text state is already flushed.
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
            let thinking = self.state == State::Thinking
                || (id == self.ids.content_thinking && self.state == State::Header);
            if thinking {
                self.reasoning_tokens += 1;
            }
        }
        self.push_impl(id, &mut ev);
        if !was_forced
            && self.ended.is_none()
            && self.state == State::Thinking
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
        false
    }

    fn undefined_seen(&self) -> bool {
        self.undefined_seen
    }

    fn trigger_early_close(&mut self) {
        InklingOutput::trigger_early_close(self);
    }

    fn think_landing_stage(&self) -> Option<&'static str> {
        InklingOutput::think_landing_stage(self)
    }

    fn loop_guard_tripped(&self) -> bool {
        InklingOutput::loop_guard_tripped(self)
    }

    fn in_thinking(&self) -> bool {
        self.state == State::Thinking
    }

    fn last_token_channel(&self) -> Option<TokenChannel> {
        Some(self.last_channel)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn run_chunks(header: &str, chunks: &[&[u8]]) -> (Vec<Event>, CallStreamParser, usize) {
        let mut parser = CallStreamParser::new();
        parser.reset(header.to_owned());
        let mut delivered = 0usize;
        let mut ev = Vec::new();
        for chunk in chunks {
            parser.push(chunk, 42, &mut delivered, &mut ev);
        }
        (ev, parser, delivered)
    }

    fn collect_args(ev: &[Event]) -> String {
        ev.iter()
            .filter_map(|e| match e {
                Event::ToolCallArgs { fragment, .. } => Some(fragment.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn multibyte_bpe_tokens_cross_envelope_and_close_boundaries() {
        // Envelope prefix + args start in one token, closing `}}` in one token.
        let (ev, parser, delivered) = run_chunks(
            "apply_patch",
            &[
                br#"{"name":"apply_patch","args":{"path":"#,
                br#""a.rs","text":"M"#,
                b"\xC3",
                b"\xBCnchen \xF0\x9F",
                b"\x8C\x8D\"}} trailing",
            ],
        );
        assert_eq!(delivered, 1);
        assert_eq!(parser.phase, CallPhase::Done);
        assert!(matches!(
            ev.first(),
            Some(Event::ToolCallStart { index: 0, name, .. }) if name == "apply_patch"
        ));
        assert_eq!(collect_args(&ev), r#"{"path":"a.rs","text":"München 🌍"}"#);

        // Entire call inside a single token: object, null, empty object, primitive.
        for (raw, want) in [
            (br#"{"name":"f","args":{"a":1}}"#.as_slice(), r#"{"a":1}"#),
            (br#"{"name":"f","args":{}}"#.as_slice(), "{}"),
            (br#"{"name":"f","args":null}"#.as_slice(), "{}"),
            (br#"{"name":"f","args":42}"#.as_slice(), "42"),
            (br#"{"name":"f","args":"hi\"x"}"#.as_slice(), r#""hi\"x""#),
        ] {
            let (ev, parser, delivered) = run_chunks("", &[raw]);
            assert_eq!(delivered, 1, "raw={}", String::from_utf8_lossy(raw));
            assert_eq!(parser.phase, CallPhase::Done);
            assert_eq!(collect_args(&ev), want);
        }

        // Fallback retains full byte-exact prefix across multi-byte tokens.
        let (ev, parser, delivered) =
            run_chunks("", &[br#"{"args":{"q":1},"#, br#""name":"web_search"}"#]);
        assert_eq!(delivered, 0);
        assert!(ev.is_empty());
        assert_eq!(parser.phase, CallPhase::Fallback);
        assert_eq!(parser.raw_buf, br#"{"args":{"q":1},"name":"web_search"}"#);
    }
}
