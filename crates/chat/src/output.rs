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
use crate::loop_guard::LoopGuardConfig;
use crate::sampler::splitmix64;
use crate::types::{Event, Finish, Next, Specials, ToolChoice, ToolDef};

/// Which route the request came through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Chat,
    Completion,
}

/// Default Stage 1 (`warn1`) wrap-up cue injected into reasoning at 60% of the thinking budget.
pub const THINK_WARN1_CUE: &str =
    "\n\n[Note: ~60% of reasoning budget reached; begin converging on a concrete solution.]\n";

/// Default Stage 2 (`warn2`) wrap-up cue injected into reasoning at 85% of the thinking budget.
pub const THINK_WARN2_CUE: &str = "\n\n[Note: ~85% of reasoning budget reached; conclude reasoning soon and output the final answer or tool call.]\n";

/// Soft thinking landing configuration carried on [`OutputConfig`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThinkBudgetConfig {
    /// Effective reasoning token budget (`>= 64`).
    pub budget: u32,
    /// Cap on Stage 1 (`warn1`) trigger threshold (default `32_768`).
    pub warn1_cap: u32,
    /// Pre-tokenized Stage 1 wrap-up cue (ordinary token IDs, no added/special tokens).
    pub warn1_ids: Vec<u32>,
    /// Pre-tokenized Stage 2 wrap-up cue (ordinary token IDs, no added/special tokens).
    pub warn2_ids: Vec<u32>,
    /// Optional single-token newline ID appended after `</think>` on Qwen4 Stage 3 close.
    pub newline_id: Option<u32>,
}

/// Progress of the two-stage soft thinking landing state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum ThinkStage {
    #[default]
    Open,
    Warn1Done,
    Warn2Done,
    Closed,
}

impl ThinkStage {
    /// Wire/header value for the highest stage reached (`None` when no stage has fired).
    pub const fn as_header_str(self) -> Option<&'static str> {
        match self {
            Self::Open => None,
            Self::Warn1Done => Some("warn1"),
            Self::Warn2Done => Some("warn2"),
            Self::Closed => Some("closed"),
        }
    }
}

/// Action returned by [`ThinkBudget::check`] when a reasoning threshold is crossed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkAction<'a> {
    None,
    /// Inject Stage 1 or Stage 2 wrap-up cue tokens inside the active reasoning channel.
    Cue(&'a [u32]),
    /// Force-close the active reasoning channel (Stage 3).
    Close,
}

/// Reusable two-stage soft thinking landing tracker embedded in family output machines.
#[derive(Clone, Debug)]
pub struct ThinkBudget {
    cfg: Option<ThinkBudgetConfig>,
    warn1_at: u64,
    warn2_at: u64,
    close_at: u64,
    stage: ThinkStage,
}

impl ThinkBudget {
    /// Create a tracker from an optional [`ThinkBudgetConfig`].
    pub fn new(cfg: Option<ThinkBudgetConfig>) -> Self {
        let (warn1_at, warn2_at, close_at) = match &cfg {
            Some(c) if c.budget > 0 => {
                let b = u64::from(c.budget);
                let w1 = (b * 60 / 100).min(u64::from(c.warn1_cap));
                let w2 = b * 85 / 100;
                (w1, w2, b)
            }
            _ => (0, 0, 0),
        };
        Self {
            cfg,
            warn1_at,
            warn2_at,
            close_at,
            stage: ThinkStage::Open,
        }
    }

    pub fn stage(&self) -> ThinkStage {
        self.stage
    }

    pub fn stage_str(&self) -> Option<&'static str> {
        self.stage.as_header_str()
    }

    pub fn is_closed(&self) -> bool {
        self.stage == ThinkStage::Closed
    }

    pub fn newline_id(&self) -> Option<u32> {
        self.cfg.as_ref().and_then(|c| c.newline_id)
    }

    /// Force-transition directly to [`ThinkStage::Closed`] (used by `trigger_early_close`).
    /// Returns `true` if the transition happened now (was not already closed).
    pub fn mark_closed(&mut self) -> bool {
        if self.stage == ThinkStage::Closed {
            return false;
        }
        self.stage = ThinkStage::Closed;
        true
    }

    /// Evaluate thresholds after a non-forced token brings total reasoning tokens to
    /// `reasoning_tokens` while still inside the thinking channel and with an empty force queue.
    pub fn check(&mut self, reasoning_tokens: u64) -> ThinkAction<'_> {
        let Some(cfg) = &self.cfg else {
            return ThinkAction::None;
        };
        if cfg.budget == 0 || self.stage == ThinkStage::Closed {
            return ThinkAction::None;
        }
        if reasoning_tokens >= self.close_at {
            self.stage = ThinkStage::Closed;
            return ThinkAction::Close;
        }
        if self.stage < ThinkStage::Warn2Done && reasoning_tokens >= self.warn2_at {
            self.stage = ThinkStage::Warn2Done;
            return if cfg.warn2_ids.is_empty() {
                ThinkAction::None
            } else {
                ThinkAction::Cue(&cfg.warn2_ids)
            };
        }
        if self.stage < ThinkStage::Warn1Done && reasoning_tokens >= self.warn1_at {
            self.stage = ThinkStage::Warn1Done;
            return if cfg.warn1_ids.is_empty() {
                ThinkAction::None
            } else {
                ThinkAction::Cue(&cfg.warn1_ids)
            };
        }
        ThinkAction::None
    }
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
    /// Optional two-stage soft thinking landing budget and pre-tokenized wrap-up cues.
    pub think_budget: Option<ThinkBudgetConfig>,
    /// Optional real-time reasoning loop-guard configuration (pre-tokenized cue + Qwen4 newline id).
    pub loop_guard: Option<LoopGuardConfig>,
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
            think_budget: None,
            loop_guard: None,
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
