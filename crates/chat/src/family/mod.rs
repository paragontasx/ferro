//! Chat behaviour per model family.
//!
//! Everything the `chat` crate does that depends on the served model sits behind [`ChatFamily`]:
//! the template kit (built-in template, tested digest, self-test), special tokens, reasoning
//! effort, caller-text marking, and the output machine with its tool grammar. A pack's
//! `config.json` `model_type` picks the family ([`for_model_type`]).

pub mod inkling2;
pub mod qwen4;
pub mod qwen4_tiktoken;

use std::borrow::Cow;
use std::sync::Arc;

use serde_json::{Map, Value};
use tokenizers::Tokenizer;

use crate::detok::ByteTable;
use crate::output::OutputConfig;
use crate::template::{ChatTemplate, TemplateError};
use crate::types::{
    ApiError, ChatRequest, Event, Finish, Next, Rendered, RequestEffort, Specials, TokenChannel,
};
use crate::vocab::VocabError;

pub use inkling2::Inkling2;
pub use qwen4::Qwen4;

/// The per-request output machine of a family: generated ids in, channel events out.
pub trait FamilyOutput: Send {
    /// Free, forced or over.
    fn next(&self) -> Next;
    /// One decided id; the events it makes ready.
    fn push(&mut self, id: u32) -> Vec<Event>;
    /// Flush and end with `why`.
    fn finish(&mut self, why: Finish) -> Vec<Event>;
    /// Generated tokens delivered (excludes the token that ended the turn).
    fn completion_tokens(&self) -> u64;
    /// Tokens generated while the reasoning channel was open.
    fn reasoning_tokens(&self) -> u64;
    /// Tokens forced by `tool_choice`.
    fn forced_tokens(&self) -> u64;
    /// How the turn ended, once it has.
    fn ended(&self) -> Option<Finish>;
    /// A tool call's markup was cut by the end of the turn.
    fn cut_tool_markup(&self) -> bool;
    /// A tool call's name was cut.
    fn cut_call_name(&self) -> bool;
    /// An id outside the defined vocabulary was generated.
    fn undefined_seen(&self) -> bool;
    /// Jump straight to Stage 3 thinking close when currently inside a reasoning channel.
    fn trigger_early_close(&mut self) {}
    /// Highest soft thinking landing stage reached so far (`"warn1"`, `"warn2"`, or `"closed"`).
    fn think_landing_stage(&self) -> Option<&'static str> {
        None
    }
    /// True when the in-engine reasoning loop-guard tripped during this turn.
    fn loop_guard_tripped(&self) -> bool {
        false
    }
    /// True when the output machine is currently inside a reasoning/thinking channel.
    fn in_thinking(&self) -> bool {
        false
    }
    /// Channel of the token most recently passed to [`Self::push`] (`None` when the output
    /// machine does not classify channels, e.g. raw `/v1/completions`).
    fn last_token_channel(&self) -> Option<TokenChannel> {
        None
    }
}

/// Model-family behaviour in the chat layer.
pub trait ChatFamily: Send + Sync + 'static {
    /// `config.json` `model_type` of this family's packs.
    fn model_type(&self) -> &'static str;

    /// Whether this family handles `model_type` (defaults to exact [`Self::model_type`] equality;
    /// families with text-only / alias `model_type` values may override).
    fn matches_model_type(&self, model_type: &str) -> bool {
        self.model_type() == model_type
    }

    /// The model's name in log lines (e.g. `Inkling 2`).
    fn display_name(&self) -> &'static str;

    /// The template used when a pack carries none (`None`: such a pack is refused).
    fn builtin_template(&self) -> Option<&'static str>;

    /// SHA-256 hex digest of the template this family was tested with (a different one is served with a warning).
    fn tested_template_sha256(&self) -> &'static str;

    /// Check that `tmpl` renders this family's fixed conversation to the exact expected prompt.
    fn self_test(&self, tmpl: &ChatTemplate) -> Result<(), TemplateError>;

    /// Tag, stop and masked-special ids, resolved by exact text from the tokenizer.
    fn specials(&self, tok: &Tokenizer, eos_ids: Vec<u32>) -> Result<Specials, VocabError>;

    /// A fresh output machine for one request.
    fn output(
        &self,
        specials: Arc<Specials>,
        table: Arc<ByteTable>,
        cfg: OutputConfig,
    ) -> Box<dyn FamilyOutput>;

    /// A fresh output machine for a validated chat request, receiving request-level metadata such
    /// as resolved reasoning effort. Families that do not need request metadata inherit [`Self::output`].
    fn output_for_request(
        &self,
        specials: Arc<Specials>,
        table: Arc<ByteTable>,
        cfg: OutputConfig,
        _req: &ChatRequest,
    ) -> Box<dyn FamilyOutput> {
        self.output(specials, table, cfg)
    }

    /// Additional top-level JSON request keys recognized by this family's [`Self::request_effort`]
    /// so request validation does not report them as ignored.
    fn extra_known_top_level_keys(&self) -> &'static [&'static str] {
        &[]
    }

    /// The template text compiled for a pack whose template is `raw`. The digest checked against
    /// [`Self::tested_template_sha256`] is always that of `raw`.
    fn prepare_template_source<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        Cow::Borrowed(raw)
    }

    /// `ensure_ascii` of a `tojson` call that does not pass it (transformers' default is `false`).
    fn tojson_ensure_ascii_default(&self) -> bool {
        false
    }

    /// A 400 naming the first field of `messages` (as the caller sent them) this family's
    /// renderer cannot keep apart from its control tokens.
    fn check_messages(&self, messages: &[Value]) -> Result<(), ApiError>;

    /// The request's effort settings, from its top level and its `chat_template_kwargs`; a key of
    /// `chat_template_kwargs` the family does not read is pushed to `ignored`.
    fn request_effort(
        &self,
        obj: &Map<String, Value>,
        ignored: &mut Vec<String>,
    ) -> Result<RequestEffort, ApiError>;

    /// Render a validated request with every caller string marked.
    fn render(&self, tmpl: &ChatTemplate, req: &ChatRequest) -> Result<Rendered, ApiError>;

    /// Whether this family accepts OpenAI `image_url` content parts with `data:` URLs.
    fn supports_images(&self) -> bool {
        false
    }
}

/// Every family this build serves, in dispatch order.
pub static FAMILIES: &[&dyn ChatFamily] = &[&Inkling2, &Qwen4];

/// The family whose packs have `model_type`, if this build serves it.
pub fn for_model_type(model_type: &str) -> Option<&'static dyn ChatFamily> {
    FAMILIES
        .iter()
        .copied()
        .find(|f| f.matches_model_type(model_type))
}
