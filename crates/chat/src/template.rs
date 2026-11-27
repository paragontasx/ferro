//! Chat template compiler and renderer on `minijinja`.
//!
//! Configured to match transformers' Jinja2 chat-template environment:
//! - `trim_blocks(true)`, `lstrip_blocks(true)`, `AutoEscape::None`
//! - `UndefinedBehavior::Chainable`
//! - `minijinja_contrib::pycompat::unknown_method_callback`
//! - `set_debug(true)` so errors carry line and byte range (column) in both debug and release builds
//! - Custom `tojson` filter backed by [`crate::pyjson::dumps_mj`] (with optional sentinel wrap for
//!   caller-text marking)
//! - Custom Python-compatible formatter (`True`, `False`, `None`, Python float `str`, [`BigInt`])
//! - Explicit `serde_json::Value` → `minijinja::Value` conversion to preserve caller key order and
//!   arbitrary-precision numbers (working around `serde_json/arbitrary_precision` serialization).

use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::path::Path;

use minijinja::value::{Kwargs, Value as MjValue, ValueKind};
use minijinja::{AutoEscape, Environment, ErrorKind, Output, State, UndefinedBehavior};
use serde_json::{Map, Value as JsonValue};
use sha2::{Digest, Sha256};

use crate::family::{ChatFamily, Inkling2};
use crate::pyjson::{self, BigInt};
use crate::types::ApiError;

/// Inkling 2's template constants, re-exported here.
pub use crate::family::inkling2::{
    BUILTIN_INKLING2_TEMPLATE, SELF_TEST_EXPECTED, TESTED_INKLING2_SHA256,
};

const TEMPLATE_NAME: &str = "chat_template";

/// Template steps one render may execute (minijinja's fuel). Bounding fuel keeps pathological
/// template renders fast and bounded while leaving a wide margin for long multi-turn agent
/// conversations.
pub const RENDER_FUEL: u64 = 160_000_000;

/// Bytes one render may print, and bytes `tojson` may print in one render.
pub const MAX_RENDER_BYTES: usize = 128 << 20;

thread_local! {
    /// Optional `(open, close)` sentinels wrapped around `tojson` filter output during a single
    /// `render_json_with_tojson_wrap` call (used by T4 `marks.rs`).
    static TOJSON_WRAP: RefCell<Option<(String, String)>> = const { RefCell::new(None) };
    /// Bytes `tojson` printed in the current render (S1).
    static TOJSON_BYTES: Cell<usize> = const { Cell::new(0) };
    /// The current render stopped on [`MAX_RENDER_BYTES`] inside `tojson` (S1).
    static TOJSON_OVER: Cell<bool> = const { Cell::new(false) };
}

struct TojsonWrapGuard {
    prev: Option<(String, String)>,
}

impl TojsonWrapGuard {
    fn push(open: &str, close: &str) -> Self {
        let prev = TOJSON_WRAP.with(|cell| {
            cell.borrow_mut()
                .replace((open.to_owned(), close.to_owned()))
        });
        Self { prev }
    }
}

impl Drop for TojsonWrapGuard {
    fn drop(&mut self) {
        TOJSON_WRAP.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

/// Where a loaded [`ChatTemplate`] came from (§7.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateOrigin {
    ChatTemplateJinja,
    TokenizerConfig,
    Builtin,
    Custom,
}

/// Errors returned while loading, compiling, self-testing, or rendering a chat template.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TemplateError {
    #[error("failed to read chat template: {0}")]
    Io(String),

    #[error("template compile error at line {}, column {}: {message}", .line.unwrap_or(0), .column.unwrap_or(0))]
    Compile {
        message: String,
        line: Option<usize>,
        column: Option<usize>,
    },

    #[error("template render error at line {}, column {}: {message}", .line.unwrap_or(0), .column.unwrap_or(0))]
    Render {
        message: String,
        line: Option<usize>,
        column: Option<usize>,
    },

    #[error("chat template failed its self-test: {detail}")]
    SelfTestFailed { detail: String },

    /// The render ran past [`RENDER_FUEL`] or [`MAX_RENDER_BYTES`] (S1).
    #[error("{0}")]
    TooLarge(String),
}

impl TemplateError {
    /// 1-based line number of a compile or render error, when reported by `minijinja`.
    pub fn line(&self) -> Option<usize> {
        match self {
            TemplateError::Compile { line, .. } | TemplateError::Render { line, .. } => *line,
            TemplateError::Io(_)
            | TemplateError::SelfTestFailed { .. }
            | TemplateError::TooLarge(_) => None,
        }
    }

    /// 1-based column number (character offset within the line) of a compile or render error.
    pub fn column(&self) -> Option<usize> {
        match self {
            TemplateError::Compile { column, .. } | TemplateError::Render { column, .. } => *column,
            TemplateError::Io(_)
            | TemplateError::SelfTestFailed { .. }
            | TemplateError::TooLarge(_) => None,
        }
    }

    /// Convert into an HTTP 400: `template_error` carrying line and column (§6.6), or
    /// `context_length_exceeded` for a render past the bounds (S1).
    pub fn into_api_error(self) -> ApiError {
        match self {
            TemplateError::TooLarge(m) => ApiError::render_too_large(m),
            other => ApiError::template_error(other.to_string()),
        }
    }
}

/// Compiled chat template ready for repeated thread-safe rendering.
pub struct ChatTemplate {
    env: Environment<'static>,
    source: String,
    sha256: String,
    origin: TemplateOrigin,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("origin", &self.origin)
            .field("sha256", &self.sha256)
            .field("source_len", &self.source.len())
            .finish()
    }
}

impl ChatTemplate {
    /// Compile an arbitrary Jinja chat template source string with Inkling 2 / transformers settings.
    pub fn compile(source: &str) -> Result<Self, TemplateError> {
        Self::compile_with_origin(source, TemplateOrigin::Custom)
    }

    /// Compile `source` as `family` compiles a pack's template: the family's source preparation
    /// ([`ChatFamily::prepare_template_source`]) and `tojson` default. The digest is that of
    /// `source` as given.
    pub fn compile_for_family(
        source: &str,
        family: &dyn ChatFamily,
    ) -> Result<Self, TemplateError> {
        Self::compile_inner(source, family, TemplateOrigin::Custom)
    }

    /// Compile the built-in Inkling 2 chat template (`fixtures/chat/inkling2_chat_template.jinja`).
    pub fn builtin() -> Self {
        Self::compile_with_origin(BUILTIN_INKLING2_TEMPLATE, TemplateOrigin::Builtin)
            .expect("built-in Inkling 2 chat template must compile")
    }

    /// Load an Inkling 2 pack's chat template ([`Self::load_for_family`] with [`Inkling2`]).
    pub fn load_from_dir(dir: &Path) -> Result<Self, TemplateError> {
        Self::load_for_family(dir, &Inkling2)
    }

    /// Load the chat template from a pack directory of `family`:
    /// 1. `<dir>/chat_template.jinja`
    /// 2. `chat_template` string inside `<dir>/tokenizer_config.json`
    /// 3. The family's built-in copy, logged as a fallback (a family without one refuses the pack)
    ///
    /// Logs the template SHA-256 (and warns if it differs from the family's tested template), then
    /// runs the family's self-test and refuses the pack if it fails.
    pub fn load_for_family(dir: &Path, family: &dyn ChatFamily) -> Result<Self, TemplateError> {
        let jinja_path = dir.join("chat_template.jinja");
        let (source, origin) = match std::fs::read_to_string(&jinja_path) {
            Ok(s) => (s, TemplateOrigin::ChatTemplateJinja),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let tok_cfg_path = dir.join("tokenizer_config.json");
                let from_tok_cfg = match std::fs::read_to_string(&tok_cfg_path) {
                    Ok(raw) => {
                        let parsed: JsonValue = serde_json::from_str(&raw).map_err(|err| {
                            TemplateError::Io(format!(
                                "invalid tokenizer_config.json at {}: {err}",
                                tok_cfg_path.display()
                            ))
                        })?;
                        parsed
                            .get("chat_template")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
                    Err(err) => {
                        return Err(TemplateError::Io(format!(
                            "{}: {err}",
                            tok_cfg_path.display()
                        )));
                    }
                };
                match (from_tok_cfg, family.builtin_template()) {
                    (Some(s), _) => (s, TemplateOrigin::TokenizerConfig),
                    (None, Some(b)) => (b.to_owned(), TemplateOrigin::Builtin),
                    (None, None) => {
                        return Err(TemplateError::Io(format!(
                            "{}: no chat template in the pack, and {} has no built-in one",
                            jinja_path.display(),
                            family.model_type()
                        )));
                    }
                }
            }
            Err(e) => {
                return Err(TemplateError::Io(format!("{}: {e}", jinja_path.display())));
            }
        };

        let tmpl = Self::compile_inner(&source, family, origin)?;
        match origin {
            TemplateOrigin::ChatTemplateJinja => {
                eprintln!(
                    "hivengine: chat template loaded from chat_template.jinja (sha256={})",
                    tmpl.sha256
                );
            }
            TemplateOrigin::TokenizerConfig => {
                eprintln!(
                    "hivengine: chat template loaded from tokenizer_config.json (sha256={})",
                    tmpl.sha256
                );
            }
            TemplateOrigin::Builtin => {
                eprintln!(
                    "hivengine: chat template missing in pack; using built-in {} template (sha256={})",
                    family.model_type(),
                    tmpl.sha256
                );
            }
            TemplateOrigin::Custom => {}
        }
        if tmpl.sha256 != family.tested_template_sha256() {
            eprintln!(
                "hivengine: warning: chat template sha256 {} differs from tested {} template {}",
                tmpl.sha256,
                family.display_name(),
                family.tested_template_sha256()
            );
        }

        family.self_test(&tmpl)?;
        Ok(tmpl)
    }

    fn compile_with_origin(source: &str, origin: TemplateOrigin) -> Result<Self, TemplateError> {
        Self::compile_inner(source, &Inkling2, origin)
    }

    /// Compile `family.prepare_template_source(raw)`; the digest is that of `raw`.
    fn compile_inner(
        raw: &str,
        family: &dyn ChatFamily,
        origin: TemplateOrigin,
    ) -> Result<Self, TemplateError> {
        let prepared = family.prepare_template_source(raw);
        let ascii_default = family.tojson_ensure_ascii_default();
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.set_undefined_behavior(UndefinedBehavior::Chainable);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_debug(true);
        env.set_formatter(py_formatter);
        env.add_filter("tojson", move |value: MjValue, kwargs: Kwargs| {
            tojson_filter(value, kwargs, ascii_default)
        });
        env.add_function("raise_exception", raise_exception);
        env.set_fuel(Some(RENDER_FUEL));

        let owned_source = prepared.into_owned();
        env.add_template_owned(TEMPLATE_NAME, owned_source.clone())
            .map_err(|err| map_mj_error(&owned_source, &err, true))?;

        let sha256 = sha256_hex(raw.as_bytes());
        Ok(Self {
            env,
            source: owned_source,
            sha256,
            origin,
        })
    }

    /// The same template with another instruction bound (`None`: unbounded). For tests and
    /// measurements; the server always renders with [`RENDER_FUEL`].
    pub fn with_fuel(mut self, fuel: Option<u64>) -> Self {
        self.env.set_fuel(fuel);
        self
    }

    /// SHA-256 hex digest of the template source bytes.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// True if this template's SHA-256 matches the tested Inkling 2 template fixture.
    pub fn is_tested_sha256(&self) -> bool {
        self.sha256 == TESTED_INKLING2_SHA256
    }

    /// Where the template source came from.
    pub fn origin(&self) -> TemplateOrigin {
        self.origin
    }

    /// Jinja template source text as compiled (after the family's preparation).
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Verify that the compiled template renders Inkling 2's self-test conversation to the exact
    /// expected prompt string.
    pub fn self_test(&self) -> Result<(), TemplateError> {
        Inkling2.self_test(self)
    }

    /// Render the template from JSON values (§7.2):
    /// - `messages`: JSON array of message objects
    /// - `tools`: optional JSON array of tools (omitted from context when `None`, `null`, or empty)
    /// - `extra`: optional map of extra template kwargs merged last into the context
    /// - `add_generation_prompt`: boolean passed to the template
    pub fn render_json(
        &self,
        messages: &JsonValue,
        tools: Option<&JsonValue>,
        extra: Option<&Map<String, JsonValue>>,
        add_generation_prompt: bool,
    ) -> Result<String, TemplateError> {
        let ctx = build_context(messages, tools, extra, add_generation_prompt);
        let tmpl = self
            .env
            .get_template(TEMPLATE_NAME)
            .map_err(|err| map_mj_error(&self.source, &err, false))?;
        TOJSON_BYTES.with(|c| c.set(0));
        TOJSON_OVER.with(|c| c.set(false));
        let out = tmpl.render(ctx).map_err(|err| {
            if TOJSON_OVER.with(Cell::get) {
                TemplateError::TooLarge(too_large_bytes())
            } else {
                map_mj_error(&self.source, &err, false)
            }
        })?;
        if out.len() > MAX_RENDER_BYTES {
            return Err(TemplateError::TooLarge(too_large_bytes()));
        }
        Ok(out)
    }

    /// The text this template's engine prints for `value` (`{{ value }}`, with the same formatter
    /// and value conversion as a render).
    pub fn display_value(&self, value: &JsonValue) -> Result<String, TemplateError> {
        const SRC: &str = "{{ v }}";
        let ctx: MjValue = [(MjValue::from("v"), json_to_mj(value))]
            .into_iter()
            .collect();
        self.env
            .render_str(SRC, ctx)
            .map_err(|err| map_mj_error(SRC, &err, false))
    }

    /// Render the template just like [`Self::render_json`], wrapping every `tojson` filter output
    /// in `(open_sentinel, close_sentinel)` on the current thread so caller-text marking can
    /// identify caller-authored bytes produced through `tojson` without modifying the template.
    pub fn render_json_with_tojson_wrap(
        &self,
        messages: &JsonValue,
        tools: Option<&JsonValue>,
        extra: Option<&Map<String, JsonValue>>,
        add_generation_prompt: bool,
        open_sentinel: &str,
        close_sentinel: &str,
    ) -> Result<String, TemplateError> {
        let _guard = TojsonWrapGuard::push(open_sentinel, close_sentinel);
        self.render_json(messages, tools, extra, add_generation_prompt)
    }
}

/// Convert a `serde_json::Value` (with `preserve_order` + `arbitrary_precision`) into a
/// `minijinja::Value`, preserving caller object key order, distinguishing integers from floats,
/// and keeping arbitrary-precision integer spellings intact.
pub fn json_to_mj(val: &JsonValue) -> MjValue {
    match val {
        JsonValue::Null => MjValue::from(()),
        JsonValue::Bool(b) => MjValue::from(*b),
        JsonValue::Number(n) => {
            let raw = n.as_str();
            if pyjson::is_json_int_spelling(raw) {
                let canon = pyjson::canonical_json_int(raw);
                if let Ok(i) = canon.parse::<i64>() {
                    MjValue::from(i)
                } else if let Ok(u) = canon.parse::<u64>() {
                    MjValue::from(u)
                } else if let Ok(i) = canon.parse::<i128>() {
                    MjValue::from(i)
                } else if let Ok(u) = canon.parse::<u128>() {
                    MjValue::from(u)
                } else {
                    MjValue::from_object(BigInt::new(canon.to_owned()))
                }
            } else if let Ok(f) = raw.parse::<f64>() {
                MjValue::from(f)
            } else {
                MjValue::from(raw)
            }
        }
        JsonValue::String(s) => MjValue::from(s.as_str()),
        JsonValue::Array(arr) => arr.iter().map(json_to_mj).collect(),
        JsonValue::Object(map) => map
            .iter()
            .map(|(k, v)| (MjValue::from(k.as_str()), json_to_mj(v)))
            .collect(),
    }
}

fn build_context(
    messages: &JsonValue,
    tools: Option<&JsonValue>,
    extra: Option<&Map<String, JsonValue>>,
    add_generation_prompt: bool,
) -> MjValue {
    let mut entries: Vec<(MjValue, MjValue)> =
        Vec::with_capacity(2 + usize::from(tools.is_some()) + extra.map_or(0, Map::len));
    entries.push((MjValue::from("messages"), json_to_mj(messages)));

    if let Some(t) = tools {
        let non_empty = match t {
            JsonValue::Null => false,
            JsonValue::Array(arr) => !arr.is_empty(),
            _ => true,
        };
        if non_empty {
            entries.push((MjValue::from("tools"), json_to_mj(t)));
        }
    }

    entries.push((
        MjValue::from("add_generation_prompt"),
        MjValue::from(add_generation_prompt),
    ));

    if let Some(extra_map) = extra {
        for (k, v) in extra_map {
            let key = MjValue::from(k.as_str());
            let val = json_to_mj(v);
            if let Some(existing) = entries.iter_mut().find(|(ek, _)| *ek == key) {
                existing.1 = val;
            } else {
                entries.push((key, val));
            }
        }
    }

    entries.into_iter().collect()
}

fn too_large_bytes() -> String {
    format!(
        "the conversation renders to more than {} MiB of prompt text",
        MAX_RENDER_BYTES >> 20
    )
}

/// transformers' `raise_exception(message)`: the render stops with the template's message.
fn raise_exception(message: String) -> Result<MjValue, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, message))
}

/// transformers' `tojson(x, ensure_ascii, indent=None, separators, sort_keys)`. `ascii_default` is
/// the family's default for `ensure_ascii` (`false` for Inkling 2 / transformers).
fn tojson_filter(
    value: MjValue,
    kwargs: Kwargs,
    ascii_default: bool,
) -> Result<String, minijinja::Error> {
    let ensure_ascii: bool = kwargs
        .get::<Option<bool>>("ensure_ascii")?
        .unwrap_or(ascii_default);
    let sort_keys: bool = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let mut opts = pyjson::DumpOpts {
        ensure_ascii,
        sort_keys,
        ..pyjson::DumpOpts::default()
    };
    if let Some(seps) = kwargs.get::<Option<MjValue>>("separators")?
        && !seps.is_none()
    {
        let pair: Vec<String> = seps
            .try_iter()?
            .map(|v| v.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .filter(|p| p.len() == 2)
            .ok_or_else(|| {
                minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    "tojson separators must be a pair of strings",
                )
            })?;
        opts.item_sep.clone_from(&pair[0]);
        opts.key_sep.clone_from(&pair[1]);
    }
    if let Some(indent) = kwargs.get::<Option<MjValue>>("indent")?
        && !indent.is_none()
    {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "tojson indent is not supported",
        ));
    }
    let dumped = pyjson::dumps_mj_with(&value, &opts);
    let total = TOJSON_BYTES.with(|c| {
        let t = c.get().saturating_add(dumped.len());
        c.set(t);
        t
    });
    if total > MAX_RENDER_BYTES {
        TOJSON_OVER.with(|c| c.set(true));
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            too_large_bytes(),
        ));
    }
    Ok(TOJSON_WRAP.with(|cell| {
        if let Some((open, close)) = cell.borrow().as_ref() {
            let mut wrapped = String::with_capacity(open.len() + dumped.len() + close.len());
            wrapped.push_str(open);
            wrapped.push_str(&dumped);
            wrapped.push_str(close);
            wrapped
        } else {
            dumped
        }
    }))
}

fn py_formatter(out: &mut Output, _state: &State, value: &MjValue) -> Result<(), minijinja::Error> {
    if value.is_undefined() {
        return Ok(());
    }
    if value.is_none() {
        return out.write_str("None").map_err(minijinja::Error::from);
    }
    if let Some(big) = value.downcast_object_ref::<BigInt>() {
        return out.write_str(big.as_str()).map_err(minijinja::Error::from);
    }
    match value.kind() {
        ValueKind::Bool => {
            let s = if value.is_true() { "True" } else { "False" };
            out.write_str(s).map_err(minijinja::Error::from)
        }
        ValueKind::Number if !value.is_integer() => {
            if let Ok(f) = f64::try_from(value.clone()) {
                out.write_str(&pyjson::format_py_float_str(f))
                    .map_err(minijinja::Error::from)
            } else {
                write!(out, "{value}").map_err(minijinja::Error::from)
            }
        }
        _ => write!(out, "{value}").map_err(minijinja::Error::from),
    }
}

fn map_mj_error(source: &str, err: &minijinja::Error, is_compile: bool) -> TemplateError {
    if err.kind() == ErrorKind::OutOfFuel {
        return TemplateError::TooLarge(format!(
            "the conversation is too large to render: the template ran past its bound of {RENDER_FUEL} steps"
        ));
    }
    let range = err.range();
    let (line, column) = locate_error(source, err.line(), range);
    let message = err.to_string();
    if is_compile {
        TemplateError::Compile {
            message,
            line,
            column,
        }
    } else {
        TemplateError::Render {
            message,
            line,
            column,
        }
    }
}

fn locate_error(
    source: &str,
    reported_line: Option<usize>,
    range: Option<std::ops::Range<usize>>,
) -> (Option<usize>, Option<usize>) {
    if let Some(r) = range {
        let start = r.start.min(source.len());
        // Ensure we slice on a valid UTF-8 char boundary.
        let mut idx = start;
        while idx > 0 && !source.is_char_boundary(idx) {
            idx -= 1;
        }
        let prefix = &source[..idx];
        let computed_line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
        let line_start = prefix.rfind('\n').map_or(0, |pos| pos + 1);
        let col = prefix[line_start..].chars().count() + 1;
        (reported_line.or(Some(computed_line)), Some(col))
    } else {
        (reported_line, reported_line.map(|_| 1))
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}
