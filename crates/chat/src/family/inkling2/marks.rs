//! Caller-text marking for Inkling 2's template.
//!
//! Text a caller wrote is never read as a control token:
//! - The template prints a caller string in two ways: **raw** (`content`, a text part's `text`,
//!   `reasoning_content`, an assistant's or a tool's `name`, a call's `function.name` in the call's
//!   header) and **through `tojson`** (tool definitions, a call's `function.name` again, its argument
//!   keys and values). Raw strings are replaced by marks (private-use runs carrying an index; equal
//!   texts get equal marks, so the template's `==` still holds). Strings printed only through
//!   `tojson` are left as they are: the template sorts them (`dictsort`, `sort_keys`), and a mark
//!   would sort differently. Every `tojson` output is wrapped in two more sentinels and becomes
//!   caller text whole; a mark inside it (a call's name) expands to its text JSON-escaped, exactly
//!   as `json.dumps` writes it.
//! - The template sees only the keys it reads: `role`, `content`, `reasoning_content`, `name`,
//!   `tool_call_id`, `tool_calls` (`id`, `function.name`, `function.arguments`); in a part `type`
//!   and `text`. A shape outside these is a 400 naming the field.
//! - Server side, before the template: `developer` is `system` and `function` is `tool`; an
//!   assistant's `reasoning` stands in for a missing `reasoning_content`; a call's `arguments` given
//!   as a JSON string is parsed (not an object: 400). No message is dropped.
//! - Media parts: live requests accept OpenAI `image_url` parts with `data:` URLs in `user` and
//!   `tool` messages (`http(s)` URLs and other media types are 400 by name); the template sees only
//!   `{"type": "image_url"}` and emits one `<|unused_200054|>` placeholder per image. The oracle
//!   tests render `image`/`input_image`/`image_url` through [`render_marked_json`].

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use serde_json::{Map, Value};

use crate::pyjson;
use crate::template::ChatTemplate;
use crate::types::{ApiError, ChatRequest, Rendered, ToolChoice};

/// Part types the template prints as fixed image tags.
const IMAGE_TYPES: &[&str] = &["image", "input_image", "image_url"];

/// Part types the template prints as text.
const TEXT_TYPES: &[&str] = &["text", "input_text"];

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

fn collect(v: &Value, used: &mut HashSet<u32>) {
    match v {
        Value::String(s) => used.extend(s.chars().map(|c| c as u32).filter(|&c| is_pua(c))),
        Value::Array(a) => a.iter().for_each(|x| collect(x, used)),
        Value::Object(m) => {
            for (k, x) in m {
                used.extend(k.chars().map(|c| c as u32).filter(|&c| is_pua(c)));
                collect(x, used);
            }
        }
        _ => {}
    }
}

/// Four private-use code points that occur nowhere in the template or the input.
fn pick_sentinels(source: &str, values: &[&Value]) -> Result<Sentinels, ApiError> {
    let mut used: HashSet<u32> = source
        .chars()
        .map(|c| c as u32)
        .filter(|&c| is_pua(c))
        .collect();
    for v in values {
        collect(v, &mut used);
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

struct Table {
    s: Sentinels,
    index: HashMap<String, usize>,
    texts: Vec<String>,
}

impl Table {
    fn new(s: Sentinels) -> Self {
        Self {
            s,
            index: HashMap::new(),
            texts: Vec::new(),
        }
    }

    /// The mark of `text` (`""` for an empty text: the template's truth tests stay the same).
    fn mark(&mut self, text: &str) -> Value {
        if text.is_empty() {
            return Value::String(String::new());
        }
        let i = match self.index.get(text) {
            Some(&i) => i,
            None => {
                self.texts.push(text.to_owned());
                self.index.insert(text.to_owned(), self.texts.len() - 1);
                self.texts.len() - 1
            }
        };
        Value::String(format!("{}{i}{}", self.s.mark_open, self.s.mark_close))
    }

    fn is_mark(&self, s: &str) -> bool {
        s.strip_prefix(self.s.mark_open)
            .and_then(|r| r.strip_suffix(self.s.mark_close))
            .and_then(|d| d.parse::<usize>().ok())
            .is_some_and(|i| i < self.texts.len())
    }
}

fn bad(path: &str, what: &str) -> ApiError {
    ApiError::invalid_value(path, format!("{path} {what}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MediaMode {
    /// Live API requests (EI-D13): OpenAI `image_url` parts with `data:` URLs in `user`/`tool`.
    Request,
    /// Template oracle fixtures: accepts `image`, `input_image`, `image_url` without URL checks.
    Oracle,
}

/// Builds the template's view of the messages.
struct Marker<'a> {
    table: &'a mut Table,
    media: MediaMode,
}

impl Marker<'_> {
    fn string(&mut self, v: &Value, path: &str) -> Result<Value, ApiError> {
        match v {
            Value::String(s) => Ok(self.table.mark(s)),
            _ => Err(bad(path, "must be a string")),
        }
    }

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
            let c = self.content(c, role, &format!("{path}.content"))?;
            out.insert("content".to_owned(), c);
        }
        if matches!(role, "assistant" | "tool") {
            match obj.get("name") {
                None | Some(Value::Null) => {}
                Some(v) => {
                    let m = self.string(v, &format!("{path}.name"))?;
                    out.insert("name".to_owned(), m);
                }
            }
        }
        if role == "tool" {
            match obj.get("tool_call_id") {
                None | Some(Value::Null) => {}
                Some(v) => {
                    let m = self.string(v, &format!("{path}.tool_call_id"))?;
                    out.insert("tool_call_id".to_owned(), m);
                }
            }
        }
        if role == "assistant" {
            let reasoning = match obj.get("reasoning_content") {
                Some(Value::String(s)) => Some(s.as_str()),
                None | Some(Value::Null) => obj.get("reasoning").and_then(Value::as_str),
                Some(_) => None,
            };
            if let Some(r) = reasoning {
                out.insert("reasoning_content".to_owned(), self.table.mark(r));
            }
            match obj.get("tool_calls") {
                None | Some(Value::Null) => {}
                Some(Value::Array(calls)) => {
                    let mut marked = Vec::with_capacity(calls.len());
                    for (j, c) in calls.iter().enumerate() {
                        marked.push(self.call(c, &format!("{path}.tool_calls[{j}]"))?);
                    }
                    out.insert("tool_calls".to_owned(), Value::Array(marked));
                }
                Some(_) => return Err(bad(&format!("{path}.tool_calls"), "must be an array")),
            }
        }
        Ok(Value::Object(out))
    }

    fn content(&mut self, c: &Value, role: &str, path: &str) -> Result<Value, ApiError> {
        match c {
            Value::Null => Ok(Value::Null),
            Value::String(s) => Ok(self.table.mark(s)),
            Value::Array(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                for (i, p) in parts.iter().enumerate() {
                    out.push(self.part(p, role, &format!("{path}[{i}]"))?);
                }
                Ok(Value::Array(out))
            }
            _ => Err(bad(
                path,
                "must be a string, an array of content parts, or null",
            )),
        }
    }

    fn part(&mut self, p: &Value, role: &str, path: &str) -> Result<Value, ApiError> {
        let obj = match p {
            Value::String(s) => return Ok(self.table.mark(s)),
            Value::Object(o) => o,
            _ => return Err(bad(path, "must be a string or an object")),
        };
        let ty = match obj.get("type") {
            None => None,
            Some(Value::String(t)) => Some(t.as_str()),
            Some(_) => return Err(bad(&format!("{path}.type"), "must be a string")),
        };
        let mut out = Map::new();
        match ty {
            None | Some("text" | "input_text") => {
                if let Some(t) = ty {
                    out.insert("type".to_owned(), Value::String(t.to_owned()));
                }
                match obj.get("text") {
                    Some(Value::String(s)) => {
                        out.insert("text".to_owned(), self.table.mark(s));
                    }
                    None | Some(Value::Null) => {}
                    Some(_) => return Err(bad(&format!("{path}.text"), "must be a string")),
                }
            }
            Some(t) if IMAGE_TYPES.contains(&t) => {
                if self.media == MediaMode::Request {
                    if t != "image_url" {
                        return Err(ApiError::unsupported_content(
                            path,
                            format!(
                                "{path}: unsupported content part type `{t}`; use `image_url` with a data: URL"
                            ),
                        ));
                    }
                    if !matches!(role, "user" | "tool") {
                        return Err(bad(
                            path,
                            "is an image: images are accepted in user and tool messages only",
                        ));
                    }
                    check_image_url(obj, path)?;
                } else if !matches!(role, "user" | "tool") {
                    return Err(bad(
                        path,
                        "is an image: images are accepted in user and tool messages only",
                    ));
                }
                out.insert("type".to_owned(), Value::String(t.to_owned()));
            }
            Some(t) => {
                return Err(ApiError::unsupported_content(
                    path,
                    format!(
                        "{path}: unsupported content part type `{t}`; accepted: {}, image_url",
                        TEXT_TYPES.join(", ")
                    ),
                ));
            }
        }
        Ok(Value::Object(out))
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
            .ok_or_else(|| bad(&format!("{path}.function.name"), "is required"))?;
        fout.insert(
            "name".to_owned(),
            self.string(name, &format!("{path}.function.name"))?,
        );
        let ap = format!("{path}.function.arguments");
        match f.get("arguments") {
            None | Some(Value::Null) => {}
            Some(Value::Object(m)) => {
                fout.insert("arguments".to_owned(), Value::Object(m.clone()));
            }
            Some(Value::String(s)) if s.trim().is_empty() => {}
            Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                Ok(Value::Object(m)) => {
                    fout.insert("arguments".to_owned(), Value::Object(m));
                }
                _ => return Err(bad(&ap, "must be a JSON object (or a string holding one)")),
            },
            Some(_) => return Err(bad(&ap, "must be a JSON object (or a string holding one)")),
        }
        let mut out = Map::new();
        match obj.get("id") {
            None | Some(Value::Null) => {}
            Some(v) => {
                out.insert("id".to_owned(), self.string(v, &format!("{path}.id"))?);
            }
        }
        out.insert("function".to_owned(), Value::Object(fout));
        Ok(Value::Object(out))
    }
}

/// Every string leaf of the marked messages that is neither a mark, empty, a role or part type,
/// nor inside a call's `arguments` (printed only through `tojson`): must be none.
fn unmarked_leaves(messages: &Value, table: &Table) -> Vec<String> {
    fn walk(v: &Value, path: &str, table: &Table, out: &mut Vec<String>) {
        match v {
            Value::String(s) => {
                if !s.is_empty() && !table.is_mark(s) {
                    out.push(path.to_owned());
                }
            }
            Value::Array(a) => {
                for (i, x) in a.iter().enumerate() {
                    walk(x, &format!("{path}[{i}]"), table, out);
                }
            }
            Value::Object(m) => {
                for (k, x) in m {
                    if matches!(k.as_str(), "role" | "type" | "arguments") {
                        continue;
                    }
                    walk(x, &format!("{path}.{k}"), table, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(messages, "messages", table, &mut out);
    out
}

/// Validate an OpenAI `image_url` content part against EI-D13 (`data:` URLs only, never echoing
/// URL bytes in error messages).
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
    let lower_prefix = |pfx: &str| {
        url.len() >= pfx.len()
            && url.is_char_boundary(pfx.len())
            && url[..pfx.len()].eq_ignore_ascii_case(pfx)
    };
    if lower_prefix("http://") || lower_prefix("https://") {
        return Err(bad(
            &url_path,
            "uses http(s): network image URLs are not supported; pass a data: URL (PNG, JPEG, or WebP)",
        ));
    }
    if !lower_prefix("data:") {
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

fn mark_messages(
    messages: &[Value],
    table: &mut Table,
    media: MediaMode,
) -> Result<Vec<Value>, ApiError> {
    let mut m = Marker { table, media };
    messages
        .iter()
        .enumerate()
        .map(|(i, msg)| m.message(msg, &format!("messages[{i}]")))
        .collect()
}

/// Validate the caller's messages with no render: a 400 naming the first field that cannot be
/// rendered with its text kept as text.
pub fn check_messages(messages: &[Value]) -> Result<(), ApiError> {
    let mut table = Table::new(Sentinels {
        mark_open: '\u{E000}',
        mark_close: '\u{E001}',
        tojson_open: '\u{E002}',
        tojson_close: '\u{E003}',
    });
    mark_messages(messages, &mut table, MediaMode::Request).map(|_| ())
}

fn render_with(
    template: &ChatTemplate,
    messages: &[Value],
    tools: Option<&Value>,
    extra: Option<&Map<String, Value>>,
    media: MediaMode,
) -> Result<Rendered, ApiError> {
    let all = Value::Array(messages.to_vec());
    let mut scanned = vec![&all];
    if let Some(t) = tools {
        scanned.push(t);
    }
    let extra_v = extra.map(|e| Value::Object(e.clone()));
    if let Some(e) = &extra_v {
        scanned.push(e);
    }
    let s = pick_sentinels(template.source(), &scanned)?;
    let mut table = Table::new(s);
    let marked = Value::Array(mark_messages(messages, &mut table, media)?);
    if let Some(path) = unmarked_leaves(&marked, &table).into_iter().next() {
        return Err(bad(
            &path,
            "cannot be rendered with its text kept apart from the control tokens",
        ));
    }
    let mut open = [0u8; 4];
    let mut close = [0u8; 4];
    let raw = template
        .render_json_with_tojson_wrap(
            &marked,
            tools,
            extra,
            false,
            s.tojson_open.encode_utf8(&mut open),
            s.tojson_close.encode_utf8(&mut close),
        )
        .map_err(|e| e.into_api_error())?;
    Ok(expand(&raw, &table))
}

/// Render a validated request: the caller's messages marked, the server's tool list (none for
/// `tool_choice: "none"`), the resolved effort. No generation prompt.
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
    let extra = (!extra.is_empty()).then_some(&extra);
    render_with(
        template,
        &req.messages,
        tools.as_ref(),
        extra,
        MediaMode::Request,
    )
}

/// Render template inputs as given (the oracle's conversations), media parts accepted, with the
/// same marking as a request. `tools` and `extra` come from the server or a test, never a caller.
pub fn render_marked_json(
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    extra: Option<&Map<String, Value>>,
) -> Result<Rendered, ApiError> {
    let Value::Array(msgs) = messages else {
        return Err(bad("messages", "must be an array"));
    };
    render_with(template, msgs, tools, extra, MediaMode::Oracle)
}

/// Expand the marks and drop the `tojson` sentinels, collecting the caller's byte ranges.
fn expand(raw: &str, table: &Table) -> Rendered {
    let s = table.s;
    let mut out = String::with_capacity(raw.len());
    let mut spans: Vec<Range<usize>> = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < raw.len() {
        let ch = raw[i..].chars().next().expect("non-empty");
        i += ch.len_utf8();
        if ch == s.tojson_open {
            if depth == 0 {
                start = out.len();
            }
            depth += 1;
        } else if ch == s.tojson_close {
            if depth > 0 {
                depth -= 1;
                if depth == 0 {
                    push_span(&mut spans, start..out.len());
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
                // Inside `tojson`: the mark sat in a JSON string; write the text as json.dumps would.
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
        push_span(&mut spans, start..out.len());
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
