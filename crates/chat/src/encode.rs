//! Segmented prompt encoding that keeps caller-authored text from becoming control tokens.
//!
//! [`PromptEncoder`] builds two `tokenizers::Tokenizer` instances from the same `tokenizer.json`:
//! 1. `full`: the unmodified tokenizer (used by `/v1/completions` via [`PromptEncoder::encode_plain`]
//!    and by oracle parity checks).
//! 2. `stripped`: built from the same `tokenizer.json` with `"added_tokens": []`, so text between
//!    real template tags can never tokenize as an added/control token.
//!
//! [`PromptEncoder::encode_rendered`] scans `rendered.text` for added-token spellings whose byte
//! ranges lie completely outside every range in `rendered.caller_spans` (leftmost-longest match at
//! each byte offset). Each real tag becomes its token id; every piece between real tags is encoded
//! continuously by `stripped` with `add_special_tokens = false`.

use std::ops::Range;
use std::path::Path;

use serde_json::Value;
use tokenizers::Tokenizer;

use crate::types::{ApiError, Rendered};

/// Prompt encoder supporting both segmented caller-safe chat encoding and plain encoding (§7.3).
pub struct PromptEncoder {
    full: Tokenizer,
    stripped: Tokenizer,
    /// Non-empty added tokens `(spelling, id)` sorted by descending spelling length.
    added_tokens: Vec<(String, u32)>,
    /// Indices into `added_tokens` bucketed by `spelling.as_bytes()[0]`, preserving descending
    /// length order within each bucket.
    by_first_byte: Box<[Vec<usize>; 256]>,
}

impl std::fmt::Debug for PromptEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptEncoder")
            .field("added_tokens_len", &self.added_tokens.len())
            .finish()
    }
}

impl PromptEncoder {
    /// Construct a [`PromptEncoder`] from raw `tokenizer.json` bytes (§7.3).
    pub fn from_tokenizer_json(json_bytes: &[u8]) -> Result<Self, ApiError> {
        let full = Tokenizer::from_bytes(json_bytes)
            .map_err(|err| ApiError::engine_error(format!("failed to load tokenizer: {err}")))?;

        let (added_val, stripped_bytes) = match find_top_level_added_tokens(json_bytes) {
            Ok(Some(range)) => {
                let val: Value =
                    serde_json::from_slice(&json_bytes[range.clone()]).map_err(|err| {
                        ApiError::engine_error(format!("invalid tokenizer.json: {err}"))
                    })?;
                let mut out = Vec::with_capacity(
                    json_bytes
                        .len()
                        .saturating_sub(range.len())
                        .saturating_add(2),
                );
                out.extend_from_slice(&json_bytes[..range.start]);
                out.extend_from_slice(b"[]");
                out.extend_from_slice(&json_bytes[range.end..]);
                (Some(val), out)
            }
            Ok(None) => (None, json_bytes.to_vec()),
            Err(()) => {
                // Fallback for non-standard JSON (e.g. BOM or duplicate top-level `added_tokens` keys).
                let mut parsed: Value = serde_json::from_slice(json_bytes).map_err(|err| {
                    ApiError::engine_error(format!("invalid tokenizer.json: {err}"))
                })?;
                let val = parsed.get("added_tokens").cloned();
                if let Some(obj) = parsed.as_object_mut() {
                    obj.insert("added_tokens".to_owned(), Value::Array(Vec::new()));
                }
                let out = serde_json::to_vec(&parsed).map_err(|err| {
                    ApiError::engine_error(format!(
                        "failed to serialize stripped tokenizer.json: {err}"
                    ))
                })?;
                (val, out)
            }
        };

        let mut added_tokens = Vec::new();
        if let Some(entries) = added_val.as_ref().and_then(Value::as_array) {
            for entry in entries {
                let Some(obj) = entry.as_object() else {
                    continue;
                };
                let Some(content) = obj.get("content").and_then(Value::as_str) else {
                    continue;
                };
                let Some(id_u64) = obj.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let Ok(id) = u32::try_from(id_u64) else {
                    continue;
                };
                if !content.is_empty() {
                    added_tokens.push((content.to_owned(), id));
                }
            }
        }

        // Longest spelling first so leftmost-longest semantics apply at every byte offset;
        // tie-break by lower token id for deterministic matching.
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut buckets: Vec<Vec<usize>> = (0..256).map(|_| Vec::new()).collect();
        for (idx, (spelling, _)) in added_tokens.iter().enumerate() {
            buckets[spelling.as_bytes()[0] as usize].push(idx);
        }
        let by_first_byte: Box<[Vec<usize>; 256]> = buckets
            .into_boxed_slice()
            .try_into()
            .expect("256 byte buckets");

        let stripped = Tokenizer::from_bytes(&stripped_bytes).map_err(|err| {
            ApiError::engine_error(format!("failed to load stripped tokenizer: {err}"))
        })?;

        Ok(Self {
            full,
            stripped,
            added_tokens,
            by_first_byte,
        })
    }

    /// Load a [`PromptEncoder`] from a `tokenizer.json` file on disk.
    pub fn from_file(path: &Path) -> Result<Self, ApiError> {
        let bytes = std::fs::read(path).map_err(|err| {
            ApiError::engine_error(format!("failed to read {}: {err}", path.display()))
        })?;
        Self::from_tokenizer_json(&bytes)
    }

    /// All non-empty added tokens `(spelling, id)` sorted by descending spelling length.
    pub fn added_tokens(&self) -> &[(String, u32)] {
        &self.added_tokens
    }

    /// Borrow the underlying full tokenizer.
    pub fn full_tokenizer(&self) -> &Tokenizer {
        &self.full
    }

    /// Borrow the underlying stripped (no-added-tokens) tokenizer.
    pub fn stripped_tokenizer(&self) -> &Tokenizer {
        &self.stripped
    }

    /// Encode a [`Rendered`] chat prompt so only added-token spellings strictly outside every
    /// range in `rendered.caller_spans` become tag token ids (§7.3).
    pub fn encode_rendered(&self, rendered: &Rendered) -> Result<Vec<u32>, ApiError> {
        let text = rendered.text.as_str();
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let spans = normalize_spans(&rendered.caller_spans, text.len());
        let bytes = text.as_bytes();
        let len = bytes.len();

        let mut ids = Vec::new();
        let mut seg_start = 0usize;
        let mut pos = 0usize;
        let mut span_idx = 0usize;

        while pos < len {
            while span_idx < spans.len() && spans[span_idx].end <= pos {
                span_idx += 1;
            }
            if span_idx < spans.len() && pos >= spans[span_idx].start {
                // Inside a caller span: no real tag can overlap it. Jump past the span without
                // splitting the plain-text segment so BPE boundaries are never broken artificially.
                pos = spans[span_idx].end;
                continue;
            }
            let next_span_start = spans.get(span_idx).map_or(len, |r| r.start);

            let bucket = &self.by_first_byte[bytes[pos] as usize];
            let mut matched: Option<(usize, u32)> = None;
            for &tok_idx in bucket {
                let (ref spelling, tok_id) = self.added_tokens[tok_idx];
                let end = pos + spelling.len();
                if end <= next_span_start && &bytes[pos..end] == spelling.as_bytes() {
                    matched = Some((end, tok_id));
                    break;
                }
            }

            if let Some((end, tok_id)) = matched {
                if pos > seg_start {
                    self.encode_stripped_into(&text[seg_start..pos], &mut ids)?;
                }
                ids.push(tok_id);
                pos = end;
                seg_start = end;
            } else {
                pos += 1;
            }
        }

        if seg_start < len {
            self.encode_stripped_into(&text[seg_start..len], &mut ids)?;
        }

        Ok(ids)
    }

    /// Encode text with the full tokenizer (`add_special_tokens = false`), used by
    /// `/v1/completions` and oracle whole-encode parity checks (§7.3).
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>, ApiError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let enc = self
            .full
            .encode(text, false)
            .map_err(|err| ApiError::engine_error(format!("tokenizer encode failed: {err}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encode raw text with the stripped (no-added-tokens) tokenizer (`add_special_tokens = false`),
    /// e.g. for forced tool names (§8.5).
    pub fn encode_text_no_added(&self, text: &str) -> Result<Vec<u32>, ApiError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::new();
        self.encode_stripped_into(text, &mut ids)?;
        Ok(ids)
    }

    /// Decode token ids back into text using the full tokenizer.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, ApiError> {
        self.full
            .decode(ids, skip_special_tokens)
            .map_err(|err| ApiError::engine_error(format!("tokenizer decode failed: {err}")))
    }

    fn encode_stripped_into(&self, piece: &str, out: &mut Vec<u32>) -> Result<(), ApiError> {
        if piece.is_empty() {
            return Ok(());
        }
        let enc = self
            .stripped
            .encode(piece, false)
            .map_err(|err| ApiError::engine_error(format!("stripped encode failed: {err}")))?;
        out.extend_from_slice(enc.get_ids());
        Ok(())
    }
}

/// Clamp, sort, and merge caller spans into canonical non-overlapping non-empty byte ranges.
fn normalize_spans(raw: &[Range<usize>], max_len: usize) -> Vec<Range<usize>> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut cleaned: Vec<Range<usize>> = raw
        .iter()
        .filter_map(|r| {
            let start = r.start.min(max_len);
            let end = r.end.min(max_len);
            (start < end).then_some(start..end)
        })
        .collect();
    cleaned.sort_by_key(|r| (r.start, r.end));

    let mut merged: Vec<Range<usize>> = Vec::with_capacity(cleaned.len());
    for r in cleaned {
        if let Some(last) = merged.last_mut()
            && r.start <= last.end
        {
            if r.end > last.end {
                last.end = r.end;
            }
        } else {
            merged.push(r);
        }
    }
    merged
}

/// Locate the byte range of the value for the top-level `"added_tokens"` key in a JSON object
/// without deserializing the rest of the document (e.g. a 25 MiB `model.vocab` / `model.merges`).
///
/// Returns:
/// - `Ok(Some(range))` when a unique top-level `"added_tokens"` field is found.
/// - `Ok(None)` when the top-level JSON object has no `"added_tokens"` field.
/// - `Err(())` for non-object JSON, BOM, malformed syntax, or duplicate `"added_tokens"` keys,
///   telling the caller to fall back to `serde_json::from_slice::<Value>`.
fn find_top_level_added_tokens(b: &[u8]) -> Result<Option<Range<usize>>, ()> {
    let mut i = 0usize;
    skip_json_ws(b, &mut i);
    if b.get(i) != Some(&b'{') {
        return Err(());
    }
    i += 1;
    skip_json_ws(b, &mut i);
    if b.get(i) == Some(&b'}') {
        i += 1;
        skip_json_ws(b, &mut i);
        return if i == b.len() { Ok(None) } else { Err(()) };
    }

    let mut found: Option<Range<usize>> = None;
    loop {
        skip_json_ws(b, &mut i);
        let key_range = skip_json_string(b, &mut i).ok_or(())?;
        skip_json_ws(b, &mut i);
        if b.get(i) != Some(&b':') {
            return Err(());
        }
        i += 1;
        let val_range = skip_json_value(b, &mut i).ok_or(())?;

        let raw_key = &b[key_range];
        let is_added_tokens = raw_key == b"\"added_tokens\""
            || (raw_key.contains(&b'\\')
                && serde_json::from_slice::<String>(raw_key).ok().as_deref()
                    == Some("added_tokens"));
        if is_added_tokens {
            if found.is_some() {
                return Err(());
            }
            found = Some(val_range);
        }

        skip_json_ws(b, &mut i);
        match b.get(i).copied() {
            Some(b',') => i += 1,
            Some(b'}') => {
                i += 1;
                skip_json_ws(b, &mut i);
                return if i == b.len() { Ok(found) } else { Err(()) };
            }
            _ => return Err(()),
        }
    }
}

fn skip_json_ws(b: &[u8], i: &mut usize) {
    while let Some(&c) = b.get(*i) {
        if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        } else {
            break;
        }
    }
}

fn skip_json_string(b: &[u8], i: &mut usize) -> Option<Range<usize>> {
    if b.get(*i) != Some(&b'"') {
        return None;
    }
    let start = *i;
    *i += 1;
    while *i < b.len() {
        match b[*i] {
            b'\\' => {
                *i += 2;
                if *i > b.len() {
                    return None;
                }
            }
            b'"' => {
                *i += 1;
                return Some(start..*i);
            }
            _ => *i += 1,
        }
    }
    None
}

fn skip_json_value(b: &[u8], i: &mut usize) -> Option<Range<usize>> {
    skip_json_ws(b, i);
    let start = *i;
    match b.get(*i).copied()? {
        b'"' => skip_json_string(b, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            while *i < b.len() {
                match b[*i] {
                    b'"' => {
                        skip_json_string(b, i)?;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        *i += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        *i += 1;
                        if depth == 0 {
                            return Some(start..*i);
                        }
                    }
                    _ => *i += 1,
                }
            }
            None
        }
        _ => {
            while let Some(&c) = b.get(*i) {
                if matches!(c, b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']') {
                    break;
                }
                *i += 1;
            }
            (*i > start).then_some(start..*i)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_added_tokens_handles_standard_and_edge_cases() {
        let normal = br#"{"version":"1.0","added_tokens":[{"id":1,"content":"<a>{\"x\":[1,2]}</a>"}],"model":{"vocab":{"\"added_tokens\"":0}}}"#;
        let r = find_top_level_added_tokens(normal).unwrap().unwrap();
        assert_eq!(
            &normal[r],
            br#"[{"id":1,"content":"<a>{\"x\":[1,2]}</a>"}]"#
        );

        let absent = br#"{"version":"1.0","model":{"added_tokens":[1,2,3]}}"#;
        assert_eq!(find_top_level_added_tokens(absent), Ok(None));

        let escaped_key = br#"{"\u0061dded_tokens": [1, 2], "x": true}"#;
        let r2 = find_top_level_added_tokens(escaped_key).unwrap().unwrap();
        assert_eq!(&escaped_key[r2], b"[1, 2]");

        // Duplicate top-level key triggers fallback Err(()).
        let dup = br#"{"added_tokens":[],"added_tokens":[{"id":1,"content":"x"}]}"#;
        assert_eq!(find_top_level_added_tokens(dup), Err(()));
    }
}
