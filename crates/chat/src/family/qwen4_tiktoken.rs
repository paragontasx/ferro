//! Clean-room pure-Rust `tiktoken.model` BPE loader, Unicode pre-tokenizer, and `encoding_qwen4`
//! segment encoder.
//!
//! Zero external base64 or regex dependencies and `#![forbid(unsafe_code)]`. Supports:
//! - Parsing standard `<base64_bytes> <rank>` `tiktoken.model` files.
//! - Parsing Qwen4 special tokens from `tokenizer_config.json` (`added_tokens_decoder`).
//! - Exact 7-branch Qwen4 Unicode pre-tokenization and byte-pair encoding + lossless byte decode.
//! - Segment-based encoding (`encode_segments`) with per-segment `allow_special: bool` so
//!   protocol delimiters (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`,
//!   `</tool_call>`) become special token IDs (`248045`, `248046`, `248068`, ...) while caller
//!   text containing `"<think>"` encodes as ordinary BPE tokens (exact training–inference parity).

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

use serde_json::Value;
use thiserror::Error;

use super::qwen4::{
    DEFAULT_EFFORT, EFFORT_LEVELS, TOK_ENDOFTEXT, TOK_IM_END, TOK_IM_START, TOK_IMAGE_PAD,
    TOK_THINK_CLOSE, TOK_THINK_OPEN, TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN, TOK_TOOL_RESP_CLOSE,
    TOK_TOOL_RESP_OPEN, TOK_VIDEO_PAD, TOK_VISION_END, TOK_VISION_START,
};
use crate::detok::ByteTable;
use crate::pyjson;
use crate::types::{ApiError, Rendered, Specials, ToolDef};

/// Errors returned while loading or running [`Qwen4Tiktoken`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TiktokenError {
    #[error("failed to read tiktoken vocabulary file: {0}")]
    Io(String),
    #[error("malformed tiktoken rank line {line}: {detail}")]
    MalformedLine { line: usize, detail: String },
    #[error("invalid base64 payload on line {line}")]
    InvalidBase64 { line: usize },
    #[error("invalid token rank `{raw}` on line {line}")]
    InvalidRank { line: usize, raw: String },
    #[error("invalid tokenizer_config.json: {0}")]
    InvalidConfigJson(String),
    #[error("single byte 0x{0:02x} missing from BPE mergeable rank table")]
    UnknownByte(u8),
}

/// One contiguous segment of a Qwen4 conversation prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Segment {
    pub text: String,
    /// When `true`, special-token spellings in `text` are recognized as control token IDs.
    /// When `false`, `text` is encoded purely with ordinary BPE (never emitting special IDs).
    pub allow_special: bool,
}

impl Qwen4Segment {
    /// Construct a scaffolding segment where special-token spellings are active.
    pub fn special(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            allow_special: true,
        }
    }

    /// Construct a data segment where special-looking substrings stay ordinary text.
    pub fn data(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            allow_special: false,
        }
    }
}

/// Pure-Rust `tiktoken.model` BPE tokenizer + Qwen4 special-token registry.
#[derive(Clone, Debug)]
pub struct Qwen4Tiktoken {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Option<Vec<u8>>>,
    special_tokens: HashMap<String, u32>,
    /// Non-empty special tokens sorted by descending byte length (tie-break: lower id).
    special_sorted: Vec<(String, u32)>,
    /// Indices into `special_sorted` bucketed by first UTF-8 byte.
    special_by_first_byte: Box<[Vec<usize>; 256]>,
}

impl Qwen4Tiktoken {
    /// Parse a `tiktoken.model` text payload (`<base64_bytes> <rank>` per non-empty line) and
    /// attach `special_tokens`.
    pub fn from_tiktoken_str(
        content: &str,
        special_tokens: HashMap<String, u32>,
    ) -> Result<Self, TiktokenError> {
        let mut ranks = Vec::new();
        for (idx, raw_line) in content.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(b64) = parts.next() else {
                continue;
            };
            let Some(rank_str) = parts.next() else {
                return Err(TiktokenError::MalformedLine {
                    line: line_no,
                    detail: "expected `<base64> <rank>`".to_owned(),
                });
            };
            if parts.next().is_some() {
                return Err(TiktokenError::MalformedLine {
                    line: line_no,
                    detail: "unexpected extra columns".to_owned(),
                });
            }
            let bytes = decode_base64(b64).ok_or(TiktokenError::InvalidBase64 { line: line_no })?;
            let rank = rank_str
                .parse::<u32>()
                .map_err(|_| TiktokenError::InvalidRank {
                    line: line_no,
                    raw: rank_str.to_owned(),
                })?;
            ranks.push((bytes, rank));
        }
        Ok(Self::from_ranks(ranks, special_tokens))
    }

    /// Load a `tiktoken.model` file from disk and attach `special_tokens`.
    pub fn from_tiktoken_file(
        path: &Path,
        special_tokens: HashMap<String, u32>,
    ) -> Result<Self, TiktokenError> {
        let content = std::fs::read_to_string(path)
            .map_err(|err| TiktokenError::Io(format!("{}: {err}", path.display())))?;
        Self::from_tiktoken_str(&content, special_tokens)
    }

    /// Build a [`Qwen4Tiktoken`] directly from `(raw_bytes, rank)` pairs and `special_tokens`.
    pub fn from_ranks(
        mergeable_ranks: Vec<(Vec<u8>, u32)>,
        special_tokens: HashMap<String, u32>,
    ) -> Self {
        let max_id = mergeable_ranks
            .iter()
            .map(|&(_, id)| id)
            .chain(special_tokens.values().copied())
            .max();
        let vocab_len = max_id.map_or(0, |m| m as usize + 1);

        let mut encoder = HashMap::with_capacity(mergeable_ranks.len());
        let mut decoder: Vec<Option<Vec<u8>>> = vec![None; vocab_len];

        for (bytes, rank) in mergeable_ranks {
            decoder[rank as usize] = Some(bytes.clone());
            encoder.insert(bytes, rank);
        }

        let mut special_sorted = Vec::with_capacity(special_tokens.len());
        for (spelling, &id) in &special_tokens {
            decoder[id as usize] = Some(spelling.as_bytes().to_vec());
            if !spelling.is_empty() {
                special_sorted.push((spelling.clone(), id));
            }
        }
        special_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut buckets: Vec<Vec<usize>> = (0..256).map(|_| Vec::new()).collect();
        for (idx, (spelling, _)) in special_sorted.iter().enumerate() {
            buckets[spelling.as_bytes()[0] as usize].push(idx);
        }
        let special_by_first_byte: Box<[Vec<usize>; 256]> = buckets
            .into_boxed_slice()
            .try_into()
            .expect("256 byte buckets");

        Self {
            encoder,
            decoder,
            special_tokens,
            special_sorted,
            special_by_first_byte,
        }
    }

    /// Defined vocabulary length (`max_id + 1`).
    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    /// Look up the ID of a special token by exact spelling.
    pub fn special_id(&self, spelling: &str) -> Option<u32> {
        self.special_tokens.get(spelling).copied()
    }

    /// Look up raw bytes for one token ID.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.decoder.get(id as usize).and_then(|v| v.as_deref())
    }

    /// Build a [`ByteTable`] directly from this tiktoken table (for [`super::qwen4::Qwen4Output`]).
    pub fn to_byte_table(&self) -> ByteTable {
        ByteTable::from_entries(self.decoder.clone())
    }

    /// Build Qwen4 [`Specials`] directly from this tiktoken table's registered special tokens.
    pub fn to_specials(&self, eos_ids: Vec<u32>) -> Result<Specials, crate::vocab::VocabError> {
        use super::qwen4::{ASSISTANT_GRAMMAR_TOKENS, REQUIRED_TOKENS};
        use crate::vocab::VocabError;

        let defined_vocab =
            u32::try_from(self.decoder.len()).map_err(|_| VocabError::VocabOverflow)?;
        if defined_vocab == 0 {
            return Err(VocabError::EmptyVocab);
        }
        for tok in REQUIRED_TOKENS {
            if !self.special_tokens.contains_key(tok) {
                return Err(VocabError::MissingTag(tok));
            }
        }
        let im_end = self.special_tokens[TOK_IM_END];
        let endoftext = self.special_tokens[TOK_ENDOFTEXT];
        let grammar: Vec<u32> = ASSISTANT_GRAMMAR_TOKENS
            .iter()
            .map(|t| self.special_tokens[*t])
            .collect();

        let mut chat_stop_ids = vec![im_end];
        if endoftext != im_end {
            chat_stop_ids.push(endoftext);
        }
        let eos_ids = if eos_ids.is_empty() {
            chat_stop_ids.clone()
        } else {
            eos_ids
        };

        let mut masked_special_ids: Vec<u32> = self
            .special_tokens
            .values()
            .copied()
            .filter(|id| !grammar.contains(id))
            .collect();
        masked_special_ids.sort_unstable();
        masked_special_ids.dedup();

        Ok(Specials {
            defined_vocab,
            eos_ids,
            chat_stop_ids,
            masked_special_ids,
            added_tokens: self.special_sorted.clone(),
        })
    }

    /// Encode ordinary text without recognizing any special tokens.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, TiktokenError> {
        let mut out = Vec::new();
        self.encode_ordinary_into(text, &mut out)?;
        Ok(out)
    }

    /// Encode text while recognizing all registered special tokens (leftmost-longest match).
    pub fn encode_with_special(&self, text: &str) -> Result<Vec<u32>, TiktokenError> {
        let mut out = Vec::new();
        self.encode_with_special_into(text, &mut out)?;
        Ok(out)
    }

    /// Encode a sequence of [`Qwen4Segment`]s honoring each segment's `allow_special` flag.
    pub fn encode_segments(&self, segments: &[Qwen4Segment]) -> Result<Vec<u32>, TiktokenError> {
        let mut out = Vec::new();
        for seg in segments {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                self.encode_with_special_into(&seg.text, &mut out)?;
            } else {
                self.encode_ordinary_into(&seg.text, &mut out)?;
            }
        }
        Ok(out)
    }

    /// Encode a [`Rendered`] chat prompt (from [`super::qwen4::Qwen4::render`]) so special-token
    /// spellings strictly outside every range in `rendered.caller_spans` become special token IDs,
    /// while text inside caller spans is encoded continuously with ordinary BPE.
    pub fn encode_rendered(&self, rendered: &Rendered) -> Result<Vec<u32>, TiktokenError> {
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
                pos = spans[span_idx].end;
                continue;
            }
            let next_span_start = spans.get(span_idx).map_or(len, |r| r.start);

            let bucket = &self.special_by_first_byte[bytes[pos] as usize];
            let mut matched: Option<(usize, u32)> = None;
            for &tok_idx in bucket {
                let (ref spelling, tok_id) = self.special_sorted[tok_idx];
                let end = pos + spelling.len();
                if end <= next_span_start && &bytes[pos..end] == spelling.as_bytes() {
                    matched = Some((end, tok_id));
                    break;
                }
            }

            if let Some((end, tok_id)) = matched {
                if pos > seg_start {
                    self.encode_ordinary_into(&text[seg_start..pos], &mut ids)?;
                }
                ids.push(tok_id);
                pos = end;
                seg_start = end;
            } else {
                pos += 1;
            }
        }

        if seg_start < len {
            self.encode_ordinary_into(&text[seg_start..len], &mut ids)?;
        }
        Ok(ids)
    }

    /// Decode a slice of token IDs into raw bytes.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(bytes) = self.token_bytes(id) {
                out.extend_from_slice(bytes);
            }
        }
        out
    }

    /// Decode a slice of token IDs into a UTF-8 `String` (replacing invalid byte sequences with
    /// `U+FFFD`).
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    fn encode_with_special_into(
        &self,
        text: &str,
        out: &mut Vec<u32>,
    ) -> Result<(), TiktokenError> {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut seg_start = 0usize;
        let mut pos = 0usize;

        while pos < len {
            let bucket = &self.special_by_first_byte[bytes[pos] as usize];
            let mut matched: Option<(usize, u32)> = None;
            for &tok_idx in bucket {
                let (ref spelling, tok_id) = self.special_sorted[tok_idx];
                let end = pos + spelling.len();
                if end <= len && &bytes[pos..end] == spelling.as_bytes() {
                    matched = Some((end, tok_id));
                    break;
                }
            }
            if let Some((end, tok_id)) = matched {
                if pos > seg_start {
                    self.encode_ordinary_into(&text[seg_start..pos], out)?;
                }
                out.push(tok_id);
                pos = end;
                seg_start = end;
            } else {
                pos += 1;
            }
        }

        if seg_start < len {
            self.encode_ordinary_into(&text[seg_start..len], out)?;
        }
        Ok(())
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) -> Result<(), TiktokenError> {
        for piece in pretokenize_qwen4(text) {
            self.bpe_encode_piece(piece.as_bytes(), out)?;
        }
        Ok(())
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<(), TiktokenError> {
        if piece.is_empty() {
            return Ok(());
        }
        if piece.len() == 1 {
            let id = self
                .encoder
                .get(piece)
                .copied()
                .ok_or(TiktokenError::UnknownByte(piece[0]))?;
            out.push(id);
            return Ok(());
        }

        // Standard clean-room byte-pair merge loop:
        // `parts[i] = (start_byte_offset, merge_rank_of_pair_(i, i+1))`, with a trailing sentinel
        // `(piece.len(), u32::MAX)`.
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let pair_rank = if i + 2 <= piece.len() {
                self.encoder
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, pair_rank));
        }
        parts.push((piece.len(), u32::MAX));

        while parts.len() > 2 {
            let mut best_idx = None;
            let mut best_rank = u32::MAX;
            for (i, &(_, rank)) in parts[..parts.len() - 2].iter().enumerate() {
                if rank < best_rank {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
            let Some(idx) = best_idx else {
                break;
            };

            // Merge part `idx` with `idx + 1` by removing the boundary `idx + 1`.
            parts.remove(idx + 1);

            // Recompute pair rank at `idx` (pair `(idx, idx+1)`) and `idx - 1` (pair `(idx-1, idx)`).
            parts[idx].1 = if idx + 2 < parts.len() {
                self.encoder
                    .get(&piece[parts[idx].0..parts[idx + 2].0])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            if idx > 0 {
                let prev = idx - 1;
                parts[prev].1 = if prev + 2 < parts.len() {
                    self.encoder
                        .get(&piece[parts[prev].0..parts[prev + 2].0])
                        .copied()
                        .unwrap_or(u32::MAX)
                } else {
                    u32::MAX
                };
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            let id = self
                .encoder
                .get(slice)
                .copied()
                .ok_or_else(|| TiktokenError::UnknownByte(slice[0]))?;
            out.push(id);
        }
        Ok(())
    }
}

/// Parse special token spellings and IDs from a Qwen4 `tokenizer_config.json` document's
/// `added_tokens_decoder` map (`{ "<id>": { "content": "..." } }`).
pub fn parse_special_tokens_from_tokenizer_config(
    json: &str,
) -> Result<HashMap<String, u32>, TiktokenError> {
    let parsed: Value = serde_json::from_str(json)
        .map_err(|err| TiktokenError::InvalidConfigJson(err.to_string()))?;
    let mut specials = HashMap::new();

    let Some(decoder) = parsed
        .get("added_tokens_decoder")
        .and_then(Value::as_object)
    else {
        return Ok(specials);
    };

    for (id_str, entry) in decoder {
        let id = id_str.parse::<u32>().map_err(|_| {
            TiktokenError::InvalidConfigJson(format!(
                "invalid integer token id `{id_str}` in added_tokens_decoder"
            ))
        })?;
        let content = match entry {
            Value::String(s) => s.as_str(),
            Value::Object(obj) => obj.get("content").and_then(Value::as_str).ok_or_else(|| {
                TiktokenError::InvalidConfigJson(format!(
                    "added_tokens_decoder.{id_str} missing string `content`"
                ))
            })?,
            _ => {
                return Err(TiktokenError::InvalidConfigJson(format!(
                    "added_tokens_decoder.{id_str} must be an object or string"
                )));
            }
        };
        if !content.is_empty() {
            specials.insert(content.to_owned(), id);
        }
    }

    Ok(specials)
}

/// Return Qwen4's canonical special token ID map (`248044..=248076`).
pub fn default_qwen4_special_tokens() -> HashMap<String, u32> {
    [
        (TOK_ENDOFTEXT, 248_044u32),
        (TOK_IM_START, 248_045),
        (TOK_IM_END, 248_046),
        ("<|object_ref_start|>", 248_047),
        ("<|object_ref_end|>", 248_048),
        ("<|box_start|>", 248_049),
        ("<|box_end|>", 248_050),
        ("<|quad_start|>", 248_051),
        ("<|quad_end|>", 248_052),
        (TOK_VISION_START, 248_053),
        (TOK_VISION_END, 248_054),
        ("<|vision_pad|>", 248_055),
        (TOK_IMAGE_PAD, 248_056),
        (TOK_VIDEO_PAD, 248_057),
        (TOK_TOOL_CALL_OPEN, 248_058),
        (TOK_TOOL_CALL_CLOSE, 248_059),
        ("<|fim_prefix|>", 248_060),
        ("<|fim_middle|>", 248_061),
        ("<|fim_suffix|>", 248_062),
        ("<|fim_pad|>", 248_063),
        ("<|repo_name|>", 248_064),
        ("<|file_sep|>", 248_065),
        (TOK_TOOL_RESP_OPEN, 248_066),
        (TOK_TOOL_RESP_CLOSE, 248_067),
        (TOK_THINK_OPEN, 248_068),
        (TOK_THINK_CLOSE, 248_069),
        ("<|audio_start|>", 248_070),
        ("<|audio_end|>", 248_071),
        ("<tts_pad>", 248_072),
        ("<tts_text_bos>", 248_073),
        ("<tts_text_eod>", 248_074),
        ("<tts_text_bos_single>", 248_075),
        ("<|audio_pad|>", 248_076),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}

/// Clean-room native Qwen4 message-to-segment encoder matching the `encoding_qwen4` protocol:
/// protocol delimiters (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`,
/// `</tool_call>`) are emitted with `allow_special = true`, while all message text, tool schemas,
/// and XML function/parameter bodies are emitted with `allow_special = false`.
pub fn encode_chat_segments(
    messages: &[Value],
    tools: &[ToolDef],
    reasoning_effort: Option<&str>,
    preserve_thinking: bool,
    add_generation_prompt: bool,
) -> Result<Vec<Qwen4Segment>, ApiError> {
    let effort = match reasoning_effort {
        None => DEFAULT_EFFORT,
        Some(raw) => {
            let low = raw.trim().to_ascii_lowercase();
            match EFFORT_LEVELS.iter().find(|&&e| e == low) {
                Some(&e) => e,
                None => {
                    return Err(ApiError::invalid_value(
                        "reasoning_effort",
                        format!(
                            "invalid reasoning_effort `{raw}`; accepted: off, low, high, xhigh"
                        ),
                    ));
                }
            }
        }
    };

    let mut segs: Vec<Qwen4Segment> = Vec::new();

    // 1. Leading system header turn (`Reasoning effort is set to <effort>.` + optional `# Tools`).
    segs.push(Qwen4Segment::special(TOK_IM_START));
    let mut sys_body = format!("system\nReasoning effort is set to {effort}.");
    if !tools.is_empty() {
        sys_body.push_str(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for tool in tools {
            sys_body.push_str(&pyjson::dumps(&tool.template_value(), false));
            sys_body.push('\n');
        }
        sys_body
            .push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        segs.push(Qwen4Segment::data(sys_body));
        segs.push(Qwen4Segment::special(TOK_TOOL_CALL_OPEN));
        segs.push(Qwen4Segment::data(
            "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        ));
        segs.push(Qwen4Segment::special(TOK_TOOL_CALL_CLOSE));
    } else {
        segs.push(Qwen4Segment::data(sys_body));
    }
    segs.push(Qwen4Segment::special(TOK_IM_END));
    segs.push(Qwen4Segment::data("\n"));

    // 2. Reorder consecutive text-only tool-result runs matching preceding assistant `tool_calls`.
    let ordered = reorder_tool_runs(messages);

    // 3. Locate last user message when `preserve_thinking == false`.
    let last_user: isize = if preserve_thinking {
        -1
    } else {
        ordered
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.get("role").and_then(Value::as_str) == Some("user"))
            .map_or(-1, |(i, _)| i as isize)
    };

    // 4. Emit every message.
    for (idx, msg) in ordered.iter().enumerate() {
        let obj = msg.as_object().ok_or_else(|| {
            ApiError::invalid_value(
                format!("messages[{idx}]"),
                format!("messages[{idx}] must be an object"),
            )
        })?;
        let raw_role = obj.get("role").and_then(Value::as_str).unwrap_or("");
        let role = match raw_role {
            "developer" => "system",
            "function" => "tool",
            r @ ("system" | "user" | "assistant" | "tool") => r,
            other => {
                return Err(ApiError::invalid_value(
                    format!("messages[{idx}].role"),
                    format!("unsupported role `{other}`"),
                ));
            }
        };

        match role {
            "system" | "user" => {
                segs.push(Qwen4Segment::special(TOK_IM_START));
                segs.push(Qwen4Segment::data(format!("{role}\n")));
                let body = extract_text_content(obj.get("content"));
                if !body.is_empty() {
                    segs.push(Qwen4Segment::data(body));
                }
                segs.push(Qwen4Segment::special(TOK_IM_END));
                segs.push(Qwen4Segment::data("\n"));
            }
            "tool" => {
                segs.push(Qwen4Segment::special(TOK_IM_START));
                segs.push(Qwen4Segment::data("tool\n"));
                let body = extract_text_content(obj.get("content"));
                if !body.is_empty() {
                    segs.push(Qwen4Segment::data(body));
                }
                segs.push(Qwen4Segment::data("\n"));
                segs.push(Qwen4Segment::special(TOK_IM_END));
                segs.push(Qwen4Segment::data("\n"));
            }
            "assistant" => {
                let reasoning = if !preserve_thinking && (idx as isize) < last_user {
                    String::new()
                } else if let Some(rc) = obj.get("reasoning_content") {
                    extract_text_content(Some(rc)).trim().to_owned()
                } else if let Some(r) = obj.get("reasoning") {
                    extract_text_content(Some(r)).trim().to_owned()
                } else {
                    String::new()
                };
                let content = extract_text_content(obj.get("content")).trim().to_owned();

                segs.push(Qwen4Segment::special(TOK_IM_START));
                segs.push(Qwen4Segment::data("assistant\n"));
                segs.push(Qwen4Segment::special(TOK_THINK_OPEN));
                if !reasoning.is_empty() {
                    segs.push(Qwen4Segment::data(reasoning));
                }
                segs.push(Qwen4Segment::special(TOK_THINK_CLOSE));
                if !content.is_empty() {
                    segs.push(Qwen4Segment::data(content));
                }
                if let Some(calls) = obj.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        emit_tool_call_segments(call, &mut segs)?;
                    }
                }
                segs.push(Qwen4Segment::special(TOK_IM_END));
                segs.push(Qwen4Segment::data("\n"));
            }
            _ => unreachable!(),
        }
    }

    // 5. Optional generation prompt.
    if add_generation_prompt {
        segs.push(Qwen4Segment::special(TOK_IM_START));
        segs.push(Qwen4Segment::data("assistant\n"));
        segs.push(Qwen4Segment::special(TOK_THINK_OPEN));
        if effort == "off" {
            segs.push(Qwen4Segment::special(TOK_THINK_CLOSE));
        }
    }

    Ok(segs)
}

fn emit_tool_call_segments(call: &Value, segs: &mut Vec<Qwen4Segment>) -> Result<(), ApiError> {
    let fn_obj = call
        .get("function")
        .and_then(Value::as_object)
        .or_else(|| call.as_object())
        .ok_or_else(|| ApiError::invalid_value("tool_calls", "tool call must be an object"))?;
    let name = fn_obj
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default();

    let mut body = format!("\n<function={name}>\n");
    let parsed_args = match fn_obj.get("arguments") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m.clone()),
        Some(Value::String(s)) if s.trim().is_empty() => None,
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(m)) => Some(m),
            _ => {
                return Err(ApiError::invalid_value(
                    "tool_calls.function.arguments",
                    "tool call arguments must be a JSON object",
                ));
            }
        },
        Some(_) => {
            return Err(ApiError::invalid_value(
                "tool_calls.function.arguments",
                "tool call arguments must be a JSON object",
            ));
        }
    };
    if let Some(args) = parsed_args {
        for (k, v) in args {
            body.push_str("<parameter=");
            body.push_str(&k);
            body.push_str(">\n");
            match v {
                Value::String(s) => body.push_str(&s),
                other => body.push_str(&pyjson::dumps(&other, false)),
            }
            body.push_str("\n</parameter>\n");
        }
    }
    body.push_str("</function>\n");

    segs.push(Qwen4Segment::special(TOK_TOOL_CALL_OPEN));
    segs.push(Qwen4Segment::data(body));
    segs.push(Qwen4Segment::special(TOK_TOOL_CALL_CLOSE));
    Ok(())
}

fn extract_text_content(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(o) => {
                        if let Some(t) = o.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    _ => {}
                }
            }
            out
        }
        Some(other) => pyjson::dumps(other, false),
    }
}

fn reorder_tool_runs(messages: &[Value]) -> Vec<Value> {
    let mut ordered = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, Value)> = Vec::new();
    let mut unresolved = false;

    let flush = |pending: &mut Vec<(Option<usize>, Value)>,
                 unresolved: &mut bool,
                 ordered: &mut Vec<Value>| {
        if !*unresolved {
            pending.sort_by_key(|(pos, _)| *pos);
        }
        for (_, msg) in pending.drain(..) {
            ordered.push(msg);
        }
        *unresolved = false;
    };

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str);
        if matches!(role, Some("tool" | "function")) {
            let cid = msg.get("tool_call_id").and_then(Value::as_str);
            let pos = cid.and_then(|c| call_ids.iter().position(|known| known == c));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg.clone()));
        } else {
            flush(&mut pending, &mut unresolved, &mut ordered);
            if role == Some("assistant") {
                call_ids.clear();
                if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        if let Some(id) = call.get("id").and_then(Value::as_str) {
                            call_ids.push(id.to_owned());
                        }
                    }
                }
            }
            ordered.push(msg.clone());
        }
    }
    flush(&mut pending, &mut unresolved, &mut ordered);
    ordered
}

// ============================================================================
// Clean-room pure-Rust Base64 decoder (RFC 4648 standard alphabet)
// ============================================================================

/// Decode a standard base64 string (`A-Z`, `a-z`, `0-9`, `+`, `/`, optional `=` padding) into raw
/// bytes without any external crate.
pub fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Some(Vec::new());
    }
    if !bytes.len().is_multiple_of(4) {
        return None;
    }

    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let mut i = 0usize;
    while i < bytes.len() {
        let a = b64_val(bytes[i])?;
        let b = b64_val(bytes[i + 1])?;
        let c_raw = bytes[i + 2];
        let d_raw = bytes[i + 3];
        let is_last = i + 4 == bytes.len();

        if c_raw == b'=' {
            if !is_last || d_raw != b'=' {
                return None;
            }
            out.push((a << 2) | (b >> 4));
        } else if d_raw == b'=' {
            if !is_last {
                return None;
            }
            let c = b64_val(c_raw)?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = b64_val(c_raw)?;
            let d = b64_val(d_raw)?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
        i += 4;
    }
    Some(out)
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

// ============================================================================
// Clean-room 7-branch Qwen4 Unicode pre-tokenizer
// ============================================================================
// Exact grammar:
//   1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//   3. \p{N}
//   4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   5. \s*[\r\n]+
//   6. \s+(?!\S)
//   7. \s+

/// Split `text` into pre-tokenized pieces following Qwen4's exact 7-branch Unicode grammar.
pub fn pretokenize_qwen4(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        let end = next_qwen4_piece(text, pos);
        debug_assert!(end > pos);
        pieces.push(&text[pos..end]);
        pos = end;
    }
    pieces
}

fn next_qwen4_piece(text: &str, start: usize) -> usize {
    let rest = &text[start..];

    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(len) = match_english_contraction(rest) {
        return start + len;
    }

    let mut chars = rest.char_indices();
    let (_, c0) = chars.next().expect("start < text.len()");
    let c0_len = c0.len_utf8();

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if is_letter(c0) || is_mark(c0) {
        let mut end = c0_len;
        for (off, ch) in chars {
            if is_letter(ch) || is_mark(ch) {
                end = off + ch.len_utf8();
            } else {
                break;
            }
        }
        return start + end;
    }
    if !is_crlf(c0) && !is_number(c0) {
        let mut peek = rest[c0_len..].char_indices();
        if let Some((_, c1)) = peek.next()
            && (is_letter(c1) || is_mark(c1))
        {
            let mut end = c0_len + c1.len_utf8();
            for (off, ch) in peek {
                if is_letter(ch) || is_mark(ch) {
                    end = c0_len + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            return start + end;
        }
    }

    // Branch 3: \p{N}
    if is_number(c0) {
        return start + c0_len;
    }

    // Branch 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
    let b4_start = if c0 == ' ' {
        if let Some(c1) = rest[c0_len..].chars().next()
            && is_other_non_ws(c1)
        {
            Some(c0_len)
        } else {
            None
        }
    } else if is_other_non_ws(c0) {
        Some(0)
    } else {
        None
    };
    if let Some(sym_start) = b4_start {
        let mut end = sym_start;
        for (off, ch) in rest[sym_start..].char_indices() {
            if is_other_non_ws(ch) {
                end = sym_start + off + ch.len_utf8();
            } else {
                break;
            }
        }
        for (off, ch) in rest[end..].char_indices() {
            if is_crlf(ch) {
                end += ch.len_utf8();
                let _ = off;
            } else {
                break;
            }
        }
        return start + end;
    }

    // Branches 5, 6, 7 operate on contiguous whitespace `\s+`.
    if c0.is_whitespace() {
        let mut ws_end = c0_len;
        let mut last_crlf_end: Option<usize> = is_crlf(c0).then_some(c0_len);
        let mut prev_ws_end = 0usize;
        let mut ws_count = 1usize;

        for (off, ch) in rest[c0_len..].char_indices() {
            if ch.is_whitespace() {
                prev_ws_end = ws_end;
                ws_end = c0_len + off + ch.len_utf8();
                ws_count += 1;
                if is_crlf(ch) {
                    last_crlf_end = Some(ws_end);
                }
            } else {
                break;
            }
        }

        // Branch 5: \s*[\r\n]+
        if let Some(nl_end) = last_crlf_end {
            return start + nl_end;
        }

        // Branch 6: \s+(?!\S)
        if ws_end == rest.len() {
            return start + ws_end;
        }
        if ws_count >= 2 {
            return start + prev_ws_end;
        }

        // Branch 7: \s+
        return start + ws_end;
    }

    // Defensive fallback: always advance at least one char.
    start + c0_len
}

fn match_english_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.first() != Some(&b'\'') || b.len() < 2 {
        return None;
    }
    let c1 = b[1].to_ascii_lowercase();
    match c1 {
        b's' | b't' | b'm' | b'd' => Some(2),
        b'r' if b.get(2).is_some_and(|x| x.eq_ignore_ascii_case(&b'e')) => Some(3),
        b'v' if b.get(2).is_some_and(|x| x.eq_ignore_ascii_case(&b'e')) => Some(3),
        b'l' if b.get(2).is_some_and(|x| x.eq_ignore_ascii_case(&b'l')) => Some(3),
        _ => None,
    }
}

fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0x302A..=0x302F
            | 0x3099..=0x309A
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xE0100..=0xE01EF
    )
}

fn is_other_non_ws(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_mark(c) && !is_number(c)
}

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
