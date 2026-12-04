//! Pack tokenizers (`tiktoken.model`, `tokenizer.json`, `tokenizer-compat/tokenizer.json`)
//! and stop ids from `generation_config.json` / `config.json`.

use std::collections::HashMap;
use std::path::Path;

use chat::encode::PromptEncoder;
use chat::family::qwen4_tiktoken::{
    Qwen4Tiktoken, default_qwen4_special_tokens, parse_special_tokens_from_tokenizer_config,
};
use chat::types::{ApiError, Rendered};
use serde_json::Value;
use thiserror::Error;
use tokenizers::Tokenizer;

/// Built-in default Inkling 2 stop id (`<|content_model_end_sampling|>`) when `generation_config.json`
/// is missing or omits `eos_token_id`.
pub const DEFAULT_STOP_IDS: [u32; 1] = [200_006];

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("cannot read {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot load tokenizer from {path}: {msg}")]
    Load { path: String, msg: String },
    #[error("encode failed: {0}")]
    Encode(String),
    #[error("decode failed: {0}")]
    Decode(String),
    #[error("invalid generation_config.json at {path}: {msg}")]
    GenerationConfig { path: String, msg: String },
    #[error("invalid ids file {path}: {msg}")]
    IdsFile { path: String, msg: String },
}

/// Prompt encoder abstraction supporting both HuggingFace `tokenizer.json` and pure-Rust
/// Qwen4 `tiktoken.model` (preserving exact `allow_special` boundaries across caller spans).
#[derive(Debug)]
pub enum ServeEncoder {
    /// HuggingFace `tokenizer.json` (`PromptEncoder` with full + stripped instances).
    Hf(Box<PromptEncoder>),
    /// Pure-Rust Qwen4 `tiktoken.model` BPE encoder.
    Qwen4Tiktoken(Box<Qwen4Tiktoken>),
}

impl ServeEncoder {
    /// True when backed by pure-Rust `tiktoken.model`.
    pub fn is_tiktoken(&self) -> bool {
        matches!(self, Self::Qwen4Tiktoken(_))
    }

    /// Encode a [`Rendered`] chat prompt so only special tokens strictly outside
    /// `rendered.caller_spans` become control token IDs.
    pub fn encode_rendered(&self, rendered: &Rendered) -> Result<Vec<u32>, ApiError> {
        match self {
            Self::Hf(enc) => enc.encode_rendered(rendered),
            Self::Qwen4Tiktoken(tik) => tik
                .encode_rendered(rendered)
                .map_err(|e| ApiError::engine_error(format!("tiktoken encode failed: {e}"))),
        }
    }

    /// Encode raw completion text recognizing special tokens (`/v1/completions`).
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>, ApiError> {
        match self {
            Self::Hf(enc) => enc.encode_plain(text),
            Self::Qwen4Tiktoken(tik) => tik
                .encode_with_special(text)
                .map_err(|e| ApiError::engine_error(format!("tiktoken encode failed: {e}"))),
        }
    }

    /// Encode ordinary text without recognizing any special/added tokens (e.g. forced tool names).
    pub fn encode_text_no_added(&self, text: &str) -> Result<Vec<u32>, ApiError> {
        match self {
            Self::Hf(enc) => enc.encode_text_no_added(text),
            Self::Qwen4Tiktoken(tik) => tik
                .encode_ordinary(text)
                .map_err(|e| ApiError::engine_error(format!("tiktoken encode failed: {e}"))),
        }
    }

    /// Decode token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, ApiError> {
        match self {
            Self::Hf(enc) => enc.decode(ids, skip_special_tokens),
            Self::Qwen4Tiktoken(tik) => Ok(tik.decode(ids)),
        }
    }
}

/// Load a Qwen4 `tiktoken.model` from `dir`, resolving special tokens from
/// `<dir>/tokenizer_config.json` or `<dir>/tokenizer-compat/tokenizer_config.json`
/// (falling back to Qwen4's canonical special token IDs when absent).
pub fn load_qwen4_tiktoken(dir: &Path) -> Result<Qwen4Tiktoken, TokenizerError> {
    let tik_path = dir.join("tiktoken.model");
    let specials = load_qwen4_special_tokens(dir)?;
    Qwen4Tiktoken::from_tiktoken_file(&tik_path, specials).map_err(|e| TokenizerError::Load {
        path: tik_path.display().to_string(),
        msg: e.to_string(),
    })
}

fn load_qwen4_special_tokens(dir: &Path) -> Result<HashMap<String, u32>, TokenizerError> {
    let candidates = [
        dir.join("tokenizer_config.json"),
        dir.join("tokenizer-compat").join("tokenizer_config.json"),
    ];
    for path in &candidates {
        match std::fs::read_to_string(path) {
            Ok(raw) => {
                let parsed = parse_special_tokens_from_tokenizer_config(&raw).map_err(|e| {
                    TokenizerError::Load {
                        path: path.display().to_string(),
                        msg: e.to_string(),
                    }
                })?;
                if !parsed.is_empty() {
                    return Ok(parsed);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(TokenizerError::Io {
                    path: path.display().to_string(),
                    source,
                });
            }
        }
    }
    Ok(default_qwen4_special_tokens())
}

enum PackTokInner {
    Hf(Box<Tokenizer>),
    Qwen4Tiktoken(Box<Qwen4Tiktoken>),
}

/// Pack tokenizer and stop-id list loaded from a pack directory.
pub struct PackTokenizer {
    inner: PackTokInner,
    stop_ids: Vec<u32>,
}

impl PackTokenizer {
    /// Load a tokenizer from `dir` (`tiktoken.model` when present on Qwen4 packs or without
    /// `tokenizer.json`, else `tokenizer.json`, else `tokenizer-compat/tokenizer.json`) and stop
    /// ids from `generation_config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        let tik_path = dir.join("tiktoken.model");
        let root_tok = dir.join("tokenizer.json");
        let compat_tok = dir.join("tokenizer-compat").join("tokenizer.json");
        let is_qwen4 = crate::boot::is_qwen4_pack(dir);

        if tik_path.is_file() && (is_qwen4 || !root_tok.is_file()) {
            let tik = load_qwen4_tiktoken(dir)?;
            let stop_ids = match stop_ids_from_dir_optional(dir)? {
                Some(ids) => ids,
                None => stop_ids_from_config_json(dir).unwrap_or_else(|| {
                    tik.to_specials(Vec::new())
                        .map(|s| s.eos_ids)
                        .unwrap_or_default()
                }),
            };
            return Ok(Self {
                inner: PackTokInner::Qwen4Tiktoken(Box::new(tik)),
                stop_ids,
            });
        }

        let tok_path = if root_tok.is_file() || !compat_tok.is_file() {
            root_tok
        } else {
            compat_tok
        };
        let inner = Tokenizer::from_file(&tok_path).map_err(|e| TokenizerError::Load {
            path: tok_path.display().to_string(),
            msg: e.to_string(),
        })?;
        let stop_ids = if is_qwen4 {
            match stop_ids_from_dir_optional(dir)? {
                Some(ids) => ids,
                None => stop_ids_from_config_json(dir).unwrap_or_default(),
            }
        } else {
            stop_ids_from_dir(dir)?
        };
        Ok(Self {
            inner: PackTokInner::Hf(Box::new(inner)),
            stop_ids,
        })
    }

    /// Encode text with `add_special_tokens = false`; added/special tokens spelled in `text`
    /// are matched directly into their token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        match &self.inner {
            PackTokInner::Hf(tok) => {
                let enc = tok
                    .encode(text, false)
                    .map_err(|e| TokenizerError::Encode(e.to_string()))?;
                Ok(enc.get_ids().to_vec())
            }
            PackTokInner::Qwen4Tiktoken(tik) => tik
                .encode_with_special(text)
                .map_err(|e| TokenizerError::Encode(e.to_string())),
        }
    }

    /// Decode token ids to UTF-8 text, preserving special tokens as text.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        match &self.inner {
            PackTokInner::Hf(tok) => tok
                .decode(ids, false)
                .map_err(|e| TokenizerError::Decode(e.to_string())),
            PackTokInner::Qwen4Tiktoken(tik) => Ok(tik.decode(ids)),
        }
    }

    /// Stop token ids (`eos_token_id` from `generation_config.json`, or [`DEFAULT_STOP_IDS`]).
    pub fn stop_ids(&self) -> &[u32] {
        &self.stop_ids
    }

    /// Every added token's spelling, sorted by id.
    pub fn added_spellings(&self) -> Vec<String> {
        match &self.inner {
            PackTokInner::Hf(tok) => {
                let mut added: Vec<(u32, String)> = tok
                    .get_added_tokens_decoder()
                    .into_iter()
                    .map(|(id, tok)| (id, tok.content))
                    .collect();
                added.sort();
                added.into_iter().map(|(_, s)| s).collect()
            }
            PackTokInner::Qwen4Tiktoken(tik) => {
                let mut added: Vec<(u32, String)> = tik
                    .to_specials(Vec::new())
                    .map(|s| s.added_tokens.into_iter().map(|(t, id)| (id, t)).collect())
                    .unwrap_or_default();
                added.sort();
                added.into_iter().map(|(_, s)| s).collect()
            }
        }
    }
}

/// Read `eos_token_id` from `<dir>/generation_config.json`, returning `Ok(None)` when the file or
/// `eos_token_id` field is absent.
pub fn stop_ids_from_dir_optional(dir: &Path) -> Result<Option<Vec<u32>>, TokenizerError> {
    let path = dir.join("generation_config.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(source) => {
            return Err(TokenizerError::Io {
                path: path.display().to_string(),
                source,
            });
        }
    };
    let val: Value = serde_json::from_str(&text).map_err(|e| TokenizerError::GenerationConfig {
        path: path.display().to_string(),
        msg: e.to_string(),
    })?;
    let Some(eos) = val.get("eos_token_id") else {
        return Ok(None);
    };
    if eos.is_null() {
        return Ok(None);
    }
    parse_eos_value(eos, &path).map(Some)
}

/// Read `eos_token_id` from `<dir>/config.json` (best-effort fallback when `generation_config.json`
/// is absent).
pub fn stop_ids_from_config_json(dir: &Path) -> Option<Vec<u32>> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    let eos = val
        .get("eos_token_id")
        .or_else(|| val.get("text_config").and_then(|tc| tc.get("eos_token_id")))?;
    if eos.is_null() {
        return None;
    }
    parse_eos_value(eos, &path).ok()
}

fn parse_eos_value(eos: &Value, path: &Path) -> Result<Vec<u32>, TokenizerError> {
    match eos {
        Value::Number(n) => {
            let id = n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| TokenizerError::GenerationConfig {
                    path: path.display().to_string(),
                    msg: format!("eos_token_id is not a u32: {n}"),
                })?;
            Ok(vec![id])
        }
        Value::Array(arr) => {
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                let id = item
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| TokenizerError::GenerationConfig {
                        path: path.display().to_string(),
                        msg: format!("eos_token_id entry is not a u32: {item}"),
                    })?;
                ids.push(id);
            }
            if ids.is_empty() {
                return Err(TokenizerError::GenerationConfig {
                    path: path.display().to_string(),
                    msg: "eos_token_id array is empty".into(),
                });
            }
            Ok(ids)
        }
        other => Err(TokenizerError::GenerationConfig {
            path: path.display().to_string(),
            msg: format!("eos_token_id must be a number or array, got {other}"),
        }),
    }
}

/// Read `eos_token_id` from `<dir>/generation_config.json`, or [`DEFAULT_STOP_IDS`] if missing.
pub fn stop_ids_from_dir(dir: &Path) -> Result<Vec<u32>, TokenizerError> {
    Ok(stop_ids_from_dir_optional(dir)?.unwrap_or_else(|| DEFAULT_STOP_IDS.to_vec()))
}

/// Read little-endian `u32` token ids from a binary file (`--ids-file`).
pub fn read_ids_file(path: &Path) -> Result<Vec<u32>, TokenizerError> {
    let bytes = std::fs::read(path).map_err(|source| TokenizerError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let (chunks, rem) = bytes.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(TokenizerError::IdsFile {
            path: path.display().to_string(),
            msg: format!("length {} is not a multiple of 4 bytes", bytes.len()),
        });
    }
    Ok(chunks.iter().copied().map(u32::from_le_bytes).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn inkling2_toy_tokenizer_loads_and_round_trips() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tok/inkling2-toy");
        let tok = PackTokenizer::from_dir(&dir).expect("inkling2 toy tokenizer");
        assert_eq!(tok.added_spellings().len(), 60);
        assert_eq!(tok.stop_ids(), &[200_006]);
        let s = "<|message_user|><|content_text|>Hello!<|end_message|>";
        let ids = tok.encode(s).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), s);
    }

    #[test]
    fn stop_ids_come_from_generation_config() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(stop_ids_from_dir(dir.path()).unwrap(), DEFAULT_STOP_IDS);

        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"eos_token_id": [200006, 200010]}"#,
        )
        .unwrap();
        assert_eq!(
            stop_ids_from_dir(dir.path()).unwrap(),
            vec![200_006, 200_010]
        );

        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"eos_token_id": 200006}"#,
        )
        .unwrap();
        assert_eq!(stop_ids_from_dir(dir.path()).unwrap(), vec![200_006]);
    }

    #[test]
    fn read_ids_file_round_trips_and_rejects_unaligned() {
        let dir = tempfile::tempdir().unwrap();
        let good = dir.path().join("ids.u32");
        let want = [200_000u32, 200_004, 200_010, 42];
        let mut raw = Vec::new();
        for id in want {
            raw.extend_from_slice(&id.to_le_bytes());
        }
        std::fs::write(&good, &raw).unwrap();
        assert_eq!(read_ids_file(&good).unwrap(), want);

        let bad = dir.path().join("bad.u32");
        std::fs::write(&bad, [1u8, 2, 3]).unwrap();
        assert!(matches!(
            read_ids_file(&bad),
            Err(TokenizerError::IdsFile { .. })
        ));
    }
}
