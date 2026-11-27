//! Pack tokenizer over `tokenizer.json` and stop ids from `generation_config.json`.

use std::path::Path;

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

/// Pack tokenizer and stop-id list loaded from a pack directory.
pub struct PackTokenizer {
    inner: Tokenizer,
    stop_ids: Vec<u32>,
}

impl PackTokenizer {
    /// Load `<dir>/tokenizer.json` and stop ids from `<dir>/generation_config.json`
    /// (falling back to [`DEFAULT_STOP_IDS`] when `generation_config.json` is absent).
    pub fn from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        let tok_path = dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tok_path).map_err(|e| TokenizerError::Load {
            path: tok_path.display().to_string(),
            msg: e.to_string(),
        })?;
        let stop_ids = stop_ids_from_dir(dir)?;
        Ok(Self { inner, stop_ids })
    }

    /// Encode text with `add_special_tokens = false`; added/special tokens spelled in `text`
    /// are matched directly into their token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| TokenizerError::Encode(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decode token ids to UTF-8 text, preserving special tokens as text.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, false)
            .map_err(|e| TokenizerError::Decode(e.to_string()))
    }

    /// Stop token ids (`eos_token_id` from `generation_config.json`, or [`DEFAULT_STOP_IDS`]).
    pub fn stop_ids(&self) -> &[u32] {
        &self.stop_ids
    }

    /// Every added token's spelling, sorted by id.
    pub fn added_spellings(&self) -> Vec<String> {
        let mut added: Vec<(u32, String)> = self
            .inner
            .get_added_tokens_decoder()
            .into_iter()
            .map(|(id, tok)| (id, tok.content))
            .collect();
        added.sort();
        added.into_iter().map(|(_, s)| s).collect()
    }
}

/// Read `eos_token_id` from `<dir>/generation_config.json`, or [`DEFAULT_STOP_IDS`] if missing.
pub fn stop_ids_from_dir(dir: &Path) -> Result<Vec<u32>, TokenizerError> {
    let path = dir.join("generation_config.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(DEFAULT_STOP_IDS.to_vec());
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
        return Ok(DEFAULT_STOP_IDS.to_vec());
    };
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
