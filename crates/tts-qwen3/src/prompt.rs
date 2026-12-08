//! Qwen2 BPE tokenizer, CustomVoice speaker/persona mapping, `0b6` instruct rule,
//! on-demand host-mmap `text_embedding` lookup, and exact prefill embedding assembly.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use half::bf16;
use safetensors_mmap::{Dtype, Shard, TensorEntry};
use serde::Deserialize;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer};

use crate::admit::TEXT_EMBEDDING_KEY;
use crate::config::Qwen3TtsConfig;
use crate::error::{Qwen3TtsError, Result};

/// Official Qwen2 byte-level BPE split regex.
const QWEN2_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Maps a Lowatt / Ferro persona tag (`warm`, `clear`, `neutral`, `urgent`, `calm`) to its
/// canonical CustomVoice style instruction string.
pub fn persona_to_instruct(persona: &str) -> Option<&'static str> {
    match persona.trim().to_ascii_lowercase().as_str() {
        "warm" => Some("Warm, friendly, natural conversational tone."),
        "clear" => Some("Clear, steady, articulate tone."),
        "neutral" => Some("Calm, concise, natural conversational tone."),
        "urgent" => Some("Brisk, clear, attentive tone."),
        "calm" => Some("Soft, unhurried, reassuring tone."),
        _ => None,
    }
}

/// Resolves the effective CustomVoice instruction text given optional explicit `instruct` and
/// `persona`, applying the pinned `0b6` rule (`tts_model_size == "0b6"` drops `instruct` to `None`).
pub fn resolve_effective_instruct(
    cfg: &Qwen3TtsConfig,
    persona: Option<&str>,
    instruct: Option<&str>,
) -> Option<String> {
    if cfg.is_0b6() {
        return None;
    }
    if let Some(raw) = instruct {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Some(p) = persona {
        if let Some(mapped) = persona_to_instruct(p) {
            return Some(mapped.to_string());
        }
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

#[derive(Deserialize)]
struct AddedTokenDef {
    content: String,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct TokenizerConfigJson {
    #[serde(default)]
    added_tokens_decoder: BTreeMap<String, AddedTokenDef>,
}

/// Qwen2 BPE tokenizer built from `vocab.json`, `merges.txt`, and `tokenizer_config.json`.
pub struct Qwen2Tokenizer {
    inner: Tokenizer,
}

impl Qwen2Tokenizer {
    /// Loads the Qwen2 tokenizer from a snapshot directory containing `vocab.json`, `merges.txt`,
    /// and `tokenizer_config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        let tok_cfg_path = dir.join("tokenizer_config.json");

        let vocab_str = vocab_path
            .to_str()
            .ok_or_else(|| Qwen3TtsError::Tokenizer("non-UTF8 vocab.json path".into()))?;
        let merges_str = merges_path
            .to_str()
            .ok_or_else(|| Qwen3TtsError::Tokenizer("non-UTF8 merges.txt path".into()))?;

        let bpe = BPE::from_file(vocab_str, merges_str)
            .build()
            .map_err(|e| Qwen3TtsError::Tokenizer(format!("BPE build failed: {e}")))?;

        let mut tokenizer = Tokenizer::new(bpe);
        tokenizer.with_normalizer(Some(NFC));

        let split = Split::new(
            SplitPattern::Regex(QWEN2_PRETOKENIZE_REGEX.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| Qwen3TtsError::Tokenizer(format!("regex pre-tokenizer failed: {e}")))?;
        let byte_level = ByteLevel::new(false, true, false);
        let seq = Sequence::new(vec![
            PreTokenizerWrapper::Split(split),
            PreTokenizerWrapper::ByteLevel(byte_level),
        ]);
        tokenizer.with_pre_tokenizer(Some(seq));

        // Register added/special tokens sorted by numeric ID so IDs match HuggingFace exactly.
        let tok_cfg_text = fs::read_to_string(&tok_cfg_path)?;
        let tok_cfg: TokenizerConfigJson = serde_json::from_str(&tok_cfg_text)?;
        let mut by_id: Vec<(u32, AddedTokenDef)> = tok_cfg
            .added_tokens_decoder
            .into_iter()
            .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
            .collect();
        by_id.sort_by_key(|(id, _)| *id);

        let mut special_tokens = Vec::new();
        let mut normal_tokens = Vec::new();
        for (_id, def) in by_id {
            let tok = AddedToken::from(def.content, def.special)
                .single_word(def.single_word)
                .lstrip(def.lstrip)
                .rstrip(def.rstrip)
                .normalized(def.normalized);
            if def.special {
                special_tokens.push(tok);
            } else {
                normal_tokens.push(tok);
            }
        }
        // Add in ID order? Wait: `add_special_tokens` / `add_tokens` assigns sequential IDs after
        // vocab size if tokens aren't in vocab.json. Let's add them in exact sorted ID order!
        // Re-collect preserving exact sorted ID order:
        let tok_cfg2: TokenizerConfigJson = serde_json::from_str(&tok_cfg_text)?;
        let mut sorted: Vec<(u32, AddedTokenDef)> = tok_cfg2
            .added_tokens_decoder
            .into_iter()
            .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
            .collect();
        sorted.sort_by_key(|(id, _)| *id);
        let _ = (special_tokens, normal_tokens);
        for (expected_id, def) in sorted {
            let tok = AddedToken::from(def.content.clone(), def.special)
                .single_word(def.single_word)
                .lstrip(def.lstrip)
                .rstrip(def.rstrip)
                .normalized(def.normalized);
            if def.special {
                tokenizer.add_special_tokens(&[tok]);
            } else {
                tokenizer.add_tokens(&[tok]);
            }
            if let Some(actual_id) = tokenizer.token_to_id(&def.content)
                && actual_id != expected_id
            {
                return Err(Qwen3TtsError::Tokenizer(format!(
                    "added token `{}` got id {actual_id}, expected {expected_id}",
                    def.content
                )));
            }
        }

        Ok(Qwen2Tokenizer { inner: tokenizer })
    }

    /// Encodes `text` into Qwen2 token IDs without inserting automatic BOS/EOS.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| Qwen3TtsError::Tokenizer(format!("encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }
}

/// Tokenized CustomVoice prompt components ready for prefill embedding assembly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedPromptTokens {
    /// Full chat-formatted prompt token IDs (`<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`).
    pub prompt_token_ids: Vec<u32>,
    /// Role prefix IDs (`ids[0..3]` = `[151644, 77091, 198]`).
    pub role_ids: Vec<u32>,
    /// Text body token IDs (`ids[3..ids.len()-5]`).
    pub body_text_ids: Vec<u32>,
    /// Optional `1b7` instruct token IDs (`<|im_start|>user\n{instruct}<|im_end|>\n`); always `None` on `0b6`.
    pub instruct_token_ids: Option<Vec<u32>>,
    /// Codec prefix sequence BEFORE `codec_pad` and `codec_bos`:
    /// - CustomVoice explicit language: `[codec_think, codec_think_bos, lang_id, codec_think_eos, spk_id]` (5 tokens)
    /// - CustomVoice `"auto"` language: `[codec_nothink, codec_think_bos, codec_think_eos, spk_id]` (4 tokens)
    /// - Base (voice clone): omits `spk_id` here and inserts the continuous ECAPA-TDNN speaker
    ///   embedding right after `codec_prefix_ids` when `uses_speaker_embed == true`.
    pub codec_prefix_ids: Vec<u32>,
    pub speaker_id: u32,
    pub language_id: Option<u32>,
    /// True when the speaker slot is supplied as a continuous `[talker_hidden]` embedding (`1.7B-Base`).
    pub uses_speaker_embed: bool,
}

impl PreparedPromptTokens {
    /// Builds the exact CustomVoice token layout matching `SUMMARY.md` §2.
    pub fn build(
        cfg: &Qwen3TtsConfig,
        tokenizer: &Qwen2Tokenizer,
        text: &str,
        speaker: &str,
        language: &str,
        persona: Option<&str>,
        instruct: Option<&str>,
    ) -> Result<Self> {
        let speaker_id = cfg.talker_config.resolve_speaker(speaker)?;
        let language_id = cfg.talker_config.resolve_language(language)?;
        let effective_instruct = resolve_effective_instruct(cfg, persona, instruct);

        let chat_text = format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n");
        let prompt_token_ids = tokenizer.encode(&chat_text)?;
        if prompt_token_ids.len() < 8 {
            return Err(Qwen3TtsError::InvalidInput(format!(
                "prompt token sequence too short: {} tokens",
                prompt_token_ids.len()
            )));
        }
        let role_ids = prompt_token_ids[..3].to_vec();
        let body_text_ids = prompt_token_ids[3..prompt_token_ids.len() - 5].to_vec();

        let instruct_token_ids = if let Some(inst) = effective_instruct {
            let inst_text = format!("<|im_start|>user\n{inst}<|im_end|>\n");
            Some(tokenizer.encode(&inst_text)?)
        } else {
            None
        };

        let tc = &cfg.talker_config;
        let codec_prefix_ids = if let Some(lang_id) = language_id {
            vec![
                tc.codec_think_id,
                tc.codec_think_bos_id,
                lang_id,
                tc.codec_think_eos_id,
                speaker_id,
            ]
        } else {
            vec![
                tc.codec_nothink_id,
                tc.codec_think_bos_id,
                tc.codec_think_eos_id,
                speaker_id,
            ]
        };

        Ok(PreparedPromptTokens {
            prompt_token_ids,
            role_ids,
            body_text_ids,
            instruct_token_ids,
            codec_prefix_ids,
            speaker_id,
            language_id,
            uses_speaker_embed: false,
        })
    }

    /// Builds the `Base` (`1.7B-Base` / `0.6B-Base`) voice-clone prompt layout where a continuous
    /// ECAPA-TDNN speaker embedding occupies the speaker slot right after `codec_think_eos`.
    pub fn build_base(
        cfg: &Qwen3TtsConfig,
        tokenizer: &Qwen2Tokenizer,
        text: &str,
        language: &str,
        has_speaker_embed: bool,
    ) -> Result<Self> {
        let language_id = cfg.talker_config.resolve_language(language)?;
        let chat_text = format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n");
        let prompt_token_ids = tokenizer.encode(&chat_text)?;
        if prompt_token_ids.len() < 8 {
            return Err(Qwen3TtsError::InvalidInput(format!(
                "prompt token sequence too short: {} tokens",
                prompt_token_ids.len()
            )));
        }
        let role_ids = prompt_token_ids[..3].to_vec();
        let body_text_ids = prompt_token_ids[3..prompt_token_ids.len() - 5].to_vec();

        let tc = &cfg.talker_config;
        let codec_prefix_ids = if let Some(lang_id) = language_id {
            vec![
                tc.codec_think_id,
                tc.codec_think_bos_id,
                lang_id,
                tc.codec_think_eos_id,
            ]
        } else {
            vec![
                tc.codec_nothink_id,
                tc.codec_think_bos_id,
                tc.codec_think_eos_id,
            ]
        };

        Ok(PreparedPromptTokens {
            prompt_token_ids,
            role_ids,
            body_text_ids,
            instruct_token_ids: None,
            codec_prefix_ids,
            speaker_id: 0,
            language_id,
            uses_speaker_embed: has_speaker_embed,
        })
    }

    /// Total prefill sequence length `L_prefill`.
    pub fn prefill_len(&self) -> usize {
        let inst_len = self.instruct_token_ids.as_ref().map_or(0, Vec::len);
        let spk_slot = usize::from(self.uses_speaker_embed);
        inst_len
            + self.role_ids.len()
            + self.codec_prefix_ids.len()
            + spk_slot
            + 1
            + self.body_text_ids.len()
            + 2
    }
}

/// Host-mmap'd `talker.model.text_embedding.weight` (`[151936, 2048]` BF16, `593.5 MiB`).
///
/// Only the ~20–50 rows needed for a prompt are touched per utterance, keeping the full
/// `593.5 MiB` table completely out of Metal VRAM.
pub struct MmapTextEmbedding {
    shard: Shard,
    entry: TensorEntry,
    vocab_size: usize,
    hidden_size: usize,
}

impl MmapTextEmbedding {
    /// Opens `model.safetensors` read-only and locates `talker.model.text_embedding.weight`.
    pub fn open(model_path: &Path) -> Result<Self> {
        let shard = Shard::open(model_path)?;
        let entry = shard
            .tensors()
            .iter()
            .find(|t| t.name == TEXT_EMBEDDING_KEY)
            .cloned()
            .ok_or_else(|| {
                Qwen3TtsError::Admission(format!(
                    "missing `{TEXT_EMBEDDING_KEY}` in {}",
                    model_path.display()
                ))
            })?;
        if entry.dtype != Some(Dtype::BF16) || entry.shape.len() != 2 {
            return Err(Qwen3TtsError::Admission(format!(
                "invalid `{TEXT_EMBEDDING_KEY}`: dtype={:?}, shape={:?}",
                entry.dtype, entry.shape
            )));
        }
        let vocab_size = entry.shape[0] as usize;
        let hidden_size = entry.shape[1] as usize;
        Ok(MmapTextEmbedding {
            shard,
            entry,
            vocab_size,
            hidden_size,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Reads ONLY the requested `token_ids` rows from the mmap and decodes BF16 -> F32
    /// (`[token_ids.len(), hidden_size]`).
    pub fn lookup_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let raw = self.shard.bytes(&self.entry);
        let row_bytes = self.hidden_size * 2;
        let mut out = Vec::with_capacity(token_ids.len() * self.hidden_size);
        for &id in token_ids {
            let idx = id as usize;
            if idx >= self.vocab_size {
                return Err(Qwen3TtsError::InvalidInput(format!(
                    "text token id {id} out of range (vocab_size={})",
                    self.vocab_size
                )));
            }
            let start = idx * row_bytes;
            let row = &raw[start..start + row_bytes];
            for &chunk in row.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                out.push(bf16::from_bits(bits).to_f32());
            }
        }
        Ok(out)
    }

    /// Reads ONLY the requested `token_ids` rows as raw BF16 bytes (`[token_ids.len() * hidden_size * 2]`).
    pub fn lookup_bf16_bytes(&self, token_ids: &[u32]) -> Result<Vec<u8>> {
        let raw = self.shard.bytes(&self.entry);
        let row_bytes = self.hidden_size * 2;
        let mut out = Vec::with_capacity(token_ids.len() * row_bytes);
        for &id in token_ids {
            let idx = id as usize;
            if idx >= self.vocab_size {
                return Err(Qwen3TtsError::InvalidInput(format!(
                    "text token id {id} out of range (vocab_size={})",
                    self.vocab_size
                )));
            }
            let start = idx * row_bytes;
            out.extend_from_slice(&raw[start..start + row_bytes]);
        }
        Ok(out)
    }

    /// Advises the OS to drop resident pages from the mmap after prompt lookup if desired.
    pub fn release_pages(&self) {
        self.shard.release_pages();
    }
}
