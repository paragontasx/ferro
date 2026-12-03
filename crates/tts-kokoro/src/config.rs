//! Kokoro-82M `config.json` parser, validation, and phoneme vocabulary tokenization.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{KokoroError, Result};

/// Default sample rate of Kokoro-82M (`24 kHz`).
pub const SAMPLE_RATE: u32 = 24_000;

/// Maximum per-phoneme duration in frames (matches Kokoro `max_frames_per_phoneme = 100`).
pub const MAX_FRAMES_PER_PHONEME: u32 = 100;

/// ISTFTNet generator configuration inside `config.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IstftNetConfig {
    pub upsample_kernel_sizes: Vec<usize>,
    pub upsample_rates: Vec<usize>,
    pub gen_istft_hop_size: usize,
    pub gen_istft_n_fft: usize,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub resblock_kernel_sizes: Vec<usize>,
    pub upsample_initial_channel: usize,
}

impl IstftNetConfig {
    /// Total upsample factor from F0 frames (`2T`) to audio samples (`600 * T`).
    pub fn total_upsample_factor(&self) -> usize {
        self.upsample_rates
            .iter()
            .copied()
            .product::<usize>()
            .saturating_mul(self.gen_istft_hop_size)
    }

    /// Number of STFT frequency bins (`n_fft / 2 + 1`).
    pub fn n_freq(&self) -> usize {
        self.gen_istft_n_fft / 2 + 1
    }
}

fn default_embedding_size() -> usize {
    128
}

fn default_type_vocab_size() -> usize {
    2
}

fn default_layer_norm_eps() -> f32 {
    1e-12
}

/// PLBERT (ALBERT) configuration inside `config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlbertConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub dropout: f32,
    #[serde(default = "default_embedding_size")]
    pub embedding_size: usize,
    #[serde(default = "default_type_vocab_size")]
    pub type_vocab_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f32,
}

impl PlbertConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

/// Top-level Kokoro-82M model configuration parsed from `config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KokoroConfig {
    pub istftnet: IstftNetConfig,
    pub dim_in: usize,
    #[serde(default)]
    pub dropout: f32,
    pub hidden_dim: usize,
    pub max_conv_dim: usize,
    pub max_dur: usize,
    #[serde(default = "default_multispeaker")]
    pub multispeaker: bool,
    pub n_layer: usize,
    pub n_mels: usize,
    pub n_token: usize,
    pub style_dim: usize,
    pub text_encoder_kernel_size: usize,
    pub plbert: PlbertConfig,
    pub vocab: BTreeMap<String, u32>,
}

fn default_multispeaker() -> bool {
    true
}

impl KokoroConfig {
    /// Parses and validates `config.json` from a file path.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| KokoroError::io(path, e))?;
        let cfg: Self = serde_json::from_slice(&bytes).map_err(|e| KokoroError::json(path, e))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parses and validates `config.json` from a JSON string.
    pub fn from_json_str(s: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(s)
            .map_err(|e| KokoroError::Config(format!("JSON parse failed: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all architectural invariants required by the neural graph.
    pub fn validate(&self) -> Result<()> {
        if self.n_token == 0 || self.hidden_dim == 0 || self.style_dim == 0 || self.n_layer == 0 {
            return Err(KokoroError::Config(
                "n_token, hidden_dim, style_dim, and n_layer must be > 0".into(),
            ));
        }
        if !self.hidden_dim.is_multiple_of(2) {
            return Err(KokoroError::Config(format!(
                "hidden_dim ({}) must be even for BiLSTM",
                self.hidden_dim
            )));
        }
        if self.max_dur == 0 {
            return Err(KokoroError::Config("max_dur must be > 0".into()));
        }
        if self.text_encoder_kernel_size == 0 || self.text_encoder_kernel_size.is_multiple_of(2) {
            return Err(KokoroError::Config(format!(
                "text_encoder_kernel_size ({}) must be odd and >= 1",
                self.text_encoder_kernel_size
            )));
        }

        // PLBERT checks
        let p = &self.plbert;
        if p.hidden_size == 0
            || p.num_attention_heads == 0
            || p.intermediate_size == 0
            || p.num_hidden_layers == 0
            || p.embedding_size == 0
            || p.max_position_embeddings < 3
            || !p.hidden_size.is_multiple_of(p.num_attention_heads)
        {
            return Err(KokoroError::Config(format!(
                "invalid plbert config: hidden={}, heads={}, inter={}, layers={}, emb={}, max_pos={}",
                p.hidden_size,
                p.num_attention_heads,
                p.intermediate_size,
                p.num_hidden_layers,
                p.embedding_size,
                p.max_position_embeddings
            )));
        }

        // ISTFTNet checks
        let g = &self.istftnet;
        if g.upsample_rates.len() != 2 || g.upsample_kernel_sizes.len() != 2 {
            return Err(KokoroError::Config(format!(
                "Kokoro ISTFTNet requires 2 upsample stages, got rates={:?}, kernels={:?}",
                g.upsample_rates, g.upsample_kernel_sizes
            )));
        }
        if g.resblock_kernel_sizes.is_empty()
            || g.resblock_kernel_sizes.len() != g.resblock_dilation_sizes.len()
        {
            return Err(KokoroError::Config(
                "resblock_kernel_sizes and resblock_dilation_sizes length mismatch".into(),
            ));
        }
        for dils in &g.resblock_dilation_sizes {
            if dils.len() != 3 {
                return Err(KokoroError::Config(format!(
                    "expected 3 dilations per AdaINResBlock1, got {}",
                    dils.len()
                )));
            }
        }
        if g.gen_istft_n_fft == 0 || g.gen_istft_hop_size == 0 {
            return Err(KokoroError::Config(
                "gen_istft_n_fft and gen_istft_hop_size must be > 0".into(),
            ));
        }
        if !g.upsample_initial_channel.is_multiple_of(4) {
            return Err(KokoroError::Config(format!(
                "upsample_initial_channel ({}) must be divisible by 4",
                g.upsample_initial_channel
            )));
        }

        // Vocab checks: every key is a single Unicode scalar and ID < n_token.
        for (sym, &id) in &self.vocab {
            if sym.chars().count() != 1 {
                return Err(KokoroError::Config(format!(
                    "vocab symbol `{sym}` is not a single character"
                )));
            }
            if id as usize >= self.n_token {
                return Err(KokoroError::Config(format!(
                    "vocab id {id} for `{sym}` >= n_token ({})",
                    self.n_token
                )));
            }
        }
        Ok(())
    }

    /// Builds a fast `char -> u32` lookup table for phoneme tokenization.
    pub fn char_vocab(&self) -> HashMap<char, u32> {
        let mut map = HashMap::with_capacity(self.vocab.len());
        for (sym, &id) in &self.vocab {
            if let Some(ch) = sym.chars().next() {
                map.insert(ch, id);
            }
        }
        map
    }

    /// Converts an IPA phoneme string into Kokoro token IDs `[0, *ids, 0]`, dropping any
    /// characters absent from `vocab`.
    pub fn tokenize_phonemes(&self, phonemes: &str) -> Result<Vec<u32>> {
        let map = self.char_vocab();
        let mut ids = Vec::with_capacity(phonemes.chars().count() + 2);
        ids.push(0);
        for ch in phonemes.chars() {
            if let Some(&id) = map.get(&ch) {
                ids.push(id);
            }
        }
        ids.push(0);
        if ids.len() > self.plbert.max_position_embeddings {
            return Err(KokoroError::Input(format!(
                "phoneme sequence produces {} tokens > max_position_embeddings ({})",
                ids.len(),
                self.plbert.max_position_embeddings
            )));
        }
        Ok(ids)
    }
}
