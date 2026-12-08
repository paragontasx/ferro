//! Configuration parsing for `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` (`config.json` and
//! `speech_tokenizer/config.json`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Qwen3TtsError, Result};

/// Output PCM sample rate (`24 kHz`).
pub const SAMPLE_RATE: u32 = 24_000;

/// Codec frame rate (`12.5 Hz` = `24000 / 1920`).
pub const FRAME_RATE_HZ: f32 = 12.5;

/// PCM samples per 12Hz codec frame (`1,920` = `4 * 480`).
pub const SAMPLES_PER_FRAME: usize = 1_920;

/// Default streaming interval in seconds (`0.4 s` = `5` frames = `9,600` samples).
pub const DEFAULT_STREAMING_INTERVAL_SECS: f32 = 0.4;

/// Default left-context frame count for stateless chunked vocoder decode (`25` frames).
pub const DEFAULT_LEFT_CONTEXT_FRAMES: usize = 25;

/// First-chunk linear fade-in duration in samples (`5 ms` at `24 kHz` = `120` samples).
pub const FADE_IN_SAMPLES: usize = 120;

/// Default CustomVoice speaker name.
pub const DEFAULT_SPEAKER: &str = "serena";

/// Default synthesis language name.
pub const DEFAULT_LANGUAGE: &str = "English";

/// Quantization parameters stored in `config.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub group_size: u32,
    pub bits: u32,
    pub mode: String,
}

/// ECAPA-TDNN speaker encoder configuration (`Qwen3-TTS-12Hz-1.7B-Base` / `0.6B-Base`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeakerEncoderConfig {
    #[serde(default = "default_se_mel_dim")]
    pub mel_dim: usize,
    #[serde(default = "default_se_enc_dim")]
    pub enc_dim: usize,
    #[serde(default = "default_se_channels")]
    pub enc_channels: Vec<usize>,
    #[serde(default = "default_se_kernels")]
    pub enc_kernel_sizes: Vec<usize>,
    #[serde(default = "default_se_dilations")]
    pub enc_dilations: Vec<usize>,
    #[serde(default = "default_se_attn_ch")]
    pub enc_attention_channels: usize,
    #[serde(default = "default_se_scale")]
    pub enc_res2net_scale: usize,
    #[serde(default = "default_se_se_ch")]
    pub enc_se_channels: usize,
    #[serde(default = "default_se_sr")]
    pub sample_rate: u32,
}

fn default_se_mel_dim() -> usize {
    128
}
fn default_se_enc_dim() -> usize {
    2048
}
fn default_se_channels() -> Vec<usize> {
    vec![512, 512, 512, 512, 1536]
}
fn default_se_kernels() -> Vec<usize> {
    vec![5, 3, 3, 3, 1]
}
fn default_se_dilations() -> Vec<usize> {
    vec![1, 2, 3, 4, 1]
}
fn default_se_attn_ch() -> usize {
    128
}
fn default_se_scale() -> usize {
    8
}
fn default_se_se_ch() -> usize {
    128
}
fn default_se_sr() -> u32 {
    SAMPLE_RATE
}

/// Top-level `config.json` for `Qwen3-TTS`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen3TtsConfig {
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub tts_model_size: String,
    pub tts_model_type: String,
    pub tokenizer_type: String,
    pub im_start_token_id: u32,
    pub im_end_token_id: u32,
    pub assistant_token_id: u32,
    pub tts_pad_token_id: u32,
    pub tts_bos_token_id: u32,
    pub tts_eos_token_id: u32,
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
    #[serde(default)]
    pub quantization_config: Option<QuantizationConfig>,
    pub talker_config: TalkerConfig,
    #[serde(default)]
    pub speaker_encoder_config: Option<SpeakerEncoderConfig>,
}

impl Qwen3TtsConfig {
    /// Parses and validates `config.json` from a file path.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Returns the effective quantization descriptor (`quantization` or `quantization_config`).
    pub fn effective_quantization(&self) -> Option<&QuantizationConfig> {
        self.quantization
            .as_ref()
            .or(self.quantization_config.as_ref())
    }

    /// Returns true if this checkpoint is the `0.6B` (`"0b6"`) variant where CustomVoice drops
    /// `instruct` to `None`.
    pub fn is_0b6(&self) -> bool {
        self.tts_model_size.eq_ignore_ascii_case("0b6")
    }

    /// Returns true if this checkpoint is a `1.7B` (`"1b7"`) checkpoint.
    pub fn is_1b7(&self) -> bool {
        self.tts_model_size.eq_ignore_ascii_case("1b7")
    }

    /// Returns true if this checkpoint is a voice-cloning `Base` model (`tts_model_type == "base"`).
    pub fn is_base(&self) -> bool {
        self.tts_model_type.eq_ignore_ascii_case("base")
    }

    /// Returns true when Talker hidden size differs from CodePredictor hidden size (e.g. `1.7B`: `2048 -> 1024`).
    pub fn needs_mtp_projection(&self) -> bool {
        self.talker_config.hidden_size != self.talker_config.code_predictor_config.hidden_size
    }

    /// Validates all required architectural invariants.
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "qwen3_tts" {
            return Err(Qwen3TtsError::Config(format!(
                "expected model_type `qwen3_tts`, got `{}`",
                self.model_type
            )));
        }
        let q = self.effective_quantization().ok_or_else(|| {
            Qwen3TtsError::Config("missing quantization / quantization_config block".into())
        })?;
        if q.bits != 8 || q.group_size != 64 || q.mode != "affine" {
            return Err(Qwen3TtsError::Config(format!(
                "unsupported quantization: bits={}, group_size={}, mode=`{}` (expected 8-bit g64 affine)",
                q.bits, q.group_size, q.mode
            )));
        }
        self.talker_config.validate()?;
        Ok(())
    }
}

/// MRoPE metadata inside `talker_config.rope_scaling`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RopeScalingConfig {
    #[serde(default)]
    pub interleaved: bool,
    #[serde(default)]
    pub mrope_section: Vec<u32>,
    #[serde(default)]
    pub rope_type: Option<String>,
}

/// `talker_config` block inside `config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TalkerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub attention_bias: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingConfig>,
    pub max_position_embeddings: usize,
    pub vocab_size: usize,
    pub text_hidden_size: usize,
    pub text_vocab_size: usize,
    pub num_code_groups: usize,
    pub codec_bos_id: u32,
    pub codec_eos_token_id: u32,
    pub codec_pad_id: u32,
    pub codec_think_id: u32,
    pub codec_nothink_id: u32,
    pub codec_think_bos_id: u32,
    pub codec_think_eos_id: u32,
    #[serde(default)]
    pub spk_id: BTreeMap<String, u32>,
    #[serde(default)]
    pub codec_language_id: BTreeMap<String, u32>,
    pub code_predictor_config: CodePredictorConfig,
}

impl TalkerConfig {
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 || !self.hidden_size.is_multiple_of(64) {
            return Err(Qwen3TtsError::Config(format!(
                "talker hidden_size {} must be a nonzero multiple of 64",
                self.hidden_size
            )));
        }
        if self.intermediate_size == 0 || !self.intermediate_size.is_multiple_of(64) {
            return Err(Qwen3TtsError::Config(format!(
                "talker intermediate_size {} must be a nonzero multiple of 64",
                self.intermediate_size
            )));
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Qwen3TtsError::Config(format!(
                "invalid talker GQA heads: q={}, kv={}",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(Qwen3TtsError::Config(format!(
                "invalid talker head_dim {}",
                self.head_dim
            )));
        }
        if self.num_code_groups < 2 {
            return Err(Qwen3TtsError::Config(format!(
                "num_code_groups {} must be >= 2",
                self.num_code_groups
            )));
        }
        if self.vocab_size < 2048 || (self.codec_eos_token_id as usize) >= self.vocab_size {
            return Err(Qwen3TtsError::Config(format!(
                "invalid talker vocab_size {} / eos {}",
                self.vocab_size, self.codec_eos_token_id
            )));
        }
        self.code_predictor_config.validate(self.num_code_groups)?;
        Ok(())
    }

    /// Resolves a CustomVoice speaker name (case-insensitive) to its codec token ID.
    pub fn resolve_speaker(&self, speaker: &str) -> Result<u32> {
        let key = speaker.trim().to_ascii_lowercase();
        if let Some(&id) = self.spk_id.get(&key) {
            return Ok(id);
        }
        for (name, &id) in &self.spk_id {
            if name.eq_ignore_ascii_case(&key) {
                return Ok(id);
            }
        }
        let known: Vec<&str> = self.spk_id.keys().map(String::as_str).collect();
        Err(Qwen3TtsError::InvalidInput(format!(
            "unknown speaker `{speaker}`; supported speakers: {}",
            known.join(", ")
        )))
    }

    /// Resolves a language name (`"auto"` -> `None`; otherwise case-insensitive lookup).
    pub fn resolve_language(&self, language: &str) -> Result<Option<u32>> {
        let trimmed = language.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(None);
        }
        let key = trimmed.to_ascii_lowercase();
        if let Some(&id) = self.codec_language_id.get(&key) {
            return Ok(Some(id));
        }
        for (name, &id) in &self.codec_language_id {
            if name.eq_ignore_ascii_case(&key) {
                return Ok(Some(id));
            }
        }
        let known: Vec<&str> = self.codec_language_id.keys().map(String::as_str).collect();
        Err(Qwen3TtsError::InvalidInput(format!(
            "unknown language `{language}`; supported languages: auto, {}",
            known.join(", ")
        )))
    }
}

/// `code_predictor_config` block inside `talker_config`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CodePredictorConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub attention_bias: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    pub num_code_groups: usize,
}

impl CodePredictorConfig {
    pub fn validate(&self, talker_code_groups: usize) -> Result<()> {
        if self.hidden_size == 0 || !self.hidden_size.is_multiple_of(64) {
            return Err(Qwen3TtsError::Config(format!(
                "code_predictor hidden_size {} must be a nonzero multiple of 64",
                self.hidden_size
            )));
        }
        if self.num_code_groups != talker_code_groups {
            return Err(Qwen3TtsError::Config(format!(
                "code_predictor num_code_groups {} != talker {}",
                self.num_code_groups, talker_code_groups
            )));
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Qwen3TtsError::Config(format!(
                "invalid code_predictor GQA heads: q={}, kv={}",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        Ok(())
    }

    /// Number of acoustic codebooks predicted per frame (`num_code_groups - 1 = 15`).
    pub fn num_steps(&self) -> usize {
        self.num_code_groups - 1
    }
}

/// Top-level `speech_tokenizer/config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeechTokenizerConfig {
    pub model_type: String,
    pub output_sample_rate: u32,
    pub decode_upsample_rate: usize,
    pub decoder_config: VocoderDecoderConfig,
}

impl SpeechTokenizerConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.model_type != "qwen3_tts_tokenizer_12hz" {
            return Err(Qwen3TtsError::Config(format!(
                "expected speech_tokenizer model_type `qwen3_tts_tokenizer_12hz`, got `{}`",
                self.model_type
            )));
        }
        if self.output_sample_rate != SAMPLE_RATE {
            return Err(Qwen3TtsError::Config(format!(
                "expected output_sample_rate {SAMPLE_RATE}, got {}",
                self.output_sample_rate
            )));
        }
        if self.decode_upsample_rate != SAMPLES_PER_FRAME {
            return Err(Qwen3TtsError::Config(format!(
                "expected decode_upsample_rate {SAMPLES_PER_FRAME}, got {}",
                self.decode_upsample_rate
            )));
        }
        self.decoder_config.validate()?;
        Ok(())
    }
}

/// `decoder_config` inside `speech_tokenizer/config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VocoderDecoderConfig {
    pub latent_dim: usize,
    pub codebook_dim: usize,
    pub codebook_size: usize,
    pub decoder_dim: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub num_quantizers: usize,
    pub num_semantic_quantizers: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub layer_scale_initial_scale: f32,
    pub upsample_rates: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
    pub vector_quantization_hidden_dimension: usize,
}

impl VocoderDecoderConfig {
    /// Codebook embedding vector width (`codebook_dim / 2 = 256`, matching safetensors `[2048, 256]`).
    pub fn codebook_embed_dim(&self) -> usize {
        self.codebook_dim / 2
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_quantizers != 16 || self.num_semantic_quantizers != 1 {
            return Err(Qwen3TtsError::Config(format!(
                "expected 16 quantizers (1 semantic), got {} ({} semantic)",
                self.num_quantizers, self.num_semantic_quantizers
            )));
        }
        let prod_up: usize = self.upsampling_ratios.iter().product();
        let prod_dec: usize = self.upsample_rates.iter().product();
        if prod_up * prod_dec != SAMPLES_PER_FRAME {
            return Err(Qwen3TtsError::Config(format!(
                "upsample product {prod_up} * {prod_dec} != {SAMPLES_PER_FRAME}"
            )));
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err(Qwen3TtsError::Config(
                "vocoder pre_transformer attention heads must be > 0".into(),
            ));
        }
        Ok(())
    }
}
