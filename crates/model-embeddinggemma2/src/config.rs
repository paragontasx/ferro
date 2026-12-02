//! Strict parsers for EmbeddingGemma 2 `config.json` and `1_Pooling/config.json`.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::error::{Eg2Error, Result};

/// Top-level `config.json` for `embedding_gemma2`.
#[derive(Clone, Debug, PartialEq)]
pub struct Eg2Config {
    pub model_type: String,
    pub text_config: TextConfig,
    pub quantization: Option<QuantizationConfig>,
    pub has_vision_config: bool,
    pub has_audio_config: bool,
}

/// Attention pattern of a single encoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayerType {
    SlidingAttention,
    FullAttention,
}

/// Per-layer attention override (for example, full-attention layers `05, 11, 17, 23` with
/// `head_dim = 512` and `num_key_value_heads = 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerLayerAttnConfig {
    pub head_dim: Option<u32>,
    pub num_key_value_heads: Option<u32>,
}

/// RoPE parameters for one attention kind (`sliding_attention` or `full_attention`).
#[derive(Clone, Debug, PartialEq)]
pub struct RopeParams {
    pub rope_theta: f32,
    pub rope_type: String,
}

/// Text backbone configuration (`text_config` inside `config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct TextConfig {
    pub model_type: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub hidden_size_per_layer_input: u32,
    pub intermediate_size: u32,
    pub embedding_dim: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub sliding_window: u32,
    pub rms_norm_eps: f32,
    pub hidden_activation: String,
    pub attention_bias: bool,
    pub max_position_embeddings: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub layer_types: Vec<LayerType>,
    pub per_layer_config: BTreeMap<usize, PerLayerAttnConfig>,
    pub rope_sliding: RopeParams,
    pub rope_full: RopeParams,
}

/// MLX-style group quantization metadata (`bits = 8, group_size = 64, mode = "affine"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizationConfig {
    pub bits: u32,
    pub group_size: u32,
    pub mode: String,
}

/// Pooling mode from `1_Pooling/config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolingMode {
    Mean,
}

/// Sentence-Transformers pooling module configuration (`1_Pooling/config.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolingConfig {
    pub embedding_dimension: u32,
    pub pooling_mode: PoolingMode,
    pub include_prompt: bool,
}

impl TextConfig {
    /// Attention pattern (`sliding_attention` or `full_attention`) for `layer_idx`.
    pub fn layer_type(&self, layer_idx: usize) -> LayerType {
        self.layer_types[layer_idx]
    }

    /// Head dimension for `layer_idx`, honoring `per_layer_config` overrides.
    pub fn layer_head_dim(&self, layer_idx: usize) -> u32 {
        self.per_layer_config
            .get(&layer_idx)
            .and_then(|c| c.head_dim)
            .unwrap_or(self.head_dim)
    }

    /// Number of KV heads for `layer_idx`, honoring `per_layer_config` overrides.
    pub fn layer_num_kv_heads(&self, layer_idx: usize) -> u32 {
        self.per_layer_config
            .get(&layer_idx)
            .and_then(|c| c.num_key_value_heads)
            .unwrap_or(self.num_key_value_heads)
    }

    /// RoPE base theta for `layer_idx` (`10_000.0` sliding vs `1_000_000.0` full on EG2).
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        match self.layer_type(layer_idx) {
            LayerType::SlidingAttention => self.rope_sliding.rope_theta,
            LayerType::FullAttention => self.rope_full.rope_theta,
        }
    }

    /// Symmetric sliding-window radius `r` (`|i - j| <= r`) or `None` for full attention.
    pub fn layer_window(&self, layer_idx: usize) -> Option<u32> {
        match self.layer_type(layer_idx) {
            LayerType::SlidingAttention => Some(self.sliding_window),
            LayerType::FullAttention => None,
        }
    }

    /// Total query projection width `num_attention_heads * layer_head_dim(i)`.
    pub fn layer_q_dim(&self, layer_idx: usize) -> u32 {
        self.num_attention_heads * self.layer_head_dim(layer_idx)
    }

    /// Total key/value projection width `layer_num_kv_heads(i) * layer_head_dim(i)`.
    pub fn layer_kv_dim(&self, layer_idx: usize) -> u32 {
        self.layer_num_kv_heads(layer_idx) * self.layer_head_dim(layer_idx)
    }

    /// Maximum query projection width across all layers.
    pub fn max_q_dim(&self) -> u32 {
        (0..self.num_hidden_layers as usize)
            .map(|i| self.layer_q_dim(i))
            .max()
            .unwrap_or(0)
    }

    /// Maximum key/value projection width across all layers.
    pub fn max_kv_dim(&self) -> u32 {
        (0..self.num_hidden_layers as usize)
            .map(|i| self.layer_kv_dim(i))
            .max()
            .unwrap_or(0)
    }
}

#[derive(Deserialize)]
struct RawConfig {
    model_type: String,
    text_config: RawTextConfig,
    #[serde(default)]
    quantization: Option<RawQuantConfig>,
    #[serde(default)]
    quantization_config: Option<RawQuantConfig>,
    #[serde(default)]
    vision_config: Option<serde_json::Value>,
    #[serde(default)]
    audio_config: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct RawQuantConfig {
    bits: u32,
    group_size: u32,
    mode: String,
}

#[derive(Deserialize)]
struct RawPerLayerConfig {
    #[serde(default)]
    head_dim: Option<u32>,
    #[serde(default)]
    num_key_value_heads: Option<u32>,
}

#[derive(Deserialize)]
struct RawRopeParams {
    rope_theta: f32,
    #[serde(default = "default_rope_type")]
    rope_type: String,
}

fn default_rope_type() -> String {
    "default".to_string()
}

#[derive(Deserialize)]
struct RawRopeParametersMap {
    sliding_attention: RawRopeParams,
    full_attention: RawRopeParams,
}

#[derive(Deserialize)]
struct RawTextConfig {
    #[serde(default = "default_text_model_type")]
    model_type: String,
    vocab_size: u32,
    hidden_size: u32,
    hidden_size_per_layer_input: u32,
    intermediate_size: u32,
    embedding_dim: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    sliding_window: u32,
    rms_norm_eps: f32,
    hidden_activation: String,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: u32,
    #[serde(default = "default_bos")]
    bos_token_id: u32,
    #[serde(default = "default_eos")]
    eos_token_id: u32,
    #[serde(default)]
    pad_token_id: u32,
    layer_types: Vec<String>,
    #[serde(default)]
    per_layer_config: BTreeMap<String, RawPerLayerConfig>,
    rope_parameters: RawRopeParametersMap,
}

fn default_text_model_type() -> String {
    "embedding_gemma2_text".to_string()
}
fn default_max_pos() -> u32 {
    262_144
}
fn default_bos() -> u32 {
    2
}
fn default_eos() -> u32 {
    1
}

#[derive(Deserialize)]
struct RawPoolingConfig {
    embedding_dimension: u32,
    pooling_mode: String,
    #[serde(default = "default_true")]
    include_prompt: bool,
}

fn default_true() -> bool {
    true
}

impl Eg2Config {
    /// Parses `config.json` from raw JSON bytes with strict validation.
    pub fn from_json_bytes(bytes: &[u8], path: &Path) -> Result<Self> {
        let raw: RawConfig = serde_json::from_slice(bytes).map_err(|e| Eg2Error::Json {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
        Self::from_raw(raw)
    }

    /// Reads and parses `<dir>/config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).map_err(|e| Eg2Error::io(&path, e))?;
        Self::from_json_bytes(&bytes, &path)
    }

    fn from_raw(raw: RawConfig) -> Result<Self> {
        if raw.model_type != "embedding_gemma2" {
            return Err(Eg2Error::Config(format!(
                "expected model_type = \"embedding_gemma2\", got {:?}",
                raw.model_type
            )));
        }
        let tc = raw.text_config;
        if tc.num_hidden_layers == 0 {
            return Err(Eg2Error::Config("num_hidden_layers must be > 0".into()));
        }
        if tc.hidden_size == 0
            || tc.hidden_size_per_layer_input == 0
            || tc.intermediate_size == 0
            || tc.embedding_dim == 0
            || tc.vocab_size == 0
            || tc.num_attention_heads == 0
            || tc.num_key_value_heads == 0
            || tc.head_dim == 0
        {
            return Err(Eg2Error::Config(
                "all text dimensions must be nonzero".into(),
            ));
        }
        if tc.hidden_activation != "gelu_pytorch_tanh" {
            return Err(Eg2Error::Config(format!(
                "unsupported hidden_activation {:?} (expected \"gelu_pytorch_tanh\")",
                tc.hidden_activation
            )));
        }
        if tc.attention_bias {
            return Err(Eg2Error::Config(
                "attention_bias = true is not supported".into(),
            ));
        }
        if !tc.rms_norm_eps.is_finite() || tc.rms_norm_eps <= 0.0 {
            return Err(Eg2Error::Config(format!(
                "invalid rms_norm_eps {}",
                tc.rms_norm_eps
            )));
        }
        if tc.layer_types.len() != tc.num_hidden_layers as usize {
            return Err(Eg2Error::Config(format!(
                "layer_types length {} does not match num_hidden_layers {}",
                tc.layer_types.len(),
                tc.num_hidden_layers
            )));
        }

        let mut layer_types = Vec::with_capacity(tc.layer_types.len());
        for (i, lt) in tc.layer_types.iter().enumerate() {
            match lt.as_str() {
                "sliding_attention" => layer_types.push(LayerType::SlidingAttention),
                "full_attention" => layer_types.push(LayerType::FullAttention),
                other => {
                    return Err(Eg2Error::Config(format!(
                        "layer {i}: unsupported layer_type {other:?}"
                    )));
                }
            }
        }

        let mut per_layer_config = BTreeMap::new();
        for (k, v) in tc.per_layer_config {
            let idx: usize = k.parse().map_err(|_| {
                Eg2Error::Config(format!("invalid per_layer_config layer index key {k:?}"))
            })?;
            if idx >= tc.num_hidden_layers as usize {
                return Err(Eg2Error::Config(format!(
                    "per_layer_config index {idx} out of range 0..{}",
                    tc.num_hidden_layers
                )));
            }
            if let Some(hd) = v.head_dim
                && (hd == 0 || !hd.is_multiple_of(2))
            {
                return Err(Eg2Error::Config(format!(
                    "layer {idx}: per_layer_config head_dim {hd} must be a positive even integer"
                )));
            }
            if let Some(nkv) = v.num_key_value_heads
                && (nkv == 0 || !tc.num_attention_heads.is_multiple_of(nkv))
            {
                return Err(Eg2Error::Config(format!(
                    "layer {idx}: num_attention_heads {} not divisible by per_layer num_key_value_heads {nkv}",
                    tc.num_attention_heads
                )));
            }
            per_layer_config.insert(
                idx,
                PerLayerAttnConfig {
                    head_dim: v.head_dim,
                    num_key_value_heads: v.num_key_value_heads,
                },
            );
        }

        if !tc.head_dim.is_multiple_of(2) {
            return Err(Eg2Error::Config(format!(
                "head_dim {} must be even for RoPE",
                tc.head_dim
            )));
        }
        if !tc
            .num_attention_heads
            .is_multiple_of(tc.num_key_value_heads)
        {
            return Err(Eg2Error::Config(format!(
                "num_attention_heads {} not divisible by num_key_value_heads {}",
                tc.num_attention_heads, tc.num_key_value_heads
            )));
        }

        let validate_rope = |name: &str, r: RawRopeParams| -> Result<RopeParams> {
            if !r.rope_theta.is_finite() || r.rope_theta <= 0.0 {
                return Err(Eg2Error::Config(format!(
                    "rope_parameters.{name}.rope_theta must be positive and finite, got {}",
                    r.rope_theta
                )));
            }
            if r.rope_type != "default" {
                return Err(Eg2Error::Config(format!(
                    "rope_parameters.{name}.rope_type {:?} unsupported (expected \"default\")",
                    r.rope_type
                )));
            }
            Ok(RopeParams {
                rope_theta: r.rope_theta,
                rope_type: r.rope_type,
            })
        };
        let rope_sliding =
            validate_rope("sliding_attention", tc.rope_parameters.sliding_attention)?;
        let rope_full = validate_rope("full_attention", tc.rope_parameters.full_attention)?;

        let raw_q = raw.quantization.or(raw.quantization_config);
        let quantization = match raw_q {
            Some(q) => {
                if q.bits != 8 || q.group_size != 64 || q.mode != "affine" {
                    return Err(Eg2Error::Config(format!(
                        "unsupported quantization {{bits={}, group_size={}, mode={:?}}} (expected bits=8, group_size=64, mode=\"affine\")",
                        q.bits, q.group_size, q.mode
                    )));
                }
                Some(QuantizationConfig {
                    bits: q.bits,
                    group_size: q.group_size,
                    mode: q.mode,
                })
            }
            None => None,
        };

        let text_config = TextConfig {
            model_type: tc.model_type,
            vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            hidden_size_per_layer_input: tc.hidden_size_per_layer_input,
            intermediate_size: tc.intermediate_size,
            embedding_dim: tc.embedding_dim,
            num_hidden_layers: tc.num_hidden_layers,
            num_attention_heads: tc.num_attention_heads,
            num_key_value_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            sliding_window: tc.sliding_window,
            rms_norm_eps: tc.rms_norm_eps,
            hidden_activation: tc.hidden_activation,
            attention_bias: tc.attention_bias,
            max_position_embeddings: tc.max_position_embeddings,
            bos_token_id: tc.bos_token_id,
            eos_token_id: tc.eos_token_id,
            pad_token_id: tc.pad_token_id,
            layer_types,
            per_layer_config,
            rope_sliding,
            rope_full,
        };

        // Ensure head dimensions stay within `ops::bidir_attn` bounds.
        for i in 0..text_config.num_hidden_layers as usize {
            let hd = text_config.layer_head_dim(i);
            if hd > ops::BIDIR_ATTN_MAX_HEAD_DIM {
                return Err(Eg2Error::Config(format!(
                    "layer {i}: head_dim {hd} exceeds bidir_attn limit {}",
                    ops::BIDIR_ATTN_MAX_HEAD_DIM
                )));
            }
        }

        Ok(Eg2Config {
            model_type: raw.model_type,
            text_config,
            quantization,
            has_vision_config: raw.vision_config.is_some(),
            has_audio_config: raw.audio_config.is_some(),
        })
    }
}

impl PoolingConfig {
    /// Parses `1_Pooling/config.json` from raw JSON bytes.
    pub fn from_json_bytes(bytes: &[u8], path: &Path) -> Result<Self> {
        let raw: RawPoolingConfig = serde_json::from_slice(bytes).map_err(|e| Eg2Error::Json {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
        let pooling_mode = match raw.pooling_mode.as_str() {
            "mean" => PoolingMode::Mean,
            other => {
                return Err(Eg2Error::Config(format!(
                    "unsupported pooling_mode {other:?} (expected \"mean\")"
                )));
            }
        };
        if raw.embedding_dimension == 0 {
            return Err(Eg2Error::Config(
                "1_Pooling/config.json: embedding_dimension must be > 0".into(),
            ));
        }
        Ok(PoolingConfig {
            embedding_dimension: raw.embedding_dimension,
            pooling_mode,
            include_prompt: raw.include_prompt,
        })
    }

    /// Reads `<dir>/1_Pooling/config.json` if present, otherwise returns `Ok(None)`.
    pub fn from_dir_optional(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join("1_Pooling").join("config.json");
        if !path.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(&path).map_err(|e| Eg2Error::io(&path, e))?;
        Ok(Some(Self::from_json_bytes(&bytes, &path)?))
    }
}
