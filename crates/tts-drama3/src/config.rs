//! Configuration parsing and invariants for Fish Audio Drama 3 packs.
//!
//! Supports BOTH:
//! - Clean-room Ferro EXL3 mixed-precision packs (`drama3-exl3-k192-2.5bpw`: `E=192` or `256`
//!   EXL3 `mcg` routed experts with per-expert `K in {2, 3}`, MLX 8-bit g64 affine dense/tower/head).
//! - Standard MLX mixed-quant packs (`mlx-community/fish-audio-drama-3-3bit` / `4bit` / `8bit`:
//!   `E=256` or `192` `switch_mlp` routed experts at 3/4/8-bit g64, MLX 8-bit g64 dense/tower/head).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use ops::q_affine::{QAffineBits, QAffineGroup};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Drama3Error, Result};

/// Native Fish S1 DAC output sample rate (`44.1 kHz`).
pub const NATIVE_SAMPLE_RATE: u32 = 44_100;

/// Live WebSocket output sample rate (`24 kHz`, resampled by exact `80 / 147` polyphase FIR).
pub const LIVE_SAMPLE_RATE: u32 = 24_000;

/// Audio samples per Fish S1 DAC frame at `44.1 kHz` (`2048` = `2 * 2 * 8 * 8 * 4 * 2`).
pub const SAMPLES_PER_FRAME: usize = 2_048;

/// Codec frame rate (`44100 / 2048 ≈ 21.5332 Hz`).
pub const FRAME_RATE_HZ: f32 = NATIVE_SAMPLE_RATE as f32 / SAMPLES_PER_FRAME as f32;

/// Default first streamed chunk size in codec frames (`4` frames ≈ `185.8 ms` @ 44.1 kHz).
pub const DEFAULT_FIRST_CHUNK_FRAMES: usize = 4;

/// Default subsequent streaming interval in seconds (`0.32 s` ≈ `7` frames).
pub const DEFAULT_STREAMING_INTERVAL_SECS: f32 = 0.32;

/// First-chunk linear fade-in duration at `44.1 kHz` (`5 ms` ≈ `220` samples).
pub const FADE_IN_SAMPLES_44K: usize = 220;

/// Default LRU voice-prefix cache capacity (holds encoded Fish DAC codes + post-ref KV/SSM checkpoints).
pub const DEFAULT_VOICE_CACHE_CAPACITY: usize = 8;

/// Default reference voice name under `~/.lowatt/voices/<name>.{wav,txt}`.
pub const DEFAULT_VOICE_NAME: &str = "relay-drama3";

/// Maximum supported reference WAV duration in seconds (`30 s`).
pub const MAX_REFERENCE_AUDIO_SECS: f32 = 30.0;

/// Number of codebooks per Drama 3 frame (`1` semantic + `9` residual acoustic = `10`).
pub const NUM_CODEBOOKS: usize = 10;

/// Number of residual acoustic codebooks predicted by the MTP Audio Tower.
pub const NUM_RESIDUAL_CODEBOOKS: usize = 9;

/// Number of shared enrichment transformer blocks in the Audio Tower.
pub const TOWER_SHARED_LAYERS: usize = 4;

/// Top-level `config.json` for Fish Audio Drama 3.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Drama3Config {
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub eos_token_id: u32,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub audio_pad_token_id: Option<u32>,
    pub semantic_start_token_id: u32,
    pub semantic_end_token_id: u32,
    pub text_config: TextConfig,
    pub audio_decoder_config: AudioDecoderConfig,
    #[serde(default)]
    pub quantization: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub exl3_experts: Option<Exl3ExpertsMeta>,
}

/// Optional metadata block emitted by `tools/exl3_cook/drama3_cook.py` for EXL3 expert packs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Exl3ExpertsMeta {
    pub format: String,
    pub codebook: String,
    pub num_experts: usize,
    #[serde(default)]
    pub avg_k_bpw: Option<f32>,
    #[serde(default)]
    pub candidate: Option<String>,
    #[serde(default)]
    pub pruning_source: Option<String>,
}

/// Backbone (`Qwen3.5-MoE` hybrid Gated DeltaNet + full GQA) configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_full_attn_interval")]
    pub full_attention_interval: usize,
    #[serde(default = "default_linear_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_linear_key_head_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_linear_value_head_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_linear_num_key_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_linear_num_value_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
}

fn default_full_attn_interval() -> usize {
    4
}
fn default_linear_conv_kernel() -> usize {
    4
}
fn default_linear_key_head_dim() -> usize {
    128
}
fn default_linear_value_head_dim() -> usize {
    128
}
fn default_linear_num_key_heads() -> usize {
    16
}
fn default_linear_num_value_heads() -> usize {
    32
}
fn default_rope_theta() -> f32 {
    10_000_000.0
}
fn default_partial_rotary() -> f32 {
    0.25
}
fn default_true() -> bool {
    true
}
fn default_max_pos() -> usize {
    32_768
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
}

/// 13-block Audio MTP Tower configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioDecoderConfig {
    pub dim: usize,
    pub intermediate_size: usize,
    pub n_head: usize,
    pub n_local_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_tower_shared")]
    pub num_shared_layers: usize,
    #[serde(default = "default_num_codebooks")]
    pub num_codebooks: usize,
    #[serde(default = "default_cb_vocab")]
    pub vocab_size: usize,
    #[serde(default = "default_tower_rope_base")]
    pub rope_base: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    #[serde(default = "default_true")]
    pub attention_qkv_gate: bool,
}

fn default_tower_shared() -> usize {
    TOWER_SHARED_LAYERS
}
fn default_num_codebooks() -> usize {
    NUM_CODEBOOKS
}
fn default_cb_vocab() -> usize {
    4096
}
fn default_tower_rope_base() -> f32 {
    10_000_000.0
}
fn default_norm_eps() -> f32 {
    1e-6
}

/// Per-linear MLX affine quantization descriptor parsed from `config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QAffineSpec {
    pub bits: QAffineBits,
    pub group_size: QAffineGroup,
}

/// How routed MoE experts are stored in a Drama 3 pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drama3ExpertFormat {
    /// Clean-room Ferro EXL3 trellis (`mcg` or `mul1`, uniform or mixed `K in {2, 3, 4}`).
    Exl3,
    /// MLX stacked `switch_mlp` unsigned affine (`bits in {3, 4, 6, 8}`, `group_size in {32, 64, 128}`).
    MlxQAffine(QAffineSpec),
}

impl Drama3Config {
    /// Reads and validates `config.json` from `path`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Returns the number of semantic tokens (`semantic_end - semantic_start + 1 = 4096`).
    pub fn semantic_vocab_size(&self) -> usize {
        (self.semantic_end_token_id - self.semantic_start_token_id) as usize + 1
    }

    /// Returns the total candidate count in `semantic_head` (`4096` semantic + `1` EOS = `4097`).
    pub fn semantic_head_rows(&self) -> usize {
        self.semantic_vocab_size() + 1
    }

    /// Effective backbone RoPE base (`1e7`).
    pub fn backbone_rope_theta(&self) -> f32 {
        self.text_config
            .rope_parameters
            .as_ref()
            .map_or(self.text_config.rope_theta, |r| r.rope_theta)
    }

    /// Effective backbone rotary dimension (`head_dim * partial_rotary_factor = 64`).
    pub fn backbone_rotary_dim(&self) -> usize {
        let factor = self
            .text_config
            .rope_parameters
            .as_ref()
            .map_or(self.text_config.partial_rotary_factor, |r| {
                r.partial_rotary_factor
            });
        ((self.text_config.head_dim as f32 * factor).round() as usize).max(2)
    }

    /// Effective tower rotary dimension (`head_dim * partial_rotary_factor = 64`).
    pub fn tower_rotary_dim(&self) -> usize {
        ((self.audio_decoder_config.head_dim as f32
            * self.audio_decoder_config.partial_rotary_factor)
            .round() as usize)
            .max(2)
    }

    /// Returns `true` if backbone layer `layer_idx` uses Gated DeltaNet linear attention
    /// (`false` means full gated GQA attention, every 4th layer `3, 7, 11, ..., 39`).
    pub fn is_linear_layer(&self, layer_idx: usize) -> bool {
        if let Some(ty) = self.text_config.layer_types.get(layer_idx) {
            return ty == "linear_attention";
        }
        !(layer_idx + 1).is_multiple_of(self.text_config.full_attention_interval.max(1))
    }

    /// Looks up the per-module MLX affine spec from `config.json`'s `quantization` map, falling
    /// back to the top-level `bits` / `group_size` defaults if present.
    pub fn quant_spec_for(&self, module_prefix: &str) -> Option<QAffineSpec> {
        let q = self.quantization.as_ref()?;
        let default_bits = q.get("bits").and_then(Value::as_u64).map(|v| v as u32);
        let default_gs = q
            .get("group_size")
            .and_then(Value::as_u64)
            .map(|v| v as u32);

        if let Some(Value::Object(obj)) = q.get(module_prefix) {
            let bits = obj
                .get("bits")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .or(default_bits)?;
            let gs = obj
                .get("group_size")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .or(default_gs)?;
            return Some(QAffineSpec {
                bits: QAffineBits::from_bits(bits)?,
                group_size: QAffineGroup::from_group_size(gs)?,
            });
        }
        Some(QAffineSpec {
            bits: QAffineBits::from_bits(default_bits?)?,
            group_size: QAffineGroup::from_group_size(default_gs?)?,
        })
    }

    /// Validates Drama 3 architectural invariants.
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "fish_drama3" {
            return Err(Drama3Error::Config(format!(
                "expected model_type `fish_drama3`, got `{}`",
                self.model_type
            )));
        }
        if self.semantic_end_token_id <= self.semantic_start_token_id {
            return Err(Drama3Error::Config(format!(
                "invalid semantic token range {}..={}",
                self.semantic_start_token_id, self.semantic_end_token_id
            )));
        }
        let tc = &self.text_config;
        if tc.hidden_size == 0 || !tc.hidden_size.is_multiple_of(128) {
            return Err(Drama3Error::Config(format!(
                "backbone hidden_size {} must be a nonzero multiple of 128",
                tc.hidden_size
            )));
        }
        if tc.num_hidden_layers == 0 {
            return Err(Drama3Error::Config("num_hidden_layers must be > 0".into()));
        }
        if tc.num_experts == 0
            || tc.num_experts_per_tok == 0
            || tc.num_experts_per_tok > tc.num_experts
        {
            return Err(Drama3Error::Config(format!(
                "invalid MoE expert counts: num_experts={}, top_k={}",
                tc.num_experts, tc.num_experts_per_tok
            )));
        }
        if tc.moe_intermediate_size == 0 || !tc.moe_intermediate_size.is_multiple_of(128) {
            return Err(Drama3Error::Config(format!(
                "moe_intermediate_size {} must be a nonzero multiple of 128",
                tc.moe_intermediate_size
            )));
        }
        if tc.num_attention_heads == 0
            || tc.num_key_value_heads == 0
            || !tc
                .num_attention_heads
                .is_multiple_of(tc.num_key_value_heads)
        {
            return Err(Drama3Error::Config(format!(
                "invalid backbone GQA heads: q={}, kv={}",
                tc.num_attention_heads, tc.num_key_value_heads
            )));
        }
        if tc.linear_num_value_heads == 0
            || tc.linear_num_key_heads == 0
            || !tc
                .linear_num_value_heads
                .is_multiple_of(tc.linear_num_key_heads)
        {
            return Err(Drama3Error::Config(format!(
                "invalid linear_attn heads: k={}, v={}",
                tc.linear_num_key_heads, tc.linear_num_value_heads
            )));
        }
        let ac = &self.audio_decoder_config;
        if ac.dim != tc.hidden_size {
            return Err(Drama3Error::Config(format!(
                "tower dim {} != backbone hidden_size {}",
                ac.dim, tc.hidden_size
            )));
        }
        if ac.num_codebooks != NUM_CODEBOOKS {
            return Err(Drama3Error::Config(format!(
                "expected {NUM_CODEBOOKS} codebooks, got {}",
                ac.num_codebooks
            )));
        }
        if ac.n_head == 0 || ac.n_local_heads == 0 || !ac.n_head.is_multiple_of(ac.n_local_heads) {
            return Err(Drama3Error::Config(format!(
                "invalid tower GQA heads: q={}, kv={}",
                ac.n_head, ac.n_local_heads
            )));
        }
        Ok(())
    }
}
