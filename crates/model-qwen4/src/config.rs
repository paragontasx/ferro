//! Strict parsers and validators for Qwen4 (`qwen4_moe` / `qwen4_moe_text`) `config.json`.
//!
//! Supports:
//! - Nested multimodal `config.json` (`model_type == "qwen4_moe"` with `text_config` and optional `vision_config`)
//! - Flat text-only `config.json` (`model_type == "qwen4_moe_text"`)
//! - MLX `quantization` / `quantization_config` with global `{bits, group_size, mode}` and per-tensor mixed overrides
//!   (such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hrnax_format::{HrnaxConfig, validate_quantization_config};
use hrnax_ref::{AttnTier, HeadTier, QuantizationConfig as HrnaxQuantizationConfig};
use serde::{Deserialize, Serialize};

use crate::error::{Qwen4Error, Result};

/// Attention layer kind in the Qwen4 hybrid backbone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

/// Output gate activation used by `Qwen4MoeTextRMSNormGated` and QSA output gating.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputGateType {
    Sigmoid,
    Silu,
}

/// Quantization parameters for an MLX affine tensor or default pack policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationSpec {
    pub bits: u32,
    pub group_size: u32,
    pub mode: String,
}

/// Global MLX quantization configuration plus optional per-module mixed-bit overrides.
///
/// An override value of `None` means the module was marked `false` (explicitly kept unquantized).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub default: QuantizationSpec,
    pub overrides: BTreeMap<String, Option<QuantizationSpec>>,
}

impl QuantizationConfig {
    /// Looks up the effective quantization spec for a module prefix (exact or longest prefix match).
    pub fn spec_for(&self, module_prefix: &str) -> Option<&QuantizationSpec> {
        if let Some(ov) = self.overrides.get(module_prefix) {
            return ov.as_ref();
        }
        let mut best: Option<(&str, &Option<QuantizationSpec>)> = None;
        for (key, val) in &self.overrides {
            if module_prefix.starts_with(key.as_str())
                && module_prefix
                    .as_bytes()
                    .get(key.len())
                    .is_some_and(|&b| b == b'.')
                && best.is_none_or(|(bk, _)| key.len() > bk.len())
            {
                best = Some((key.as_str(), val));
            }
        }
        match best {
            Some((_, ov)) => ov.as_ref(),
            None => Some(&self.default),
        }
    }
}

/// Vision encoder configuration (`qwen4_moe_vision`, 27L ViT on 35B-A3B).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionConfig {
    pub depth: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub spatial_merge_size: u32,
    pub out_hidden_size: u32,
    pub num_position_embeddings: u32,
    pub hidden_act: String,
}

impl VisionConfig {
    /// RGB input channel count (`3`).
    pub const fn in_channels(&self) -> u32 {
        3
    }

    /// Per-head dimension (`hidden_size / num_heads`, `72` on 35B-A3B).
    pub const fn head_dim(&self) -> u32 {
        self.hidden_size / self.num_heads
    }

    /// Flattened patch input dimension (`3 * temporal_patch_size * patch_size * patch_size`).
    pub const fn patch_in_dim(&self) -> u32 {
        self.in_channels() * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Number of raw patches collapsed into one merged vision token (`spatial_merge_size^2`).
    pub const fn merge_unit(&self) -> u32 {
        self.spatial_merge_size * self.spatial_merge_size
    }

    /// Merger intermediate width (`hidden_size * spatial_merge_size^2`).
    pub const fn merged_hidden_size(&self) -> u32 {
        self.hidden_size * self.merge_unit()
    }

    /// Smart-resize pixel alignment factor (`patch_size * spatial_merge_size`, `32` on 35B-A3B).
    pub const fn factor(&self) -> u32 {
        self.patch_size * self.spatial_merge_size
    }

    /// Grid side length of the learned square `pos_embed` table (`sqrt(num_position_embeddings)`).
    pub fn num_grid_per_side(&self) -> u32 {
        (self.num_position_embeddings as f64).sqrt().round() as u32
    }

    /// Compact 2-block vision config for fast unit/parity tests (`depth=2, hidden=32, inter=64,
    /// num_heads=4, patch=4, temporal=2, merge=2, num_pos=16`).
    pub fn tiny_toy(out_hidden_size: u32) -> Self {
        Self {
            depth: 2,
            hidden_size: 32,
            intermediate_size: 64,
            num_heads: 4,
            patch_size: 4,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size,
            num_position_embeddings: 16,
            hidden_act: "gelu_pytorch_tanh".to_string(),
        }
    }
}

/// Text backbone configuration (`qwen4_moe_text`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextConfig {
    pub model_type: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub max_position_embeddings: u32,
    pub rms_norm_eps: f32,
    pub hidden_act: String,
    pub full_attention_interval: u32,
    pub layer_types: Vec<LayerType>,

    // Gated DeltaNet linear attention
    pub linear_num_key_heads: u32,
    pub linear_num_value_heads: u32,
    pub linear_key_head_dim: u32,
    pub linear_value_head_dim: u32,
    pub linear_conv_kernel_dim: u32,
    pub mamba_ssm_dtype: String,
    pub output_gate_type: OutputGateType,

    // QSA full attention + compressed MQA indexer
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub mrope_interleaved: bool,
    pub mrope_section: [u32; 3],
    pub indexer_n_heads: u32,
    pub indexer_kv_heads: u32,
    pub indexer_head_dim: u32,
    pub indexer_compress_ratio: u32,
    pub indexer_budget: u32,

    // 4-stream Hyper-Connections
    pub hc_count: u32,
    pub hc_lowrank: u32,

    // Sparse MoE + shared expert
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_expert_intermediate_size: u32,
    pub norm_topk_prob: bool,

    // PLE hashed n-gram embeddings
    pub ple_layer_ids: Vec<u32>,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub ple_embed_dim: u32,
    pub ple_conv_kernel_size: u32,
    pub ple_conv_dilation: u32,
    pub ngram_vocab_size_base: u64,
    pub split_ngram_parts: u32,
    pub ple_seed: u64,
}

impl TextConfig {
    /// Width of the multi-stream Hyper-Connection hidden state: `hc_count * hidden_size`.
    pub const fn hc_width(&self) -> u32 {
        self.hc_count * self.hidden_size
    }

    /// Number of Gated DeltaNet linear-attention layers.
    pub fn num_linear_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&lt| lt == LayerType::LinearAttention)
            .count()
    }

    /// Number of QSA full-attention layers.
    pub fn num_full_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&lt| lt == LayerType::FullAttention)
            .count()
    }

    /// Total channel width of Gated DeltaNet `in_proj_qkv` / `conv1d`.
    pub const fn linear_conv_dim(&self) -> u32 {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Number of rotary dimensions (`head_dim * partial_rotary_factor`).
    pub fn rotary_dim(&self) -> u32 {
        (self.head_dim as f32 * self.partial_rotary_factor).round() as u32
    }

    /// Total number of PLE n-gram lookup heads: `(ngram_size - 1) * heads_per_ngram`.
    pub const fn ple_total_heads(&self) -> u32 {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Per-head embedding dimension in the PLE table: `ple_embed_dim / ple_total_heads()`.
    pub const fn ple_head_dim(&self) -> u32 {
        self.ple_embed_dim / self.ple_total_heads()
    }

    /// Returns `true` if 0-indexed layer `layer_idx` has a PLE block.
    ///
    /// Note: `ple_layer_ids` in HF `config.json` is 1-indexed (`[2]` -> 0-indexed `layers.1`).
    pub fn has_ple_at(&self, layer_idx: usize) -> bool {
        let one_based = (layer_idx as u32).saturating_add(1);
        self.ple_layer_ids.contains(&one_based)
    }

    /// Returns the ordinal index (`0..ple_layer_ids.len()`) if `layer_idx` has a PLE block.
    pub fn ple_ordinal_at(&self, layer_idx: usize) -> Option<usize> {
        let one_based = (layer_idx as u32).saturating_add(1);
        self.ple_layer_ids.iter().position(|&id| id == one_based)
    }
}

/// Top-level Qwen4 configuration parsed from `config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen4Config {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub language_model_only: bool,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    /// EOS token ID used by PLE `_shift_right_ignore_eos` boundary resets (`248044` on 35B-A3B).
    pub ple_eos_token_id: u32,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub text_config: TextConfig,
    pub vision_config: Option<VisionConfig>,
    pub quantization: Option<QuantizationConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hrnax: Option<HrnaxQuantizationConfig>,
    #[serde(default)]
    pub is_exl3: bool,
    #[serde(default)]
    pub exlr8_e4m3: bool,
}

impl Qwen4Config {
    /// Exact verified configuration of `Qwen/Qwen4-35B-A3B` (`PLAN-qwen4-35b-a3b.md §1.1`).
    pub fn full_35b_a3b() -> Self {
        let num_hidden_layers = 40u32;
        let full_attention_interval = 4u32;
        let layer_types = (0..num_hidden_layers)
            .map(|i| {
                if (i + 1).is_multiple_of(full_attention_interval) {
                    LayerType::FullAttention
                } else {
                    LayerType::LinearAttention
                }
            })
            .collect();

        Qwen4Config {
            model_type: "qwen4_moe".to_string(),
            architectures: vec!["Qwen4MoeForConditionalGeneration".to_string()],
            language_model_only: false,
            tie_word_embeddings: false,
            bos_token_id: 248_044,
            eos_token_ids: vec![248_046, 248_044],
            ple_eos_token_id: 248_044,
            vision_start_token_id: Some(248_053),
            vision_end_token_id: Some(248_054),
            image_token_id: Some(248_056),
            video_token_id: Some(248_057),
            text_config: TextConfig {
                model_type: "qwen4_moe_text".to_string(),
                vocab_size: 248_320,
                hidden_size: 2048,
                num_hidden_layers,
                max_position_embeddings: 1_048_576,
                rms_norm_eps: 1e-6,
                hidden_act: "silu".to_string(),
                full_attention_interval,
                layer_types,
                linear_num_key_heads: 16,
                linear_num_value_heads: 32,
                linear_key_head_dim: 128,
                linear_value_head_dim: 128,
                linear_conv_kernel_dim: 4,
                mamba_ssm_dtype: "float32".to_string(),
                output_gate_type: OutputGateType::Sigmoid,
                num_attention_heads: 16,
                num_key_value_heads: 2,
                head_dim: 256,
                partial_rotary_factor: 0.25,
                rope_theta: 10_000_000.0,
                mrope_interleaved: true,
                mrope_section: [11, 11, 10],
                indexer_n_heads: 4,
                indexer_kv_heads: 1,
                indexer_head_dim: 128,
                indexer_compress_ratio: 4,
                indexer_budget: 2048,
                hc_count: 4,
                hc_lowrank: 256,
                num_experts: 256,
                num_experts_per_tok: 8,
                moe_intermediate_size: 512,
                shared_expert_intermediate_size: 512,
                norm_topk_prob: true,
                ple_layer_ids: vec![2],
                ngram_size: 3,
                heads_per_ngram: 8,
                ple_embed_dim: 2048,
                ple_conv_kernel_size: 4,
                ple_conv_dilation: 3,
                ngram_vocab_size_base: 10_000_000,
                split_ngram_parts: 128,
                ple_seed: 1234,
            },
            vision_config: Some(VisionConfig {
                depth: 27,
                hidden_size: 1152,
                intermediate_size: 4304,
                num_heads: 16,
                patch_size: 16,
                temporal_patch_size: 2,
                spatial_merge_size: 2,
                out_hidden_size: 2048,
                num_position_embeddings: 2304,
                hidden_act: "gelu_pytorch_tanh".to_string(),
            }),
            quantization: None,
            hrnax: None,
            is_exl3: false,
            exlr8_e4m3: false,
        }
    }

    /// Tiny 4-layer synthetic config (3 GatedDeltaNet + 1 QSA, PLE at 0-indexed layer 1)
    /// used by `toypack` and unit/oracle tests.
    pub fn tiny_toy() -> Self {
        Qwen4Config {
            model_type: "qwen4_moe".to_string(),
            architectures: vec!["Qwen4MoeForConditionalGeneration".to_string()],
            language_model_only: true,
            tie_word_embeddings: false,
            bos_token_id: 2,
            eos_token_ids: vec![3, 2],
            ple_eos_token_id: 2,
            vision_start_token_id: None,
            vision_end_token_id: None,
            image_token_id: None,
            video_token_id: None,
            text_config: TextConfig {
                model_type: "qwen4_moe_text".to_string(),
                vocab_size: 64,
                hidden_size: 32,
                num_hidden_layers: 4,
                max_position_embeddings: 256,
                rms_norm_eps: 1e-6,
                hidden_act: "silu".to_string(),
                full_attention_interval: 4,
                layer_types: vec![
                    LayerType::LinearAttention,
                    LayerType::LinearAttention,
                    LayerType::LinearAttention,
                    LayerType::FullAttention,
                ],
                linear_num_key_heads: 2,
                linear_num_value_heads: 4,
                linear_key_head_dim: 8,
                linear_value_head_dim: 8,
                linear_conv_kernel_dim: 4,
                mamba_ssm_dtype: "float32".to_string(),
                output_gate_type: OutputGateType::Sigmoid,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 16,
                partial_rotary_factor: 0.25,
                rope_theta: 10_000.0,
                mrope_interleaved: true,
                mrope_section: [1, 1, 0],
                indexer_n_heads: 2,
                indexer_kv_heads: 1,
                indexer_head_dim: 8,
                indexer_compress_ratio: 4,
                indexer_budget: 8,
                hc_count: 4,
                hc_lowrank: 16,
                num_experts: 4,
                num_experts_per_tok: 2,
                moe_intermediate_size: 16,
                shared_expert_intermediate_size: 16,
                norm_topk_prob: true,
                ple_layer_ids: vec![2],
                ngram_size: 3,
                heads_per_ngram: 2,
                ple_embed_dim: 32,
                ple_conv_kernel_size: 4,
                ple_conv_dilation: 3,
                ngram_vocab_size_base: 64,
                split_ngram_parts: 4,
                ple_seed: 1234,
            },
            vision_config: None,
            quantization: None,
            hrnax: None,
            is_exl3: false,
            exlr8_e4m3: false,
        }
    }

    /// Compact 4-layer 128-aligned synthetic config (`H=128`, `I=128`, `E=8`, `V=256`,
    /// `hc_width=512`, `hc_lowrank=128`, `v_total=256`, `q_total=256`) for `hrnax-v6` GPU/CPU
    /// parity and Zipf head (`t8_rows=128`, `t4_rows=128`) tests.
    pub fn tiny_hrnax() -> Self {
        Qwen4Config {
            model_type: "qwen4_moe".to_string(),
            architectures: vec!["Qwen4MoeForConditionalGeneration".to_string()],
            language_model_only: true,
            tie_word_embeddings: false,
            bos_token_id: 2,
            eos_token_ids: vec![3, 2],
            ple_eos_token_id: 2,
            vision_start_token_id: None,
            vision_end_token_id: None,
            image_token_id: None,
            video_token_id: None,
            text_config: TextConfig {
                model_type: "qwen4_moe_text".to_string(),
                vocab_size: 256,
                hidden_size: 128,
                num_hidden_layers: 4,
                max_position_embeddings: 512,
                rms_norm_eps: 1e-6,
                hidden_act: "silu".to_string(),
                full_attention_interval: 4,
                layer_types: vec![
                    LayerType::LinearAttention,
                    LayerType::LinearAttention,
                    LayerType::LinearAttention,
                    LayerType::FullAttention,
                ],
                linear_num_key_heads: 2,
                linear_num_value_heads: 4,
                linear_key_head_dim: 64,
                linear_value_head_dim: 64,
                linear_conv_kernel_dim: 4,
                mamba_ssm_dtype: "float32".to_string(),
                output_gate_type: OutputGateType::Sigmoid,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 64,
                partial_rotary_factor: 0.25,
                rope_theta: 10_000.0,
                mrope_interleaved: true,
                mrope_section: [3, 3, 2],
                indexer_n_heads: 2,
                indexer_kv_heads: 1,
                indexer_head_dim: 32,
                indexer_compress_ratio: 4,
                indexer_budget: 8,
                hc_count: 4,
                hc_lowrank: 128,
                num_experts: 8,
                num_experts_per_tok: 2,
                moe_intermediate_size: 128,
                shared_expert_intermediate_size: 128,
                norm_topk_prob: true,
                ple_layer_ids: vec![2],
                ngram_size: 3,
                heads_per_ngram: 4,
                ple_embed_dim: 128,
                ple_conv_kernel_size: 4,
                ple_conv_dilation: 3,
                ngram_vocab_size_base: 128,
                split_ngram_parts: 4,
                ple_seed: 1234,
            },
            vision_config: None,
            quantization: None,
            hrnax: None,
            is_exl3: false,
            exlr8_e4m3: false,
        }
    }

    /// Compact 4-layer 128-aligned EXL3/EXLR8 synthetic config for `ToyPackKind::Exl3Mixed`.
    pub fn tiny_exl3_toy(exlr8_e4m3: bool) -> Self {
        let mut cfg = Self::tiny_hrnax();
        cfg.is_exl3 = true;
        cfg.exlr8_e4m3 = exlr8_e4m3;
        cfg
    }

    /// Validates and returns the parsed `hrnax-v6` configuration, if this pack uses HR-NAX.
    pub fn hrnax_config(&self) -> Result<Option<HrnaxConfig>> {
        let Some(ref hq) = self.hrnax else {
            return Ok(None);
        };
        let hc = validate_quantization_config(hq)
            .map_err(|e| Qwen4Error::Config(format!("invalid hrnax quantization_config: {e}")))?;
        Ok(Some(hc))
    }

    /// Tiny 4-layer multimodal synthetic config (identical text backbone to [`Self::tiny_toy`]
    /// with a 2-block `VisionConfig::tiny_toy(32)` and vision special token IDs `58..=61`).
    pub fn tiny_toy_multimodal() -> Self {
        let mut cfg = Self::tiny_toy();
        cfg.language_model_only = false;
        cfg.vision_start_token_id = Some(58);
        cfg.vision_end_token_id = Some(59);
        cfg.image_token_id = Some(60);
        cfg.video_token_id = Some(61);
        let out_h = cfg.text_config.hidden_size;
        cfg.vision_config = Some(VisionConfig::tiny_toy(out_h));
        cfg
    }

    /// Parses `config.json` from raw bytes with strict architectural invariant checks.
    pub fn from_json_bytes(bytes: &[u8], path: &Path) -> Result<Self> {
        let raw_val: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Qwen4Error::Json {
                path: path.to_path_buf(),
                message: e.to_string(),
            })?;
        let obj = raw_val.as_object().ok_or_else(|| Qwen4Error::Json {
            path: path.to_path_buf(),
            message: "top-level config.json must be a JSON object".into(),
        })?;
        let model_type = obj
            .get("model_type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Qwen4Error::Config("missing string field `model_type`".into()))?
            .to_string();

        let (raw_text_val, raw_top) = match model_type.as_str() {
            "qwen4_moe" => {
                let tc = obj.get("text_config").ok_or_else(|| {
                    Qwen4Error::Config("model_type \"qwen4_moe\" requires `text_config`".into())
                })?;
                (tc.clone(), raw_val.clone())
            }
            "qwen4_moe_text" => (raw_val.clone(), raw_val.clone()),
            other => {
                return Err(Qwen4Error::Config(format!(
                    "expected model_type \"qwen4_moe\" or \"qwen4_moe_text\", got {other:?}"
                )));
            }
        };

        let top: RawTopMeta = serde_json::from_value(raw_top).map_err(|e| Qwen4Error::Json {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
        let mut tc: RawTextConfig =
            serde_json::from_value(raw_text_val).map_err(|e| Qwen4Error::Json {
                path: path.to_path_buf(),
                message: e.to_string(),
            })?;

        let (quantization, hrnax, is_exl3, exlr8_e4m3) =
            match top.quantization.or(top.quantization_config) {
                Some(v) if is_hrnax_quant_value(&v) => {
                    let hq: HrnaxQuantizationConfig = serde_json::from_value(v).map_err(|e| {
                        Qwen4Error::Config(format!("invalid hrnax quantization_config: {e}"))
                    })?;
                    (None, Some(hq), false, false)
                }
                Some(v) if is_exl3_quant_value(&v) => (None, None, true, detect_exlr8_e4m3(&v)),
                Some(v) => (Some(parse_quantization_value(&v)?), None, false, false),
                None => (None, None, false, false),
            };

        let vision_config = match top.vision_config {
            Some(v) if !v.is_null() => Some(parse_vision_config(v)?),
            _ => None,
        };

        let bos_token_id = top.bos_token_id.or(tc.bos_token_id).unwrap_or(248_044);
        let eos_token_ids = top
            .eos_token_id
            .or_else(|| tc.eos_token_id.take())
            .map(IntOrVec::into_vec)
            .unwrap_or_else(|| vec![248_046, 248_044]);
        if eos_token_ids.is_empty() {
            return Err(Qwen4Error::Config("eos_token_id must not be empty".into()));
        }
        let ple_eos_token_id = tc
            .ple_eos_token_id
            .or(top.ple_eos_token_id)
            .unwrap_or_else(|| {
                if eos_token_ids.contains(&bos_token_id) {
                    bos_token_id
                } else {
                    eos_token_ids[0]
                }
            });

        let text_config = build_and_validate_text_config(tc)?;

        let cfg = Qwen4Config {
            model_type,
            architectures: top.architectures,
            language_model_only: top.language_model_only,
            tie_word_embeddings: top.tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            ple_eos_token_id,
            vision_start_token_id: top.vision_start_token_id,
            vision_end_token_id: top.vision_end_token_id,
            image_token_id: top.image_token_id,
            video_token_id: top.video_token_id,
            text_config,
            vision_config,
            quantization,
            hrnax,
            is_exl3,
            exlr8_e4m3,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Reads and parses `<dir>/config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).map_err(|e| Qwen4Error::io(&path, e))?;
        Self::from_json_bytes(&bytes, &path)
    }

    /// Validates all architectural invariants on an already-constructed `Qwen4Config`.
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "qwen4_moe" && self.model_type != "qwen4_moe_text" {
            return Err(Qwen4Error::Config(format!(
                "unsupported model_type {:?}",
                self.model_type
            )));
        }
        validate_text_config(&self.text_config)?;
        if let Some(ref vc) = self.vision_config {
            validate_vision_config(vc, &self.text_config)?;
        }
        if self.quantization.is_some() && self.hrnax.is_some() {
            return Err(Qwen4Error::Config(
                "config cannot declare both MLX `quantization` and `hrnax`".into(),
            ));
        }
        if let Some(ref q) = self.quantization {
            validate_quant_spec("default", &q.default)?;
            for (k, ov) in &q.overrides {
                if let Some(spec) = ov {
                    validate_quant_spec(k, spec)?;
                }
            }
        }
        if let Some(ref hq) = self.hrnax {
            let hc = validate_quantization_config(hq).map_err(|e| {
                Qwen4Error::Config(format!("invalid hrnax quantization_config: {e}"))
            })?;
            validate_hrnax_qwen4(&hc, &self.text_config, self.tie_word_embeddings)?;
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum IntOrVec {
    One(u32),
    Many(Vec<u32>),
}

impl IntOrVec {
    fn into_vec(self) -> Vec<u32> {
        match self {
            IntOrVec::One(v) => vec![v],
            IntOrVec::Many(v) => v,
        }
    }
}

#[derive(Deserialize)]
struct RawTopMeta {
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    language_model_only: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    bos_token_id: Option<u32>,
    #[serde(default)]
    eos_token_id: Option<IntOrVec>,
    #[serde(default)]
    ple_eos_token_id: Option<u32>,
    #[serde(default)]
    vision_start_token_id: Option<u32>,
    #[serde(default)]
    vision_end_token_id: Option<u32>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    vision_config: Option<serde_json::Value>,
    #[serde(default)]
    quantization: Option<serde_json::Value>,
    #[serde(default)]
    quantization_config: Option<serde_json::Value>,
}

#[derive(Deserialize, Default)]
struct RawRopeParameters {
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    #[serde(default)]
    mrope_interleaved: Option<bool>,
    #[serde(default)]
    mrope_section: Option<[u32; 3]>,
}

#[derive(Deserialize)]
struct RawTextConfig {
    #[serde(default = "default_text_model_type")]
    model_type: String,
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    #[serde(default = "default_max_position_embeddings")]
    max_position_embeddings: u32,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_hidden_act")]
    hidden_act: String,
    #[serde(default = "default_full_attention_interval")]
    full_attention_interval: u32,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    bos_token_id: Option<u32>,
    #[serde(default)]
    eos_token_id: Option<IntOrVec>,
    #[serde(default)]
    ple_eos_token_id: Option<u32>,

    // Gated DeltaNet
    #[serde(default = "default_lin_k_heads")]
    linear_num_key_heads: u32,
    #[serde(default = "default_lin_v_heads")]
    linear_num_value_heads: u32,
    #[serde(default = "default_lin_dim")]
    linear_key_head_dim: u32,
    #[serde(default = "default_lin_dim")]
    linear_value_head_dim: u32,
    #[serde(default = "default_conv_k")]
    linear_conv_kernel_dim: u32,
    #[serde(default = "default_mamba_dtype")]
    mamba_ssm_dtype: String,
    #[serde(default = "default_output_gate_type")]
    output_gate_type: String,

    // QSA
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    mrope_interleaved: Option<bool>,
    #[serde(default)]
    mrope_section: Option<[u32; 3]>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParameters>,
    #[serde(default)]
    rope_scaling: Option<RawRopeParameters>,
    #[serde(default = "default_indexer_n_heads")]
    indexer_n_heads: u32,
    #[serde(default = "default_indexer_kv_heads")]
    indexer_kv_heads: u32,
    #[serde(default = "default_indexer_head_dim")]
    indexer_head_dim: u32,
    #[serde(default = "default_indexer_compress_ratio")]
    indexer_compress_ratio: u32,
    #[serde(default = "default_indexer_budget")]
    indexer_budget: u32,

    // Hyper-Connections
    #[serde(default = "default_hc_count")]
    hc_count: u32,
    #[serde(default = "default_hc_lowrank")]
    hc_lowrank: u32,

    // MoE
    num_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
    shared_expert_intermediate_size: u32,
    #[serde(default = "default_true")]
    norm_topk_prob: bool,

    // PLE
    #[serde(default)]
    ple_layer_ids: Vec<u32>,
    #[serde(default = "default_ngram_size")]
    ngram_size: u32,
    #[serde(default = "default_heads_per_ngram")]
    heads_per_ngram: u32,
    #[serde(default)]
    ple_embed_dim: Option<u32>,
    #[serde(default = "default_conv_k")]
    ple_conv_kernel_size: u32,
    #[serde(default)]
    ple_conv_dilation: Option<u32>,
    #[serde(default = "default_ngram_vocab_base")]
    ngram_vocab_size_base: u64,
    #[serde(default = "default_split_ngram_parts")]
    split_ngram_parts: u32,
    #[serde(default = "default_ple_seed")]
    ple_seed: u64,
}

fn default_text_model_type() -> String {
    "qwen4_moe_text".to_string()
}
fn default_max_position_embeddings() -> u32 {
    1_048_576
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_full_attention_interval() -> u32 {
    4
}
fn default_lin_k_heads() -> u32 {
    16
}
fn default_lin_v_heads() -> u32 {
    32
}
fn default_lin_dim() -> u32 {
    128
}
fn default_conv_k() -> u32 {
    4
}
fn default_mamba_dtype() -> String {
    "float32".to_string()
}
fn default_output_gate_type() -> String {
    "sigmoid".to_string()
}
fn default_indexer_n_heads() -> u32 {
    4
}
fn default_indexer_kv_heads() -> u32 {
    1
}
fn default_indexer_head_dim() -> u32 {
    128
}
fn default_indexer_compress_ratio() -> u32 {
    4
}
fn default_indexer_budget() -> u32 {
    2048
}
fn default_hc_count() -> u32 {
    4
}
fn default_hc_lowrank() -> u32 {
    256
}
fn default_true() -> bool {
    true
}
fn default_ngram_size() -> u32 {
    3
}
fn default_heads_per_ngram() -> u32 {
    8
}
fn default_ngram_vocab_base() -> u64 {
    10_000_000
}
fn default_split_ngram_parts() -> u32 {
    128
}
fn default_ple_seed() -> u64 {
    1234
}

fn parse_vision_config(val: serde_json::Value) -> Result<VisionConfig> {
    #[derive(Deserialize)]
    struct RawVision {
        #[serde(default = "def_v_depth")]
        depth: u32,
        #[serde(default = "def_v_hidden")]
        hidden_size: u32,
        #[serde(default = "def_v_inter")]
        intermediate_size: u32,
        #[serde(default = "def_v_heads")]
        num_heads: u32,
        #[serde(default = "def_v_patch")]
        patch_size: u32,
        #[serde(default = "def_v_tpatch")]
        temporal_patch_size: u32,
        #[serde(default = "def_v_merge")]
        spatial_merge_size: u32,
        #[serde(default = "def_v_out")]
        out_hidden_size: u32,
        #[serde(default = "def_v_pos")]
        num_position_embeddings: u32,
        #[serde(default = "def_v_act")]
        hidden_act: String,
    }
    fn def_v_depth() -> u32 {
        27
    }
    fn def_v_hidden() -> u32 {
        1152
    }
    fn def_v_inter() -> u32 {
        4304
    }
    fn def_v_heads() -> u32 {
        16
    }
    fn def_v_patch() -> u32 {
        16
    }
    fn def_v_tpatch() -> u32 {
        2
    }
    fn def_v_merge() -> u32 {
        2
    }
    fn def_v_out() -> u32 {
        2048
    }
    fn def_v_pos() -> u32 {
        2304
    }
    fn def_v_act() -> String {
        "gelu_pytorch_tanh".to_string()
    }

    let rv: RawVision = serde_json::from_value(val)
        .map_err(|e| Qwen4Error::Config(format!("invalid vision_config: {e}")))?;
    Ok(VisionConfig {
        depth: rv.depth,
        hidden_size: rv.hidden_size,
        intermediate_size: rv.intermediate_size,
        num_heads: rv.num_heads,
        patch_size: rv.patch_size,
        temporal_patch_size: rv.temporal_patch_size,
        spatial_merge_size: rv.spatial_merge_size,
        out_hidden_size: rv.out_hidden_size,
        num_position_embeddings: rv.num_position_embeddings,
        hidden_act: rv.hidden_act,
    })
}

fn is_hrnax_quant_value(val: &serde_json::Value) -> bool {
    val.as_object()
        .and_then(|o| o.get("quant_method"))
        .and_then(|v| v.as_str())
        == Some("hrnax")
}

fn is_exl3_quant_value(val: &serde_json::Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if let Some(m) = obj.get("quant_method").and_then(|v| v.as_str())
        && (m.eq_ignore_ascii_case("exl3") || m.eq_ignore_ascii_case("exlr8"))
    {
        return true;
    }
    if let Some(f) = obj.get("format").and_then(|v| v.as_str()) {
        let lower = f.to_ascii_lowercase();
        if lower.starts_with("exl3") || lower.starts_with("exlr8") {
            return true;
        }
    }
    false
}

fn detect_exlr8_e4m3(val: &serde_json::Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if obj
        .get("quant_method")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("exlr8"))
    {
        return true;
    }
    if obj
        .get("format")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.to_ascii_lowercase().starts_with("exlr8"))
    {
        return true;
    }
    if obj.get("e4m3").and_then(|v| v.as_bool()) == Some(true)
        || obj.get("fp8").and_then(|v| v.as_bool()) == Some(true)
    {
        return true;
    }
    obj.get("codebook")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.to_ascii_lowercase().contains("e4m3"))
}

fn validate_hrnax_qwen4(
    hc: &HrnaxConfig,
    tc: &TextConfig,
    tie_word_embeddings: bool,
) -> Result<()> {
    if !hc.is_v6() || !hc.is_qwen4() {
        return Err(Qwen4Error::Config(format!(
            "Qwen4 HR-NAX requires format_version=6 and model_family=\"qwen4\" (got v{}, {:?})",
            hc.format_version, hc.model_family
        )));
    }
    if hc.layers() != Some(tc.num_hidden_layers) {
        return Err(Qwen4Error::Config(format!(
            "hrnax-v6 layer count {:?} != text_config.num_hidden_layers {}",
            hc.layers(),
            tc.num_hidden_layers
        )));
    }
    if !tc.hidden_size.is_multiple_of(128) || !tc.moe_intermediate_size.is_multiple_of(128) {
        return Err(Qwen4Error::Config(format!(
            "hrnax-v6 requires hidden_size ({}) and moe_intermediate_size ({}) divisible by 128",
            tc.hidden_size, tc.moe_intermediate_size
        )));
    }
    let shared_tier = hc.shared_expert_tier.unwrap_or(AttnTier::T8);
    if shared_tier != AttnTier::Bf16 && !tc.shared_expert_intermediate_size.is_multiple_of(128) {
        return Err(Qwen4Error::Config(format!(
            "hrnax-v6 non-BF16 shared_expert requires shared_expert_intermediate_size ({}) divisible by 128",
            tc.shared_expert_intermediate_size
        )));
    }
    if hc.head_tier == HeadTier::ZipfT8T4 {
        let n8 = hc.head_t8_rows.unwrap_or(0);
        if n8 == 0 || n8 >= tc.vocab_size {
            return Err(Qwen4Error::Config(format!(
                "hrnax-v6 zipf head_t8_rows ({n8}) must be in 1..{}",
                tc.vocab_size
            )));
        }
    }
    if tie_word_embeddings && hc.int8_embed {
        return Err(Qwen4Error::Config(
            "hrnax-v6 int8_embed cannot be combined with tie_word_embeddings".into(),
        ));
    }
    for l in 0..tc.num_hidden_layers {
        let gu = hc.gu_tier_counts(l).ok_or_else(|| {
            Qwen4Error::Config(format!("hrnax-v6 missing gate_up tier counts at layer {l}"))
        })?;
        let dn = hc.dn_tier_counts(l).ok_or_else(|| {
            Qwen4Error::Config(format!("hrnax-v6 missing down tier counts at layer {l}"))
        })?;
        let gu_sum = gu[0] + gu[1] + gu[2] + gu[3];
        let dn_sum = dn[0] + dn[1] + dn[2] + dn[3];
        if gu_sum != tc.num_experts || dn_sum != tc.num_experts {
            return Err(Qwen4Error::Config(format!(
                "hrnax-v6 layer {l}: expert counts gu={gu:?} (sum {gu_sum}), dn={dn:?} (sum {dn_sum}) != num_experts {}",
                tc.num_experts
            )));
        }
        if hc.attn_tier(l) != Some(AttnTier::Bf16) {
            match tc.layer_types[l as usize] {
                LayerType::LinearAttention => {
                    let v_tot = tc.linear_num_value_heads * tc.linear_value_head_dim;
                    if !v_tot.is_multiple_of(128) {
                        return Err(Qwen4Error::Config(format!(
                            "hrnax-v6 layer {l} linear_attn out_proj in_features ({v_tot}) must be divisible by 128"
                        )));
                    }
                }
                LayerType::FullAttention => {
                    let q_tot = tc.num_attention_heads * tc.head_dim;
                    if !q_tot.is_multiple_of(128) {
                        return Err(Qwen4Error::Config(format!(
                            "hrnax-v6 layer {l} self_attn o_proj in_features ({q_tot}) must be divisible by 128"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn parse_quantization_value(val: &serde_json::Value) -> Result<QuantizationConfig> {
    let obj = val
        .as_object()
        .ok_or_else(|| Qwen4Error::Config("quantization must be a JSON object".into()))?;
    let bits = obj
        .get("bits")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| Qwen4Error::Config("quantization missing integer `bits`".into()))?
        as u32;
    let group_size = obj
        .get("group_size")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| Qwen4Error::Config("quantization missing integer `group_size`".into()))?
        as u32;
    let mode = obj
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("affine")
        .to_string();

    let default = QuantizationSpec {
        bits,
        group_size,
        mode,
    };
    validate_quant_spec("default", &default)?;

    let mut overrides = BTreeMap::new();
    for (k, v) in obj {
        if matches!(k.as_str(), "bits" | "group_size" | "mode") {
            continue;
        }
        if let Some(false) = v.as_bool() {
            overrides.insert(k.clone(), None);
        } else if let Some(sub) = v.as_object() {
            let obits = sub
                .get("bits")
                .and_then(|x| x.as_u64())
                .map(|x| x as u32)
                .unwrap_or(default.bits);
            let ogs = sub
                .get("group_size")
                .and_then(|x| x.as_u64())
                .map(|x| x as u32)
                .unwrap_or(default.group_size);
            let omode = sub
                .get("mode")
                .and_then(|x| x.as_str())
                .unwrap_or(&default.mode)
                .to_string();
            let spec = QuantizationSpec {
                bits: obits,
                group_size: ogs,
                mode: omode,
            };
            validate_quant_spec(k, &spec)?;
            overrides.insert(k.clone(), Some(spec));
        } else {
            return Err(Qwen4Error::Config(format!(
                "quantization override `{k}` must be `false` or an object"
            )));
        }
    }

    Ok(QuantizationConfig { default, overrides })
}

fn validate_quant_spec(label: &str, spec: &QuantizationSpec) -> Result<()> {
    if !matches!(spec.bits, 4 | 6 | 8) {
        return Err(Qwen4Error::Config(format!(
            "quantization `{label}` unsupported bits={} (expected 4, 6, or 8)",
            spec.bits
        )));
    }
    if !matches!(spec.group_size, 8 | 16 | 32 | 64 | 128) {
        return Err(Qwen4Error::Config(format!(
            "quantization `{label}` unsupported group_size={} (expected 8, 16, 32, 64, or 128)",
            spec.group_size
        )));
    }
    if spec.mode != "affine" {
        return Err(Qwen4Error::Config(format!(
            "quantization `{label}` unsupported mode={:?} (expected \"affine\")",
            spec.mode
        )));
    }
    Ok(())
}

fn build_and_validate_text_config(tc: RawTextConfig) -> Result<TextConfig> {
    if tc.num_hidden_layers == 0 {
        return Err(Qwen4Error::Config("num_hidden_layers must be > 0".into()));
    }
    if tc.full_attention_interval == 0 {
        return Err(Qwen4Error::Config(
            "full_attention_interval must be >= 1".into(),
        ));
    }

    let layer_types = match tc.layer_types {
        Some(raw_lts) => {
            let mut out = Vec::with_capacity(raw_lts.len());
            for (i, s) in raw_lts.iter().enumerate() {
                match s.as_str() {
                    "linear_attention" => out.push(LayerType::LinearAttention),
                    "full_attention" | "indexed_attention" => out.push(LayerType::FullAttention),
                    other => {
                        return Err(Qwen4Error::Config(format!(
                            "layer {i}: unsupported layer_type {other:?}"
                        )));
                    }
                }
            }
            out
        }
        None => (0..tc.num_hidden_layers)
            .map(|i| {
                if (i + 1).is_multiple_of(tc.full_attention_interval) {
                    LayerType::FullAttention
                } else {
                    LayerType::LinearAttention
                }
            })
            .collect(),
    };

    let output_gate_type = match tc.output_gate_type.as_str() {
        "sigmoid" => OutputGateType::Sigmoid,
        "silu" => OutputGateType::Silu,
        other => {
            return Err(Qwen4Error::Config(format!(
                "unsupported output_gate_type {other:?} (expected \"sigmoid\" or \"silu\")"
            )));
        }
    };

    let rp = tc.rope_parameters.as_ref();
    let rs = tc.rope_scaling.as_ref();
    let partial_rotary_factor = tc
        .partial_rotary_factor
        .or_else(|| rp.and_then(|r| r.partial_rotary_factor))
        .or_else(|| rs.and_then(|r| r.partial_rotary_factor))
        .unwrap_or(0.25);
    let rope_theta = tc
        .rope_theta
        .or_else(|| rp.and_then(|r| r.rope_theta))
        .or_else(|| rs.and_then(|r| r.rope_theta))
        .unwrap_or(10_000_000.0);
    let mrope_interleaved = tc
        .mrope_interleaved
        .or_else(|| rp.and_then(|r| r.mrope_interleaved))
        .or_else(|| rs.and_then(|r| r.mrope_interleaved))
        .unwrap_or(true);
    let mrope_section = tc
        .mrope_section
        .or_else(|| rp.and_then(|r| r.mrope_section))
        .or_else(|| rs.and_then(|r| r.mrope_section))
        .unwrap_or([11, 11, 10]);

    let ple_embed_dim = tc.ple_embed_dim.unwrap_or(tc.hidden_size);
    let ple_conv_dilation = tc.ple_conv_dilation.unwrap_or(tc.ngram_size);

    let cfg = TextConfig {
        model_type: tc.model_type,
        vocab_size: tc.vocab_size,
        hidden_size: tc.hidden_size,
        num_hidden_layers: tc.num_hidden_layers,
        max_position_embeddings: tc.max_position_embeddings,
        rms_norm_eps: tc.rms_norm_eps,
        hidden_act: tc.hidden_act,
        full_attention_interval: tc.full_attention_interval,
        layer_types,
        linear_num_key_heads: tc.linear_num_key_heads,
        linear_num_value_heads: tc.linear_num_value_heads,
        linear_key_head_dim: tc.linear_key_head_dim,
        linear_value_head_dim: tc.linear_value_head_dim,
        linear_conv_kernel_dim: tc.linear_conv_kernel_dim,
        mamba_ssm_dtype: tc.mamba_ssm_dtype,
        output_gate_type,
        num_attention_heads: tc.num_attention_heads,
        num_key_value_heads: tc.num_key_value_heads,
        head_dim: tc.head_dim,
        partial_rotary_factor,
        rope_theta,
        mrope_interleaved,
        mrope_section,
        indexer_n_heads: tc.indexer_n_heads,
        indexer_kv_heads: tc.indexer_kv_heads,
        indexer_head_dim: tc.indexer_head_dim,
        indexer_compress_ratio: tc.indexer_compress_ratio,
        indexer_budget: tc.indexer_budget,
        hc_count: tc.hc_count,
        hc_lowrank: tc.hc_lowrank,
        num_experts: tc.num_experts,
        num_experts_per_tok: tc.num_experts_per_tok,
        moe_intermediate_size: tc.moe_intermediate_size,
        shared_expert_intermediate_size: tc.shared_expert_intermediate_size,
        norm_topk_prob: tc.norm_topk_prob,
        ple_layer_ids: tc.ple_layer_ids,
        ngram_size: tc.ngram_size,
        heads_per_ngram: tc.heads_per_ngram,
        ple_embed_dim,
        ple_conv_kernel_size: tc.ple_conv_kernel_size,
        ple_conv_dilation,
        ngram_vocab_size_base: tc.ngram_vocab_size_base,
        split_ngram_parts: tc.split_ngram_parts,
        ple_seed: tc.ple_seed,
    };

    validate_text_config(&cfg)?;
    Ok(cfg)
}

fn validate_text_config(tc: &TextConfig) -> Result<()> {
    if tc.num_hidden_layers == 0
        || tc.hidden_size == 0
        || tc.vocab_size == 0
        || tc.max_position_embeddings == 0
    {
        return Err(Qwen4Error::Config(
            "num_hidden_layers, hidden_size, vocab_size, and max_position_embeddings must be > 0"
                .into(),
        ));
    }
    if tc.hidden_act != "silu" {
        return Err(Qwen4Error::Config(format!(
            "unsupported hidden_act {:?} (expected \"silu\")",
            tc.hidden_act
        )));
    }
    if !tc.rms_norm_eps.is_finite() || tc.rms_norm_eps <= 0.0 {
        return Err(Qwen4Error::Config(format!(
            "invalid rms_norm_eps {}",
            tc.rms_norm_eps
        )));
    }
    if tc.full_attention_interval == 0 {
        return Err(Qwen4Error::Config(
            "full_attention_interval must be >= 1".into(),
        ));
    }
    if tc.layer_types.len() != tc.num_hidden_layers as usize {
        return Err(Qwen4Error::Config(format!(
            "layer_types length {} does not match num_hidden_layers {}",
            tc.layer_types.len(),
            tc.num_hidden_layers
        )));
    }
    for (i, &lt) in tc.layer_types.iter().enumerate() {
        let expected = if (i as u32 + 1).is_multiple_of(tc.full_attention_interval) {
            LayerType::FullAttention
        } else {
            LayerType::LinearAttention
        };
        if lt != expected {
            return Err(Qwen4Error::Config(format!(
                "layer {i}: layer_type {lt:?} disagrees with full_attention_interval={} (expected {expected:?})",
                tc.full_attention_interval
            )));
        }
    }

    // Hyper-Connections
    if tc.hc_count == 0 || tc.hc_lowrank == 0 {
        return Err(Qwen4Error::Config(
            "hc_count and hc_lowrank must be > 0".into(),
        ));
    }

    // Gated DeltaNet
    if tc.linear_num_key_heads == 0
        || tc.linear_num_value_heads == 0
        || tc.linear_key_head_dim == 0
        || tc.linear_value_head_dim == 0
        || tc.linear_conv_kernel_dim == 0
    {
        return Err(Qwen4Error::Config(
            "Gated DeltaNet head counts, dims, and conv kernel must be > 0".into(),
        ));
    }
    if !tc
        .linear_num_value_heads
        .is_multiple_of(tc.linear_num_key_heads)
    {
        return Err(Qwen4Error::Config(format!(
            "linear_num_value_heads {} must be divisible by linear_num_key_heads {}",
            tc.linear_num_value_heads, tc.linear_num_key_heads
        )));
    }

    // QSA full attention + RoPE + compressed indexer
    if tc.num_attention_heads == 0 || tc.num_key_value_heads == 0 || tc.head_dim == 0 {
        return Err(Qwen4Error::Config(
            "QSA head counts and head_dim must be > 0".into(),
        ));
    }
    if !tc
        .num_attention_heads
        .is_multiple_of(tc.num_key_value_heads)
    {
        return Err(Qwen4Error::Config(format!(
            "num_attention_heads {} must be divisible by num_key_value_heads {}",
            tc.num_attention_heads, tc.num_key_value_heads
        )));
    }
    if !tc.partial_rotary_factor.is_finite()
        || tc.partial_rotary_factor <= 0.0
        || tc.partial_rotary_factor > 1.0
    {
        return Err(Qwen4Error::Config(format!(
            "partial_rotary_factor {} must be in (0, 1]",
            tc.partial_rotary_factor
        )));
    }
    let rotary_dim = tc.rotary_dim();
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > tc.head_dim {
        return Err(Qwen4Error::Config(format!(
            "rotary_dim {rotary_dim} must be positive, even, and <= head_dim {}",
            tc.head_dim
        )));
    }
    let mrope_sum: u32 = tc.mrope_section.iter().sum();
    if mrope_sum * 2 != rotary_dim {
        return Err(Qwen4Error::Config(format!(
            "mrope_section {:?} sums to {mrope_sum} (2 * sum = {}), expected rotary_dim {rotary_dim}",
            tc.mrope_section,
            mrope_sum * 2
        )));
    }
    if !tc.rope_theta.is_finite() || tc.rope_theta <= 0.0 {
        return Err(Qwen4Error::Config(format!(
            "rope_theta {} must be positive and finite",
            tc.rope_theta
        )));
    }
    if tc.indexer_n_heads == 0
        || tc.indexer_kv_heads == 0
        || !tc.indexer_n_heads.is_multiple_of(tc.indexer_kv_heads)
    {
        return Err(Qwen4Error::Config(format!(
            "invalid indexer head counts: q={}, kv={}",
            tc.indexer_n_heads, tc.indexer_kv_heads
        )));
    }
    if tc.indexer_head_dim == 0 || !tc.indexer_head_dim.is_multiple_of(2) {
        return Err(Qwen4Error::Config(format!(
            "indexer_head_dim {} must be a positive even integer",
            tc.indexer_head_dim
        )));
    }
    if tc.indexer_compress_ratio == 0
        || tc.indexer_budget == 0
        || !tc.indexer_budget.is_multiple_of(tc.indexer_compress_ratio)
    {
        return Err(Qwen4Error::Config(format!(
            "indexer_budget {} must be a positive multiple of indexer_compress_ratio {}",
            tc.indexer_budget, tc.indexer_compress_ratio
        )));
    }

    // MoE
    if tc.num_experts == 0 || tc.num_experts_per_tok == 0 || tc.num_experts_per_tok > tc.num_experts
    {
        return Err(Qwen4Error::Config(format!(
            "invalid MoE routing: num_experts={}, num_experts_per_tok={}",
            tc.num_experts, tc.num_experts_per_tok
        )));
    }
    if tc.moe_intermediate_size == 0 || tc.shared_expert_intermediate_size == 0 {
        return Err(Qwen4Error::Config(
            "moe_intermediate_size and shared_expert_intermediate_size must be > 0".into(),
        ));
    }

    // PLE
    let mut seen_ple = BTreeSet::new();
    for &lid in &tc.ple_layer_ids {
        if lid == 0 || lid > tc.num_hidden_layers {
            return Err(Qwen4Error::Config(format!(
                "ple_layer_id {lid} out of 1-based range 1..={}",
                tc.num_hidden_layers
            )));
        }
        if !seen_ple.insert(lid) {
            return Err(Qwen4Error::Config(format!("duplicate ple_layer_id {lid}")));
        }
    }
    if !tc.ple_layer_ids.is_empty() {
        if tc.ngram_size < 2 || tc.heads_per_ngram == 0 {
            return Err(Qwen4Error::Config(format!(
                "invalid PLE ngram config: ngram_size={}, heads_per_ngram={}",
                tc.ngram_size, tc.heads_per_ngram
            )));
        }
        let total_heads = tc.ple_total_heads();
        if tc.ple_embed_dim == 0 || !tc.ple_embed_dim.is_multiple_of(total_heads) {
            return Err(Qwen4Error::Config(format!(
                "ple_embed_dim {} must be a positive multiple of total PLE heads {total_heads}",
                tc.ple_embed_dim
            )));
        }
        if tc.ple_conv_kernel_size == 0 || tc.ple_conv_dilation == 0 {
            return Err(Qwen4Error::Config(
                "ple_conv_kernel_size and ple_conv_dilation must be > 0".into(),
            ));
        }
        if tc.ngram_vocab_size_base < 2 || tc.split_ngram_parts == 0 {
            return Err(Qwen4Error::Config(
                "ngram_vocab_size_base must be >= 2 and split_ngram_parts >= 1".into(),
            ));
        }
    }

    Ok(())
}

fn validate_vision_config(vc: &VisionConfig, tc: &TextConfig) -> Result<()> {
    if vc.depth == 0
        || vc.hidden_size == 0
        || vc.intermediate_size == 0
        || vc.num_heads == 0
        || vc.patch_size == 0
        || vc.temporal_patch_size == 0
        || vc.spatial_merge_size == 0
        || vc.out_hidden_size == 0
        || vc.num_position_embeddings == 0
    {
        return Err(Qwen4Error::Config(
            "vision_config dimensions and counts must all be > 0".into(),
        ));
    }
    if !vc.hidden_size.is_multiple_of(vc.num_heads) {
        return Err(Qwen4Error::Config(format!(
            "vision_config.hidden_size {} must be divisible by num_heads {}",
            vc.hidden_size, vc.num_heads
        )));
    }
    let hd = vc.head_dim();
    if hd == 0 || !hd.is_multiple_of(4) {
        return Err(Qwen4Error::Config(format!(
            "vision_config head_dim {hd} must be a positive multiple of 4 for axial 2D RoPE"
        )));
    }
    let side = vc.num_grid_per_side();
    if side.checked_mul(side) != Some(vc.num_position_embeddings) {
        return Err(Qwen4Error::Config(format!(
            "vision_config.num_position_embeddings {} must be a perfect square",
            vc.num_position_embeddings
        )));
    }
    if vc.out_hidden_size != tc.hidden_size {
        return Err(Qwen4Error::Config(format!(
            "vision_config.out_hidden_size {} must match text_config.hidden_size {}",
            vc.out_hidden_size, tc.hidden_size
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_35b_config_validates_and_counts_layers() {
        let cfg = Qwen4Config::full_35b_a3b();
        cfg.validate().expect("full_35b_a3b must be valid");
        assert_eq!(cfg.text_config.num_linear_layers(), 30);
        assert_eq!(cfg.text_config.num_full_layers(), 10);
        assert_eq!(cfg.text_config.hc_width(), 8192);
        assert_eq!(cfg.text_config.linear_conv_dim(), 8192);
        assert_eq!(cfg.text_config.rotary_dim(), 64);
        assert_eq!(cfg.text_config.ple_total_heads(), 16);
        assert_eq!(cfg.text_config.ple_head_dim(), 128);
        assert!(!cfg.text_config.has_ple_at(0));
        assert!(cfg.text_config.has_ple_at(1));
        assert!(!cfg.text_config.has_ple_at(2));
    }

    #[test]
    fn parses_nested_and_flat_and_mixed_mlx_quant() {
        let nested = serde_json::json!({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "bos_token_id": 248044,
            "eos_token_id": [248046, 248044],
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "language_model.lm_head": { "bits": 6, "group_size": 64 },
                "language_model.model.layers.1.ple.ngram_embedding": { "bits": 8, "group_size": 64 },
                "language_model.model.layers.0.mlp.gate": false
            },
            "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "ple_layer_ids": [2]
            }
        });
        let cfg =
            Qwen4Config::from_json_bytes(nested.to_string().as_bytes(), Path::new("config.json"))
                .expect("parse nested");
        let q = cfg.quantization.as_ref().expect("quantization");
        assert_eq!(q.default.bits, 4);
        assert_eq!(q.spec_for("language_model.lm_head").unwrap().bits, 6);
        assert_eq!(
            q.spec_for("language_model.model.layers.1.ple.ngram_embedding.shards.0")
                .unwrap()
                .bits,
            8
        );
        assert!(
            q.spec_for("language_model.model.layers.0.mlp.gate")
                .is_none()
        );

        // Flat qwen4_moe_text
        let flat = serde_json::json!({
            "model_type": "qwen4_moe_text",
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_compress_ratio": 4,
            "indexer_budget": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "hc_count": 4,
            "hc_lowrank": 16,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "ple_layer_ids": [2],
            "heads_per_ngram": 2,
            "ple_embed_dim": 32,
            "ngram_vocab_size_base": 64,
            "split_ngram_parts": 4,
            "output_gate_type": "silu"
        });
        let fcfg =
            Qwen4Config::from_json_bytes(flat.to_string().as_bytes(), Path::new("flat.json"))
                .expect("parse flat");
        assert_eq!(fcfg.text_config.output_gate_type, OutputGateType::Silu);
    }

    #[test]
    fn rejects_invalid_invariants() {
        let mut cfg = Qwen4Config::tiny_toy();
        cfg.text_config.mrope_section = [2, 2, 2];
        assert!(cfg.validate().is_err());

        let mut cfg = Qwen4Config::tiny_toy();
        cfg.text_config.ple_layer_ids = vec![0];
        assert!(cfg.validate().is_err());

        let mut cfg = Qwen4Config::tiny_toy();
        cfg.text_config.indexer_budget = 7;
        assert!(cfg.validate().is_err());
    }
}
