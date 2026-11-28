//! `config.json` `quantization_config` parsing and `hrnax-v1` / `hrnax-v3` / `hrnax-v4` policy
//! validation.

use std::collections::BTreeSet;
use std::path::Path;

use hrnax_ref::{AttnTier, ExpertTier, HeadTier, QuantizationConfig};
use serde_json::Value;

use crate::error::{HrnaxFormatError, Result};

/// `format_version` values this crate admits.
pub const SUPPORTED_FORMAT_VERSIONS: [u32; 3] = [1, 3, 4];

/// Validated `hrnax-v1`, `hrnax-v3`, or `hrnax-v4` configuration extracted from `config.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrnaxConfig {
    /// Raw parsed `quantization_config` payload.
    pub raw: QuantizationConfig,
    /// `1`, `3`, or `4`.
    pub format_version: u32,
    /// v1: expert layer indices promoted from `T4` to `T8`. v3/v4: layers whose tier is `t8`.
    pub t8_expert_layers: BTreeSet<u32>,
    /// v3/v4: one expert tier per text layer. Empty for v1.
    pub expert_tiers: Vec<ExpertTier>,
    /// v3/v4: one attention tier per text layer. Empty for v1.
    pub attn_tiers: Vec<AttnTier>,
    /// Output head tier (`T8` for v1/v3 and default v4; `ZipfT8T4` in v4).
    pub head_tier: HeadTier,
    /// Hot `T8` row count for `HeadTier::ZipfT8T4` (divisible by 128).
    pub head_t8_rows: Option<u32>,
}

impl HrnaxConfig {
    /// True when routed experts in `layer` are declared as `T8`.
    pub fn is_t8_expert_layer(&self, layer: u32) -> bool {
        self.t8_expert_layers.contains(&layer)
    }

    /// True for a `format_version: 3` config.
    pub fn is_v3(&self) -> bool {
        self.format_version == 3
    }

    /// True for a `format_version: 4` config.
    pub fn is_v4(&self) -> bool {
        self.format_version == 4
    }

    /// True when per-layer `expert_tiers` and `attn_tiers` are declared (`v3` and `v4`).
    pub fn has_layer_tiers(&self) -> bool {
        self.format_version >= 3
    }

    /// True when any attention layer is `BF16` (`N1` / `N1-Zipf`).
    pub fn has_bf16_attn(&self) -> bool {
        self.attn_tiers.contains(&AttnTier::Bf16)
    }

    /// Number of text layers the config declares tiers for (`v3` / `v4` only).
    pub fn layers(&self) -> Option<u32> {
        self.has_layer_tiers()
            .then_some(self.expert_tiers.len() as u32)
    }

    /// Expert tier of `layer`: v1 = `T8` if listed else `T4` (any layer); v3/v4 = declared tier,
    /// `None` past the declared layers.
    pub fn expert_tier(&self, layer: u32) -> Option<ExpertTier> {
        if self.has_layer_tiers() {
            self.expert_tiers.get(layer as usize).copied()
        } else if self.is_t8_expert_layer(layer) {
            Some(ExpertTier::T8)
        } else {
            Some(ExpertTier::T4)
        }
    }

    /// Attention tier of `layer`: v1 = always `T8`; v3/v4 = declared tier, `None` past the
    /// declared layers.
    pub fn attn_tier(&self, layer: u32) -> Option<AttnTier> {
        if self.has_layer_tiers() {
            self.attn_tiers.get(layer as usize).copied()
        } else {
            Some(AttnTier::T8)
        }
    }
}

/// Validate a parsed [`QuantizationConfig`] against the locked `hrnax-v1` (`HR-D11`) policy or
/// the `hrnax-v3` extension (`docs/HRNAX-V3-format.md`).
///
/// Admits only:
/// - `quant_method == "hrnax"`
/// - `format_version` 1 or 3 (v3 adds `expert_tiers` / `attn_tiers` / `source`; v1 must not carry
///   them; v3 must give both lists, equally long and non-empty, and no `t8_expert_layers`)
/// - `scale_granularity == "per_row"` and `block_size.is_none()`
/// - `rotation == "h128_p_h128"`
/// - `mid_riser == true`
/// - `act_dtype == "float16"`
/// - `int8_embed == false` (explicit [`HrnaxFormatError::UnsupportedInt8Embed`] when true)
pub fn validate_quantization_config(cfg: &QuantizationConfig) -> Result<HrnaxConfig> {
    if cfg.quant_method != "hrnax" {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: format!("quant_method `{}` (want `hrnax`)", cfg.quant_method),
        });
    }
    if !SUPPORTED_FORMAT_VERSIONS.contains(&cfg.format_version) {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: format!("format_version {} (want 1, 3, or 4)", cfg.format_version),
        });
    }
    let v3 = cfg.format_version == 3;
    let v4 = cfg.format_version == 4;
    let layered = v3 || v4;
    if !layered
        && (!cfg.expert_tiers.is_empty()
            || !cfg.attn_tiers.is_empty()
            || cfg.source.is_some()
            || cfg.head_tier.is_some()
            || cfg.head_t8_rows.is_some()
            || cfg.kv_dtype.is_some())
    {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: "expert_tiers / attn_tiers / source / head_tier need format_version 3 or 4"
                .into(),
        });
    }
    if layered {
        if cfg.expert_tiers.is_empty() || cfg.expert_tiers.len() != cfg.attn_tiers.len() {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: format!(
                    "format_version {} needs one expert and one attention tier per layer (expert_tiers {}, attn_tiers {})",
                    cfg.format_version,
                    cfg.expert_tiers.len(),
                    cfg.attn_tiers.len()
                ),
            });
        }
        if !cfg.t8_expert_layers.is_empty() {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: format!(
                    "format_version {} declares tiers in expert_tiers; t8_expert_layers must be absent",
                    cfg.format_version
                ),
            });
        }
    }
    if v3 {
        if cfg.attn_tiers.contains(&AttnTier::T4) {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: "attn_tiers `t4` requires format_version 4".into(),
            });
        }
        if cfg.head_tier.is_some() || cfg.head_t8_rows.is_some() || cfg.kv_dtype.is_some() {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: "head_tier / head_t8_rows / kv_dtype require format_version 4".into(),
            });
        }
    }
    let head_tier = cfg.head_tier.unwrap_or(HeadTier::T8);
    if v4 {
        match head_tier {
            HeadTier::ZipfT8T4 => match cfg.head_t8_rows {
                Some(n8) if n8 > 0 && n8.is_multiple_of(128) => {}
                Some(n8) => {
                    return Err(HrnaxFormatError::UnsupportedConfig {
                        reason: format!(
                            "head_t8_rows {n8} must be > 0 and a multiple of 128 for head_tier zipf_t8_t4"
                        ),
                    });
                }
                None => {
                    return Err(HrnaxFormatError::UnsupportedConfig {
                        reason: "head_tier zipf_t8_t4 requires head_t8_rows".into(),
                    });
                }
            },
            HeadTier::T8 => {
                if cfg.head_t8_rows.is_some() {
                    return Err(HrnaxFormatError::UnsupportedConfig {
                        reason: "head_t8_rows must be omitted when head_tier is t8".into(),
                    });
                }
            }
        }
        if let Some(ref kv) = cfg.kv_dtype
            && !matches!(kv.as_str(), "f16" | "bf16" | "f32")
        {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: format!("kv_dtype `{kv}` (want `f16`, `bf16`, or `f32`)"),
            });
        }
    }
    if cfg.scale_granularity != "per_row" || cfg.block_size.is_some() {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: format!(
                "scale_granularity `{}` / block_size {:?} (v1 requires per_row with no block_size)",
                cfg.scale_granularity, cfg.block_size
            ),
        });
    }
    if cfg.rotation != "h128_p_h128" {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: format!("rotation `{}` (want `h128_p_h128`)", cfg.rotation),
        });
    }
    if !cfg.mid_riser {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: "mid_riser is false (v1 requires mid_riser = true)".into(),
        });
    }
    if cfg.act_dtype != "float16" {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: format!("act_dtype `{}` (want `float16`)", cfg.act_dtype),
        });
    }
    if cfg.int8_embed {
        return Err(HrnaxFormatError::UnsupportedInt8Embed);
    }
    let t8_expert_layers: BTreeSet<u32> = if layered {
        (0u32..)
            .zip(&cfg.expert_tiers)
            .filter(|(_, t)| **t == ExpertTier::T8)
            .map(|(l, _)| l)
            .collect()
    } else {
        cfg.t8_expert_layers.iter().copied().collect()
    };
    Ok(HrnaxConfig {
        raw: cfg.clone(),
        format_version: cfg.format_version,
        t8_expert_layers,
        expert_tiers: cfg.expert_tiers.clone(),
        attn_tiers: cfg.attn_tiers.clone(),
        head_tier,
        head_t8_rows: cfg.head_t8_rows,
    })
}

/// Read the raw `quantization_config` object from `<dir>/config.json` without validating policy.
pub fn read_raw_quantization_config(dir: &Path) -> Result<QuantizationConfig> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(|e| HrnaxFormatError::io(&path, e))?;
    let root: Value = serde_json::from_slice(&bytes).map_err(|e| HrnaxFormatError::ConfigJson {
        path: path.clone(),
        message: e.to_string(),
    })?;
    let qcfg = root
        .get("quantization_config")
        .ok_or_else(|| HrnaxFormatError::MissingQuantizationConfig { path: path.clone() })?;
    serde_json::from_value(qcfg.clone()).map_err(|e| HrnaxFormatError::ConfigJson {
        path,
        message: format!("quantization_config: {e}"),
    })
}

/// Read and validate `<dir>/config.json`'s `quantization_config` (`hrnax-v1` or `hrnax-v3`).
pub fn read_quantization_config(dir: &Path) -> Result<HrnaxConfig> {
    let raw = read_raw_quantization_config(dir)?;
    validate_quantization_config(&raw)
}
