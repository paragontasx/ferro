//! `config.json` `quantization_config` parsing and `hrnax-v1` / `hrnax-v3` / `hrnax-v4` policy
//! validation.

use std::collections::BTreeSet;
use std::path::Path;

use hrnax_ref::{
    AttnTier, BaseExpertCodec, ExpertTier, HeadTier, ModelFamily, ProtocolProvenance,
    QuantizationConfig,
};
use serde_json::Value;

use crate::error::{HrnaxFormatError, Result};

/// `format_version` values this crate admits (`v1`, `v3`, `v4`, and `v6`).
pub const SUPPORTED_FORMAT_VERSIONS: [u32; 4] = [1, 3, 4, 6];

/// Validated `hrnax-v1`, `hrnax-v3`, `hrnax-v4`, or `hrnax-v6` configuration extracted from
/// `config.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrnaxConfig {
    /// Raw parsed `quantization_config` payload.
    pub raw: QuantizationConfig,
    /// `1`, `3`, `4`, or `6`.
    pub format_version: u32,
    /// Target architecture family (`Inkling2` default for `v1..v4`, explicit in `v6`).
    pub model_family: ModelFamily,
    /// v1: expert layer indices promoted from `T4` to `T8`. v3/v4: layers whose tier is `t8`.
    pub t8_expert_layers: BTreeSet<u32>,
    /// v3/v4: one expert tier per text layer. Empty for v1 and v6.
    pub expert_tiers: Vec<ExpertTier>,
    /// v6: contiguous per-layer `[n8, n6, n4, n3]` routed-expert counts (symmetric).
    pub expert_tier_counts: Vec<[u32; 4]>,
    /// v6: optional asymmetric `gate_up` per-layer `[n8, n6, n4, n3]` counts.
    pub expert_gu_tier_counts: Vec<[u32; 4]>,
    /// v6: optional asymmetric `down` per-layer `[n8, n6, n4, n3]` counts.
    pub expert_dn_tier_counts: Vec<[u32; 4]>,
    /// v3/v4/v6: one attention tier per text layer. Empty for v1.
    pub attn_tiers: Vec<AttnTier>,
    /// v6: optional shared-expert tier (`t8` or `bf16` for architectures like Qwen4).
    pub shared_expert_tier: Option<AttnTier>,
    /// Output head tier (`T8` for v1/v3 and default v4/v6; `ZipfT8T4` in v4/v6).
    pub head_tier: HeadTier,
    /// Hot `T8` row count for `HeadTier::ZipfT8T4` (divisible by 128).
    pub head_t8_rows: Option<u32>,
    /// True when block-128 non-rotated `INT8` input embeddings are enabled (`v6` only).
    pub int8_embed: bool,
    /// Activation dtype (`"float16"` for `v1..v4`; `"float16"` or `"bfloat16"` for `v6`).
    pub act_dtype: String,
    /// `v6`: codec for the `[n8+n6..n8+n6+n4)` routed experts (`"t4"`, `"dl1_4b"`, `"dl1_3b"`, `"dl1_2b"`).
    pub t4_codec: BaseExpertCodec,
    /// `v6`: optional 4th-tier (`[n8+n6+n4..E)`) sub-4-bit Direct-L1 expert codec (`"dl1_3b"` or `"dl1_2b"`).
    pub t3_codec: Option<BaseExpertCodec>,
    /// Zipf `lm_head` tail codec (`"t4"` default, `"dl1_4b"`, or `"dl1_4b_t12"`).
    pub head_tail_codec: BaseExpertCodec,
    /// Optional FQP protocol provenance (`name`, `version`, `profile`, `corpus_spec`, `model_spec`).
    pub protocol: Option<ProtocolProvenance>,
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

    /// True for a `format_version: 6` config.
    pub fn is_v6(&self) -> bool {
        self.format_version == 6
    }

    /// True when this config targets `Qwen4`.
    pub fn is_qwen4(&self) -> bool {
        self.model_family == ModelFamily::Qwen4
    }

    /// True when per-layer `attn_tiers` and per-layer expert configs are declared (`v3`, `v4`, `v6`).
    pub fn has_layer_tiers(&self) -> bool {
        self.format_version >= 3
    }

    /// True when this config uses `v6` contiguous per-expert `[n8, n6, n4]` tier counts.
    pub fn has_split_experts(&self) -> bool {
        self.format_version == 6
    }

    /// True when any attention layer is `BF16` (`N1` / `N1-Zipf` / `Q1-128G`).
    pub fn has_bf16_attn(&self) -> bool {
        self.attn_tiers.contains(&AttnTier::Bf16)
    }

    /// Number of text layers the config declares tiers for (`v3` / `v4` / `v6` only).
    pub fn layers(&self) -> Option<u32> {
        self.has_layer_tiers()
            .then_some(self.attn_tiers.len() as u32)
    }

    /// `v6` effective `gate_up` `[n8, n6, n4, n3]` counts for `layer`.
    pub fn gu_tier_counts(&self, layer: u32) -> Option<[u32; 4]> {
        if !self.is_v6() {
            return None;
        }
        if !self.expert_gu_tier_counts.is_empty() {
            self.expert_gu_tier_counts.get(layer as usize).copied()
        } else {
            self.expert_tier_counts.get(layer as usize).copied()
        }
    }

    /// `v6` effective `down` `[n8, n6, n4, n3]` counts for `layer`.
    pub fn dn_tier_counts(&self, layer: u32) -> Option<[u32; 4]> {
        if !self.is_v6() {
            return None;
        }
        if !self.expert_dn_tier_counts.is_empty() {
            self.expert_dn_tier_counts.get(layer as usize).copied()
        } else {
            self.expert_tier_counts.get(layer as usize).copied()
        }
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
            reason: format!("format_version {} (want 1, 3, 4, or 6)", cfg.format_version),
        });
    }
    let v3 = cfg.format_version == 3;
    let v4 = cfg.format_version == 4;
    let v6 = cfg.format_version == 6;
    let layered = v3 || v4 || v6;

    if !v6
        && (cfg.model_family.is_some()
            || !cfg.expert_tier_counts.is_empty()
            || !cfg.expert_gu_tier_counts.is_empty()
            || !cfg.expert_dn_tier_counts.is_empty()
            || cfg.shared_expert_tier.is_some()
            || cfg.ple_format.is_some()
            || cfg.t3_codec.is_some())
    {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: "model_family / expert_tier_counts / shared_expert_tier / ple_format / t3_codec require format_version 6".into(),
        });
    }
    if !(v4 || v6) && (cfg.t4_codec.is_some() || cfg.head_tail_codec.is_some()) {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: "t4_codec / head_tail_codec require format_version 4 or 6".into(),
        });
    }
    if let Some(htc) = cfg.head_tail_codec
        && !matches!(
            htc,
            BaseExpertCodec::T4 | BaseExpertCodec::Dl1_4b | BaseExpertCodec::Dl1_4bT12
        )
    {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: format!(
                "head_tail_codec `{}` unsupported (only `t4`, `dl1_4b`, or `dl1_4b_t12`)",
                htc.name()
            ),
        });
    }
    if let Some(proto) = &cfg.protocol
        && (proto.name.trim().is_empty()
            || proto.version.trim().is_empty()
            || proto.profile.trim().is_empty()
            || proto.corpus_spec.trim().is_empty()
            || proto
                .model_spec
                .as_deref()
                .is_some_and(|s| s.trim().is_empty()))
    {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: "protocol provenance fields must be non-empty".into(),
        });
    }

    if !layered
        && (!cfg.expert_tiers.is_empty()
            || !cfg.attn_tiers.is_empty()
            || cfg.source.is_some()
            || cfg.head_tier.is_some()
            || cfg.head_t8_rows.is_some()
            || cfg.kv_dtype.is_some())
    {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: "expert_tiers / attn_tiers / source / head_tier need format_version 3, 4, or 6"
                .into(),
        });
    }
    if v3 || v4 {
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
    if v6 {
        if !cfg.t8_expert_layers.is_empty() || !cfg.expert_tiers.is_empty() {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: "format_version 6 uses expert_tier_counts (or expert_gu/dn_tier_counts); legacy t8_expert_layers / expert_tiers must be absent".into(),
            });
        }
        let has_sym = !cfg.expert_tier_counts.is_empty();
        let has_asym =
            !cfg.expert_gu_tier_counts.is_empty() || !cfg.expert_dn_tier_counts.is_empty();
        if has_sym == has_asym {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: "format_version 6 requires either expert_tier_counts or both expert_gu_tier_counts and expert_dn_tier_counts (not neither/both)".into(),
            });
        }
        let n_layers = if has_sym {
            cfg.expert_tier_counts.len()
        } else {
            if cfg.expert_gu_tier_counts.len() != cfg.expert_dn_tier_counts.len() {
                return Err(HrnaxFormatError::UnsupportedConfig {
                    reason: format!(
                        "expert_gu_tier_counts ({}) and expert_dn_tier_counts ({}) must have equal length",
                        cfg.expert_gu_tier_counts.len(),
                        cfg.expert_dn_tier_counts.len()
                    ),
                });
            }
            cfg.expert_gu_tier_counts.len()
        };
        if n_layers == 0 || cfg.attn_tiers.len() != n_layers {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: format!(
                    "format_version 6 needs non-empty equal layer counts (experts {n_layers}, attn_tiers {})",
                    cfg.attn_tiers.len()
                ),
            });
        }
        let mut expected_e: Option<u32> = None;
        let mut any_n3 = false;
        for l in 0..n_layers {
            let gu = if has_sym {
                cfg.expert_tier_counts[l]
            } else {
                cfg.expert_gu_tier_counts[l]
            };
            let dn = if has_sym {
                cfg.expert_tier_counts[l]
            } else {
                cfg.expert_dn_tier_counts[l]
            };
            any_n3 |= gu[3] > 0 || dn[3] > 0;
            let gu_sum = gu[0]
                .checked_add(gu[1])
                .and_then(|s| s.checked_add(gu[2]))
                .and_then(|s| s.checked_add(gu[3]))
                .ok_or_else(|| HrnaxFormatError::UnsupportedConfig {
                    reason: format!("layer {l} gate_up expert_tier_counts overflow"),
                })?;
            let dn_sum = dn[0]
                .checked_add(dn[1])
                .and_then(|s| s.checked_add(dn[2]))
                .and_then(|s| s.checked_add(dn[3]))
                .ok_or_else(|| HrnaxFormatError::UnsupportedConfig {
                    reason: format!("layer {l} down expert_tier_counts overflow"),
                })?;
            if gu_sum == 0 || gu_sum != dn_sum {
                return Err(HrnaxFormatError::UnsupportedConfig {
                    reason: format!(
                        "layer {l}: gate_up expert total ({gu_sum}) must be > 0 and equal down total ({dn_sum})"
                    ),
                });
            }
            match expected_e {
                None => expected_e = Some(gu_sum),
                Some(e) if e == gu_sum => {}
                Some(e) => {
                    return Err(HrnaxFormatError::UnsupportedConfig {
                        reason: format!(
                            "layer {l}: total experts {gu_sum} mismatches earlier layers' {e}"
                        ),
                    });
                }
            }
        }
        if let Some(c3) = cfg.t3_codec
            && !c3.is_sub4_dl1()
        {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: format!("t3_codec `{}` must be `dl1_3b` or `dl1_2b`", c3.name()),
            });
        }
        if any_n3 && cfg.t3_codec.is_none() {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason:
                    "4-tier expert_tier_counts with n3 > 0 requires t3_codec (`dl1_3b` or `dl1_2b`)"
                        .into(),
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
    if v4 || v6 {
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
        if let Some(ref kv) = cfg.kv_dtype {
            let ok = if v6 {
                matches!(kv.as_str(), "f16" | "bf16" | "f32" | "q8")
            } else {
                matches!(kv.as_str(), "f16" | "bf16" | "f32")
            };
            if !ok {
                return Err(HrnaxFormatError::UnsupportedConfig {
                    reason: format!(
                        "kv_dtype `{kv}` is not supported for format_version {}",
                        cfg.format_version
                    ),
                });
            }
        }
    }
    if cfg.scale_granularity != "per_row" || cfg.block_size.is_some() {
        return Err(HrnaxFormatError::UnsupportedConfig {
            reason: format!(
                "scale_granularity `{}` / block_size {:?} (requires per_row with no block_size)",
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
            reason: "mid_riser is false (requires mid_riser = true)".into(),
        });
    }
    if v6 {
        if !matches!(cfg.act_dtype.as_str(), "float16" | "bfloat16") {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: format!(
                    "act_dtype `{}` (want `float16` or `bfloat16` for v6)",
                    cfg.act_dtype
                ),
            });
        }
    } else {
        if cfg.act_dtype != "float16" {
            return Err(HrnaxFormatError::UnsupportedConfig {
                reason: format!("act_dtype `{}` (want `float16`)", cfg.act_dtype),
            });
        }
        if cfg.int8_embed {
            return Err(HrnaxFormatError::UnsupportedInt8Embed);
        }
    }
    let t8_expert_layers: BTreeSet<u32> = if v3 || v4 {
        (0u32..)
            .zip(&cfg.expert_tiers)
            .filter(|(_, t)| **t == ExpertTier::T8)
            .map(|(l, _)| l)
            .collect()
    } else if v6 {
        BTreeSet::new()
    } else {
        cfg.t8_expert_layers.iter().copied().collect()
    };
    Ok(HrnaxConfig {
        raw: cfg.clone(),
        format_version: cfg.format_version,
        model_family: cfg.model_family.unwrap_or(ModelFamily::Inkling2),
        t8_expert_layers,
        expert_tiers: cfg.expert_tiers.clone(),
        expert_tier_counts: cfg.expert_tier_counts.clone(),
        expert_gu_tier_counts: cfg.expert_gu_tier_counts.clone(),
        expert_dn_tier_counts: cfg.expert_dn_tier_counts.clone(),
        attn_tiers: cfg.attn_tiers.clone(),
        shared_expert_tier: cfg.shared_expert_tier,
        head_tier,
        head_t8_rows: cfg.head_t8_rows,
        int8_embed: cfg.int8_embed,
        act_dtype: cfg.act_dtype.clone(),
        t4_codec: cfg.t4_codec.unwrap_or_default(),
        t3_codec: cfg.t3_codec,
        head_tail_codec: cfg.head_tail_codec.unwrap_or_default(),
        protocol: cfg.protocol.clone(),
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
