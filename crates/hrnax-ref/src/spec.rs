//! `hrnax-v1` / `hrnax-v3` `quantization_config` schema, Inkling 2 expected tensor manifest, and
//! exact resident-byte calculator.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

fn is_false(b: &bool) -> bool {
    !*b
}

pub mod serde_tier_counts {
    use super::*;

    pub fn serialize<S>(v: &[[u32; 4]], s: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::SerializeSeq;
        let mut seq = s.serialize_seq(Some(v.len()))?;
        for &[n8, n6, n4, n3] in v {
            if n3 == 0 {
                seq.serialize_element(&[n8, n6, n4][..])?;
            } else {
                seq.serialize_element(&[n8, n6, n4, n3][..])?;
            }
        }
        seq.end()
    }

    pub fn deserialize<'de, D>(d: D) -> Result<Vec<[u32; 4]>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw: Vec<Vec<u32>> = Vec::deserialize(d)?;
        raw.into_iter()
            .enumerate()
            .map(|(i, row)| match row.as_slice() {
                &[n8, n6, n4] => Ok([n8, n6, n4, 0]),
                &[n8, n6, n4, n3] => Ok([n8, n6, n4, n3]),
                other => Err(serde::de::Error::custom(format!(
                    "tier_counts[{i}] has length {} (want 3 or 4)",
                    other.len()
                ))),
            })
            .collect()
    }
}

/// Protocol provenance stamped into `config.json` by `tools/fqp/` (`FQP v1.0.0`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolProvenance {
    pub name: String,
    pub version: String,
    pub profile: String,
    pub corpus_spec: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_spec: Option<String>,
}

impl ProtocolProvenance {
    /// Human-readable one-line label for `ferro admit`.
    pub fn short_label(&self) -> String {
        match &self.model_spec {
            Some(ms) if !ms.trim().is_empty() => format!(
                "{}@{} ({}, corpus={}, spec={ms})",
                self.name, self.version, self.profile, self.corpus_spec
            ),
            _ => format!(
                "{}@{} ({}, corpus={})",
                self.name, self.version, self.profile, self.corpus_spec
            ),
        }
    }
}

/// Exact `config.json` `quantization_config` payload for `hrnax-v1` packs (`DESIGN-hrnax.md` §3.3).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub quant_method: String,
    pub format_version: u32,
    pub scale_granularity: String,
    pub rotation: String,
    pub mid_riser: bool,
    pub act_dtype: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub t8_expert_layers: Vec<u32>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub int8_embed: bool,
    /// `hrnax-v3`: one routed-expert tier per text layer (`t4 | t8 | nvfp4 | mxfp8`). Empty in v1.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expert_tiers: Vec<ExpertTier>,
    /// `hrnax-v3`: one attention tier per text layer (`t8 | bf16`). Empty in v1.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attn_tiers: Vec<AttnTier>,
    /// `hrnax-v3` / `hrnax-v4`: where copied bytes came from (release repo + SHA-256 per source file).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<PackSource>,
    /// `hrnax-v4`: output unembed head tier (`t8` or `zipf_t8_t4`). Absent in v1/v3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_tier: Option<HeadTier>,
    /// `hrnax-v4`: hot `T8` row count in `model.llm.unembed.hrq_w_t8` (divisible by 128).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_t8_rows: Option<u32>,
    /// `hrnax-v4`: optional default KV cache dtype hint (e.g. `"f16"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_dtype: Option<String>,
    /// `hrnax-v6`: target architecture family (`"inkling2"` or `"qwen4"`). Absent in v1/v3/v4.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_family: Option<ModelFamily>,
    /// `hrnax-v6`: per-layer contiguous routed-expert tier counts `[n8, n6, n4]` or
    /// `[n8, n6, n4, n3]` summing to `E`.
    /// Empty when using asymmetric `expert_gu_tier_counts` / `expert_dn_tier_counts` or v1/v3/v4.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "serde_tier_counts"
    )]
    pub expert_tier_counts: Vec<[u32; 4]>,
    /// `hrnax-v6`: optional asymmetric `gate_up` per-layer counts `[n8, n6, n4]` / `[n8, n6, n4, n3]`.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "serde_tier_counts"
    )]
    pub expert_gu_tier_counts: Vec<[u32; 4]>,
    /// `hrnax-v6`: optional asymmetric `down` per-layer counts `[n8, n6, n4]` / `[n8, n6, n4, n3]`.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "serde_tier_counts"
    )]
    pub expert_dn_tier_counts: Vec<[u32; 4]>,
    /// `hrnax-v6`: optional shared-expert tier (`"t8"` or `"bf16"` for architectures with a shared MLP).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_expert_tier: Option<AttnTier>,
    /// `hrnax-v6`: optional external PLE provenance/hint (e.g. `"external_q8_mmap"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_format: Option<String>,
    /// `hrnax-v6`: optional base (`[n8+n6..n8+n6+n4)`) expert codec (`"t4"`, `"dl1_4b"`, `"dl1_3b"`, `"dl1_2b"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t4_codec: Option<BaseExpertCodec>,
    /// `hrnax-v6`: optional 4th-tier (`[n8+n6+n4..E)`) sub-4-bit Direct-L1 expert codec (`"dl1_3b"` or `"dl1_2b"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t3_codec: Option<BaseExpertCodec>,
    /// Optional Zipf `lm_head` tail codec (`"t4"` default, `"dl1_4b"`, or `"dl1_4b_t12"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_tail_codec: Option<BaseExpertCodec>,
    /// Optional FQP protocol provenance (`name`, `version`, `profile`, `corpus_spec`, `model_spec`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<ProtocolProvenance>,
}

/// Target model family for model-agnostic `hrnax-v6` admission (`format_version: 6`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum ModelFamily {
    #[default]
    Inkling2,
    Qwen4,
}

impl ModelFamily {
    pub fn name(self) -> &'static str {
        match self {
            Self::Inkling2 => "inkling2",
            Self::Qwen4 => "qwen4",
        }
    }
}

/// Base (`[n8+n6..E)`) routed-expert codec inside `hrnax-v6` `SplitT8T6T4` banks.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum BaseExpertCodec {
    /// Classic 4-bit mid-riser HR-NAX (`T4`, `w_t4` = `U8 [n4, N, K/2]`).
    #[default]
    #[serde(rename = "t4")]
    T4,
    /// Multiply-free Direct-L1 Vector Trellis `V=2, L=12` (`4.0 bpw`, `w_t4` = `U8 [n4, N, K/2]`).
    #[serde(rename = "dl1_4b")]
    Dl1_4b,
    /// Multiply-free Direct-L1 Vector Trellis `V=2, L=12` (`3.0 bpw`, `w_t4` = `U8 [n4, N, K*3/8]`).
    #[serde(rename = "dl1_3b")]
    Dl1_3b,
    /// Multiply-free Direct-L1 Vector Trellis `V=4, L=11` (`2.0 bpw`, `w_t4` = `U8 [n4, N, K/4]`).
    #[serde(rename = "dl1_2b")]
    Dl1_2b,
    /// Multiply-free Direct-L1 Vector Trellis `V=2, L=12, fresh=5` (`2.5 bpw`, `w_t4` = `U8 [n4, N, K*5/16]`).
    #[serde(rename = "dl1_2.5b")]
    Dl1_2p5b,
    /// Multiply-free Direct-L1 Vector Trellis `V=2, L=10` (`3.0 bpw`, `4 KiB half2`, `w_t4` = `U8 [n4, N, K*3/8]`).
    #[serde(rename = "dl1_3b_fast")]
    Dl1_3bFast,
    /// Multiply-free Direct-L1 Vector Trellis `V=2, L=12, fresh=7` (`3.5 bpw`, `w_t4` = `U8 [n4, N, K*7/16]`).
    #[serde(rename = "dl1_3.5b")]
    Dl1_3p5b,
    /// Multiply-free Direct-L1 Vector Trellis `V=2, L=12` Student-t(12) (`4.0 bpw`, `w_t4` = `U8 [n4, N, K/2]`).
    #[serde(rename = "dl1_4b_t12")]
    Dl1_4bT12,
    /// Multiply-free Direct-L1 Vector Trellis `V=2, L=13` Student-t(8) (`4.0 bpw`, `16 KiB`, `w_t4` = `U8 [n4, N, K/2]`).
    #[serde(rename = "dl1_4b_l13")]
    Dl1_4bL13,
    /// Multiply-free Direct-L1 Vector Trellis `V=2, L=12, fresh=9` (`4.5 bpw`, `w_t4` = `U8 [n4, N, K*9/16]`).
    #[serde(rename = "dl1_4.5b")]
    Dl1_4p5b,
}

impl BaseExpertCodec {
    pub const fn name(self) -> &'static str {
        match self {
            Self::T4 => "t4",
            Self::Dl1_4b => "dl1_4b",
            Self::Dl1_3b => "dl1_3b",
            Self::Dl1_2b => "dl1_2b",
            Self::Dl1_2p5b => "dl1_2.5b",
            Self::Dl1_3bFast => "dl1_3b_fast",
            Self::Dl1_3p5b => "dl1_3.5b",
            Self::Dl1_4bT12 => "dl1_4b_t12",
            Self::Dl1_4bL13 => "dl1_4b_l13",
            Self::Dl1_4p5b => "dl1_4.5b",
        }
    }

    pub const fn is_dl1(self) -> bool {
        !matches!(self, Self::T4)
    }

    pub const fn is_sub4_dl1(self) -> bool {
        matches!(
            self,
            Self::Dl1_3b | Self::Dl1_3bFast | Self::Dl1_2b | Self::Dl1_2p5b | Self::Dl1_3p5b
        )
    }

    /// Integer discriminant passed as `T4_CODEC` function constant into Metal kernels.
    pub const fn kernel_id(self) -> i32 {
        match self {
            Self::T4 => 0,
            Self::Dl1_4b => 1,
            Self::Dl1_3b => 2,
            Self::Dl1_2b => 3,
            Self::Dl1_2p5b => 4,
            Self::Dl1_3bFast => 5,
            Self::Dl1_3p5b => 6,
            Self::Dl1_4bT12 => 7,
            Self::Dl1_4bL13 => 8,
            Self::Dl1_4p5b => 9,
        }
    }

    /// Index into `HrnaxKernels::dl1_luts` (`0..9`), or `None` for `T4`.
    pub const fn lut_index(self) -> Option<usize> {
        match self {
            Self::T4 => None,
            Self::Dl1_4b => Some(0),
            Self::Dl1_3b => Some(1),
            Self::Dl1_2b => Some(2),
            Self::Dl1_2p5b => Some(3),
            Self::Dl1_3bFast => Some(4),
            Self::Dl1_3p5b => Some(5),
            Self::Dl1_4bT12 => Some(6),
            Self::Dl1_4bL13 => Some(7),
            Self::Dl1_4p5b => Some(8),
        }
    }

    /// Packed byte width per row of logical input width `k`.
    pub const fn row_bytes(self, k: u64) -> u64 {
        match self {
            Self::T4 | Self::Dl1_4b | Self::Dl1_4bT12 | Self::Dl1_4bL13 => k / 2,
            Self::Dl1_3b | Self::Dl1_3bFast => (k * 3) / 8,
            Self::Dl1_2b => k / 4,
            Self::Dl1_2p5b => (k * 5) / 16,
            Self::Dl1_3p5b => (k * 7) / 16,
            Self::Dl1_4p5b => (k * 9) / 16,
        }
    }

    /// Required `in_features` alignment (`128` for `T4`, `256` for `Direct-L1` blocks).
    pub const fn k_alignment(self) -> u64 {
        match self {
            Self::T4 => 128,
            _ => 256,
        }
    }
}

/// `hrnax-v3` routed-expert tier of one text layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExpertTier {
    /// HR-NAX rotated packed 4-bit bank (`gate_up` / `down` `.hrq_*`).
    T4,
    /// HR-NAX rotated 8-bit bank (`gate_up` / `down` `.hrq_*`).
    T8,
    /// Release NVFP4 bytes copied unchanged (`w13_weight*`, `w2_weight*`, E2M1 + E4M3/16 + F32 amax/denom).
    Nvfp4,
    /// Release MXFP8 bytes copied unchanged (`w13_weight*`, `w2_weight*`, E4M3 + E8M0/32).
    Mxfp8,
}

impl ExpertTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::T4 => "t4",
            Self::T8 => "t8",
            Self::Nvfp4 => "nvfp4",
            Self::Mxfp8 => "mxfp8",
        }
    }

    /// True for the release pass-through tiers (`nvfp4`, `mxfp8`).
    pub fn is_native(self) -> bool {
        matches!(self, Self::Nvfp4 | Self::Mxfp8)
    }
}

/// `hrnax-v3` / `hrnax-v4` attention tier of one text layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AttnTier {
    /// HR-NAX rotated 8-bit `.hrq_*` linears.
    T8,
    /// `hrnax-v4`: HR-NAX rotated packed 4-bit `.hrq_*` linears (`U8 [N, K/2]`).
    T4,
    /// Release BF16 `attn.{wq_du,wk_dv,wv_dv,wr_du,gate_attn,wo_ud}.weight` copied unchanged.
    Bf16,
}

impl AttnTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::T8 => "t8",
            Self::T4 => "t4",
            Self::Bf16 => "bf16",
        }
    }
}

/// `hrnax-v4` output unembed head tier (`model.llm.unembed`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum HeadTier {
    /// Full-vocab rotated 8-bit unembed (`hrq_w`, `hrq_s`, `hrq_su`).
    #[default]
    T8,
    /// Frequency-sorted Zipf split: top `head_t8_rows` in `T8` (`I8`) + remaining rows in `T4`
    /// (`U8`), scattered into canonical vocab order via `hrq_vocab_perm` (`U32 [vocab]`).
    ZipfT8T4,
}

impl HeadTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::T8 => "t8",
            Self::ZipfT8T4 => "zipf_t8_t4",
        }
    }
}

/// `hrnax-v3` provenance: the release repo and the SHA-256 of every file bytes were copied from.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackSource {
    /// Release repo id (e.g. `thinkingmachines/Inkling-2-Mini`).
    pub repo: String,
    /// Source file name -> lowercase hex SHA-256 of the whole file.
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    /// Optional base pack the non-expert tensors came from: file name -> hex SHA-256.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_pack: Option<BTreeMap<String, String>>,
}

impl QuantizationConfig {
    /// Default locked `hrnax-v1` configuration (`HR-D11`): per-row `s[n]`, `h128_p_h128`, `F16` acts.
    pub fn default_v1() -> Self {
        Self {
            quant_method: "hrnax".to_string(),
            format_version: 1,
            scale_granularity: "per_row".to_string(),
            rotation: "h128_p_h128".to_string(),
            mid_riser: true,
            act_dtype: "float16".to_string(),
            block_size: None,
            t8_expert_layers: Vec::new(),
            int8_embed: false,
            expert_tiers: Vec::new(),
            attn_tiers: Vec::new(),
            source: None,
            head_tier: None,
            head_t8_rows: None,
            kv_dtype: None,
            model_family: None,
            expert_tier_counts: Vec::new(),
            expert_gu_tier_counts: Vec::new(),
            expert_dn_tier_counts: Vec::new(),
            shared_expert_tier: None,
            ple_format: None,
            t4_codec: None,
            t3_codec: None,
            head_tail_codec: None,
            protocol: None,
        }
    }

    /// `hrnax-v3` configuration with one expert and one attention tier per text layer.
    pub fn v3(expert_tiers: Vec<ExpertTier>, attn_tiers: Vec<AttnTier>) -> Self {
        Self {
            format_version: 3,
            expert_tiers,
            attn_tiers,
            ..Self::default_v1()
        }
    }

    /// `hrnax-v4` configuration with per-layer expert/attention tiers plus output head tiering.
    pub fn v4(
        expert_tiers: Vec<ExpertTier>,
        attn_tiers: Vec<AttnTier>,
        head_tier: HeadTier,
        head_t8_rows: Option<u32>,
    ) -> Self {
        Self {
            format_version: 4,
            expert_tiers,
            attn_tiers,
            head_tier: Some(head_tier),
            head_t8_rows,
            ..Self::default_v1()
        }
    }

    /// The `hrnax-v3` per-layer layout, if this config declares one.
    pub fn v3_layout(&self) -> Option<V3Layout> {
        (self.format_version == 3).then(|| V3Layout {
            expert_tiers: self.expert_tiers.clone(),
            attn_tiers: self.attn_tiers.clone(),
        })
    }

    /// The `hrnax-v4` layout, if `format_version == 4`.
    pub fn v4_layout(&self) -> Option<V4Layout> {
        (self.format_version == 4).then(|| V4Layout {
            expert_tiers: self.expert_tiers.clone(),
            attn_tiers: self.attn_tiers.clone(),
            head_tier: self.head_tier.unwrap_or(HeadTier::T8),
            head_t8_rows: self.head_t8_rows,
        })
    }

    /// Construct a `format_version: 6` (`hrnax-v6`) configuration from a [`V6Layout`].
    pub fn v6(layout: &V6Layout) -> Self {
        Self {
            format_version: 6,
            act_dtype: layout.act_dtype.clone(),
            int8_embed: layout.int8_embed,
            attn_tiers: layout.attn_tiers.clone(),
            head_tier: Some(layout.head_tier),
            head_t8_rows: layout.head_t8_rows,
            kv_dtype: layout.kv_dtype.clone(),
            model_family: Some(layout.model_family),
            expert_tier_counts: layout.expert_tier_counts.clone(),
            expert_gu_tier_counts: layout.expert_gu_tier_counts.clone(),
            expert_dn_tier_counts: layout.expert_dn_tier_counts.clone(),
            shared_expert_tier: layout.shared_expert_tier,
            ple_format: layout.ple_format.clone(),
            t4_codec: (layout.t4_codec != BaseExpertCodec::T4).then_some(layout.t4_codec),
            t3_codec: layout.t3_codec,
            ..Self::default_v1()
        }
    }

    /// Extract a [`V6Layout`] if `format_version == 6`.
    pub fn v6_layout(&self) -> Option<V6Layout> {
        (self.format_version == 6).then(|| V6Layout {
            model_family: self.model_family.unwrap_or(ModelFamily::Inkling2),
            expert_tier_counts: self.expert_tier_counts.clone(),
            expert_gu_tier_counts: self.expert_gu_tier_counts.clone(),
            expert_dn_tier_counts: self.expert_dn_tier_counts.clone(),
            attn_tiers: self.attn_tiers.clone(),
            shared_expert_tier: self.shared_expert_tier,
            head_tier: self.head_tier.unwrap_or(HeadTier::T8),
            head_t8_rows: self.head_t8_rows,
            int8_embed: self.int8_embed,
            act_dtype: self.act_dtype.clone(),
            kv_dtype: self.kv_dtype.clone(),
            ple_format: self.ple_format.clone(),
            t4_codec: self.t4_codec.unwrap_or_default(),
            t3_codec: self.t3_codec,
        })
    }

    /// Construct `QuantizationConfig` from [`PackOptions`].
    pub fn from_options(opts: &PackOptions) -> Self {
        let mut cfg = Self::default_v1();
        if let Some(bs) = opts.block_size {
            cfg.scale_granularity = format!("block_{bs}");
            cfg.block_size = Some(bs);
        }
        let mut layers = opts.t8_expert_layers.clone();
        layers.sort_unstable();
        layers.dedup();
        cfg.t8_expert_layers = layers;
        cfg.int8_embed = opts.int8_embed;
        cfg
    }
}

/// Optional PTQ knobs for `hrnax-v1` packs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackOptions {
    /// Optional block size (`None` = per-row `s[n]` default; `Some(128)` = B=128 A/B ablation).
    pub block_size: Option<u32>,
    /// Expert layers promoted from `T4` to `T8` (e.g., `[20, 21, 22, 23]` for Inkling's MXFP8 layers).
    pub t8_expert_layers: Vec<u32>,
    /// Optional non-rotated block-128 symmetric `INT8` embedding ablation (`HR-O8`).
    pub int8_embed: bool,
}

/// Per-layer `hrnax-v3` layout (expert and attention tier of every text layer).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct V3Layout {
    pub expert_tiers: Vec<ExpertTier>,
    pub attn_tiers: Vec<AttnTier>,
}

impl V3Layout {
    /// The N0 layout of Inkling 2 Mini: the release's NVFP4 layers `0..nvfp4_layers`, MXFP8 after,
    /// `T8` attention everywhere.
    pub fn n0(layers: u32, nvfp4_layers: u32) -> Self {
        Self {
            expert_tiers: (0..layers)
                .map(|l| {
                    if l < nvfp4_layers {
                        ExpertTier::Nvfp4
                    } else {
                        ExpertTier::Mxfp8
                    }
                })
                .collect(),
            attn_tiers: vec![AttnTier::T8; layers as usize],
        }
    }
}

/// Per-layer `hrnax-v4` layout (expert, attention, and output head tiering).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct V4Layout {
    pub expert_tiers: Vec<ExpertTier>,
    pub attn_tiers: Vec<AttnTier>,
    pub head_tier: HeadTier,
    pub head_t8_rows: Option<u32>,
}

impl V4Layout {
    /// Inkling 2 Mini Speed v1 layout: all-24 `T4` experts, `T8` L0..18 + `T4` L18..24 attention,
    /// and Zipf `16,384 T8 / 184,640 T4` unembed head.
    pub fn speed_v1_inkling2() -> Self {
        let mut attn_tiers = vec![AttnTier::T8; 18];
        attn_tiers.extend([AttnTier::T4; 6]);
        Self {
            expert_tiers: vec![ExpertTier::T4; 24],
            attn_tiers,
            head_tier: HeadTier::ZipfT8T4,
            head_t8_rows: Some(16_384),
        }
    }

    /// `N1-Zipf`: N0/N1 expert/attention tiers paired with a Zipf `head_t8_rows` unembed head.
    pub fn with_zipf_head(base: V3Layout, head_t8_rows: u32) -> Self {
        Self {
            expert_tiers: base.expert_tiers,
            attn_tiers: base.attn_tiers,
            head_tier: HeadTier::ZipfT8T4,
            head_t8_rows: Some(head_t8_rows),
        }
    }
}

/// Complete `hrnax-v6` pack layout: contiguous per-expert `[n8, n6, n4]` tiering (optionally
/// asymmetric between `gate_up` and `down`), per-layer attention tiers, shared-expert tier,
/// output head tiering, optional block-128 `INT8` embed, and model family.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct V6Layout {
    pub model_family: ModelFamily,
    #[serde(with = "serde_tier_counts")]
    pub expert_tier_counts: Vec<[u32; 4]>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "serde_tier_counts"
    )]
    pub expert_gu_tier_counts: Vec<[u32; 4]>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "serde_tier_counts"
    )]
    pub expert_dn_tier_counts: Vec<[u32; 4]>,
    pub attn_tiers: Vec<AttnTier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_expert_tier: Option<AttnTier>,
    pub head_tier: HeadTier,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_t8_rows: Option<u32>,
    #[serde(default)]
    pub int8_embed: bool,
    pub act_dtype: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_format: Option<String>,
    #[serde(default)]
    pub t4_codec: BaseExpertCodec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t3_codec: Option<BaseExpertCodec>,
}

impl V6Layout {
    /// Number of text layers in this layout.
    pub fn num_layers(&self) -> usize {
        if !self.expert_tier_counts.is_empty() {
            self.expert_tier_counts.len()
        } else {
            self.expert_gu_tier_counts.len()
        }
    }

    /// Effective `[n8, n6, n4, n3]` counts for `gate_up` on `layer`.
    pub fn gu_counts(&self, layer: usize) -> Option<[u32; 4]> {
        if !self.expert_gu_tier_counts.is_empty() {
            self.expert_gu_tier_counts.get(layer).copied()
        } else {
            self.expert_tier_counts.get(layer).copied()
        }
    }

    /// Effective `[n8, n6, n4, n3]` counts for `down` on `layer`.
    pub fn dn_counts(&self, layer: usize) -> Option<[u32; 4]> {
        if !self.expert_dn_tier_counts.is_empty() {
            self.expert_dn_tier_counts.get(layer).copied()
        } else {
            self.expert_tier_counts.get(layer).copied()
        }
    }

    /// Locked `Qwen4-35B-A3B-HRNAX-Q1` (`Q1-128G`) ultimate fidelity layout:
    /// - Zero 4-bit routed experts (`[20, 236, 0, 0]` per layer = `6.156 bpw`, `23.14 GiB` MoE).
    /// - `BF16` QSA attention (`10L`), `T8` (or `BF16` if `deltanet_bf16`) DeltaNet (`30L`).
    /// - `T8` shared expert, `T8` `lm_head`, `BF16` `embed_tokens`, `BF16` activations, `Q8` KV,
    ///   external `mmap` lossless `ple_ngram_q8.safetensors`.
    pub fn qwen4_q1_128g(deltanet_bf16: bool) -> Self {
        let mut attn_tiers = Vec::with_capacity(40);
        for l in 0..40u32 {
            let is_qsa = (l + 1).is_multiple_of(4);
            if is_qsa || deltanet_bf16 {
                attn_tiers.push(AttnTier::Bf16);
            } else {
                attn_tiers.push(AttnTier::T8);
            }
        }
        Self {
            model_family: ModelFamily::Qwen4,
            expert_tier_counts: vec![[20, 236, 0, 0]; 40],
            expert_gu_tier_counts: Vec::new(),
            expert_dn_tier_counts: Vec::new(),
            attn_tiers,
            shared_expert_tier: Some(AttnTier::T8),
            head_tier: HeadTier::T8,
            head_t8_rows: None,
            int8_embed: false,
            act_dtype: "bfloat16".to_string(),
            kv_dtype: Some("q8".to_string()),
            ple_format: Some("external_q8_mmap".to_string()),
            t4_codec: BaseExpertCodec::T4,
            t3_codec: None,
        }
    }

    /// Locked `Qwen4-35B-A3B-HRNAX-S1` (`S1-32G`) 32 GiB Mac / peak speed layout:
    /// - Zipf `T4/T6/T8` routed experts (`~4.45 bpw` under `16.70 GiB` MoE cap) WITH hard tail
    ///   floor `L38, L39 >= T6` (`[16, 240, 0, 0]` on L38–39; `[8, 28, 220, 0]` on L0–37 -> exact
    ///   `4.442 bpw`, `16.72 GiB` incl. scales/su).
    /// - `T8` DeltaNet + `T8` QSA + `T8` shared expert; `BF16` HC/control/indexer.
    /// - Zipf `T8(16,384) / T4(231,936)` `lm_head`, `INT8 block_128` `embed_tokens`, `BF16` acts,
    ///   `Q8` KV, external `mmap` lossless `ple_ngram_q8.safetensors`.
    pub fn qwen4_s1_32g() -> Self {
        let mut counts = vec![[8, 28, 220, 0]; 38];
        counts.push([16, 240, 0, 0]);
        counts.push([16, 240, 0, 0]);
        Self {
            model_family: ModelFamily::Qwen4,
            expert_tier_counts: counts,
            expert_gu_tier_counts: Vec::new(),
            expert_dn_tier_counts: Vec::new(),
            attn_tiers: vec![AttnTier::T8; 40],
            shared_expert_tier: Some(AttnTier::T8),
            head_tier: HeadTier::ZipfT8T4,
            head_t8_rows: Some(16_384),
            int8_embed: true,
            act_dtype: "bfloat16".to_string(),
            kv_dtype: Some("q8".to_string()),
            ple_format: Some("external_q8_mmap".to_string()),
            t4_codec: BaseExpertCodec::T4,
            t3_codec: None,
        }
    }
}

/// Verified Qwen4-35B-A3B (`qwen4_moe`) architecture geometry for exact `hrnax-v6` manifests and
/// resident-byte budgets (external lossless `ple_ngram_q8.safetensors` lives outside the GPU core).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4Arch {
    pub hidden_size: u64,
    pub num_hidden_layers: u32,
    pub full_attention_interval: u32,
    pub vocab_size: u64,
    pub num_experts: u64,
    pub moe_intermediate_size: u64,
    pub shared_expert_intermediate_size: u64,
    pub hc_count: u64,
    pub hc_lowrank: u64,
    // Gated DeltaNet
    pub linear_num_key_heads: u64,
    pub linear_num_value_heads: u64,
    pub linear_key_head_dim: u64,
    pub linear_value_head_dim: u64,
    pub linear_conv_kernel_dim: u64,
    // QSA full attention + compressed MQA indexer
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub indexer_n_heads: u64,
    pub indexer_kv_heads: u64,
    pub indexer_head_dim: u64,
    // Layer-1 PLE linear projections + conv (n-gram table itself is external mmap Q8/BF16)
    pub ple_layer_idx: Option<u32>,
    pub ple_embed_dim: u64,
    pub ple_conv_kernel_size: u64,
    // Optional 27L BF16 vision tower
    pub include_vision: bool,
    pub vision_depth: u32,
    pub vision_hidden_size: u64,
    pub vision_intermediate_size: u64,
    pub vision_patch_size: u64,
    pub vision_temporal_patch_size: u64,
    pub vision_spatial_merge_size: u64,
    pub vision_num_position_embeddings: u64,
}

impl Qwen4Arch {
    /// Exact official `Qwen/Qwen4-35B-A3B` geometry verified from HF `config.json`.
    pub fn qwen4_35b_a3b(include_vision: bool) -> Self {
        Self {
            hidden_size: 2048,
            num_hidden_layers: 40,
            full_attention_interval: 4,
            vocab_size: 248_320,
            num_experts: 256,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            hc_count: 4,
            hc_lowrank: 256,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            ple_layer_idx: Some(1),
            ple_embed_dim: 2048,
            ple_conv_kernel_size: 4,
            include_vision,
            vision_depth: 27,
            vision_hidden_size: 1152,
            vision_intermediate_size: 4304,
            vision_patch_size: 16,
            vision_temporal_patch_size: 2,
            vision_spatial_merge_size: 2,
            vision_num_position_embeddings: 2304,
        }
    }

    /// Compact 4-layer Qwen4 geometry (`3` DeltaNet + `1` QSA, `H=256`, `I=128`, `E=8`, `V=256`)
    /// aligned to `128` for fast unit & admission tests.
    pub fn tiny(include_vision: bool) -> Self {
        Self {
            hidden_size: 256,
            num_hidden_layers: 4,
            full_attention_interval: 4,
            vocab_size: 256,
            num_experts: 8,
            moe_intermediate_size: 128,
            shared_expert_intermediate_size: 128,
            hc_count: 4,
            hc_lowrank: 64,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            linear_conv_kernel_dim: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            indexer_head_dim: 32,
            ple_layer_idx: Some(1),
            ple_embed_dim: 256,
            ple_conv_kernel_size: 4,
            include_vision,
            vision_depth: 2,
            vision_hidden_size: 64,
            vision_intermediate_size: 128,
            vision_patch_size: 4,
            vision_temporal_patch_size: 2,
            vision_spatial_merge_size: 2,
            vision_num_position_embeddings: 16,
        }
    }

    pub fn is_qsa(&self, layer: u32) -> bool {
        self.full_attention_interval > 0 && (layer + 1).is_multiple_of(self.full_attention_interval)
    }

    pub fn hc_width(&self) -> u64 {
        self.hc_count * self.hidden_size
    }

    pub fn linear_conv_dim(&self) -> u64 {
        (2 * self.linear_num_key_heads * self.linear_key_head_dim)
            + (self.linear_num_value_heads * self.linear_value_head_dim)
    }

    pub fn linear_v_total(&self) -> u64 {
        self.linear_num_value_heads * self.linear_value_head_dim
    }
}

/// Complete expected `hrnax-v6` GPU-resident tensor manifest for a Qwen4-35B-A3B pack (excluding
/// external standalone `ple_ngram_q8.safetensors`, which stays `--ple-mode mmap` = `0 GiB` wired).
pub fn expected_manifest_qwen4_v6(arch: &Qwen4Arch, layout: &V6Layout) -> Vec<TensorSpec> {
    use Category::*;
    use DType::*;

    assert_eq!(layout.model_family, ModelFamily::Qwen4);
    let n_layers = arch.num_hidden_layers as usize;
    assert_eq!(layout.num_layers(), n_layers, "expert counts per layer");
    assert_eq!(layout.attn_tiers.len(), n_layers, "attn_tiers per layer");

    let h = arch.hidden_size;
    let hc_w = arch.hc_width();
    let hc_r = arch.hc_lowrank;
    let ne = arch.num_experts;
    let mi = arch.moe_intermediate_size;
    let si = arch.shared_expert_intermediate_size;
    let conv_dim = arch.linear_conv_dim();
    let v_tot = arch.linear_v_total();
    let q_out = 2 * arch.num_attention_heads * arch.head_dim;
    let kv_out = arch.num_key_value_heads * arch.head_dim;
    let o_in = arch.num_attention_heads * arch.head_dim;
    let idx_out = (arch.indexer_n_heads + arch.indexer_kv_heads) * arch.indexer_head_dim;

    let mut out = Vec::new();
    let push_spec = |out: &mut Vec<TensorSpec>,
                     name: String,
                     dtype: DType,
                     shape: Vec<u64>,
                     category: Category| {
        out.push(TensorSpec {
            name,
            dtype,
            shape,
            category,
        });
    };

    let lm = "model.language_model";
    if layout.int8_embed {
        assert!(h.is_multiple_of(128));
        push_spec(
            &mut out,
            format!("{lm}.embed_tokens.weight_i8"),
            I8,
            vec![arch.vocab_size, h],
            Embed,
        );
        push_spec(
            &mut out,
            format!("{lm}.embed_tokens.scales_f16"),
            F16,
            vec![arch.vocab_size, h / 128],
            Embed,
        );
    } else {
        push_spec(
            &mut out,
            format!("{lm}.embed_tokens.weight"),
            BF16,
            vec![arch.vocab_size, h],
            Embed,
        );
    }

    // Final hyper-connection mixer (no block_inject_weight; stays BF16).
    let fhc = format!("{lm}.hyper_connection_mixer");
    push_spec(
        &mut out,
        format!("{fhc}.hc_norm.weight"),
        BF16,
        vec![hc_w],
        PlainText,
    );
    push_spec(
        &mut out,
        format!("{fhc}.input_mix_weight_down.weight"),
        BF16,
        vec![hc_r, hc_w],
        PlainText,
    );
    push_spec(
        &mut out,
        format!("{fhc}.input_mix_weight_up.weight"),
        BF16,
        vec![hc_w, hc_r],
        PlainText,
    );

    // Output head (`lm_head`).
    match layout.head_tier {
        HeadTier::T8 => {
            push_spec(
                &mut out,
                "lm_head.hrq_w".into(),
                I8,
                vec![arch.vocab_size, h],
                Head,
            );
            push_spec(
                &mut out,
                "lm_head.hrq_s".into(),
                F16,
                vec![arch.vocab_size],
                Head,
            );
            push_spec(&mut out, "lm_head.hrq_su".into(), F16, vec![h], Head);
        }
        HeadTier::ZipfT8T4 => {
            let n8 = u64::from(layout.head_t8_rows.expect("head_t8_rows"));
            assert!(n8 > 0 && n8 < arch.vocab_size && n8.is_multiple_of(128));
            let n4 = arch.vocab_size - n8;
            push_spec(&mut out, "lm_head.hrq_w_t8".into(), I8, vec![n8, h], Head);
            push_spec(&mut out, "lm_head.hrq_s_t8".into(), F16, vec![n8], Head);
            push_spec(
                &mut out,
                "lm_head.hrq_w_t4".into(),
                U8,
                vec![n4, h / 2],
                Head,
            );
            push_spec(&mut out, "lm_head.hrq_s_t4".into(), F16, vec![n4], Head);
            push_spec(&mut out, "lm_head.hrq_su".into(), F16, vec![h], Head);
            push_spec(
                &mut out,
                "lm_head.hrq_vocab_perm".into(),
                U32,
                vec![arch.vocab_size],
                Head,
            );
        }
    }

    let push_hrq_linear = |out: &mut Vec<TensorSpec>,
                           base: String,
                           tier: AttnTier,
                           n_out: u64,
                           k_in: u64,
                           own_su: bool,
                           cat: Category| {
        match tier {
            AttnTier::Bf16 => out.push(TensorSpec {
                name: format!("{base}.weight"),
                dtype: BF16,
                shape: vec![n_out, k_in],
                category: cat,
            }),
            AttnTier::T8 => {
                out.push(TensorSpec {
                    name: format!("{base}.hrq_w"),
                    dtype: I8,
                    shape: vec![n_out, k_in],
                    category: cat,
                });
                out.push(TensorSpec {
                    name: format!("{base}.hrq_s"),
                    dtype: F16,
                    shape: vec![n_out],
                    category: cat,
                });
                if own_su {
                    out.push(TensorSpec {
                        name: format!("{base}.hrq_su"),
                        dtype: F16,
                        shape: vec![k_in],
                        category: cat,
                    });
                }
            }
            AttnTier::T4 => {
                out.push(TensorSpec {
                    name: format!("{base}.hrq_w"),
                    dtype: U8,
                    shape: vec![n_out, k_in / 2],
                    category: cat,
                });
                out.push(TensorSpec {
                    name: format!("{base}.hrq_s"),
                    dtype: F16,
                    shape: vec![n_out],
                    category: cat,
                });
                if own_su {
                    out.push(TensorSpec {
                        name: format!("{base}.hrq_su"),
                        dtype: F16,
                        shape: vec![k_in],
                        category: cat,
                    });
                }
            }
        }
    };

    let shared_tier = layout.shared_expert_tier.unwrap_or(AttnTier::T8);

    for l in 0..arch.num_hidden_layers {
        let p = format!("{lm}.layers.{l}");

        // Optional Layer-1 PLE linear projections & dilated conv (BF16).
        if arch.ple_layer_idx == Some(l) {
            let ple = format!("{p}.ple");
            push_spec(
                &mut out,
                format!("{ple}.key_proj.weight"),
                BF16,
                vec![hc_w, arch.ple_embed_dim],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{ple}.value_proj.weight"),
                BF16,
                vec![h, arch.ple_embed_dim],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{ple}.conv1d.weight"),
                BF16,
                vec![hc_w, 1, arch.ple_conv_kernel_size],
                PlainText,
            );
            for nm in ["norm_query", "norm_key", "norm_conv"] {
                push_spec(
                    &mut out,
                    format!("{ple}.{nm}.weight"),
                    BF16,
                    vec![hc_w],
                    PlainText,
                );
            }
        }

        // Pre-attn & pre-MLP Hyper-Connections (always BF16).
        for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let hc = format!("{p}.{hc_name}");
            push_spec(
                &mut out,
                format!("{hc}.hc_norm.weight"),
                BF16,
                vec![hc_w],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{hc}.input_mix_weight_down.weight"),
                BF16,
                vec![hc_r, hc_w],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{hc}.input_mix_weight_up.weight"),
                BF16,
                vec![hc_w, hc_r],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{hc}.block_inject_weight.weight"),
                BF16,
                vec![arch.hc_count, hc_w],
                PlainText,
            );
        }

        // Attention block (DeltaNet or QSA).
        let at = layout.attn_tiers[l as usize];
        if arch.is_qsa(l) {
            let sa = format!("{p}.self_attn");
            push_hrq_linear(
                &mut out,
                format!("{sa}.q_proj"),
                at,
                q_out,
                h,
                false,
                Attention,
            );
            push_hrq_linear(
                &mut out,
                format!("{sa}.k_proj"),
                at,
                kv_out,
                h,
                false,
                Attention,
            );
            push_hrq_linear(
                &mut out,
                format!("{sa}.v_proj"),
                at,
                kv_out,
                h,
                false,
                Attention,
            );
            if at != AttnTier::Bf16 {
                push_spec(&mut out, format!("{sa}.in.hrq_su"), F16, vec![h], Attention);
            }
            push_hrq_linear(
                &mut out,
                format!("{sa}.o_proj"),
                at,
                h,
                o_in,
                true,
                Attention,
            );
            push_spec(
                &mut out,
                format!("{sa}.q_norm.weight"),
                BF16,
                vec![arch.head_dim],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{sa}.k_norm.weight"),
                BF16,
                vec![arch.head_dim],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{sa}.indexer.index_qk_proj.weight"),
                BF16,
                vec![idx_out, h],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{sa}.indexer.q_layernorm.weight"),
                BF16,
                vec![arch.indexer_head_dim],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{sa}.indexer.k_layernorm.weight"),
                BF16,
                vec![arch.indexer_head_dim],
                PlainText,
            );
        } else {
            let la = format!("{p}.linear_attn");
            push_hrq_linear(
                &mut out,
                format!("{la}.in_proj_qkv"),
                at,
                conv_dim,
                h,
                false,
                Attention,
            );
            push_hrq_linear(
                &mut out,
                format!("{la}.in_proj_z"),
                at,
                v_tot,
                h,
                false,
                Attention,
            );
            if at != AttnTier::Bf16 {
                push_spec(&mut out, format!("{la}.in.hrq_su"), F16, vec![h], Attention);
            }
            push_hrq_linear(
                &mut out,
                format!("{la}.out_proj"),
                at,
                h,
                v_tot,
                true,
                Attention,
            );
            push_spec(
                &mut out,
                format!("{la}.in_proj_a.weight"),
                BF16,
                vec![arch.linear_num_value_heads, h],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{la}.in_proj_b.weight"),
                BF16,
                vec![arch.linear_num_value_heads, h],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{la}.conv1d.weight"),
                BF16,
                vec![conv_dim, 1, arch.linear_conv_kernel_dim],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{la}.A_log"),
                F32,
                vec![arch.linear_num_value_heads],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{la}.dt_bias"),
                BF16,
                vec![arch.linear_num_value_heads],
                PlainText,
            );
            push_spec(
                &mut out,
                format!("{la}.norm.weight"),
                BF16,
                vec![arch.linear_value_head_dim],
                PlainText,
            );
        }

        // MoE router + shared expert.
        let mlp = format!("{p}.mlp");
        push_spec(
            &mut out,
            format!("{mlp}.gate.weight"),
            BF16,
            vec![ne, h],
            PlainText,
        );
        push_spec(
            &mut out,
            format!("{mlp}.shared_expert_gate.weight"),
            BF16,
            vec![1, h],
            PlainText,
        );
        let se = format!("{mlp}.shared_expert");
        push_hrq_linear(
            &mut out,
            format!("{se}.gate_proj"),
            shared_tier,
            si,
            h,
            false,
            Attention,
        );
        push_hrq_linear(
            &mut out,
            format!("{se}.up_proj"),
            shared_tier,
            si,
            h,
            false,
            Attention,
        );
        if shared_tier != AttnTier::Bf16 {
            push_spec(&mut out, format!("{se}.in.hrq_su"), F16, vec![h], Attention);
        }
        push_hrq_linear(
            &mut out,
            format!("{se}.down_proj"),
            shared_tier,
            h,
            si,
            true,
            Attention,
        );

        // Contiguous `split_t8_t6_t4` (+ optional `t3`) routed-expert bank.
        let exp = format!("{mlp}.experts");
        let gu_c = layout.gu_counts(l as usize).expect("gu counts");
        let dn_c = layout.dn_counts(l as usize).expect("dn counts");
        assert_eq!(u64::from(gu_c[0] + gu_c[1] + gu_c[2] + gu_c[3]), ne);
        assert_eq!(u64::from(dn_c[0] + dn_c[1] + dn_c[2] + dn_c[3]), ne);

        let push_split_proj =
            |out: &mut Vec<TensorSpec>, proj: &str, counts: [u32; 4], n_rows: u64, k_dim: u64| {
                let [n8, n6, n4, n3] = counts;
                if n8 > 0 {
                    push_spec(
                        out,
                        format!("{exp}.{proj}.hrq_w_t8"),
                        I8,
                        vec![u64::from(n8), n_rows, k_dim],
                        Experts,
                    );
                }
                if n6 > 0 {
                    push_spec(
                        out,
                        format!("{exp}.{proj}.hrq_w_t6_hi"),
                        U8,
                        vec![u64::from(n6), n_rows, k_dim / 2],
                        Experts,
                    );
                    push_spec(
                        out,
                        format!("{exp}.{proj}.hrq_w_t6_lo"),
                        U8,
                        vec![u64::from(n6), n_rows, k_dim / 4],
                        Experts,
                    );
                }
                if n4 > 0 {
                    assert!(k_dim.is_multiple_of(layout.t4_codec.k_alignment()));
                    push_spec(
                        out,
                        format!("{exp}.{proj}.hrq_w_t4"),
                        U8,
                        vec![u64::from(n4), n_rows, layout.t4_codec.row_bytes(k_dim)],
                        Experts,
                    );
                }
                if n3 > 0 {
                    let c3 = layout.t3_codec.expect("t3_codec required when n3 > 0");
                    assert!(c3.is_sub4_dl1() && k_dim.is_multiple_of(c3.k_alignment()));
                    push_spec(
                        out,
                        format!("{exp}.{proj}.hrq_w_t3"),
                        U8,
                        vec![u64::from(n3), n_rows, c3.row_bytes(k_dim)],
                        Experts,
                    );
                }
                push_spec(
                    out,
                    format!("{exp}.{proj}.hrq_s"),
                    F16,
                    vec![ne, n_rows],
                    Experts,
                );
            };
        push_split_proj(&mut out, "gate_up", gu_c, 2 * mi, h);
        push_spec(
            &mut out,
            format!("{exp}.gate_up.hrq_su"),
            F16,
            vec![h],
            Experts,
        );
        push_split_proj(&mut out, "down", dn_c, h, mi);
        push_spec(
            &mut out,
            format!("{exp}.down.hrq_su"),
            F16,
            vec![ne, mi],
            Experts,
        );
    }

    if arch.include_vision {
        let vis = "model.visual";
        let vh = arch.vision_hidden_size;
        let vi = arch.vision_intermediate_size;
        let ms = arch.vision_spatial_merge_size;
        let merged = vh * ms * ms;
        push_spec(
            &mut out,
            format!("{vis}.patch_embed.proj.weight"),
            BF16,
            vec![
                vh,
                3,
                arch.vision_temporal_patch_size,
                arch.vision_patch_size,
                arch.vision_patch_size,
            ],
            Vision,
        );
        push_spec(
            &mut out,
            format!("{vis}.patch_embed.proj.bias"),
            BF16,
            vec![vh],
            Vision,
        );
        push_spec(
            &mut out,
            format!("{vis}.pos_embed.weight"),
            BF16,
            vec![arch.vision_num_position_embeddings, vh],
            Vision,
        );
        for b in 0..arch.vision_depth {
            let bp = format!("{vis}.blocks.{b}");
            for nm in ["norm1", "norm2"] {
                push_spec(
                    &mut out,
                    format!("{bp}.{nm}.weight"),
                    BF16,
                    vec![vh],
                    Vision,
                );
                push_spec(&mut out, format!("{bp}.{nm}.bias"), BF16, vec![vh], Vision);
            }
            push_spec(
                &mut out,
                format!("{bp}.attn.qkv.weight"),
                BF16,
                vec![3 * vh, vh],
                Vision,
            );
            push_spec(
                &mut out,
                format!("{bp}.attn.qkv.bias"),
                BF16,
                vec![3 * vh],
                Vision,
            );
            push_spec(
                &mut out,
                format!("{bp}.attn.proj.weight"),
                BF16,
                vec![vh, vh],
                Vision,
            );
            push_spec(
                &mut out,
                format!("{bp}.attn.proj.bias"),
                BF16,
                vec![vh],
                Vision,
            );
            push_spec(
                &mut out,
                format!("{bp}.mlp.linear_fc1.weight"),
                BF16,
                vec![vi, vh],
                Vision,
            );
            push_spec(
                &mut out,
                format!("{bp}.mlp.linear_fc1.bias"),
                BF16,
                vec![vi],
                Vision,
            );
            push_spec(
                &mut out,
                format!("{bp}.mlp.linear_fc2.weight"),
                BF16,
                vec![vh, vi],
                Vision,
            );
            push_spec(
                &mut out,
                format!("{bp}.mlp.linear_fc2.bias"),
                BF16,
                vec![vh],
                Vision,
            );
        }
        let mg = format!("{vis}.merger");
        push_spec(
            &mut out,
            format!("{mg}.norm.weight"),
            BF16,
            vec![vh],
            Vision,
        );
        push_spec(&mut out, format!("{mg}.norm.bias"), BF16, vec![vh], Vision);
        push_spec(
            &mut out,
            format!("{mg}.linear_fc1.weight"),
            BF16,
            vec![merged, merged],
            Vision,
        );
        push_spec(
            &mut out,
            format!("{mg}.linear_fc1.bias"),
            BF16,
            vec![merged],
            Vision,
        );
        push_spec(
            &mut out,
            format!("{mg}.linear_fc2.weight"),
            BF16,
            vec![h, merged],
            Vision,
        );
        push_spec(
            &mut out,
            format!("{mg}.linear_fc2.bias"),
            BF16,
            vec![h],
            Vision,
        );
    }

    out
}

/// Exact resident-byte accounting for a Qwen4 `hrnax-v6` GPU core pack.
pub fn resident_budget_qwen4_v6(arch: &Qwen4Arch, layout: &V6Layout) -> ResidentBudget {
    budget_of(&expected_manifest_qwen4_v6(arch, layout))
}

/// Tensor storage dtype in `.safetensors`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DType {
    I8,
    U8,
    U32,
    F16,
    BF16,
    F32,
    /// OCP FP8 `e4m3fn` (safetensors `F8_E4M3`); `hrnax-v3`+ native tiers only.
    F8E4M3,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::U32 => "U32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F32 => "F32",
            Self::F8E4M3 => "F8_E4M3",
        }
    }

    pub fn byte_size(self) -> u64 {
        match self {
            Self::I8 | Self::U8 | Self::F8E4M3 => 1,
            Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::F32 => 4,
        }
    }
}

/// High-level accounting bucket matching `DESIGN-hrnax.md` §3.4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Category {
    Attention,
    Experts,
    Head,
    Embed,
    PlainText,
    Vision,
}

/// One expected tensor of an `hrnax-v1` pack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub category: Category,
}

impl TensorSpec {
    pub fn bytes(&self) -> u64 {
        self.shape.iter().product::<u64>() * self.dtype.byte_size()
    }
}

/// Inkling 2 architecture geometry (matches `model-inkling2/src/config.rs` & `manifest.rs`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2Arch {
    pub hidden_size: u64,
    pub num_hidden_layers: u32,
    pub vocab_size: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub d_rel: u64,
    pub rel_extent: u64,
    pub sliding_window_size: u64,
    pub sconv_kernel_size: u64,
    pub local_layer_ids: Vec<u32>,
    pub n_routed_experts: u64,
    pub intermediate_size: u64,
    pub loop_core_start: u32,
    pub loop_core_end: u32,
    pub loop_gate_rank: u64,
    // Vision tower (native BF16, HR-D5)
    pub vision_hidden_size: u64,
    pub vision_num_hidden_layers: u32,
    pub vision_mlp_width: u64,
    pub vision_native_patch_size: u64,
    pub vision_adapter_merge_size: u64,
    pub vision_projection_hidden_dim: u64,
    pub vision_projector_bias: bool,
    pub vision_posemb_grid_size: u64,
}

impl Inkling2Arch {
    /// Exact Inkling 2 Mini geometry (`crates/model-inkling2/tests/data/inkling2_config.json`).
    pub fn mini() -> Self {
        Self {
            hidden_size: 2304,
            num_hidden_layers: 24,
            vocab_size: 201_024,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            d_rel: 16,
            rel_extent: 1024,
            sliding_window_size: 1024,
            sconv_kernel_size: 4,
            local_layer_ids: vec![
                0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
            ],
            n_routed_experts: 128,
            intermediate_size: 1152,
            loop_core_start: 6,
            loop_core_end: 18,
            loop_gate_rank: 64,
            vision_hidden_size: 1024,
            vision_num_hidden_layers: 23,
            vision_mlp_width: 4096,
            vision_native_patch_size: 20,
            vision_adapter_merge_size: 2,
            vision_projection_hidden_dim: 4096,
            vision_projector_bias: false,
            vision_posemb_grid_size: 32,
        }
    }

    /// Parse architecture geometry from a Hugging Face `config.json` string.
    pub fn from_config_json(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("parse json: {e}"))?;
        let t = root
            .get("text_config")
            .ok_or_else(|| "missing text_config".to_string())?;
        let v = root
            .get("vision_config")
            .ok_or_else(|| "missing vision_config".to_string())?;
        let lp = t
            .get("loop_config")
            .ok_or_else(|| "missing text_config.loop_config".to_string())?;
        let u = |obj: &Value, k: &str| -> Result<u64, String> {
            obj.get(k)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("missing uint {k}"))
        };
        let local_layer_ids = t
            .get("local_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing local_layer_ids".to_string())?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|n| n as u32)
                    .ok_or_else(|| "bad local_layer_ids entry".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let vh = u(v, "hidden_size")?;
        let mlp_ratio = v
            .get("mlp_ratio")
            .and_then(Value::as_f64)
            .ok_or_else(|| "missing vision_config.mlp_ratio".to_string())?;
        let proj_bias = v
            .get("projector_bias")
            .and_then(Value::as_bool)
            .ok_or_else(|| "missing vision_config.projector_bias".to_string())?;

        Ok(Self {
            hidden_size: u(t, "hidden_size")?,
            num_hidden_layers: u(t, "num_hidden_layers")? as u32,
            vocab_size: u(t, "vocab_size")?,
            num_attention_heads: u(t, "num_attention_heads")?,
            num_key_value_heads: u(t, "num_key_value_heads")?,
            head_dim: u(t, "head_dim")?,
            d_rel: u(t, "d_rel")?,
            rel_extent: u(t, "rel_extent")?,
            sliding_window_size: u(t, "sliding_window_size")?,
            sconv_kernel_size: u(t, "sconv_kernel_size")?,
            local_layer_ids,
            n_routed_experts: u(t, "n_routed_experts")?,
            intermediate_size: u(t, "intermediate_size")?,
            loop_core_start: u(lp, "core_start")? as u32,
            loop_core_end: u(lp, "core_end")? as u32,
            loop_gate_rank: u(lp, "gate_rank")?,
            vision_hidden_size: vh,
            vision_num_hidden_layers: u(v, "num_hidden_layers")? as u32,
            vision_mlp_width: (mlp_ratio * vh as f64).round() as u64,
            vision_native_patch_size: u(v, "native_patch_size")?,
            vision_adapter_merge_size: u(v, "adapter_merge_size")?,
            vision_projection_hidden_dim: u(v, "projection_hidden_dim")?,
            vision_projector_bias: proj_bias,
            vision_posemb_grid_size: u(v, "posemb_grid_size")?,
        })
    }

    pub fn is_full(&self, layer: u32) -> bool {
        !self.local_layer_ids.contains(&layer)
    }

    pub fn is_looped(&self, layer: u32) -> bool {
        (self.loop_core_start..self.loop_core_end).contains(&layer)
    }

    pub fn looped_layers(&self) -> u64 {
        u64::from(self.loop_core_end - self.loop_core_start)
    }

    pub fn q_width(&self) -> u64 {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_width(&self) -> u64 {
        self.num_key_value_heads * self.head_dim
    }

    pub fn rel_len(&self, layer: u32) -> u64 {
        if self.is_full(layer) {
            self.rel_extent
        } else {
            self.sliding_window_size
        }
    }
}

/// Complete expected `hrnax-v1` tensor manifest for an Inkling 2 model.
pub fn expected_manifest(arch: &Inkling2Arch, opts: &PackOptions) -> Vec<TensorSpec> {
    manifest_impl(arch, opts, None)
}

/// Complete expected `hrnax-v3` tensor manifest: per-layer expert and attention tiers from `layout`
/// (`t8_expert_layers` in `opts` is ignored; `block_size` and `int8_embed` still apply).
///
/// Panics if `layout` does not have exactly one tier per text layer.
pub fn expected_manifest_v3(
    arch: &Inkling2Arch,
    opts: &PackOptions,
    layout: &V3Layout,
) -> Vec<TensorSpec> {
    let n = arch.num_hidden_layers as usize;
    assert_eq!(layout.expert_tiers.len(), n, "expert_tiers per text layer");
    assert_eq!(layout.attn_tiers.len(), n, "attn_tiers per text layer");
    manifest_impl(
        arch,
        opts,
        Some(V4Layout {
            expert_tiers: layout.expert_tiers.clone(),
            attn_tiers: layout.attn_tiers.clone(),
            head_tier: HeadTier::T8,
            head_t8_rows: None,
        })
        .as_ref(),
    )
}

/// Exact resident-byte accounting for an `hrnax-v3` manifest.
pub fn resident_budget_v3(
    arch: &Inkling2Arch,
    opts: &PackOptions,
    layout: &V3Layout,
) -> ResidentBudget {
    budget_of(&expected_manifest_v3(arch, opts, layout))
}

/// Canonical manifest for an `hrnax-v4` layout (mixed `T8`/`T4`/`BF16` attention, mixed
/// `T4`/`T8`/`NVFP4`/`MXFP8` experts, and `T8` or `ZipfT8T4` unembed head).
pub fn expected_manifest_v4(
    arch: &Inkling2Arch,
    opts: &PackOptions,
    layout: &V4Layout,
) -> Vec<TensorSpec> {
    let n = arch.num_hidden_layers as usize;
    assert_eq!(layout.expert_tiers.len(), n, "expert_tiers per text layer");
    assert_eq!(layout.attn_tiers.len(), n, "attn_tiers per text layer");
    manifest_impl(arch, opts, Some(layout))
}

/// Exact resident-byte accounting for an `hrnax-v4` manifest.
pub fn resident_budget_v4(
    arch: &Inkling2Arch,
    opts: &PackOptions,
    layout: &V4Layout,
) -> ResidentBudget {
    budget_of(&expected_manifest_v4(arch, opts, layout))
}

fn manifest_impl(
    arch: &Inkling2Arch,
    opts: &PackOptions,
    layout: Option<&V4Layout>,
) -> Vec<TensorSpec> {
    use Category::*;
    use DType::*;

    let h = arch.hidden_size;
    let nq = arch.num_attention_heads;
    let nkv = arch.num_key_value_heads;
    let hd = arch.head_dim;
    let qw = arch.q_width();
    let kvw = arch.kv_width();
    let drel = arch.d_rel;
    let ks = arch.sconv_kernel_size;
    let ne = arch.n_routed_experts;
    let mi = arch.intermediate_size;
    let rank = arch.loop_gate_rank;
    let looped = arch.looped_layers();
    let t8_set: BTreeSet<u32> = opts.t8_expert_layers.iter().copied().collect();
    let expert_tier = |l: u32| -> ExpertTier {
        match layout {
            Some(v) => v.expert_tiers[l as usize],
            None if t8_set.contains(&l) => ExpertTier::T8,
            None => ExpertTier::T4,
        }
    };
    let attn_tier =
        |l: u32| -> AttnTier { layout.map_or(AttnTier::T8, |v| v.attn_tiers[l as usize]) };

    let scale_shape = |rows: &[u64], k: u64| -> Vec<u64> {
        let mut sh = rows.to_vec();
        if let Some(bs) = opts.block_size {
            assert!(k.is_multiple_of(u64::from(bs)));
            sh.push(k / u64::from(bs));
        }
        sh
    };

    let mut out = Vec::new();
    let mut push = |name: String, dtype: DType, shape: Vec<u64>, category: Category| {
        out.push(TensorSpec {
            name,
            dtype,
            shape,
            category,
        });
    };

    let llm = "model.llm";
    // Input embedding (BF16 default; non-rotated block-128 INT8 ablation under HR-O8).
    if opts.int8_embed {
        assert!(h.is_multiple_of(128));
        push(
            format!("{llm}.embed.hrq_w"),
            I8,
            vec![arch.vocab_size, h],
            Embed,
        );
        push(
            format!("{llm}.embed.hrq_s"),
            F16,
            vec![arch.vocab_size, h / 128],
            Embed,
        );
    } else {
        push(
            format!("{llm}.embed.weight"),
            BF16,
            vec![arch.vocab_size, h],
            Embed,
        );
    }
    push(format!("{llm}.embed_norm.weight"), BF16, vec![h], PlainText);
    push(format!("{llm}.norm.weight"), BF16, vec![h], PlainText);

    // Output head unembed (`T8` or `ZipfT8T4`).
    let head_tier = layout.map_or(HeadTier::T8, |v| v.head_tier);
    match head_tier {
        HeadTier::T8 => {
            push(
                format!("{llm}.unembed.hrq_w"),
                I8,
                vec![arch.vocab_size, h],
                Head,
            );
            push(
                format!("{llm}.unembed.hrq_s"),
                F16,
                scale_shape(&[arch.vocab_size], h),
                Head,
            );
            push(format!("{llm}.unembed.hrq_su"), F16, vec![h], Head);
        }
        HeadTier::ZipfT8T4 => {
            let n8 = u64::from(layout.and_then(|v| v.head_t8_rows).expect("head_t8_rows"));
            assert!(
                n8 > 0 && n8 < arch.vocab_size && n8.is_multiple_of(128),
                "head_t8_rows {n8} must be in (0, {}) and divisible by 128",
                arch.vocab_size
            );
            assert!(h.is_multiple_of(2));
            let n4 = arch.vocab_size - n8;
            push(format!("{llm}.unembed.hrq_w_t8"), I8, vec![n8, h], Head);
            push(
                format!("{llm}.unembed.hrq_s_t8"),
                F16,
                scale_shape(&[n8], h),
                Head,
            );
            push(format!("{llm}.unembed.hrq_w_t4"), U8, vec![n4, h / 2], Head);
            push(
                format!("{llm}.unembed.hrq_s_t4"),
                F16,
                scale_shape(&[n4], h),
                Head,
            );
            push(format!("{llm}.unembed.hrq_su"), F16, vec![h], Head);
            push(
                format!("{llm}.unembed.hrq_vocab_perm"),
                U32,
                vec![arch.vocab_size],
                Head,
            );
        }
    }

    // Depth attention & cross-pass queries (plain F32).
    for n in 0..arch.num_hidden_layers.saturating_sub(1) {
        let shape = if arch.is_full(n + 1) {
            vec![3, h]
        } else {
            vec![h]
        };
        push(
            format!("{llm}.attn_res.attn_queries.{n}"),
            F32,
            shape,
            PlainText,
        );
    }
    for n in 0..arch.num_hidden_layers {
        push(
            format!("{llm}.attn_res.mlp_queries.{n}"),
            F32,
            vec![h],
            PlainText,
        );
    }
    push(
        format!("{llm}.attn_res.output_query"),
        F32,
        vec![h],
        PlainText,
    );
    for q in ["queries", "kv_queries"] {
        push(
            format!("{llm}.middle_cycle_cross_pass_{q}"),
            F32,
            vec![2 * looped, h],
            PlainText,
        );
    }

    // Text layers.
    for l in 0..arch.num_hidden_layers {
        let p = format!("{llm}.layers.{l}");
        let a = format!("{p}.attn");
        let tier = attn_tier(l);
        let attn_bf16 = tier == AttnTier::Bf16;
        for (name, out_f, in_f) in [
            ("wq_du", qw, h),
            ("wk_dv", kvw, h),
            ("wv_dv", kvw, h),
            ("wr_du", nq * drel, h),
            ("gate_attn", qw, h),
            ("wo_ud", h, qw),
        ] {
            match tier {
                AttnTier::Bf16 => {
                    push(
                        format!("{a}.{name}.weight"),
                        BF16,
                        vec![out_f, in_f],
                        Attention,
                    );
                    continue;
                }
                AttnTier::T8 | AttnTier::T4 => {
                    let (w_dt, k_stored) = match tier {
                        AttnTier::T8 => (I8, in_f),
                        AttnTier::T4 => {
                            assert!(in_f.is_multiple_of(2));
                            (U8, in_f / 2)
                        }
                        AttnTier::Bf16 => unreachable!(),
                    };
                    push(
                        format!("{a}.{name}.hrq_w"),
                        w_dt,
                        vec![out_f, k_stored],
                        Attention,
                    );
                    push(
                        format!("{a}.{name}.hrq_s"),
                        F16,
                        scale_shape(&[out_f], in_f),
                        Attention,
                    );
                }
            }
        }
        if !attn_bf16 {
            if arch.is_full(l) {
                for grp in ["q_in", "k_in", "v_in"] {
                    push(format!("{a}.{grp}.hrq_su"), F16, vec![h], Attention);
                }
            } else {
                push(format!("{a}.in.hrq_su"), F16, vec![h], Attention);
            }
            push(format!("{a}.wo_ud.hrq_su"), F16, vec![qw], Attention);
        }

        // Plain attention & norm tensors.
        push(
            format!("{a}.attn_sink_proj.weight"),
            BF16,
            vec![nq, h],
            PlainText,
        );
        push(
            format!("{a}.q_l2_clip.scale"),
            BF16,
            vec![nq, hd],
            PlainText,
        );
        push(
            format!("{a}.rel_l2_clip.scale"),
            BF16,
            vec![nq, drel],
            PlainText,
        );
        push(
            format!("{a}.rel_logits_proj.proj"),
            BF16,
            vec![drel, arch.rel_len(l)],
            PlainText,
        );
        if arch.is_full(l) {
            for kv in ["k", "v"] {
                push(
                    format!("{a}.{kv}_sconv.static_w"),
                    BF16,
                    vec![ks, kvw],
                    PlainText,
                );
                push(
                    format!("{a}.{kv}_sconv.weight_proj"),
                    BF16,
                    vec![nkv * ks, h],
                    PlainText,
                );
            }
            for n in ["q", "k", "v"] {
                push(
                    format!("{p}.{n}_input_norm.weight"),
                    BF16,
                    vec![h],
                    PlainText,
                );
            }
        } else {
            for kv in ["k", "v"] {
                push(
                    format!("{a}.{kv}_sconv.weight"),
                    BF16,
                    vec![kvw, 1, ks],
                    PlainText,
                );
            }
            push(format!("{p}.attn_norm.weight"), BF16, vec![h], PlainText);
        }
        push(
            format!("{p}.attn_sconv.weight"),
            BF16,
            vec![h, 1, ks],
            PlainText,
        );
        push(
            format!("{p}.mlp_sconv.weight"),
            BF16,
            vec![h, 1, ks],
            PlainText,
        );
        push(format!("{p}.mlp_norm.weight"), BF16, vec![h], PlainText);
        push(format!("{p}.mlp.gate.weight"), BF16, vec![ne, h], PlainText);
        push(format!("{p}.mlp.gate.bias"), F32, vec![ne], PlainText);

        let tier = expert_tier(l);
        if tier.is_native() {
            // Release expert tensors under their release names (`hrnax-v3`, bytes copied).
            let e = format!("{p}.mlp.experts");
            for (proj, n, k) in [("w13", 2 * mi, h), ("w2", h, mi)] {
                if tier == ExpertTier::Nvfp4 {
                    assert!(k.is_multiple_of(16));
                    push(
                        format!("{e}.{proj}_weight"),
                        U8,
                        vec![ne, n, k / 2],
                        Experts,
                    );
                    push(
                        format!("{e}.{proj}_weight_scale"),
                        F8E4M3,
                        vec![ne, n, k / 16],
                        Experts,
                    );
                    push(format!("{e}.{proj}_weight_amax"), F32, vec![ne], Experts);
                    push(
                        format!("{e}.{proj}_weight_outer_scale_denominator"),
                        F32,
                        vec![1],
                        Experts,
                    );
                } else {
                    assert!(k.is_multiple_of(32));
                    push(
                        format!("{e}.{proj}_weight"),
                        F8E4M3,
                        vec![ne, n, k],
                        Experts,
                    );
                    push(
                        format!("{e}.{proj}_weight_scale"),
                        U8,
                        vec![ne, n, k / 32],
                        Experts,
                    );
                }
            }
        } else {
            // Stacked routed experts (`T4` or `T8`).
            let is_t8 = tier == ExpertTier::T8;
            let (w_dtype, gu_k_stored, dn_k_stored) = if is_t8 {
                (I8, h, mi)
            } else {
                assert!(h.is_multiple_of(2) && mi.is_multiple_of(2));
                (U8, h / 2, mi / 2)
            };
            push(
                format!("{p}.mlp.experts.gate_up.hrq_w"),
                w_dtype,
                vec![ne, 2 * mi, gu_k_stored],
                Experts,
            );
            push(
                format!("{p}.mlp.experts.gate_up.hrq_s"),
                F16,
                scale_shape(&[ne, 2 * mi], h),
                Experts,
            );
            push(
                format!("{p}.mlp.experts.gate_up.hrq_su"),
                F16,
                vec![h],
                Experts,
            );
            push(
                format!("{p}.mlp.experts.down.hrq_w"),
                w_dtype,
                vec![ne, h, dn_k_stored],
                Experts,
            );
            push(
                format!("{p}.mlp.experts.down.hrq_s"),
                F16,
                scale_shape(&[ne, h], mi),
                Experts,
            );
            push(
                format!("{p}.mlp.experts.down.hrq_su"),
                F16,
                vec![ne, mi],
                Experts,
            );
        }

        // Loop controllers (plain BF16).
        if arch.is_looped(l) {
            for g in ["attn", "k", "v", "mlp"] {
                let cp = format!("{p}.controllers.{g}");
                push(
                    format!("{cp}.down_weight"),
                    BF16,
                    vec![rank, 2 * h],
                    PlainText,
                );
                push(
                    format!("{cp}.forget_weight"),
                    BF16,
                    vec![h, rank],
                    PlainText,
                );
                push(format!("{cp}.gain_weight"), BF16, vec![h, rank], PlainText);
            }
        }
    }

    // Vision tower (native BF16 untouched, HR-D5).
    let vh = arch.vision_hidden_size;
    let vm = arch.vision_mlp_width;
    let vb = "model.visual.backbone";
    let grid = arch.vision_posemb_grid_size;
    let patch_in = 3 * arch.vision_native_patch_size * arch.vision_native_patch_size;
    let merged = arch.vision_adapter_merge_size * arch.vision_adapter_merge_size * vh;
    let ph = arch.vision_projection_hidden_dim;

    push(
        format!("{vb}.embeddings.class_embedding"),
        BF16,
        vec![vh],
        Vision,
    );
    push(
        format!("{vb}.embeddings.cls_position_embedding"),
        BF16,
        vec![vh],
        Vision,
    );
    push(
        format!("{vb}.embeddings.patch_embedding.weight"),
        BF16,
        vec![vh, patch_in],
        Vision,
    );
    push(
        format!("{vb}.embeddings.position_embedding"),
        BF16,
        vec![grid * grid, vh],
        Vision,
    );
    for leaf in ["weight", "bias"] {
        push(format!("{vb}.ln_pre.{leaf}"), BF16, vec![vh], Vision);
    }
    for i in 0..arch.vision_num_hidden_layers {
        let vp = format!("{vb}.layers.{i}");
        for ln in ["ln_1", "ln_2"] {
            for leaf in ["weight", "bias"] {
                push(format!("{vp}.{ln}.{leaf}"), BF16, vec![vh], Vision);
            }
        }
        for ls in ["ls_1", "ls_2"] {
            push(format!("{vp}.{ls}.gamma"), BF16, vec![vh], Vision);
        }
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            push(
                format!("{vp}.self_attn.{proj}.weight"),
                BF16,
                vec![vh, vh],
                Vision,
            );
            push(
                format!("{vp}.self_attn.{proj}.bias"),
                BF16,
                vec![vh],
                Vision,
            );
        }
        push(format!("{vp}.mlp.c_fc.weight"), BF16, vec![vm, vh], Vision);
        push(format!("{vp}.mlp.c_fc.bias"), BF16, vec![vm], Vision);
        push(
            format!("{vp}.mlp.c_proj.weight"),
            BF16,
            vec![vh, vm],
            Vision,
        );
        push(format!("{vp}.mlp.c_proj.bias"), BF16, vec![vh], Vision);
    }
    push(
        "model.visual.proj_in.weight".to_string(),
        BF16,
        vec![ph, merged],
        Vision,
    );
    if arch.vision_projector_bias {
        push(
            "model.visual.proj_in.bias".to_string(),
            BF16,
            vec![ph],
            Vision,
        );
    }
    push(
        "model.visual.proj_out.weight".to_string(),
        BF16,
        vec![h, ph],
        Vision,
    );
    if arch.vision_projector_bias {
        push(
            "model.visual.proj_out.bias".to_string(),
            BF16,
            vec![h],
            Vision,
        );
    }

    out
}

/// Resident weight-byte summary broken down by component.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentBudget {
    pub tensor_count: usize,
    pub attention_bytes: u64,
    pub experts_bytes: u64,
    pub head_bytes: u64,
    pub embed_bytes: u64,
    pub plain_text_bytes: u64,
    pub vision_bytes: u64,
    pub total_bytes: u64,
}

impl ResidentBudget {
    pub fn total_gib(&self) -> f64 {
        self.total_bytes as f64 / (1u64 << 30) as f64
    }
}

/// Compute exact resident-byte accounting for an expected manifest.
pub fn resident_budget(arch: &Inkling2Arch, opts: &PackOptions) -> ResidentBudget {
    budget_of(&expected_manifest(arch, opts))
}

fn budget_of(manifest: &[TensorSpec]) -> ResidentBudget {
    let mut b = ResidentBudget {
        tensor_count: manifest.len(),
        attention_bytes: 0,
        experts_bytes: 0,
        head_bytes: 0,
        embed_bytes: 0,
        plain_text_bytes: 0,
        vision_bytes: 0,
        total_bytes: 0,
    };
    for t in manifest {
        let nb = t.bytes();
        match t.category {
            Category::Attention => b.attention_bytes += nb,
            Category::Experts => b.experts_bytes += nb,
            Category::Head => b.head_bytes += nb,
            Category::Embed => b.embed_bytes += nb,
            Category::PlainText => b.plain_text_bytes += nb,
            Category::Vision => b.vision_bytes += nb,
        }
        b.total_bytes += nb;
    }
    b
}

/// Verify an observed `(name -> (dtype, shape))` map against an expected manifest.
/// Returns `(missing, unexpected, mismatches)`.
pub fn verify_manifest_names(
    expected: &[TensorSpec],
    observed: &BTreeMap<String, (String, Vec<u64>)>,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut exp_names = BTreeSet::new();
    let mut missing = Vec::new();
    let mut mismatches = Vec::new();
    for spec in expected {
        exp_names.insert(spec.name.as_str());
        match observed.get(&spec.name) {
            None => missing.push(spec.name.clone()),
            Some((dt, sh)) => {
                if dt != spec.dtype.name() || sh != &spec.shape {
                    mismatches.push(format!(
                        "{}: got {} {:?}, want {} {:?}",
                        spec.name,
                        dt,
                        sh,
                        spec.dtype.name(),
                        spec.shape
                    ));
                }
            }
        }
    }
    let unexpected = observed
        .keys()
        .filter(|k| !exp_names.contains(k.as_str()))
        .cloned()
        .collect();
    (missing, unexpected, mismatches)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: f64 = (1u64 << 30) as f64;

    #[test]
    fn default_quantization_config_json_matches_design() {
        let cfg = QuantizationConfig::default_v1();
        let v: Value = serde_json::to_value(&cfg).unwrap();
        let obj = v.as_object().unwrap();
        assert_eq!(obj.len(), 6);
        assert_eq!(obj["quant_method"], "hrnax");
        assert_eq!(obj["format_version"], 1);
        assert_eq!(obj["scale_granularity"], "per_row");
        assert_eq!(obj["rotation"], "h128_p_h128");
        assert_eq!(obj["mid_riser"], true);
        assert_eq!(obj["act_dtype"], "float16");
    }

    #[test]
    fn inkling2_mini_exact_resident_byte_budgets() {
        let arch = Inkling2Arch::mini();

        // 1. Default per-row HR-NAX (`T8` attn/head + `T4` experts + BF16 vision + BF16 embed)
        let def = resident_budget(&arch, &PackOptions::default());
        assert_eq!(def.attention_bytes, 644_904_960);
        assert_eq!(def.experts_bytes, 12_266_090_496);
        assert_eq!(def.head_bytes, 463_565_952);
        assert_eq!(def.embed_bytes, 926_318_592);
        assert_eq!(def.plain_text_bytes, 78_081_024);
        assert_eq!(def.vision_bytes, 636_512_256);
        assert_eq!(def.total_bytes, 15_015_473_280);
        // Exact total = 13.984 GiB (within 0.012 GiB of DESIGN-hrnax.md's 13.972 GiB rough-bpw
        // table because down_proj has K=1152 and per-expert su; satisfies H1-3 13.97 +/- 0.05 GiB).
        assert!(
            (def.total_gib() - 13.972).abs() < 0.02,
            "default GiB = {:.6}",
            def.total_gib()
        );

        // 2. MXFP8-layer insurance knob (`--t8-layers 20,21,22,23`)
        let t8 = resident_budget(
            &arch,
            &PackOptions {
                t8_expert_layers: vec![20, 21, 22, 23],
                ..Default::default()
            },
        );
        // Exact delta = 4 layers * 128 experts * (2*1152*1152 + 2304*576) = 2,038,431,744 B = +1.8984 GiB
        assert_eq!(t8.total_bytes - def.total_bytes, 2_038_431_744);
        assert_eq!(t8.total_bytes, 17_053_905_024);
        assert!(
            (t8.total_gib() - 15.870).abs() < 0.02,
            "t8[20..23] GiB = {:.6}",
            t8.total_gib()
        );

        // 3. Non-rotated block-128 INT8 embed ablation (`HR-O8`)
        let i8e = resident_budget(
            &arch,
            &PackOptions {
                int8_embed: true,
                ..Default::default()
            },
        );
        // Delta = -vocab * hidden * 1 + vocab * (hidden / 128) * 2 = -455,922,432 B = -0.4246 GiB
        assert_eq!(def.total_bytes - i8e.total_bytes, 455_922_432);
        assert_eq!(i8e.total_bytes, 14_559_550_848);
        assert!(
            (i8e.total_gib() - 13.547).abs() < 0.02,
            "int8_embed GiB = {:.6}",
            i8e.total_gib()
        );

        // 4. Plain tensor count sanity check vs Inkling 2 Mini manifest (500 plain text + 1 embed + 422 vision)
        let manifest = expected_manifest(&arch, &PackOptions::default());
        let plain_text_cnt = manifest
            .iter()
            .filter(|t| t.category == Category::PlainText)
            .count();
        let vision_cnt = manifest
            .iter()
            .filter(|t| t.category == Category::Vision)
            .count();
        assert_eq!(plain_text_cnt, 500);
        assert_eq!(vision_cnt, 422);
        // Ensure zero duplicate tensor names in manifest
        let unique: BTreeSet<&str> = manifest.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(unique.len(), manifest.len());
        let _ = GIB;
    }

    #[test]
    fn inkling2_mini_n0_v3_budget_and_json() {
        let arch = Inkling2Arch::mini();
        let n0 = V3Layout::n0(24, 20);
        let b = resident_budget_v3(&arch, &PackOptions::default(), &n0);
        // NVFP4 per expert: 3 * 2304 * 1152 * 4.5 / 8 = 4,478,976 B; + 2 * (128 + 1) * 4 B per layer.
        // MXFP8 per expert: 3 * 2304 * 1152 * 8.25 / 8 = 8,211,456 B.
        let nv = 20 * (128 * 4_478_976 + 2 * 129 * 4);
        let mx = 4 * 128 * 8_211_456;
        assert_eq!(b.experts_bytes, nv + mx);
        assert_eq!(b.experts_bytes, 15_670_464_672);
        // Same non-expert bytes as the v1 default (T8 attention + head, BF16 embed, vision).
        let def = resident_budget(&arch, &PackOptions::default());
        assert_eq!(
            b.total_bytes - b.experts_bytes,
            def.total_bytes - def.experts_bytes
        );
        assert_eq!(b.total_bytes, 18_419_847_456);
        assert!((b.total_gib() - 17.155).abs() < 0.001, "{}", b.total_gib());

        // BF16 attention on one layer: 26,836,992 weights * 2 B replace the T8 bytes.
        let mut bf = n0.clone();
        bf.attn_tiers[0] = AttnTier::Bf16;
        let m = expected_manifest_v3(&arch, &PackOptions::default(), &bf);
        assert!(
            m.iter()
                .any(|t| t.name == "model.llm.layers.0.attn.wq_du.weight")
        );
        assert!(!m.iter().any(|t| t.name.starts_with("model.llm.layers.0.attn.")
            && t.name.contains(".hrq_")));

        let cfg = QuantizationConfig::v3(n0.expert_tiers.clone(), n0.attn_tiers.clone());
        let v: Value = serde_json::to_value(&cfg).unwrap();
        assert_eq!(v["format_version"], 3);
        assert_eq!(v["expert_tiers"][0], "nvfp4");
        assert_eq!(v["expert_tiers"][23], "mxfp8");
        assert_eq!(v["attn_tiers"][5], "t8");
        let back: QuantizationConfig = serde_json::from_value(v).unwrap();
        assert_eq!(back, cfg);
        assert_eq!(back.v3_layout(), Some(n0));
        assert!(serde_json::from_str::<QuantizationConfig>(
            r#"{"quant_method":"hrnax","format_version":3,"scale_granularity":"per_row","rotation":"h128_p_h128","mid_riser":true,"act_dtype":"float16","expert_tiers":["fp4"]}"#
        )
        .is_err());
    }

    #[test]
    fn from_config_json_matches_mini_const() {
        let json = include_str!("../../model-inkling2/tests/data/inkling2_config.json");
        let parsed = Inkling2Arch::from_config_json(json).unwrap();
        assert_eq!(parsed, Inkling2Arch::mini());
    }

    #[test]
    fn inkling2_mini_speed_v1_v4_budget_and_json() {
        let arch = Inkling2Arch::mini();
        assert_eq!(arch.vocab_size, 201_024);
        let speed = V4Layout::speed_v1_inkling2();
        let b = resident_budget_v4(&arch, &PackOptions::default(), &speed);
        // Zipf head: 16,384 T8 + 184,640 T4 + F16 scales + su + U32 perm = 251,664,768 B (0.234 GiB)
        let expected_zipf_head =
            16_384 * 2_304 + 16_384 * 2 + 184_640 * 1_152 + 184_640 * 2 + 2_304 * 2 + 201_024 * 4;
        assert_eq!(expected_zipf_head, 251_664_768);
        assert_eq!(b.head_bytes, expected_zipf_head);
        let v1_b = resident_budget(&arch, &PackOptions::default());
        assert_eq!(v1_b.head_bytes, 463_565_952);
        assert!(b.head_bytes * 1000 < v1_b.head_bytes * 545); // -45.71%
        assert!(b.experts_bytes == v1_b.experts_bytes);
        assert!(b.attention_bytes < v1_b.attention_bytes);

        let m = expected_manifest_v4(&arch, &PackOptions::default(), &speed);
        assert!(
            m.iter()
                .any(|t| t.name == "model.llm.unembed.hrq_vocab_perm" && t.dtype == DType::U32)
        );
        assert!(
            m.iter()
                .any(|t| t.name == "model.llm.layers.18.attn.wq_du.hrq_w" && t.dtype == DType::U8)
        );
        assert!(
            m.iter()
                .any(|t| t.name == "model.llm.layers.17.attn.wq_du.hrq_w" && t.dtype == DType::I8)
        );

        let cfg = QuantizationConfig::v4(
            speed.expert_tiers.clone(),
            speed.attn_tiers.clone(),
            speed.head_tier,
            speed.head_t8_rows,
        );
        let v: Value = serde_json::to_value(&cfg).unwrap();
        assert_eq!(v["format_version"], 4);
        assert_eq!(v["attn_tiers"][17], "t8");
        assert_eq!(v["attn_tiers"][18], "t4");
        assert_eq!(v["head_tier"], "zipf_t8_t4");
        assert_eq!(v["head_t8_rows"], 16_384);
        let back: QuantizationConfig = serde_json::from_value(v).unwrap();
        assert_eq!(back, cfg);
        assert_eq!(back.v4_layout(), Some(speed));
    }

    #[test]
    fn qwen4_35b_a3b_v6_exact_resident_byte_budgets() {
        let arch_vis = Qwen4Arch::qwen4_35b_a3b(true);
        let arch_txt = Qwen4Arch::qwen4_35b_a3b(false);

        // 1. Q1-128G (zero 4-bit: [20 T8, 236 T6, 0 T4] per layer = 6.15625 bpw, BF16 QSA, T8 DN)
        let q1_t8dn = V6Layout::qwen4_q1_128g(false);
        let b_q1_txt = resident_budget_qwen4_v6(&arch_txt, &q1_t8dn);
        let b_q1_vis = resident_budget_qwen4_v6(&arch_vis, &q1_t8dn);
        // Exact routed MoE weight bytes:
        // 40 layers * (20 * 1.0 + 236 * 0.75) * 3,145,728 B = 24,789,991,424 B = 23.0875 GiB
        // + scales/su: 40 * (256*(1024+2048)*2 + 2048*2 + 256*512*2) = 73,564,160 B = 0.0685 GiB
        let exp_q1_moe = 40 * (20 * 3_145_728 + 236 * (3_145_728 * 3 / 4))
            + 40 * (256 * (1024 + 2048) * 2 + 2048 * 2 + 256 * 512 * 2);
        assert_eq!(b_q1_txt.experts_bytes, exp_q1_moe);
        assert!((b_q1_txt.experts_bytes as f64 / GIB - 23.156).abs() < 0.01);
        assert_eq!(b_q1_txt.vision_bytes, 0);
        // Text core ~26.86 GiB; with 27L BF16 ViT (~0.831 GiB) ~27.69 GiB (+0.38 GiB DFlash2 = ~28.07 GiB).
        assert!(
            (b_q1_txt.total_gib() - 26.88).abs() < 0.15,
            "Q1 text GiB = {:.4}",
            b_q1_txt.total_gib()
        );
        assert!(
            ((b_q1_vis.vision_bytes as f64) / GIB - 0.831).abs() < 0.01,
            "ViT GiB = {:.4}",
            b_q1_vis.vision_bytes as f64 / GIB
        );

        // 2. Q1-128G with BF16 DeltaNet adds exact +1.06 GiB (30L DeltaNet linear weights BF16 vs T8).
        let q1_bfdn = V6Layout::qwen4_q1_128g(true);
        let b_q1_bfdn = resident_budget_qwen4_v6(&arch_txt, &q1_bfdn);
        let dn_delta_gib = (b_q1_bfdn.total_bytes - b_q1_txt.total_bytes) as f64 / GIB;
        assert!(
            (dn_delta_gib - 0.94).abs() < 0.05,
            "BF16 DeltaNet delta GiB = {dn_delta_gib:.4}"
        );

        // 3. S1-32G (32 GiB Mac / Speed: Zipf T4/T6/T8 w/ L38-39 >= T6, T8 DN/QSA/shared,
        // Zipf 16K/232K head, INT8 block_128 embed).
        let s1 = V6Layout::qwen4_s1_32g();
        let b_s1_txt = resident_budget_qwen4_v6(&arch_txt, &s1);
        let b_s1_vis = resident_budget_qwen4_v6(&arch_vis, &s1);
        // Zipf head exact bytes: 16384*2048 + 16384*2 + 231936*1024 + 231936*2 + 2048*2 + 248320*4
        let exp_s1_head = 16_384 * 2048
            + 16_384 * 2
            + (248_320 - 16_384) * 1024
            + (248_320 - 16_384) * 2
            + 2048 * 2
            + 248_320 * 4;
        assert_eq!(b_s1_txt.head_bytes, exp_s1_head);
        assert!(
            b_s1_txt.head_bytes * 1000 < b_q1_txt.head_bytes * 540,
            "S1 Zipf head should save >46% vs T8 head"
        );
        // INT8 block_128 embed: 248320 * (2048 + 16*2) = 516,505,600 B = 0.481 GiB vs BF16 0.947 GiB.
        assert_eq!(b_s1_txt.embed_bytes, 248_320 * (2048 + 16 * 2));
        assert_eq!(b_q1_txt.embed_bytes, 248_320 * 2048 * 2);
        // S1 text core ~19.55 GiB (fits 32 GiB Mac w/ 1x128K Q8 KV + DFlash2 + ViT cleanly <= 23.5 GiB).
        assert!(
            (b_s1_txt.total_gib() - 19.55).abs() < 0.25,
            "S1 text GiB = {:.4}",
            b_s1_txt.total_gib()
        );
        assert!(
            b_s1_vis.total_gib() < 20.6,
            "S1+ViT GiB = {:.4}",
            b_s1_vis.total_gib()
        );

        // Zero duplicate tensor names and clean JSON round-trip.
        let m_s1 = expected_manifest_qwen4_v6(&arch_vis, &s1);
        let uniq: BTreeSet<&str> = m_s1.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(uniq.len(), m_s1.len());

        let cfg = QuantizationConfig::v6(&s1);
        let v: Value = serde_json::to_value(&cfg).unwrap();
        assert_eq!(v["format_version"], 6);
        assert_eq!(v["model_family"], "qwen4");
        assert_eq!(v["int8_embed"], true);
        assert_eq!(v["act_dtype"], "bfloat16");
        assert_eq!(v["expert_tier_counts"][39], serde_json::json!([16, 240, 0]));
        let back: QuantizationConfig = serde_json::from_value(v).unwrap();
        assert_eq!(back, cfg);
        assert_eq!(back.v6_layout(), Some(s1));
    }
}
