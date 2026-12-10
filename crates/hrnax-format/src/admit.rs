//! Strict admission policy for `hrnax-v1` / `hrnax-v3` / `hrnax-v4` packs: classifies every
//! tensor, resolves shared `su` vectors, validates dense linears (`T8` and `v4` `T4`), stacked
//! routed-expert banks (`T4` and `T8`), native release expert banks (`NVFP4`, `MXFP8`), `BF16`
//! attention, and `hrnax-v4` Zipf-split unembed heads, checks scale/permutation values (fail
//! closed), and produces exact byte accounting.

use std::collections::{BTreeMap, BTreeSet};

use hrnax_ref::{
    AttnTier, BaseExpertCodec, ExpertTier, HeadTier, ModelFamily, QuantizationConfig,
    validate_vocab_perm,
};
use safetensors_mmap::{Dtype, Pack, TensorId};

use crate::classify::{
    DenseBf16Group, DenseGroup, E8M0_MAX, E8M0_MIN, ExpertBankGroup, Int8EmbedGroup,
    MXFP8_HALF_TILE_MAX_SPAN, NativeBankGroup, NativeFormat, NativeRole, RefusalCode, RowSet,
    SplitExpertBankGroup, SplitProjSlice, T6DenseGroup, TensorClass, TensorVerdict, Tier, Verdict,
    ZipfHeadGroup, split_name,
};
use crate::config::{HrnaxConfig, validate_quantization_config};
use crate::summary::{PlainStat, Summary};

/// Policy governing which plain dtypes are accepted alongside quantized tensors, and whether
/// tensor values are read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmitPolicy {
    pub plain_dtypes: Vec<Dtype>,
    /// Read tensor values and refuse bad ones: `hrq_s` NaN/Inf/<= 0, `hrq_su` NaN/Inf/0, native
    /// NaN E4M3 bytes, E8M0 outside `10..=246`, bad `amax` / denominator. Off only for
    /// headers-only admission.
    pub check_values: bool,
}

impl AdmitPolicy {
    /// Default policy (v1 and v3): plain `F16`, `BF16`, `F32` alongside HR-NAX and native
    /// tensors, with value checks.
    pub fn v1() -> Self {
        Self {
            plain_dtypes: vec![Dtype::F16, Dtype::BF16, Dtype::F32],
            check_values: true,
        }
    }

    /// Like [`AdmitPolicy::v1`] but reads no tensor bytes (headers + `config.json` only).
    pub fn headers_only() -> Self {
        Self {
            check_values: false,
            ..Self::v1()
        }
    }
}

/// Complete admission result for a pack.
#[derive(Clone, Debug)]
pub struct Admission {
    /// One verdict per tensor in [`Pack::ids`] order.
    pub tensors: Vec<TensorVerdict>,
    /// Admitted dense quantized linears (`T8` / `T4`), sorted by `base`.
    pub dense_groups: Vec<DenseGroup>,
    /// Admitted `hrnax-v6` `T6` (`4b+2b`) dense quantized linears, sorted by `base`.
    pub t6_dense_groups: Vec<T6DenseGroup>,
    /// Admitted stacked expert banks (`v1` / `v3` / `v4`), sorted by `prefix`.
    pub expert_banks: Vec<ExpertBankGroup>,
    /// Admitted `hrnax-v6` contiguous `split_t8_t6_t4` expert banks, sorted by `prefix`.
    pub split_expert_banks: Vec<SplitExpertBankGroup>,
    /// Admitted native (release pass-through) expert banks, sorted by `prefix` (`hrnax-v3`).
    pub native_banks: Vec<NativeBankGroup>,
    /// Admitted `BF16` attention linears, sorted by `base` (`hrnax-v3` / `v4` / `v6` `attn_tiers = bf16`).
    pub dense_bf16: Vec<DenseBf16Group>,
    /// Admitted `hrnax-v4` / `v6` Zipf-split unembed head (`head_tier = zipf_t8_t4`), if present.
    pub zipf_head: Option<ZipfHeadGroup>,
    /// Admitted `hrnax-v6` block-128 `INT8` input embedding table (`int8_embed: true`), if present.
    pub int8_embed: Option<Int8EmbedGroup>,
    /// Config validation error, if `admit_with_config` was given an invalid config.
    pub config_error: Option<String>,
    /// `hrnax-v3` / `v4` / `v6` layout errors: a layer/head whose declared tier lacks admitted tensors.
    pub layout_errors: Vec<String>,
    pub summary: Summary,
}

impl Admission {
    /// True iff zero unknown tensors, zero refused tensors, no config error and no layout error.
    pub fn ok(&self) -> bool {
        self.summary.unknown == 0
            && self.summary.refused_tensors == 0
            && self.config_error.is_none()
            && self.layout_errors.is_empty()
    }
}

/// Attention projections of an Inkling 2 layer (`<...>.layers.<l>.attn.<proj>`).
pub const ATTN_PROJS: [&str; 6] = ["wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"];

/// Quantizable DeltaNet linear-attention projections of a Qwen4 layer (`<...>.layers.<l>.linear_attn.<proj>`).
pub const QWEN4_DELTANET_PROJS: [&str; 3] = ["in_proj_qkv", "in_proj_z", "out_proj"];

/// Quantizable QSA full-attention projections of a Qwen4 layer (`<...>.layers.<l>.self_attn.<proj>`).
pub const QWEN4_QSA_PROJS: [&str; 4] = ["q_proj", "k_proj", "v_proj", "o_proj"];

/// Shared-expert projections of a Qwen4 layer (`<...>.layers.<l>.mlp.shared_expert.<proj>`).
pub const QWEN4_SHARED_PROJS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// Parse `l` from an attention projection base according to `family`.
fn parse_attn_layer_for(base: &str, family: ModelFamily) -> Option<u32> {
    let (parent, Some(proj)) = split_name(base) else {
        return None;
    };
    match family {
        ModelFamily::Inkling2 => {
            if !ATTN_PROJS.contains(&proj) {
                return None;
            }
            let before = parent.strip_suffix(".attn")?;
            let (_, layer_str) = before.rsplit_once(".layers.")?;
            layer_str.parse::<u32>().ok()
        }
        ModelFamily::Qwen4 => {
            let before = if QWEN4_DELTANET_PROJS.contains(&proj) {
                parent.strip_suffix(".linear_attn")?
            } else if QWEN4_QSA_PROJS.contains(&proj) {
                parent.strip_suffix(".self_attn")?
            } else {
                return None;
            };
            let (_, layer_str) = before.rsplit_once(".layers.")?;
            layer_str.parse::<u32>().ok()
        }
    }
}

fn first_bad_f16(bytes: &[u8], bad: impl Fn(u16) -> bool) -> Option<(usize, u16)> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .enumerate()
        .find(|&(_, b)| bad(b))
}

/// `hrq_s` must be finite and > 0 (no NaN, Inf, +-0 or negative).
fn bad_scale_bits(b: u16) -> bool {
    b & 0x8000 != 0 || b & 0x7C00 == 0x7C00 || b & 0x7FFF == 0
}

/// `hrq_su` (sign x scale) must be finite and non-zero.
fn bad_su_bits(b: u16) -> bool {
    b & 0x7C00 == 0x7C00 || b & 0x7FFF == 0
}

fn check_scale_values(pack: &Pack, id: TensorId) -> Result<(), Refusal> {
    match first_bad_f16(pack.bytes(id), bad_scale_bits) {
        None => Ok(()),
        Some((i, b)) => Err((
            RefusalCode::BadScaleValue,
            format!(
                "{}[{i}] = F16 0x{b:04x} (scales must be finite and > 0)",
                pack.entry(id).name
            ),
        )),
    }
}

fn check_su_values(pack: &Pack, id: TensorId) -> Result<(), Refusal> {
    match first_bad_f16(pack.bytes(id), bad_su_bits) {
        None => Ok(()),
        Some((i, b)) => Err((
            RefusalCode::BadSuValue,
            format!(
                "{}[{i}] = F16 0x{b:04x} (su must be finite and non-zero)",
                pack.entry(id).name
            ),
        )),
    }
}

/// Index of the first OCP E4M3 NaN byte (`0x7F` or `0xFF`).
fn first_e4m3_nan(bytes: &[u8]) -> Option<usize> {
    const CHUNK: usize = 4096;
    for (ci, c) in bytes.chunks(CHUNK).enumerate() {
        if c.iter().fold(false, |acc, &b| acc | (b & 0x7F == 0x7F)) {
            let j = c.iter().position(|&b| b & 0x7F == 0x7F).expect("found");
            return Some(ci * CHUNK + j);
        }
    }
    None
}

fn shape_str(shape: &[u64]) -> String {
    let s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    format!("[{}]", s.join(", "))
}

/// Parse layer index `l` from `<anything>.layers.<l>.mlp.experts` (if it matches that pattern).
fn parse_expert_bank_layer(prefix: &str) -> Option<u32> {
    let before = prefix.strip_suffix(".mlp.experts")?;
    let (_, layer_str) = before.rsplit_once(".layers.")?;
    layer_str.parse::<u32>().ok()
}

/// Check whether `<base>` ending in `.gate_up` or `.down` belongs to a stacked expert bank.
fn bank_prefix_if_expert<'a>(pack: &Pack, base: &'a str) -> Option<(&'a str, bool)> {
    let (prefix, is_gate_up) = if let Some(p) = base.strip_suffix(".gate_up") {
        (p, true)
    } else {
        let p = base.strip_suffix(".down")?;
        (p, false)
    };

    if prefix.ends_with(".experts") {
        return Some((prefix, is_gate_up));
    }

    // Also detect non-standard bank prefixes when both `.gate_up` and `.down` exist or rank-3 weights / rank-2 scales are present.
    let gu_w = pack
        .find(&format!("{prefix}.gate_up.hrq_w"))
        .or_else(|| pack.find(&format!("{prefix}.gate_up.hrq_w_t8")))
        .or_else(|| pack.find(&format!("{prefix}.gate_up.hrq_w_t6_hi")))
        .or_else(|| pack.find(&format!("{prefix}.gate_up.hrq_w_t4")))
        .or_else(|| pack.find(&format!("{prefix}.gate_up.hrq_w_t3")));
    let dn_w = pack
        .find(&format!("{prefix}.down.hrq_w"))
        .or_else(|| pack.find(&format!("{prefix}.down.hrq_w_t8")))
        .or_else(|| pack.find(&format!("{prefix}.down.hrq_w_t6_hi")))
        .or_else(|| pack.find(&format!("{prefix}.down.hrq_w_t4")))
        .or_else(|| pack.find(&format!("{prefix}.down.hrq_w_t3")));
    let gu_s = pack.find(&format!("{prefix}.gate_up.hrq_s"));
    let dn_s = pack.find(&format!("{prefix}.down.hrq_s"));
    let dn_su = pack.find(&format!("{prefix}.down.hrq_su"));
    let has_rank3_w = [gu_w, dn_w]
        .into_iter()
        .flatten()
        .any(|id| pack.entry(id).shape.len() == 3);
    let has_rank2_aux = [gu_s, dn_s, dn_su]
        .into_iter()
        .flatten()
        .any(|id| pack.entry(id).shape.len() == 2);
    let has_pair = (gu_w.is_some() || gu_s.is_some()) && (dn_w.is_some() || dn_s.is_some());
    if has_rank3_w || has_rank2_aux || has_pair {
        Some((prefix, is_gate_up))
    } else {
        None
    }
}

#[derive(Default)]
struct BankMembers {
    gu_w: Option<TensorId>,
    gu_w_t8: Option<TensorId>,
    gu_w_t6_hi: Option<TensorId>,
    gu_w_t6_lo: Option<TensorId>,
    gu_w_t4: Option<TensorId>,
    gu_w_t3: Option<TensorId>,
    gu_s: Option<TensorId>,
    gu_su: Option<TensorId>,
    dn_w: Option<TensorId>,
    dn_w_t8: Option<TensorId>,
    dn_w_t6_hi: Option<TensorId>,
    dn_w_t6_lo: Option<TensorId>,
    dn_w_t4: Option<TensorId>,
    dn_w_t3: Option<TensorId>,
    dn_s: Option<TensorId>,
    dn_su: Option<TensorId>,
}

impl BankMembers {
    fn has_split_weights(&self) -> bool {
        [
            self.gu_w_t8,
            self.gu_w_t6_hi,
            self.gu_w_t6_lo,
            self.gu_w_t4,
            self.gu_w_t3,
            self.dn_w_t8,
            self.dn_w_t6_hi,
            self.dn_w_t6_lo,
            self.dn_w_t4,
            self.dn_w_t3,
        ]
        .iter()
        .any(Option::is_some)
    }

    fn has_legacy_weights(&self) -> bool {
        self.gu_w.is_some() || self.dn_w.is_some()
    }

    fn all(&self) -> impl Iterator<Item = (TensorId, &'static str)> {
        [
            (self.gu_w, "hrq_w"),
            (self.gu_w_t8, "hrq_w_t8"),
            (self.gu_w_t6_hi, "hrq_w_t6_hi"),
            (self.gu_w_t6_lo, "hrq_w_t6_lo"),
            (self.gu_w_t4, "hrq_w_t4"),
            (self.gu_w_t3, "hrq_w_t3"),
            (self.gu_s, "hrq_s"),
            (self.gu_su, "hrq_su"),
            (self.dn_w, "hrq_w"),
            (self.dn_w_t8, "hrq_w_t8"),
            (self.dn_w_t6_hi, "hrq_w_t6_hi"),
            (self.dn_w_t6_lo, "hrq_w_t6_lo"),
            (self.dn_w_t4, "hrq_w_t4"),
            (self.dn_w_t3, "hrq_w_t3"),
            (self.dn_s, "hrq_s"),
            (self.dn_su, "hrq_su"),
        ]
        .into_iter()
        .filter_map(|(id, leaf)| id.map(|x| (x, leaf)))
    }
}

#[derive(Default)]
struct DenseMembers {
    w: Option<TensorId>,
    s: Option<TensorId>,
}

#[derive(Default)]
struct T6DenseMembers {
    w_hi: Option<TensorId>,
    w_lo: Option<TensorId>,
    s: Option<TensorId>,
}

#[derive(Default)]
struct Int8EmbedMembers {
    w: Option<TensorId>,
    s: Option<TensorId>,
}

type Refusal = (RefusalCode, String);

fn check_expert_bank(
    pack: &Pack,
    prefix: &str,
    m: &BankMembers,
    cfg: Option<&HrnaxConfig>,
    check_values: bool,
) -> Result<ExpertBankGroup, Refusal> {
    use RefusalCode::*;

    let (Some(gu_w), Some(gu_s), Some(gu_su), Some(dn_w), Some(dn_s), Some(dn_su)) =
        (m.gu_w, m.gu_s, m.gu_su, m.dn_w, m.dn_s, m.dn_su)
    else {
        let mut missing = Vec::new();
        if m.gu_w.is_none() {
            missing.push("gate_up.hrq_w");
        }
        if m.gu_s.is_none() {
            missing.push("gate_up.hrq_s");
        }
        if m.gu_su.is_none() {
            missing.push("gate_up.hrq_su");
        }
        if m.dn_w.is_none() {
            missing.push("down.hrq_w");
        }
        if m.dn_s.is_none() {
            missing.push("down.hrq_s");
        }
        if m.dn_su.is_none() {
            missing.push("down.hrq_su");
        }
        return Err((
            MissingSibling,
            format!("{prefix}: missing {}", missing.join(", ")),
        ));
    };

    let gu_we = pack.entry(gu_w);
    let dn_we = pack.entry(dn_w);
    let Some(gu_tier) = gu_we.dtype.and_then(Tier::from_weight_dtype) else {
        return Err((
            BadWeightDtype,
            format!(
                "{prefix}.gate_up.hrq_w dtype {} (want I8 or U8)",
                gu_we.dtype_raw
            ),
        ));
    };
    let Some(dn_tier) = dn_we.dtype.and_then(Tier::from_weight_dtype) else {
        return Err((
            BadWeightDtype,
            format!(
                "{prefix}.down.hrq_w dtype {} (want I8 or U8)",
                dn_we.dtype_raw
            ),
        ));
    };
    if gu_tier != dn_tier {
        return Err((
            MixedBankTier,
            format!(
                "{prefix}: gate_up is {gu_tier} ({}) but down is {dn_tier} ({})",
                gu_we.dtype_raw, dn_we.dtype_raw
            ),
        ));
    }
    let tier = gu_tier;

    if gu_we.shape.len() != 3 {
        return Err((
            BadWeightShape,
            format!(
                "{prefix}.gate_up.hrq_w shape {} is not rank 3",
                shape_str(&gu_we.shape)
            ),
        ));
    }
    if dn_we.shape.len() != 3 {
        return Err((
            BadWeightShape,
            format!(
                "{prefix}.down.hrq_w shape {} is not rank 3",
                shape_str(&dn_we.shape)
            ),
        ));
    }

    let (e_gu, two_inter, gu_k_stored) = (gu_we.shape[0], gu_we.shape[1], gu_we.shape[2]);
    let (e_dn, hidden_dn, dn_k_stored) = (dn_we.shape[0], dn_we.shape[1], dn_we.shape[2]);
    if e_gu == 0
        || e_gu != e_dn
        || two_inter == 0
        || !two_inter.is_multiple_of(2)
        || gu_k_stored == 0
        || hidden_dn == 0
        || dn_k_stored == 0
    {
        return Err((
            BadWeightShape,
            format!(
                "{prefix}: inconsistent bank weight shapes gate_up {} vs down {}",
                shape_str(&gu_we.shape),
                shape_str(&dn_we.shape)
            ),
        ));
    }
    let Some(hidden) = tier.logical_k(gu_k_stored) else {
        return Err((
            BadWeightShape,
            format!("{prefix}: gate_up logical K overflow"),
        ));
    };
    let inter = two_inter / 2;
    let Some(dn_k) = tier.logical_k(dn_k_stored) else {
        return Err((BadWeightShape, format!("{prefix}: down logical K overflow")));
    };
    if hidden != hidden_dn || inter != dn_k {
        return Err((
            BadWeightShape,
            format!(
                "{prefix}: gate_up logical [E={e_gu}, 2*I={two_inter}, H={hidden}] mismatches down logical [E={e_dn}, H={hidden_dn}, I={dn_k}]"
            ),
        ));
    }
    let codec = match tier {
        Tier::T8 => BaseExpertCodec::T4,
        Tier::T4 => cfg.map(|c| c.t4_codec).unwrap_or(BaseExpertCodec::T4),
    };
    if codec.is_dl1() && codec != BaseExpertCodec::Dl1_4b {
        return Err((
            BadConfig,
            format!(
                "{prefix}: Inkling2 expert bank t4_codec '{}' unsupported (only t4 or dl1_4b)",
                codec.name()
            ),
        ));
    }
    let k_align = if codec.is_dl1() { 256 } else { 128 };
    if !hidden.is_multiple_of(k_align) || !inter.is_multiple_of(k_align) {
        return Err((
            UnalignedK,
            format!("{prefix}: hidden={hidden}, inter={inter} must both be multiples of {k_align}"),
        ));
    }
    let (Ok(experts), Ok(hidden_u32), Ok(inter_u32)) = (
        u32::try_from(e_gu),
        u32::try_from(hidden),
        u32::try_from(inter),
    ) else {
        return Err((
            BadWeightShape,
            format!("{prefix}: dimensions exceed u32::MAX"),
        ));
    };

    let gu_se = pack.entry(gu_s);
    let dn_se = pack.entry(dn_s);
    if gu_se.dtype != Some(Dtype::F16) {
        return Err((
            BadScaleDtype,
            format!(
                "{prefix}.gate_up.hrq_s dtype {} (want F16)",
                gu_se.dtype_raw
            ),
        ));
    }
    if dn_se.dtype != Some(Dtype::F16) {
        return Err((
            BadScaleDtype,
            format!("{prefix}.down.hrq_s dtype {} (want F16)", dn_se.dtype_raw),
        ));
    }
    if gu_se.shape != [e_gu, two_inter] {
        return Err((
            BadScaleShape,
            format!(
                "{prefix}.gate_up.hrq_s shape {} (want [{e_gu}, {two_inter}])",
                shape_str(&gu_se.shape)
            ),
        ));
    }
    if dn_se.shape != [e_gu, hidden] {
        return Err((
            BadScaleShape,
            format!(
                "{prefix}.down.hrq_s shape {} (want [{e_gu}, {hidden}])",
                shape_str(&dn_se.shape)
            ),
        ));
    }

    let gu_sue = pack.entry(gu_su);
    let dn_sue = pack.entry(dn_su);
    if gu_sue.dtype != Some(Dtype::F16) {
        return Err((
            BadSuDtype,
            format!(
                "{prefix}.gate_up.hrq_su dtype {} (want F16)",
                gu_sue.dtype_raw
            ),
        ));
    }
    if dn_sue.dtype != Some(Dtype::F16) {
        return Err((
            BadSuDtype,
            format!("{prefix}.down.hrq_su dtype {} (want F16)", dn_sue.dtype_raw),
        ));
    }
    if gu_sue.shape != [hidden] {
        return Err((
            BadSuShape,
            format!(
                "{prefix}.gate_up.hrq_su shape {} (want [{hidden}])",
                shape_str(&gu_sue.shape)
            ),
        ));
    }
    if dn_sue.shape != [e_gu, inter] {
        return Err((
            BadSuShape,
            format!(
                "{prefix}.down.hrq_su shape {} (want [{e_gu}, {inter}])",
                shape_str(&dn_sue.shape)
            ),
        ));
    }

    if let Some(hc) = cfg
        && let Some(layer) = parse_expert_bank_layer(prefix)
    {
        let want = match tier {
            Tier::T8 => ExpertTier::T8,
            Tier::T4 => ExpertTier::T4,
        };
        match hc.expert_tier(layer) {
            Some(t) if t == want => {}
            Some(t) => {
                let key = if hc.is_v3() {
                    "expert_tiers"
                } else {
                    "t8_expert_layers"
                };
                return Err((
                    BadConfig,
                    format!(
                        "{prefix}: storage is {tier} but quantization_config.{key} expects {}",
                        t.name()
                    ),
                ));
            }
            None => {
                return Err((
                    BadConfig,
                    format!("{prefix}: layer {layer} is past quantization_config.expert_tiers"),
                ));
            }
        }
    }

    if check_values {
        check_scale_values(pack, gu_s)?;
        check_scale_values(pack, dn_s)?;
        check_su_values(pack, gu_su)?;
        check_su_values(pack, dn_su)?;
    }

    Ok(ExpertBankGroup {
        prefix: prefix.to_string(),
        tier,
        codec,
        experts,
        hidden: hidden_u32,
        inter: inter_u32,
        gate_up_w: gu_w,
        gate_up_s: gu_s,
        gate_up_su: gu_su,
        down_w: dn_w,
        down_s: dn_s,
        down_su: dn_su,
    })
}

#[allow(clippy::too_many_arguments)]
fn check_split_proj_slice(
    pack: &Pack,
    prefix: &str,
    proj: &str,
    counts: [u32; 4],
    t4_codec: BaseExpertCodec,
    t3_codec: Option<BaseExpertCodec>,
    w_t8: Option<TensorId>,
    w_t6_hi: Option<TensorId>,
    w_t6_lo: Option<TensorId>,
    w_t4: Option<TensorId>,
    w_t3: Option<TensorId>,
    s: TensorId,
    su: TensorId,
    n_rows: u64,
    k_dim: u64,
) -> Result<SplitProjSlice, Refusal> {
    use RefusalCode::*;
    let [n8, n6, n4, n3] = counts;

    if n8 > 0 {
        let Some(id) = w_t8 else {
            return Err((
                MissingSibling,
                format!("{prefix}.{proj}.hrq_w_t8 missing (config declares n8={n8})"),
            ));
        };
        let e = pack.entry(id);
        if e.dtype != Some(Dtype::I8) {
            return Err((
                BadWeightDtype,
                format!("{prefix}.{proj}.hrq_w_t8 dtype {} (want I8)", e.dtype_raw),
            ));
        }
        let want = [u64::from(n8), n_rows, k_dim];
        if e.shape != want {
            return Err((
                BadWeightShape,
                format!(
                    "{prefix}.{proj}.hrq_w_t8 shape {} (want {})",
                    shape_str(&e.shape),
                    shape_str(&want)
                ),
            ));
        }
    } else if w_t8.is_some() {
        return Err((
            UnexpectedTensor,
            format!("{prefix}.{proj}.hrq_w_t8 present but config declares n8=0"),
        ));
    }

    if n6 > 0 {
        let (Some(hi), Some(lo)) = (w_t6_hi, w_t6_lo) else {
            return Err((
                MissingSibling,
                format!("{prefix}.{proj}: T6 (n6={n6}) requires both hrq_w_t6_hi and hrq_w_t6_lo"),
            ));
        };
        let he = pack.entry(hi);
        let le = pack.entry(lo);
        if he.dtype != Some(Dtype::U8) {
            return Err((
                BadWeightDtype,
                format!(
                    "{prefix}.{proj}.hrq_w_t6_hi dtype {} (want U8)",
                    he.dtype_raw
                ),
            ));
        }
        if le.dtype != Some(Dtype::U8) {
            return Err((
                BadWeightDtype,
                format!(
                    "{prefix}.{proj}.hrq_w_t6_lo dtype {} (want U8)",
                    le.dtype_raw
                ),
            ));
        }
        let want_hi = [u64::from(n6), n_rows, k_dim / 2];
        let want_lo = [u64::from(n6), n_rows, k_dim / 4];
        if he.shape != want_hi {
            return Err((
                BadWeightShape,
                format!(
                    "{prefix}.{proj}.hrq_w_t6_hi shape {} (want {})",
                    shape_str(&he.shape),
                    shape_str(&want_hi)
                ),
            ));
        }
        if le.shape != want_lo {
            return Err((
                BadWeightShape,
                format!(
                    "{prefix}.{proj}.hrq_w_t6_lo shape {} (want {})",
                    shape_str(&le.shape),
                    shape_str(&want_lo)
                ),
            ));
        }
    } else if w_t6_hi.is_some() || w_t6_lo.is_some() {
        return Err((
            UnexpectedTensor,
            format!("{prefix}.{proj}.hrq_w_t6_{{hi,lo}} present but config declares n6=0"),
        ));
    }

    if n4 > 0 {
        if !k_dim.is_multiple_of(t4_codec.k_alignment()) {
            return Err((
                UnalignedK,
                format!(
                    "{prefix}.{proj}: k_dim={k_dim} must be a multiple of {} for t4_codec {}",
                    t4_codec.k_alignment(),
                    t4_codec.name()
                ),
            ));
        }
        let Some(id) = w_t4 else {
            return Err((
                MissingSibling,
                format!("{prefix}.{proj}.hrq_w_t4 missing (config declares n4={n4})"),
            ));
        };
        let e = pack.entry(id);
        if e.dtype != Some(Dtype::U8) {
            return Err((
                BadWeightDtype,
                format!("{prefix}.{proj}.hrq_w_t4 dtype {} (want U8)", e.dtype_raw),
            ));
        }
        let want = [u64::from(n4), n_rows, t4_codec.row_bytes(k_dim)];
        if e.shape != want {
            return Err((
                BadWeightShape,
                format!(
                    "{prefix}.{proj}.hrq_w_t4 shape {} (want {})",
                    shape_str(&e.shape),
                    shape_str(&want)
                ),
            ));
        }
    } else if w_t4.is_some() {
        return Err((
            UnexpectedTensor,
            format!("{prefix}.{proj}.hrq_w_t4 present but config declares n4=0"),
        ));
    }

    if n3 > 0 {
        let Some(c3) = t3_codec.filter(|c| c.is_sub4_dl1()) else {
            return Err((
                BadConfig,
                format!("{prefix}.{proj}: n3={n3} requires t3_codec dl1_3b or dl1_2b"),
            ));
        };
        if !k_dim.is_multiple_of(c3.k_alignment()) {
            return Err((
                UnalignedK,
                format!(
                    "{prefix}.{proj}: k_dim={k_dim} must be a multiple of {} for t3_codec {}",
                    c3.k_alignment(),
                    c3.name()
                ),
            ));
        }
        let Some(id) = w_t3 else {
            return Err((
                MissingSibling,
                format!("{prefix}.{proj}.hrq_w_t3 missing (config declares n3={n3})"),
            ));
        };
        let e = pack.entry(id);
        if e.dtype != Some(Dtype::U8) {
            return Err((
                BadWeightDtype,
                format!("{prefix}.{proj}.hrq_w_t3 dtype {} (want U8)", e.dtype_raw),
            ));
        }
        let want = [u64::from(n3), n_rows, c3.row_bytes(k_dim)];
        if e.shape != want {
            return Err((
                BadWeightShape,
                format!(
                    "{prefix}.{proj}.hrq_w_t3 shape {} (want {})",
                    shape_str(&e.shape),
                    shape_str(&want)
                ),
            ));
        }
    } else if w_t3.is_some() {
        return Err((
            UnexpectedTensor,
            format!("{prefix}.{proj}.hrq_w_t3 present but config declares n3=0"),
        ));
    }

    Ok(SplitProjSlice {
        counts,
        w_t8,
        w_t6_hi,
        w_t6_lo,
        w_t4,
        w_t3,
        t4_codec,
        t3_codec,
        s,
        su,
    })
}

fn check_split_expert_bank(
    pack: &Pack,
    prefix: &str,
    m: &BankMembers,
    cfg: Option<&HrnaxConfig>,
    check_values: bool,
) -> Result<SplitExpertBankGroup, Refusal> {
    use RefusalCode::*;

    if m.has_legacy_weights() {
        return Err((
            MixedBankTier,
            format!("{prefix}: cannot mix split hrq_w_t* tensors with legacy hrq_w"),
        ));
    }
    let Some(hc) = cfg.filter(|c| c.is_v6()) else {
        return Err((
            BadConfig,
            format!("{prefix}: split expert bank requires format_version 6 config.json"),
        ));
    };
    let layer = parse_expert_bank_layer(prefix).ok_or_else(|| {
        (
            BadConfig,
            format!("{prefix}: split expert bank prefix must be `<...>.layers.<l>.mlp.experts`"),
        )
    })?;
    let (Some(gu_counts), Some(dn_counts)) = (hc.gu_tier_counts(layer), hc.dn_tier_counts(layer))
    else {
        return Err((
            BadConfig,
            format!("{prefix}: layer {layer} is past quantization_config.expert_tier_counts"),
        ));
    };
    let (Some(gu_s), Some(gu_su), Some(dn_s), Some(dn_su)) = (m.gu_s, m.gu_su, m.dn_s, m.dn_su)
    else {
        let mut missing = Vec::new();
        if m.gu_s.is_none() {
            missing.push("gate_up.hrq_s");
        }
        if m.gu_su.is_none() {
            missing.push("gate_up.hrq_su");
        }
        if m.dn_s.is_none() {
            missing.push("down.hrq_s");
        }
        if m.dn_su.is_none() {
            missing.push("down.hrq_su");
        }
        return Err((
            MissingSibling,
            format!("{prefix}: split bank missing {}", missing.join(", ")),
        ));
    };

    let gu_se = pack.entry(gu_s);
    let dn_se = pack.entry(dn_s);
    let gu_sue = pack.entry(gu_su);
    let dn_sue = pack.entry(dn_su);
    for (e, name, code) in [
        (gu_se, "gate_up.hrq_s", BadScaleDtype),
        (dn_se, "down.hrq_s", BadScaleDtype),
        (gu_sue, "gate_up.hrq_su", BadSuDtype),
        (dn_sue, "down.hrq_su", BadSuDtype),
    ] {
        if e.dtype != Some(Dtype::F16) {
            return Err((
                code,
                format!("{prefix}.{name} dtype {} (want F16)", e.dtype_raw),
            ));
        }
    }
    if gu_se.shape.len() != 2 || dn_se.shape.len() != 2 {
        return Err((
            BadScaleShape,
            format!(
                "{prefix}: split scales gate_up {} / down {} must be rank 2",
                shape_str(&gu_se.shape),
                shape_str(&dn_se.shape)
            ),
        ));
    }
    let e_gu = gu_se.shape[0];
    let two_inter = gu_se.shape[1];
    let e_dn = dn_se.shape[0];
    let hidden = dn_se.shape[1];
    let expected_e = u64::from(gu_counts[0] + gu_counts[1] + gu_counts[2] + gu_counts[3]);
    if e_gu == 0
        || e_gu != expected_e
        || e_dn != expected_e
        || two_inter == 0
        || !two_inter.is_multiple_of(2)
        || hidden == 0
    {
        return Err((
            BadScaleShape,
            format!(
                "{prefix}: inconsistent split scale shapes gate_up {} / down {} for E={expected_e}",
                shape_str(&gu_se.shape),
                shape_str(&dn_se.shape)
            ),
        ));
    }
    let inter = two_inter / 2;
    let align_gu = if gu_counts[3] > 0 {
        256
    } else if gu_counts[2] > 0 {
        hc.t4_codec.k_alignment()
    } else {
        128
    };
    let align_dn = if dn_counts[3] > 0 {
        256
    } else if dn_counts[2] > 0 {
        hc.t4_codec.k_alignment()
    } else {
        128
    };
    if !hidden.is_multiple_of(align_gu) || !inter.is_multiple_of(align_dn) {
        return Err((
            UnalignedK,
            format!(
                "{prefix}: hidden={hidden} (align {align_gu}), inter={inter} (align {align_dn}) for t4_codec {}",
                hc.t4_codec.name()
            ),
        ));
    }
    if gu_sue.shape != [hidden] {
        return Err((
            BadSuShape,
            format!(
                "{prefix}.gate_up.hrq_su shape {} (want [{hidden}])",
                shape_str(&gu_sue.shape)
            ),
        ));
    }
    if dn_sue.shape != [expected_e, inter] {
        return Err((
            BadSuShape,
            format!(
                "{prefix}.down.hrq_su shape {} (want [{expected_e}, {inter}])",
                shape_str(&dn_sue.shape)
            ),
        ));
    }
    let (Ok(experts), Ok(hidden_u32), Ok(inter_u32)) = (
        u32::try_from(expected_e),
        u32::try_from(hidden),
        u32::try_from(inter),
    ) else {
        return Err((
            BadWeightShape,
            format!("{prefix}: dimensions exceed u32::MAX"),
        ));
    };

    let gate_up = check_split_proj_slice(
        pack,
        prefix,
        "gate_up",
        gu_counts,
        hc.t4_codec,
        hc.t3_codec,
        m.gu_w_t8,
        m.gu_w_t6_hi,
        m.gu_w_t6_lo,
        m.gu_w_t4,
        m.gu_w_t3,
        gu_s,
        gu_su,
        two_inter,
        hidden,
    )?;
    let down = check_split_proj_slice(
        pack,
        prefix,
        "down",
        dn_counts,
        hc.t4_codec,
        hc.t3_codec,
        m.dn_w_t8,
        m.dn_w_t6_hi,
        m.dn_w_t6_lo,
        m.dn_w_t4,
        m.dn_w_t3,
        dn_s,
        dn_su,
        hidden,
        inter,
    )?;

    if check_values {
        check_scale_values(pack, gu_s)?;
        check_scale_values(pack, dn_s)?;
        check_su_values(pack, gu_su)?;
        check_su_values(pack, dn_su)?;
    }

    Ok(SplitExpertBankGroup {
        prefix: prefix.to_string(),
        experts,
        hidden: hidden_u32,
        inter: inter_u32,
        gate_up,
        down,
    })
}

/// Leaf names of a native (release) expert bank member: `(leaf, is_w13, role)`.
const NATIVE_LEAVES: [(&str, bool, NativeRole); 8] = [
    ("w13_weight", true, NativeRole::Codes),
    ("w13_weight_scale", true, NativeRole::BlockScale),
    ("w13_weight_amax", true, NativeRole::Amax),
    (
        "w13_weight_outer_scale_denominator",
        true,
        NativeRole::Denominator,
    ),
    ("w2_weight", false, NativeRole::Codes),
    ("w2_weight_scale", false, NativeRole::BlockScale),
    ("w2_weight_amax", false, NativeRole::Amax),
    (
        "w2_weight_outer_scale_denominator",
        false,
        NativeRole::Denominator,
    ),
];

#[derive(Default)]
struct NativeMembers {
    /// Indexed like [`NATIVE_LEAVES`].
    ids: [Option<TensorId>; 8],
    /// Tensors under the bank prefix with a leaf the format does not define.
    extra: Vec<TensorId>,
}

/// The native format implied by a codes tensor dtype.
fn native_format_of(d: Option<Dtype>) -> Option<NativeFormat> {
    match d {
        Some(Dtype::U8) => Some(NativeFormat::Nvfp4),
        Some(Dtype::F8E4M3) => Some(NativeFormat::Mxfp8),
        _ => None,
    }
}

fn check_native_bank(
    pack: &Pack,
    prefix: &str,
    m: &NativeMembers,
    cfg: Option<&HrnaxConfig>,
    check_values: bool,
) -> Result<NativeBankGroup, Refusal> {
    use RefusalCode::*;

    let Some(hc) = cfg else {
        return Err((
            BadConfig,
            format!(
                "{prefix}: native expert tensors need a format_version 3 or 4 config.json (storage-only admission cannot admit them)"
            ),
        ));
    };
    if !hc.has_layer_tiers() {
        return Err((
            BadConfig,
            format!(
                "{prefix}: native expert tensors need format_version 3 or 4 (config has {})",
                hc.format_version
            ),
        ));
    }
    let [w13, w13_s, w13_a, w13_d, w2, w2_s, w2_a, w2_d] = m.ids;
    let (Some(w13), Some(w13_s), Some(w2), Some(w2_s)) = (w13, w13_s, w2, w2_s) else {
        let missing: Vec<&str> = [0, 1, 4, 5]
            .into_iter()
            .filter(|&i| m.ids[i].is_none())
            .map(|i| NATIVE_LEAVES[i].0)
            .collect();
        return Err((
            MissingSibling,
            format!("{prefix}: missing {}", missing.join(", ")),
        ));
    };
    let (w13e, w2e) = (pack.entry(w13), pack.entry(w2));
    let Some(format) = native_format_of(w13e.dtype) else {
        return Err((
            BadWeightDtype,
            format!(
                "{prefix}.w13_weight dtype {} (want U8 for NVFP4 or F8_E4M3 for MXFP8)",
                w13e.dtype_raw
            ),
        ));
    };
    if native_format_of(w2e.dtype) != Some(format) {
        return Err((
            MixedBankTier,
            format!(
                "{prefix}: w13_weight is {format} ({}) but w2_weight dtype is {}",
                w13e.dtype_raw, w2e.dtype_raw
            ),
        ));
    }
    let globals = [w13_a, w13_d, w2_a, w2_d];
    match format {
        NativeFormat::Nvfp4 if globals.iter().any(Option::is_none) => {
            let missing: Vec<&str> = [2, 3, 6, 7]
                .into_iter()
                .filter(|&i| m.ids[i].is_none())
                .map(|i| NATIVE_LEAVES[i].0)
                .collect();
            return Err((
                MissingSibling,
                format!("{prefix}: NVFP4 bank missing {}", missing.join(", ")),
            ));
        }
        NativeFormat::Mxfp8 if globals.iter().any(Option::is_some) => {
            return Err((
                UnexpectedTensor,
                format!("{prefix}: MXFP8 bank has NVFP4 amax / outer_scale_denominator tensors"),
            ));
        }
        _ => {}
    }

    if w13e.shape.len() != 3 || w2e.shape.len() != 3 {
        return Err((
            BadWeightShape,
            format!(
                "{prefix}: w13_weight {} / w2_weight {} must be rank 3",
                shape_str(&w13e.shape),
                shape_str(&w2e.shape)
            ),
        ));
    }
    let per_byte = match format {
        NativeFormat::Nvfp4 => 2,
        NativeFormat::Mxfp8 => 1,
    };
    let (e, two_inter, hidden) = (w13e.shape[0], w13e.shape[1], w13e.shape[2] * per_byte);
    let (e2, hidden2, inter) = (w2e.shape[0], w2e.shape[1], w2e.shape[2] * per_byte);
    if e == 0 || e != e2 || hidden == 0 || inter == 0 || two_inter != 2 * inter || hidden2 != hidden
    {
        return Err((
            BadWeightShape,
            format!(
                "{prefix}: inconsistent {format} shapes w13_weight {} vs w2_weight {}",
                shape_str(&w13e.shape),
                shape_str(&w2e.shape)
            ),
        ));
    }
    if !hidden.is_multiple_of(128) || !inter.is_multiple_of(128) {
        return Err((
            UnalignedK,
            format!("{prefix}: hidden={hidden}, inter={inter} must both be multiples of 128"),
        ));
    }
    let (Ok(experts), Ok(hidden_u32), Ok(inter_u32)) = (
        u32::try_from(e),
        u32::try_from(hidden),
        u32::try_from(inter),
    ) else {
        return Err((
            BadWeightShape,
            format!("{prefix}: dimensions exceed u32::MAX"),
        ));
    };
    let scale_dtype = match format {
        NativeFormat::Nvfp4 => Dtype::F8E4M3,
        NativeFormat::Mxfp8 => Dtype::U8,
    };
    let blk = format.block();
    for (id, leaf, want) in [
        (w13_s, "w13_weight_scale", [e, two_inter, hidden / blk]),
        (w2_s, "w2_weight_scale", [e, hidden, inter / blk]),
    ] {
        let se = pack.entry(id);
        if se.dtype != Some(scale_dtype) {
            return Err((
                BadScaleDtype,
                format!(
                    "{prefix}.{leaf} dtype {} (want {scale_dtype})",
                    se.dtype_raw
                ),
            ));
        }
        if se.shape != want {
            return Err((
                BadScaleShape,
                format!(
                    "{prefix}.{leaf} shape {} (want {})",
                    shape_str(&se.shape),
                    shape_str(&want)
                ),
            ));
        }
    }
    if format == NativeFormat::Nvfp4 {
        for (id, leaf, want) in [
            (w13_a, "w13_weight_amax", e),
            (w13_d, "w13_weight_outer_scale_denominator", 1),
            (w2_a, "w2_weight_amax", e),
            (w2_d, "w2_weight_outer_scale_denominator", 1),
        ] {
            let ge = pack.entry(id.expect("checked above"));
            if ge.dtype != Some(Dtype::F32) || ge.shape != [want] {
                return Err((
                    BadScaleShape,
                    format!(
                        "{prefix}.{leaf} {} {} (want F32 [{want}])",
                        ge.dtype_raw,
                        shape_str(&ge.shape)
                    ),
                ));
            }
        }
    }

    let layer = parse_expert_bank_layer(prefix).ok_or_else(|| {
        (
            BadConfig,
            format!("{prefix}: native bank prefix must be `<...>.layers.<l>.mlp.experts`"),
        )
    })?;
    let want = match format {
        NativeFormat::Nvfp4 => ExpertTier::Nvfp4,
        NativeFormat::Mxfp8 => ExpertTier::Mxfp8,
    };
    match hc.expert_tier(layer) {
        Some(t) if t == want => {}
        Some(t) => {
            return Err((
                BadConfig,
                format!(
                    "{prefix}: storage is {format} but quantization_config.expert_tiers expects {}",
                    t.name()
                ),
            ));
        }
        None => {
            return Err((
                BadConfig,
                format!("{prefix}: layer {layer} is past quantization_config.expert_tiers"),
            ));
        }
    }

    let mut g = NativeBankGroup {
        prefix: prefix.to_string(),
        format,
        experts,
        hidden: hidden_u32,
        inter: inter_u32,
        w13,
        w13_scale: w13_s,
        w2,
        w2_scale: w2_s,
        w13_amax: w13_a,
        w13_denom: w13_d,
        w2_amax: w2_a,
        w2_denom: w2_d,
        values_checked: check_values,
        w13_wide_rows: RowSet::default(),
        w2_wide_rows: RowSet::default(),
    };
    if check_values {
        check_native_values(pack, &mut g)?;
    }
    Ok(g)
}

fn check_native_values(pack: &Pack, g: &mut NativeBankGroup) -> Result<(), Refusal> {
    use RefusalCode::BadNativeValue;
    let name = |id: TensorId| pack.entry(id).name.clone();
    match g.format {
        NativeFormat::Nvfp4 => {
            for (amax, denom, scale) in [
                (g.w13_amax, g.w13_denom, g.w13_scale),
                (g.w2_amax, g.w2_denom, g.w2_scale),
            ] {
                let (amax, denom) = (amax.expect("nvfp4"), denom.expect("nvfp4"));
                let db = pack.bytes(denom);
                let d = f32::from_le_bytes(db[..4].try_into().expect("4 bytes"));
                if !(d.is_finite() && d > 0.0) {
                    return Err((
                        BadNativeValue,
                        format!("{} = {d} (must be finite and > 0)", name(denom)),
                    ));
                }
                for (i, c) in pack.bytes(amax).as_chunks::<4>().0.iter().enumerate() {
                    let a = f32::from_le_bytes(*c);
                    if !(a.is_finite() && a > 0.0) {
                        return Err((
                            BadNativeValue,
                            format!("{}[{i}] = {a} (must be finite and > 0)", name(amax)),
                        ));
                    }
                    let gv = a / d;
                    if !(gv.is_finite() && gv > 0.0) {
                        return Err((
                            BadNativeValue,
                            format!(
                                "{}[{i}] / {} = {gv} (g must be finite and > 0)",
                                name(amax),
                                name(denom)
                            ),
                        ));
                    }
                }
                if let Some(i) = first_e4m3_nan(pack.bytes(scale)) {
                    return Err((
                        BadNativeValue,
                        format!("{}[flat {i}] is an E4M3 NaN byte", name(scale)),
                    ));
                }
            }
        }
        NativeFormat::Mxfp8 => {
            for codes in [g.w13, g.w2] {
                if let Some(i) = first_e4m3_nan(pack.bytes(codes)) {
                    return Err((
                        BadNativeValue,
                        format!("{}[flat {i}] is an E4M3 NaN byte", name(codes)),
                    ));
                }
            }
            for (scale, is_w13) in [(g.w13_scale, true), (g.w2_scale, false)] {
                let e = pack.entry(scale);
                let kb = e.shape[2] as usize;
                let rows = e.shape[0] * e.shape[1];
                let mut wide = RowSet::new(rows);
                for (r, row) in pack.bytes(scale).chunks_exact(kb).enumerate() {
                    let (lo, hi) = row
                        .iter()
                        .fold((u8::MAX, u8::MIN), |(lo, hi), &b| (lo.min(b), hi.max(b)));
                    if lo < E8M0_MIN || hi > E8M0_MAX {
                        let bad = if lo < E8M0_MIN { lo } else { hi };
                        return Err((
                            BadNativeValue,
                            format!(
                                "{} row {r}: E8M0 byte {bad} outside the kernels' {E8M0_MIN}..={E8M0_MAX}",
                                e.name
                            ),
                        ));
                    }
                    if hi - lo > MXFP8_HALF_TILE_MAX_SPAN {
                        wide.insert(r as u64);
                    }
                }
                if is_w13 {
                    g.w13_wide_rows = wide;
                } else {
                    g.w2_wide_rows = wide;
                }
            }
        }
    }
    Ok(())
}

fn check_dense_bf16(
    pack: &Pack,
    base: &str,
    w: TensorId,
    layer: u32,
    cfg: Option<&HrnaxConfig>,
) -> Result<DenseBf16Group, Refusal> {
    use RefusalCode::*;
    match cfg {
        Some(hc) if hc.has_layer_tiers() => match hc.attn_tier(layer) {
            Some(AttnTier::Bf16) => {}
            Some(t) => {
                return Err((
                    BadConfig,
                    format!(
                        "{base}.weight: BF16 attention but quantization_config.attn_tiers expects {}",
                        t.name()
                    ),
                ));
            }
            None => {
                return Err((
                    BadConfig,
                    format!("{base}.weight: layer {layer} is past quantization_config.attn_tiers"),
                ));
            }
        },
        _ => {
            return Err((
                BadConfig,
                format!(
                    "{base}.weight: BF16 attention needs format_version 3 or 4 with attn_tiers = bf16"
                ),
            ));
        }
    }
    let e = pack.entry(w);
    if e.dtype != Some(Dtype::BF16) {
        return Err((
            BadWeightDtype,
            format!("{base}.weight dtype {} (want BF16)", e.dtype_raw),
        ));
    }
    if e.shape.len() != 2 || e.shape[0] == 0 || e.shape[1] == 0 {
        return Err((
            BadWeightShape,
            format!(
                "{base}.weight shape {} (want non-empty rank 2 [N, K])",
                shape_str(&e.shape)
            ),
        ));
    }
    let (Ok(out_features), Ok(in_features)) =
        (u32::try_from(e.shape[0]), u32::try_from(e.shape[1]))
    else {
        return Err((
            BadWeightShape,
            format!("{base}.weight dimensions exceed u32::MAX"),
        ));
    };
    Ok(DenseBf16Group {
        base: base.to_string(),
        in_features,
        out_features,
        w,
    })
}

/// Resolve the `hrq_su` tensor for a dense linear `<base>`.
/// Returns `(su_id, is_shared)`.
fn resolve_dense_su(pack: &Pack, base: &str) -> Option<(TensorId, bool)> {
    if let Some(id) = pack.find(&format!("{base}.hrq_su")) {
        return Some((id, false));
    }
    let (parent, Some(proj)) = split_name(base) else {
        return None;
    };
    let candidates: &[&str] = match proj {
        // Inkling 2 full-attention (`q_in`) and sliding-attention (`in`) shared groups.
        "wq_du" | "wr_du" | "gate_attn" => &["q_in", "in"],
        "wk_dv" => &["k_in", "in"],
        "wv_dv" => &["v_in", "in"],
        // Generic transformer & Qwen4 shared-input QKV / DeltaNet / SwiGLU group fallback.
        "q_proj" | "k_proj" | "v_proj" | "in_proj_qkv" | "in_proj_z" | "gate_proj" | "up_proj" => {
            &["in"]
        }
        _ => return None,
    };
    for grp in candidates {
        if let Some(id) = pack.find(&format!("{parent}.{grp}.hrq_su")) {
            return Some((id, true));
        }
    }
    None
}

fn check_dense_group(
    pack: &Pack,
    base: &str,
    m: &DenseMembers,
    resolved_su: Option<(TensorId, bool)>,
    cfg: Option<&HrnaxConfig>,
    check_values: bool,
) -> Result<DenseGroup, Refusal> {
    use RefusalCode::*;

    let Some(w_id) = m.w else {
        return Err((MissingSibling, format!("{base}.hrq_w is missing")));
    };
    let Some(s_id) = m.s else {
        return Err((MissingSibling, format!("{base}.hrq_s is missing")));
    };
    let Some((su_id, shared_su)) = resolved_su else {
        return Err((
            MissingSibling,
            format!("{base}: no own or shared .hrq_su found"),
        ));
    };

    let we = pack.entry(w_id);
    let Some(tier) = we.dtype.and_then(Tier::from_weight_dtype) else {
        return Err((
            BadWeightDtype,
            format!("{base}.hrq_w dtype {} (want I8 or U8)", we.dtype_raw),
        ));
    };
    if we.shape.len() != 2 || we.shape[0] == 0 || we.shape[1] == 0 {
        return Err((
            BadWeightShape,
            format!(
                "{base}.hrq_w shape {} (want non-empty rank 2 [N, K_stored])",
                shape_str(&we.shape)
            ),
        ));
    }
    let n = we.shape[0];
    let Some(k) = tier.logical_k(we.shape[1]) else {
        return Err((BadWeightShape, format!("{base}.hrq_w logical K overflow")));
    };
    if !k.is_multiple_of(128) {
        return Err((
            UnalignedK,
            format!("{base}.hrq_w logical K={k} is not a multiple of 128"),
        ));
    }
    let (Ok(in_features), Ok(out_features)) = (u32::try_from(k), u32::try_from(n)) else {
        return Err((
            BadWeightShape,
            format!("{base}.hrq_w dimensions exceed u32::MAX"),
        ));
    };

    let se = pack.entry(s_id);
    if se.dtype != Some(Dtype::F16) {
        return Err((
            BadScaleDtype,
            format!("{base}.hrq_s dtype {} (want F16)", se.dtype_raw),
        ));
    }
    if se.shape != [n] {
        return Err((
            BadScaleShape,
            format!("{base}.hrq_s shape {} (want [{n}])", shape_str(&se.shape)),
        ));
    }

    let sue = pack.entry(su_id);
    if sue.dtype != Some(Dtype::F16) {
        return Err((
            BadSuDtype,
            format!("{} dtype {} (want F16)", sue.name, sue.dtype_raw),
        ));
    }
    if sue.shape != [k] {
        return Err((
            BadSuShape,
            format!("{} shape {} (want [{k}])", sue.name, shape_str(&sue.shape)),
        ));
    }

    let family = cfg.map_or(ModelFamily::Inkling2, |c| c.model_family);
    if let Some(layer) = parse_attn_layer_for(base, family) {
        if let Some(hc) = cfg {
            match hc.attn_tier(layer) {
                Some(AttnTier::T8) if tier == Tier::T8 => {}
                Some(AttnTier::T4) if tier == Tier::T4 && (hc.is_v4() || hc.is_v6()) => {}
                Some(t) => {
                    return Err((
                        BadConfig,
                        format!(
                            "{base}: storage is {tier} but quantization_config.attn_tiers expects {}",
                            t.name()
                        ),
                    ));
                }
                None => {
                    return Err((
                        BadConfig,
                        format!("{base}: layer {layer} is past quantization_config.attn_tiers"),
                    ));
                }
            }
        } else if tier == Tier::T4 {
            return Err((
                BadConfig,
                format!("{base}: T4 attention needs format_version 4 or 6 config.json"),
            ));
        }
    }

    if check_values {
        check_scale_values(pack, s_id)?;
        check_su_values(pack, su_id)?;
    }

    Ok(DenseGroup {
        base: base.to_string(),
        tier,
        in_features,
        out_features,
        w: w_id,
        s: s_id,
        su: su_id,
        shared_su,
    })
}

fn check_t6_dense_group(
    pack: &Pack,
    base: &str,
    m: &T6DenseMembers,
    resolved_su: Option<(TensorId, bool)>,
    cfg: Option<&HrnaxConfig>,
    check_values: bool,
    has_conflict_dense: bool,
) -> Result<T6DenseGroup, Refusal> {
    use RefusalCode::*;

    if has_conflict_dense {
        return Err((
            MixedBankTier,
            format!("{base}: cannot mix T6 hrq_w_{{hi,lo}} with hrq_w"),
        ));
    }
    if !cfg.is_some_and(HrnaxConfig::is_v6) {
        return Err((
            BadConfig,
            format!("{base}: T6 dense linear requires format_version 6 config.json"),
        ));
    }
    let (Some(w_hi), Some(w_lo), Some(s_id)) = (m.w_hi, m.w_lo, m.s) else {
        let mut missing = Vec::new();
        if m.w_hi.is_none() {
            missing.push("hrq_w_hi");
        }
        if m.w_lo.is_none() {
            missing.push("hrq_w_lo");
        }
        if m.s.is_none() {
            missing.push("hrq_s");
        }
        return Err((
            MissingSibling,
            format!("{base}: T6 dense linear missing {}", missing.join(", ")),
        ));
    };
    let Some((su_id, shared_su)) = resolved_su else {
        return Err((
            MissingSibling,
            format!("{base}: no own or shared .hrq_su found"),
        ));
    };

    let he = pack.entry(w_hi);
    let le = pack.entry(w_lo);
    if he.dtype != Some(Dtype::U8) {
        return Err((
            BadWeightDtype,
            format!("{base}.hrq_w_hi dtype {} (want U8)", he.dtype_raw),
        ));
    }
    if le.dtype != Some(Dtype::U8) {
        return Err((
            BadWeightDtype,
            format!("{base}.hrq_w_lo dtype {} (want U8)", le.dtype_raw),
        ));
    }
    if he.shape.len() != 2 || le.shape.len() != 2 || he.shape[0] == 0 || he.shape[1] == 0 {
        return Err((
            BadWeightShape,
            format!(
                "{base}: T6 shapes hi {} / lo {} must be non-empty rank 2",
                shape_str(&he.shape),
                shape_str(&le.shape)
            ),
        ));
    }
    let n = he.shape[0];
    let Some(k) = he.shape[1].checked_mul(2) else {
        return Err((BadWeightShape, format!("{base}: logical K overflow")));
    };
    if le.shape != [n, k / 4] {
        return Err((
            BadWeightShape,
            format!(
                "{base}.hrq_w_lo shape {} (want [{n}, {}])",
                shape_str(&le.shape),
                k / 4
            ),
        ));
    }
    if !k.is_multiple_of(128) {
        return Err((
            UnalignedK,
            format!("{base}: logical K={k} is not a multiple of 128"),
        ));
    }
    let (Ok(in_features), Ok(out_features)) = (u32::try_from(k), u32::try_from(n)) else {
        return Err((
            BadWeightShape,
            format!("{base}: dimensions exceed u32::MAX"),
        ));
    };
    let se = pack.entry(s_id);
    if se.dtype != Some(Dtype::F16) {
        return Err((
            BadScaleDtype,
            format!("{base}.hrq_s dtype {} (want F16)", se.dtype_raw),
        ));
    }
    if se.shape != [n] {
        return Err((
            BadScaleShape,
            format!("{base}.hrq_s shape {} (want [{n}])", shape_str(&se.shape)),
        ));
    }
    let sue = pack.entry(su_id);
    if sue.dtype != Some(Dtype::F16) {
        return Err((
            BadSuDtype,
            format!("{} dtype {} (want F16)", sue.name, sue.dtype_raw),
        ));
    }
    if sue.shape != [k] {
        return Err((
            BadSuShape,
            format!("{} shape {} (want [{k}])", sue.name, shape_str(&sue.shape)),
        ));
    }
    if check_values {
        check_scale_values(pack, s_id)?;
        check_su_values(pack, su_id)?;
    }

    Ok(T6DenseGroup {
        base: base.to_string(),
        in_features,
        out_features,
        w_hi,
        w_lo,
        s: s_id,
        su: su_id,
        shared_su,
    })
}

fn check_int8_embed(
    pack: &Pack,
    base: &str,
    m: &Int8EmbedMembers,
    cfg: Option<&HrnaxConfig>,
    check_values: bool,
) -> Result<Int8EmbedGroup, Refusal> {
    use RefusalCode::*;
    let Some(hc) = cfg.filter(|c| c.is_v6() && c.int8_embed) else {
        return Err((
            BadConfig,
            format!(
                "{base}: INT8 block-128 embed requires format_version 6 with int8_embed = true"
            ),
        ));
    };
    let _ = hc;
    if pack.find(&format!("{base}.weight")).is_some() {
        return Err((
            MixedBankTier,
            format!("{base}: cannot mix weight_i8/scales_f16 with plain {base}.weight"),
        ));
    }
    let (Some(w), Some(s)) = (m.w, m.s) else {
        let missing = if m.w.is_none() {
            "weight_i8"
        } else {
            "scales_f16"
        };
        return Err((MissingSibling, format!("{base}.{missing} is missing")));
    };
    let we = pack.entry(w);
    let se = pack.entry(s);
    if we.dtype != Some(Dtype::I8) {
        return Err((
            BadWeightDtype,
            format!("{base}.weight_i8 dtype {} (want I8)", we.dtype_raw),
        ));
    }
    if se.dtype != Some(Dtype::F16) {
        return Err((
            BadScaleDtype,
            format!("{base}.scales_f16 dtype {} (want F16)", se.dtype_raw),
        ));
    }
    if we.shape.len() != 2 || we.shape[0] == 0 || we.shape[1] == 0 {
        return Err((
            BadWeightShape,
            format!(
                "{base}.weight_i8 shape {} (want non-empty rank 2 [V, H])",
                shape_str(&we.shape)
            ),
        ));
    }
    let (v, h) = (we.shape[0], we.shape[1]);
    if !h.is_multiple_of(128) {
        return Err((
            UnalignedK,
            format!("{base}.weight_i8 hidden={h} must be a multiple of 128"),
        ));
    }
    if se.shape != [v, h / 128] {
        return Err((
            BadScaleShape,
            format!(
                "{base}.scales_f16 shape {} (want [{v}, {}])",
                shape_str(&se.shape),
                h / 128
            ),
        ));
    }
    let (Ok(vocab_size), Ok(hidden_size)) = (u32::try_from(v), u32::try_from(h)) else {
        return Err((
            BadWeightShape,
            format!("{base}: embed dimensions exceed u32::MAX"),
        ));
    };
    if check_values {
        check_scale_values(pack, s)?;
    }
    Ok(Int8EmbedGroup {
        base: base.to_string(),
        vocab_size,
        hidden_size,
        block_size: 128,
        w,
        s,
    })
}

#[derive(Default)]
struct ZipfMembers {
    w_t8: Option<TensorId>,
    s_t8: Option<TensorId>,
    w_t4: Option<TensorId>,
    s_t4: Option<TensorId>,
    vocab_perm: Option<TensorId>,
}

fn check_zipf_head(
    pack: &Pack,
    base: &str,
    m: &ZipfMembers,
    resolved_su: Option<(TensorId, bool)>,
    cfg: Option<&HrnaxConfig>,
    check_values: bool,
    has_conflict_dense: bool,
) -> Result<ZipfHeadGroup, Refusal> {
    use RefusalCode::*;

    if has_conflict_dense {
        return Err((
            MixedBankTier,
            format!("{base}: cannot mix Zipf hrq_w_t8/hrq_w_t4 tensors with dense hrq_w/hrq_s"),
        ));
    }
    let Some(hc) = cfg else {
        return Err((
            BadConfig,
            format!("{base}: Zipf unembed requires format_version 4 config.json"),
        ));
    };
    if !(hc.is_v4() || hc.is_v6()) || hc.head_tier != HeadTier::ZipfT8T4 {
        return Err((
            BadConfig,
            format!(
                "{base}: Zipf unembed requires format_version 4 or 6 with head_tier = zipf_t8_t4"
            ),
        ));
    }
    let tail_codec = hc.head_tail_codec;
    if !matches!(
        tail_codec,
        BaseExpertCodec::T4 | BaseExpertCodec::Dl1_4b | BaseExpertCodec::Dl1_4bT12
    ) {
        return Err((
            BadConfig,
            format!(
                "{base}: Zipf head_tail_codec '{}' unsupported (only t4, dl1_4b, or dl1_4b_t12)",
                tail_codec.name()
            ),
        ));
    }

    let (Some(w_t8), Some(s_t8), Some(w_t4), Some(s_t4), Some(vocab_perm)) =
        (m.w_t8, m.s_t8, m.w_t4, m.s_t4, m.vocab_perm)
    else {
        let mut missing = Vec::new();
        if m.w_t8.is_none() {
            missing.push("hrq_w_t8");
        }
        if m.s_t8.is_none() {
            missing.push("hrq_s_t8");
        }
        if m.w_t4.is_none() {
            missing.push("hrq_w_t4");
        }
        if m.s_t4.is_none() {
            missing.push("hrq_s_t4");
        }
        if m.vocab_perm.is_none() {
            missing.push("hrq_vocab_perm");
        }
        return Err((
            MissingSibling,
            format!("{base}: Zipf unembed missing {}", missing.join(", ")),
        ));
    };
    let Some((su_id, false)) = resolved_su else {
        return Err((MissingSibling, format!("{base}.hrq_su is missing")));
    };

    let w8e = pack.entry(w_t8);
    let w4e = pack.entry(w_t4);
    if w8e.dtype != Some(Dtype::I8) {
        return Err((
            BadWeightDtype,
            format!("{base}.hrq_w_t8 dtype {} (want I8)", w8e.dtype_raw),
        ));
    }
    if w4e.dtype != Some(Dtype::U8) {
        return Err((
            BadWeightDtype,
            format!("{base}.hrq_w_t4 dtype {} (want U8)", w4e.dtype_raw),
        ));
    }
    if w8e.shape.len() != 2 || w8e.shape[0] == 0 || w8e.shape[1] == 0 {
        return Err((
            BadWeightShape,
            format!(
                "{base}.hrq_w_t8 shape {} (want [N8, K])",
                shape_str(&w8e.shape)
            ),
        ));
    }
    if w4e.shape.len() != 2 || w4e.shape[0] == 0 || w4e.shape[1] == 0 {
        return Err((
            BadWeightShape,
            format!(
                "{base}.hrq_w_t4 shape {} (want [N4, K/2])",
                shape_str(&w4e.shape)
            ),
        ));
    }
    let (n8, k8) = (w8e.shape[0], w8e.shape[1]);
    let (n4, k4_half) = (w4e.shape[0], w4e.shape[1]);
    let k_align = if matches!(
        tail_codec,
        BaseExpertCodec::Dl1_4b | BaseExpertCodec::Dl1_4bT12
    ) {
        256
    } else {
        128
    };
    if !k8.is_multiple_of(k_align) || k4_half.checked_mul(2) != Some(k8) {
        return Err((
            if !k8.is_multiple_of(k_align) {
                UnalignedK
            } else {
                BadWeightShape
            },
            format!(
                "{base}: w_t8 [N8={n8}, K={k8}] incompatible with w_t4 [N4={n4}, K/2={k4_half}] (tail_codec={}, k_align={k_align})",
                tail_codec.name()
            ),
        ));
    }
    if !n8.is_multiple_of(128) {
        return Err((
            BadWeightShape,
            format!("{base}.hrq_w_t8 N8={n8} must be a multiple of 128"),
        ));
    }
    let Some(vocab) = n8.checked_add(n4) else {
        return Err((BadWeightShape, format!("{base}: vocab overflow")));
    };
    let (Ok(in_features), Ok(t8_rows), Ok(t4_rows), Ok(vocab_size)) = (
        u32::try_from(k8),
        u32::try_from(n8),
        u32::try_from(n4),
        u32::try_from(vocab),
    ) else {
        return Err((
            BadWeightShape,
            format!("{base}: dimensions exceed u32::MAX"),
        ));
    };
    if hc.head_t8_rows != Some(t8_rows) {
        return Err((
            BadConfig,
            format!(
                "{base}: hrq_w_t8 has N8={t8_rows} rows but quantization_config.head_t8_rows is {:?}",
                hc.head_t8_rows
            ),
        ));
    }

    let s8e = pack.entry(s_t8);
    if s8e.dtype != Some(Dtype::F16) {
        return Err((
            BadScaleDtype,
            format!("{base}.hrq_s_t8 dtype {} (want F16)", s8e.dtype_raw),
        ));
    }
    if s8e.shape != [n8] {
        return Err((
            BadScaleShape,
            format!(
                "{base}.hrq_s_t8 shape {} (want [{n8}])",
                shape_str(&s8e.shape)
            ),
        ));
    }
    let s4e = pack.entry(s_t4);
    if s4e.dtype != Some(Dtype::F16) {
        return Err((
            BadScaleDtype,
            format!("{base}.hrq_s_t4 dtype {} (want F16)", s4e.dtype_raw),
        ));
    }
    if s4e.shape != [n4] {
        return Err((
            BadScaleShape,
            format!(
                "{base}.hrq_s_t4 shape {} (want [{n4}])",
                shape_str(&s4e.shape)
            ),
        ));
    }
    let sue = pack.entry(su_id);
    if sue.dtype != Some(Dtype::F16) {
        return Err((
            BadSuDtype,
            format!("{base}.hrq_su dtype {} (want F16)", sue.dtype_raw),
        ));
    }
    if sue.shape != [k8] {
        return Err((
            BadSuShape,
            format!(
                "{base}.hrq_su shape {} (want [{k8}])",
                shape_str(&sue.shape)
            ),
        ));
    }

    let pe = pack.entry(vocab_perm);
    if pe.dtype != Some(Dtype::U32) {
        return Err((
            BadPermValue,
            format!("{base}.hrq_vocab_perm dtype {} (want U32)", pe.dtype_raw),
        ));
    }
    if pe.shape != [vocab] {
        return Err((
            BadPermValue,
            format!(
                "{base}.hrq_vocab_perm shape {} (want [{vocab}])",
                shape_str(&pe.shape)
            ),
        ));
    }

    if check_values {
        check_scale_values(pack, s_t8)?;
        check_scale_values(pack, s_t4)?;
        check_su_values(pack, su_id)?;
        let pbytes = pack.bytes(vocab_perm);
        let perm: Vec<u32> = pbytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        if !validate_vocab_perm(&perm, vocab_size as usize) {
            return Err((
                BadPermValue,
                format!("{base}.hrq_vocab_perm is not a bijection over 0..{vocab_size}"),
            ));
        }
    }

    Ok(ZipfHeadGroup {
        base: base.to_string(),
        in_features,
        vocab_size,
        t8_rows,
        t4_rows,
        tail_codec,
        w_t8,
        s_t8,
        w_t4,
        s_t4,
        su: su_id,
        vocab_perm,
    })
}

fn weight_class(pack: &Pack, id: TensorId) -> TensorClass {
    TensorClass::Weight(pack.entry(id).dtype.and_then(Tier::from_weight_dtype))
}

/// Classify and admit every tensor of `pack` by storage alone under `policy`.
/// Never fails: any schema violation is recorded as a refusal verdict.
pub fn admit(pack: &Pack, policy: &AdmitPolicy) -> Admission {
    admit_with_config(pack, None, policy)
}

/// Classify and admit every tensor of `pack`, optionally validating and cross-checking
/// `config.json`'s `quantization_config`.
pub fn admit_with_config(
    pack: &Pack,
    config: Option<&QuantizationConfig>,
    policy: &AdmitPolicy,
) -> Admission {
    let mut first = Vec::with_capacity(pack.shards().len());
    let mut n = 0usize;
    for s in pack.shards() {
        first.push(n);
        n += s.tensors().len();
    }
    let pos = |id: TensorId| first[id.shard as usize] + id.tensor as usize;

    let (validated_cfg, config_error) = match config {
        None => (None, None),
        Some(raw) => match validate_quantization_config(raw) {
            Ok(hc) => (Some(hc), None),
            Err(e) => (None, Some(e.to_string())),
        },
    };

    let model_family = validated_cfg
        .as_ref()
        .map_or(ModelFamily::Inkling2, |c| c.model_family);

    // Pass 1: partition `.hrq_*`, split-expert, T6 dense, and int8-embed tensors.
    let mut banks: BTreeMap<String, BankMembers> = BTreeMap::new();
    let mut dense: BTreeMap<String, DenseMembers> = BTreeMap::new();
    let mut t6_dense: BTreeMap<String, T6DenseMembers> = BTreeMap::new();
    let mut int8_embeds: BTreeMap<String, Int8EmbedMembers> = BTreeMap::new();
    let mut all_su: BTreeSet<TensorId> = BTreeSet::new();
    let mut bank_su: BTreeSet<TensorId> = BTreeSet::new();
    let mut natives: BTreeMap<String, NativeMembers> = BTreeMap::new();
    let mut bf16_attn: BTreeMap<String, (TensorId, u32)> = BTreeMap::new();
    let mut zipf_heads: BTreeMap<String, ZipfMembers> = BTreeMap::new();
    let mut verdicts: Vec<Option<TensorVerdict>> = vec![None; n];

    for id in pack.ids() {
        let e = pack.entry(id);
        let (base, leaf) = split_name(&e.name);
        match leaf {
            Some("hrq_w") => {
                if let Some((prefix, is_gu)) = bank_prefix_if_expert(pack, base) {
                    let b = banks.entry(prefix.to_string()).or_default();
                    if is_gu {
                        b.gu_w = Some(id);
                    } else {
                        b.dn_w = Some(id);
                    }
                } else {
                    dense.entry(base.to_string()).or_default().w = Some(id);
                }
            }
            Some("hrq_w_hi") => {
                t6_dense.entry(base.to_string()).or_default().w_hi = Some(id);
            }
            Some("hrq_w_lo") => {
                t6_dense.entry(base.to_string()).or_default().w_lo = Some(id);
            }
            Some("hrq_w_t6_hi") => {
                if let Some((prefix, is_gu)) = bank_prefix_if_expert(pack, base) {
                    let b = banks.entry(prefix.to_string()).or_default();
                    if is_gu {
                        b.gu_w_t6_hi = Some(id);
                    } else {
                        b.dn_w_t6_hi = Some(id);
                    }
                } else {
                    verdicts[pos(id)] = Some(TensorVerdict {
                        id,
                        class: TensorClass::WeightT6,
                        verdict: Verdict::Refused(RefusalCode::UnexpectedTensor),
                        detail: format!(
                            "{}: hrq_w_t6_hi is only valid inside an expert bank",
                            e.name
                        ),
                    });
                }
            }
            Some("hrq_w_t6_lo") => {
                if let Some((prefix, is_gu)) = bank_prefix_if_expert(pack, base) {
                    let b = banks.entry(prefix.to_string()).or_default();
                    if is_gu {
                        b.gu_w_t6_lo = Some(id);
                    } else {
                        b.dn_w_t6_lo = Some(id);
                    }
                } else {
                    verdicts[pos(id)] = Some(TensorVerdict {
                        id,
                        class: TensorClass::WeightT6,
                        verdict: Verdict::Refused(RefusalCode::UnexpectedTensor),
                        detail: format!(
                            "{}: hrq_w_t6_lo is only valid inside an expert bank",
                            e.name
                        ),
                    });
                }
            }
            Some("hrq_s") => {
                if let Some((prefix, is_gu)) = bank_prefix_if_expert(pack, base) {
                    let b = banks.entry(prefix.to_string()).or_default();
                    if is_gu {
                        b.gu_s = Some(id);
                    } else {
                        b.dn_s = Some(id);
                    }
                } else {
                    dense.entry(base.to_string()).or_default().s = Some(id);
                }
            }
            Some("hrq_su") => {
                if let Some((prefix, is_gu)) = bank_prefix_if_expert(pack, base) {
                    let b = banks.entry(prefix.to_string()).or_default();
                    if is_gu {
                        b.gu_su = Some(id);
                    } else {
                        b.dn_su = Some(id);
                    }
                    bank_su.insert(id);
                } else {
                    all_su.insert(id);
                }
            }
            Some("hrq_w_t8") => {
                if let Some((prefix, is_gu)) = bank_prefix_if_expert(pack, base) {
                    let b = banks.entry(prefix.to_string()).or_default();
                    if is_gu {
                        b.gu_w_t8 = Some(id);
                    } else {
                        b.dn_w_t8 = Some(id);
                    }
                } else {
                    zipf_heads.entry(base.to_string()).or_default().w_t8 = Some(id);
                }
            }
            Some("hrq_s_t8") => {
                zipf_heads.entry(base.to_string()).or_default().s_t8 = Some(id);
            }
            Some("hrq_w_t4") => {
                if let Some((prefix, is_gu)) = bank_prefix_if_expert(pack, base) {
                    let b = banks.entry(prefix.to_string()).or_default();
                    if is_gu {
                        b.gu_w_t4 = Some(id);
                    } else {
                        b.dn_w_t4 = Some(id);
                    }
                } else {
                    zipf_heads.entry(base.to_string()).or_default().w_t4 = Some(id);
                }
            }
            Some("hrq_w_t3") => {
                if let Some((prefix, is_gu)) = bank_prefix_if_expert(pack, base) {
                    let b = banks.entry(prefix.to_string()).or_default();
                    if is_gu {
                        b.gu_w_t3 = Some(id);
                    } else {
                        b.dn_w_t3 = Some(id);
                    }
                } else {
                    verdicts[pos(id)] = Some(TensorVerdict {
                        id,
                        class: TensorClass::Unknown,
                        verdict: Verdict::Refused(RefusalCode::UnexpectedTensor),
                        detail: "hrq_w_t3 outside expert bank".into(),
                    });
                }
            }
            Some("hrq_s_t4") => {
                zipf_heads.entry(base.to_string()).or_default().s_t4 = Some(id);
            }
            Some("hrq_vocab_perm") => {
                zipf_heads.entry(base.to_string()).or_default().vocab_perm = Some(id);
            }
            Some("weight_i8") => {
                int8_embeds.entry(base.to_string()).or_default().w = Some(id);
            }
            Some("scales_f16") => {
                int8_embeds.entry(base.to_string()).or_default().s = Some(id);
            }
            Some(l) if base.ends_with(".experts") => {
                let m = natives.entry(base.to_string()).or_default();
                match NATIVE_LEAVES.iter().position(|(leaf, _, _)| *leaf == l) {
                    Some(i) => m.ids[i] = Some(id),
                    None => m.extra.push(id),
                }
            }
            Some("weight") if parse_attn_layer_for(base, model_family).is_some() => {
                let layer = parse_attn_layer_for(base, model_family).expect("checked");
                bf16_attn.insert(base.to_string(), (id, layer));
            }
            _ => {
                let tv = match e.dtype {
                    None => TensorVerdict {
                        id,
                        class: TensorClass::Unknown,
                        verdict: Verdict::Unknown,
                        detail: format!("dtype {}", e.dtype_raw),
                    },
                    Some(d) if policy.plain_dtypes.contains(&d) => TensorVerdict {
                        id,
                        class: TensorClass::Plain(d),
                        verdict: Verdict::Admitted,
                        detail: String::new(),
                    },
                    Some(d) => TensorVerdict {
                        id,
                        class: TensorClass::Plain(d),
                        verdict: Verdict::Refused(RefusalCode::UnsupportedPlainDtype),
                        detail: format!("plain dtype {d} not admitted by policy"),
                    },
                };
                verdicts[pos(id)] = Some(tv);
            }
        }
    }

    // Move `hrq_s` entries belonging to `T6` dense groups out of `dense` (preserving conflict detection
    // if a base has BOTH `hrq_w` and `hrq_w_hi`/`hrq_w_lo`).
    let mut t6_conflicts: BTreeSet<String> = BTreeSet::new();
    for (base, m) in &mut t6_dense {
        if let Some(dm) = dense.get_mut(base) {
            if dm.w.is_some() {
                t6_conflicts.insert(base.clone());
            } else {
                m.s = dm.s.take();
            }
        }
    }
    dense.retain(|_, dm| dm.w.is_some() || dm.s.is_some());

    // Pass 2: validate stacked expert banks (`v1..v4`) and contiguous `split_t8_t6_t4` banks (`v6`).
    let mut admitted_banks = Vec::new();
    let mut admitted_split_banks = Vec::new();
    for (prefix, m) in &banks {
        let is_split = m.has_split_weights()
            || validated_cfg
                .as_ref()
                .is_some_and(HrnaxConfig::has_split_experts);
        let (verdict, detail) = if let Some(ref cfg_err) = config_error {
            (Verdict::Refused(RefusalCode::BadConfig), cfg_err.clone())
        } else if is_split {
            match check_split_expert_bank(
                pack,
                prefix,
                m,
                validated_cfg.as_ref(),
                policy.check_values,
            ) {
                Ok(g) => {
                    let d = format!(
                        "Split bank E={} H={} I={} gu={:?} dn={:?}",
                        g.experts, g.hidden, g.inter, g.gate_up.counts, g.down.counts
                    );
                    admitted_split_banks.push(g);
                    (Verdict::Admitted, d)
                }
                Err((code, why)) => (Verdict::Refused(code), why),
            }
        } else {
            match check_expert_bank(pack, prefix, m, validated_cfg.as_ref(), policy.check_values) {
                Ok(g) => {
                    let d = format!(
                        "{} bank E={} H={} I={}",
                        g.tier, g.experts, g.hidden, g.inter
                    );
                    admitted_banks.push(g);
                    (Verdict::Admitted, d)
                }
                Err((code, why)) => (Verdict::Refused(code), why),
            }
        };
        for (id, leaf) in m.all() {
            let class = match leaf {
                "hrq_w" | "hrq_w_t8" | "hrq_w_t4" | "hrq_w_t3" => weight_class(pack, id),
                "hrq_w_t6_hi" | "hrq_w_t6_lo" => TensorClass::WeightT6,
                "hrq_s" => TensorClass::Scale,
                "hrq_su" => TensorClass::Su,
                _ => unreachable!(),
            };
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class,
                verdict,
                detail: detail.clone(),
            });
        }
    }

    // Pass 2b: validate native (release pass-through) expert banks.
    let mut admitted_native = Vec::new();
    for (prefix, m) in &natives {
        let (verdict, detail) = if let Some(ref cfg_err) = config_error {
            (Verdict::Refused(RefusalCode::BadConfig), cfg_err.clone())
        } else {
            match check_native_bank(pack, prefix, m, validated_cfg.as_ref(), policy.check_values) {
                Ok(g) => {
                    let d = format!(
                        "{} bank E={} H={} I={}",
                        g.format, g.experts, g.hidden, g.inter
                    );
                    admitted_native.push(g);
                    (Verdict::Admitted, d)
                }
                Err((code, why)) => (Verdict::Refused(code), why),
            }
        };
        for (i, (_, _, role)) in NATIVE_LEAVES.iter().enumerate() {
            let Some(id) = m.ids[i] else { continue };
            let fmt = native_format_of(pack.entry(m.ids[0].unwrap_or(id)).dtype)
                .unwrap_or(NativeFormat::Nvfp4);
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class: TensorClass::Native(fmt, *role),
                verdict,
                detail: detail.clone(),
            });
        }
        for &id in &m.extra {
            let e = pack.entry(id);
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class: e.dtype.map_or(TensorClass::Unknown, TensorClass::Plain),
                verdict: Verdict::Refused(RefusalCode::UnexpectedTensor),
                detail: format!("{}: not a tensor of a native expert bank", e.name),
            });
        }
    }

    // Pass 2c: validate `BF16` attention linears (`hrnax-v3` / `v4` / `v6` `attn_tiers = bf16`).
    let mut admitted_bf16 = Vec::new();
    for (base, &(w, layer)) in &bf16_attn {
        let (verdict, detail) = if let Some(ref cfg_err) = config_error {
            (Verdict::Refused(RefusalCode::BadConfig), cfg_err.clone())
        } else {
            match check_dense_bf16(pack, base, w, layer, validated_cfg.as_ref()) {
                Ok(g) => {
                    let d = format!("BF16 {}->{}", g.in_features, g.out_features);
                    admitted_bf16.push(g);
                    (Verdict::Admitted, d)
                }
                Err((code, why)) => (Verdict::Refused(code), why),
            }
        };
        let e = pack.entry(w);
        verdicts[pos(w)] = Some(TensorVerdict {
            id: w,
            class: e.dtype.map_or(TensorClass::Unknown, TensorClass::Plain),
            verdict,
            detail,
        });
    }

    // Pass 3: validate dense groups (`T8` / `T4`) and track how each `su` tensor is referenced.
    #[derive(Default)]
    struct SuUse {
        admitted_refs: usize,
        su_error: Option<(RefusalCode, String)>,
        other_error: Option<(RefusalCode, String)>,
    }
    let mut su_uses: BTreeMap<TensorId, SuUse> = BTreeMap::new();
    let mut admitted_dense = Vec::new();

    for (base, m) in &dense {
        let resolved_su = resolve_dense_su(pack, base);
        let (verdict, detail) = if let Some(ref cfg_err) = config_error {
            if let Some((su_id, _)) = resolved_su {
                su_uses
                    .entry(su_id)
                    .or_default()
                    .other_error
                    .get_or_insert((RefusalCode::BadConfig, cfg_err.clone()));
            }
            (Verdict::Refused(RefusalCode::BadConfig), cfg_err.clone())
        } else if t6_conflicts.contains(base) {
            (
                Verdict::Refused(RefusalCode::MixedBankTier),
                format!("{base}: cannot mix hrq_w with T6 hrq_w_{{hi,lo}}"),
            )
        } else {
            match check_dense_group(
                pack,
                base,
                m,
                resolved_su,
                validated_cfg.as_ref(),
                policy.check_values,
            ) {
                Ok(g) => {
                    su_uses.entry(g.su).or_default().admitted_refs += 1;
                    let d = format!("{} {}->{}", g.tier, g.in_features, g.out_features);
                    admitted_dense.push(g);
                    (Verdict::Admitted, d)
                }
                Err((code, why)) => {
                    if let Some((su_id, _)) = resolved_su {
                        let u = su_uses.entry(su_id).or_default();
                        if matches!(
                            code,
                            RefusalCode::BadSuDtype
                                | RefusalCode::BadSuShape
                                | RefusalCode::BadSuValue
                        ) {
                            u.su_error.get_or_insert((code, why.clone()));
                        } else {
                            u.other_error.get_or_insert((code, why.clone()));
                        }
                    }
                    (Verdict::Refused(code), why)
                }
            }
        };

        if let Some(w_id) = m.w {
            verdicts[pos(w_id)] = Some(TensorVerdict {
                id: w_id,
                class: weight_class(pack, w_id),
                verdict,
                detail: detail.clone(),
            });
        }
        if let Some(s_id) = m.s {
            verdicts[pos(s_id)] = Some(TensorVerdict {
                id: s_id,
                class: TensorClass::Scale,
                verdict,
                detail: detail.clone(),
            });
        }
    }

    // Pass 3a: validate `hrnax-v6` `T6` dense groups (`hrq_w_hi` + `hrq_w_lo` + `hrq_s`).
    let mut admitted_t6_dense = Vec::new();
    for (base, m) in &t6_dense {
        let resolved_su = resolve_dense_su(pack, base);
        let has_conflict = t6_conflicts.contains(base);
        let (verdict, detail) = if let Some(ref cfg_err) = config_error {
            if let Some((su_id, _)) = resolved_su {
                su_uses
                    .entry(su_id)
                    .or_default()
                    .other_error
                    .get_or_insert((RefusalCode::BadConfig, cfg_err.clone()));
            }
            (Verdict::Refused(RefusalCode::BadConfig), cfg_err.clone())
        } else {
            match check_t6_dense_group(
                pack,
                base,
                m,
                resolved_su,
                validated_cfg.as_ref(),
                policy.check_values,
                has_conflict,
            ) {
                Ok(g) => {
                    su_uses.entry(g.su).or_default().admitted_refs += 1;
                    let d = format!("T6 {}->{}", g.in_features, g.out_features);
                    admitted_t6_dense.push(g);
                    (Verdict::Admitted, d)
                }
                Err((code, why)) => {
                    if let Some((su_id, _)) = resolved_su {
                        let u = su_uses.entry(su_id).or_default();
                        if matches!(
                            code,
                            RefusalCode::BadSuDtype
                                | RefusalCode::BadSuShape
                                | RefusalCode::BadSuValue
                        ) {
                            u.su_error.get_or_insert((code, why.clone()));
                        } else {
                            u.other_error.get_or_insert((code, why.clone()));
                        }
                    }
                    (Verdict::Refused(code), why)
                }
            }
        };
        for id in [m.w_hi, m.w_lo].into_iter().flatten() {
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class: TensorClass::WeightT6,
                verdict,
                detail: detail.clone(),
            });
        }
        if let Some(s_id) = m.s {
            verdicts[pos(s_id)] = Some(TensorVerdict {
                id: s_id,
                class: TensorClass::Scale,
                verdict,
                detail: detail.clone(),
            });
        }
    }

    // Pass 3b: validate `hrnax-v4` / `v6` Zipf-split unembed head(s).
    let mut admitted_zipf: Option<ZipfHeadGroup> = None;
    let mut extra_zipf_bases: Vec<String> = Vec::new();
    for (base, m) in &zipf_heads {
        let resolved_su = resolve_dense_su(pack, base);
        let has_conflict_dense = dense.contains_key(base);
        let (verdict, detail) = if let Some(ref cfg_err) = config_error {
            if let Some((su_id, _)) = resolved_su {
                su_uses
                    .entry(su_id)
                    .or_default()
                    .other_error
                    .get_or_insert((RefusalCode::BadConfig, cfg_err.clone()));
            }
            (Verdict::Refused(RefusalCode::BadConfig), cfg_err.clone())
        } else if admitted_zipf.is_some() {
            extra_zipf_bases.push(base.clone());
            (
                Verdict::Refused(RefusalCode::UnexpectedTensor),
                format!("{base}: at most one Zipf unembed head is allowed"),
            )
        } else {
            match check_zipf_head(
                pack,
                base,
                m,
                resolved_su,
                validated_cfg.as_ref(),
                policy.check_values,
                has_conflict_dense,
            ) {
                Ok(g) => {
                    su_uses.entry(g.su).or_default().admitted_refs += 1;
                    let d = format!("Zipf T8={} T4={} K={}", g.t8_rows, g.t4_rows, g.in_features);
                    admitted_zipf = Some(g);
                    (Verdict::Admitted, d)
                }
                Err((code, why)) => {
                    if let Some((su_id, false)) = resolved_su {
                        let u = su_uses.entry(su_id).or_default();
                        if matches!(
                            code,
                            RefusalCode::BadSuDtype
                                | RefusalCode::BadSuShape
                                | RefusalCode::BadSuValue
                        ) {
                            u.su_error.get_or_insert((code, why.clone()));
                        } else {
                            u.other_error.get_or_insert((code, why.clone()));
                        }
                    }
                    (Verdict::Refused(code), why)
                }
            }
        };

        if let Some(id) = m.w_t8 {
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class: weight_class(pack, id),
                verdict,
                detail: detail.clone(),
            });
        }
        if let Some(id) = m.w_t4 {
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class: weight_class(pack, id),
                verdict,
                detail: detail.clone(),
            });
        }
        for id in [m.s_t8, m.s_t4].into_iter().flatten() {
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class: TensorClass::Scale,
                verdict,
                detail: detail.clone(),
            });
        }
        if let Some(id) = m.vocab_perm {
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class: TensorClass::VocabPerm,
                verdict,
                detail: detail.clone(),
            });
        }
    }

    // Pass 3c: validate `hrnax-v6` block-128 `INT8` input embedding table(s).
    let mut admitted_int8_embed: Option<Int8EmbedGroup> = None;
    let mut extra_embed_bases: Vec<String> = Vec::new();
    for (base, m) in &int8_embeds {
        let (verdict, detail) = if let Some(ref cfg_err) = config_error {
            (Verdict::Refused(RefusalCode::BadConfig), cfg_err.clone())
        } else if admitted_int8_embed.is_some() {
            extra_embed_bases.push(base.clone());
            (
                Verdict::Refused(RefusalCode::UnexpectedTensor),
                format!("{base}: at most one INT8 embed table is allowed"),
            )
        } else {
            match check_int8_embed(pack, base, m, validated_cfg.as_ref(), policy.check_values) {
                Ok(g) => {
                    let d = format!(
                        "INT8 block-{} embed V={} H={}",
                        g.block_size, g.vocab_size, g.hidden_size
                    );
                    admitted_int8_embed = Some(g);
                    (Verdict::Admitted, d)
                }
                Err((code, why)) => (Verdict::Refused(code), why),
            }
        };
        if let Some(id) = m.w {
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class: TensorClass::Int8EmbedWeight,
                verdict,
                detail: detail.clone(),
            });
        }
        if let Some(id) = m.s {
            verdicts[pos(id)] = Some(TensorVerdict {
                id,
                class: TensorClass::Int8EmbedScale,
                verdict,
                detail: detail.clone(),
            });
        }
    }

    // Pass 4: decide verdicts for every non-bank `.hrq_su` tensor (shared, own, or orphan).
    for su_id in all_su {
        debug_assert!(!bank_su.contains(&su_id));
        let (verdict, detail) = match su_uses.get(&su_id) {
            None => (
                Verdict::Refused(RefusalCode::OrphanSu),
                format!(
                    "{} is not referenced by any quantized linear",
                    pack.entry(su_id).name
                ),
            ),
            Some(u) => {
                if let Some((code, ref why)) = u.su_error {
                    (Verdict::Refused(code), why.clone())
                } else if u.admitted_refs > 0 {
                    (
                        Verdict::Admitted,
                        format!("shared by {} group(s)", u.admitted_refs),
                    )
                } else if let Some((code, ref why)) = u.other_error {
                    (Verdict::Refused(code), why.clone())
                } else {
                    (
                        Verdict::Refused(RefusalCode::OrphanSu),
                        format!("{} has no admitted consumers", pack.entry(su_id).name),
                    )
                }
            }
        };
        verdicts[pos(su_id)] = Some(TensorVerdict {
            id: su_id,
            class: TensorClass::Su,
            verdict,
            detail,
        });
    }

    // If config failed on a pack with zero quantized tensors, still mark plain tensors with BadConfig
    // so `refused_tensors > 0` matches `ok() == false`.
    let mut tensors: Vec<TensorVerdict> = verdicts
        .into_iter()
        .map(|v| v.expect("every tensor has a verdict"))
        .collect();
    if let Some(ref cfg_err) = config_error
        && banks.is_empty()
        && dense.is_empty()
        && t6_dense.is_empty()
        && int8_embeds.is_empty()
        && natives.is_empty()
        && bf16_attn.is_empty()
        && zipf_heads.is_empty()
    {
        for tv in &mut tensors {
            if tv.verdict == Verdict::Admitted {
                tv.verdict = Verdict::Refused(RefusalCode::BadConfig);
                tv.detail = cfg_err.clone();
            }
        }
    }

    // Pass 5 (`hrnax-v3` / `hrnax-v4` / `hrnax-v6`): every declared layer, head, and embed has its
    // declared tensors.
    let mut layout_errors: Vec<String> = extra_zipf_bases
        .into_iter()
        .map(|b| format!("duplicate Zipf head {b}"))
        .collect();
    layout_errors.extend(
        extra_embed_bases
            .into_iter()
            .map(|b| format!("duplicate INT8 embed {b}")),
    );
    if let Some(hc) = validated_cfg.as_ref().filter(|c| c.has_layer_tiers()) {
        let banks_at: BTreeSet<&str> = admitted_banks.iter().map(|b| b.prefix.as_str()).collect();
        let split_banks_at: BTreeSet<&str> = admitted_split_banks
            .iter()
            .map(|b| b.prefix.as_str())
            .collect();
        let native_at: BTreeSet<&str> = admitted_native.iter().map(|b| b.prefix.as_str()).collect();
        let dense_tiers: BTreeMap<&str, Tier> = admitted_dense
            .iter()
            .map(|g| (g.base.as_str(), g.tier))
            .collect();
        let bf16_at: BTreeSet<&str> = admitted_bf16.iter().map(|g| g.base.as_str()).collect();

        match hc.model_family {
            ModelFamily::Inkling2 => {
                for l in 0..hc.layers().unwrap_or(0) {
                    let p = format!("model.llm.layers.{l}");
                    let bank = format!("{p}.mlp.experts");
                    if hc.is_v6() {
                        if !split_banks_at.contains(bank.as_str()) {
                            layout_errors.push(format!(
                                "layer {l}: format_version 6 requires admitted split bank at {bank}"
                            ));
                        }
                    } else {
                        let et = hc.expert_tier(l).expect("in range");
                        let have = if et.is_native() {
                            native_at.contains(bank.as_str())
                        } else {
                            banks_at.contains(bank.as_str())
                        };
                        if !have {
                            layout_errors.push(format!(
                                "layer {l}: expert_tiers says {} but {bank} has no admitted {} bank",
                                et.name(),
                                et.name()
                            ));
                        }
                    }
                    let at = hc.attn_tier(l).expect("in range");
                    let missing: Vec<&str> = ATTN_PROJS
                        .iter()
                        .copied()
                        .filter(|proj| {
                            let key = format!("{p}.attn.{proj}");
                            match at {
                                AttnTier::T8 => dense_tiers.get(key.as_str()) != Some(&Tier::T8),
                                AttnTier::T4 => dense_tiers.get(key.as_str()) != Some(&Tier::T4),
                                AttnTier::Bf16 => !bf16_at.contains(key.as_str()),
                            }
                        })
                        .collect();
                    if !missing.is_empty() {
                        layout_errors.push(format!(
                            "layer {l}: attn_tiers says {} but {p}.attn has no admitted {} for {}",
                            at.name(),
                            at.name(),
                            missing.join(", ")
                        ));
                    }
                }
                if hc.is_v4() || hc.is_v6() {
                    match hc.head_tier {
                        HeadTier::ZipfT8T4 => {
                            if !admitted_zipf
                                .as_ref()
                                .is_some_and(|z| z.base == "model.llm.unembed")
                            {
                                layout_errors.push(
                                    "head_tier is zipf_t8_t4 but model.llm.unembed Zipf head was not admitted".into(),
                                );
                            }
                        }
                        HeadTier::T8 => {
                            if dense_tiers.get("model.llm.unembed") != Some(&Tier::T8) {
                                layout_errors.push(
                                    "head_tier is t8 but model.llm.unembed T8 dense head was not admitted"
                                        .into(),
                                );
                            }
                        }
                    }
                }
                if hc.is_v6() && hc.int8_embed && admitted_int8_embed.is_none() {
                    layout_errors.push(
                        "int8_embed is true but no INT8 embed table (weight_i8 + scales_f16) was admitted".into(),
                    );
                }
            }
            ModelFamily::Qwen4 => {
                // Detect Qwen4 layer prefix across official HF / mlx-lm / mlx-vlm dialects.
                let prefix = ["model.language_model", "model", "language_model.model"]
                    .into_iter()
                    .find(|cand| {
                        let probe = format!("{cand}.layers.0.mlp.experts");
                        split_banks_at.contains(probe.as_str())
                            || pack.find(&format!("{cand}.embed_tokens.weight")).is_some()
                            || pack
                                .find(&format!("{cand}.embed_tokens.weight_i8"))
                                .is_some()
                    })
                    .unwrap_or("model.language_model");

                for l in 0..hc.layers().unwrap_or(0) {
                    let p = format!("{prefix}.layers.{l}");
                    let bank = format!("{p}.mlp.experts");
                    if !split_banks_at.contains(bank.as_str()) {
                        layout_errors.push(format!(
                            "layer {l}: Qwen4 v6 requires admitted split expert bank at {bank}"
                        ));
                    }
                    let at = hc.attn_tier(l).expect("in range");
                    let has_proj = |key: &str| match at {
                        AttnTier::T8 => dense_tiers.get(key) == Some(&Tier::T8),
                        AttnTier::T4 => dense_tiers.get(key) == Some(&Tier::T4),
                        AttnTier::Bf16 => bf16_at.contains(key),
                    };
                    let dn_ok = QWEN4_DELTANET_PROJS
                        .iter()
                        .all(|proj| has_proj(&format!("{p}.linear_attn.{proj}")));
                    let qsa_ok = QWEN4_QSA_PROJS
                        .iter()
                        .all(|proj| has_proj(&format!("{p}.self_attn.{proj}")));
                    if !(dn_ok ^ qsa_ok) {
                        layout_errors.push(format!(
                            "layer {l}: Qwen4 attn_tiers says {} but {p} lacks complete linear_attn or self_attn projections",
                            at.name()
                        ));
                    }
                    if let Some(st) = hc.shared_expert_tier {
                        let se_ok = QWEN4_SHARED_PROJS.iter().all(|proj| {
                            let key = format!("{p}.mlp.shared_expert.{proj}");
                            match st {
                                AttnTier::T8 => dense_tiers.get(key.as_str()) == Some(&Tier::T8),
                                AttnTier::T4 => dense_tiers.get(key.as_str()) == Some(&Tier::T4),
                                AttnTier::Bf16 => pack
                                    .find(&format!("{key}.weight"))
                                    .is_some_and(|id| pack.entry(id).dtype == Some(Dtype::BF16)),
                            }
                        });
                        if !se_ok {
                            layout_errors.push(format!(
                                "layer {l}: shared_expert_tier says {} but {p}.mlp.shared_expert projections are incomplete",
                                st.name()
                            ));
                        }
                    }
                }
                let head_candidates = [
                    "lm_head",
                    "model.language_model.lm_head",
                    "language_model.lm_head",
                ];
                match hc.head_tier {
                    HeadTier::ZipfT8T4 => {
                        let ok = admitted_zipf
                            .as_ref()
                            .is_some_and(|z| head_candidates.contains(&z.base.as_str()));
                        if !ok {
                            layout_errors.push(
                                "head_tier is zipf_t8_t4 but no Qwen4 lm_head Zipf head was admitted"
                                    .into(),
                            );
                        }
                    }
                    HeadTier::T8 => {
                        let ok = head_candidates
                            .iter()
                            .any(|b| dense_tiers.get(*b) == Some(&Tier::T8));
                        if !ok {
                            layout_errors.push(
                                "head_tier is t8 but no Qwen4 lm_head T8 dense head was admitted"
                                    .into(),
                            );
                        }
                    }
                }
                if hc.int8_embed {
                    if admitted_int8_embed.is_none() {
                        layout_errors.push(
                            "int8_embed is true but no Qwen4 INT8 embed table (weight_i8 + scales_f16) was admitted".into(),
                        );
                    }
                } else if pack
                    .find(&format!("{prefix}.embed_tokens.weight"))
                    .is_none()
                {
                    layout_errors.push(format!(
                        "int8_embed is false but {prefix}.embed_tokens.weight is missing"
                    ));
                }
            }
        }
    }

    let mut summary = Summary {
        shards: pack.shards().len() as u64,
        tensors: n as u64,
        skipped_files: pack.skipped().len() as u64,
        skipped_tensors: pack.skipped().iter().map(|f| f.tensors as u64).sum(),
        dense_groups: admitted_dense.len() as u64,
        t6_dense_groups: admitted_t6_dense.len() as u64,
        expert_banks: admitted_banks.len() as u64,
        split_expert_banks: admitted_split_banks.len() as u64,
        t8_expert_banks: admitted_banks.iter().filter(|b| b.tier == Tier::T8).count() as u64,
        t4_expert_banks: admitted_banks.iter().filter(|b| b.tier == Tier::T4).count() as u64,
        nvfp4_expert_banks: admitted_native
            .iter()
            .filter(|b| b.format == NativeFormat::Nvfp4)
            .count() as u64,
        mxfp8_expert_banks: admitted_native
            .iter()
            .filter(|b| b.format == NativeFormat::Mxfp8)
            .count() as u64,
        mxfp8_wide_rows: admitted_native
            .iter()
            .map(|b| b.w13_wide_rows.count() + b.w2_wide_rows.count())
            .sum(),
        dense_bf16_groups: admitted_bf16.len() as u64,
        dense_bf16_bytes: admitted_bf16.iter().map(|g| pack.entry(g.w).len()).sum(),
        t4_attn_groups: admitted_dense
            .iter()
            .filter(|g| g.tier == Tier::T4 && parse_attn_layer_for(&g.base, model_family).is_some())
            .count() as u64,
        zipf_head: admitted_zipf.is_some(),
        zipf_head_t8_rows: admitted_zipf.as_ref().map_or(0, |z| z.t8_rows),
        int8_embed: admitted_int8_embed.is_some(),
        ..Summary::default()
    };

    for tv in &tensors {
        let bytes = pack.entry(tv.id).len();
        match tv.verdict {
            Verdict::Unknown => summary.unknown += 1,
            Verdict::Refused(_) => summary.refused_tensors += 1,
            Verdict::Admitted => {
                summary.total_bytes += bytes;
                match tv.class {
                    TensorClass::Weight(Some(Tier::T8)) => summary.t8_weight_bytes += bytes,
                    TensorClass::Weight(Some(Tier::T4)) => summary.t4_weight_bytes += bytes,
                    TensorClass::Weight(None) => unreachable!("admitted weight always has a tier"),
                    TensorClass::WeightT6 => summary.t6_weight_bytes += bytes,
                    TensorClass::Scale => summary.scale_bytes += bytes,
                    TensorClass::Su => summary.su_bytes += bytes,
                    TensorClass::VocabPerm => summary.zipf_perm_bytes += bytes,
                    TensorClass::Int8EmbedWeight | TensorClass::Int8EmbedScale => {
                        summary.int8_embed_bytes += bytes;
                    }
                    TensorClass::Plain(d) => {
                        let st: &mut PlainStat =
                            summary.plain.entry(d.name().to_string()).or_default();
                        st.count += 1;
                        st.bytes += bytes;
                        summary.plain_tensors += 1;
                        summary.plain_bytes += bytes;
                    }
                    TensorClass::Native(_, NativeRole::Codes) => {
                        summary.native_code_bytes += bytes;
                    }
                    TensorClass::Native(_, NativeRole::BlockScale) => {
                        summary.native_scale_bytes += bytes;
                    }
                    TensorClass::Native(_, NativeRole::Amax | NativeRole::Denominator) => {
                        summary.native_global_bytes += bytes;
                    }
                    TensorClass::Unknown => unreachable!("unknown tensors are never admitted"),
                }
            }
        }
    }

    Admission {
        tensors,
        dense_groups: admitted_dense,
        t6_dense_groups: admitted_t6_dense,
        expert_banks: admitted_banks,
        split_expert_banks: admitted_split_banks,
        native_banks: admitted_native,
        dense_bf16: admitted_bf16,
        zipf_head: admitted_zipf,
        int8_embed: admitted_int8_embed,
        config_error,
        layout_errors,
        summary,
    }
}
