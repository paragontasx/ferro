//! Quantization tiers, admitted tensor groups, storage classes, verdicts, and refusal codes.

use std::fmt;

use hrnax_ref::BaseExpertCodec;
use safetensors_mmap::{Dtype, Pack, TensorId};
use serde::{Deserialize, Serialize};

/// Leaf suffixes belonging to `hrnax-v1` quantized tensors.
pub const HRQ_LEAVES: [&str; 3] = ["hrq_w", "hrq_s", "hrq_su"];

/// Split a tensor name at its last dot into `(base, leaf)`. A name without a dot has no leaf.
pub fn split_name(name: &str) -> (&str, Option<&str>) {
    match name.rfind('.') {
        Some(i) => (&name[..i], Some(&name[i + 1..])),
        None => (name, None),
    }
}

/// `hrnax-v1` weight quantization tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Tier {
    /// Signed 8-bit integer (`I8`, `[..., N, K]`, `K % 128 == 0`).
    T8,
    /// Packed signed 4-bit two's complement (`U8`, `[..., N, K/2]`, `K % 128 == 0`,
    /// low nibble = even `k`, high nibble = odd `k`).
    T4,
}

impl Tier {
    /// Expected safetensors weight dtype for this tier.
    pub fn weight_dtype(self) -> Dtype {
        match self {
            Tier::T8 => Dtype::I8,
            Tier::T4 => Dtype::U8,
        }
    }

    /// Infer tier from a safetensors weight dtype (`I8` -> `T8`, `U8` -> `T4`).
    pub fn from_weight_dtype(dtype: Dtype) -> Option<Self> {
        match dtype {
            Dtype::I8 => Some(Tier::T8),
            Dtype::U8 => Some(Tier::T4),
            _ => None,
        }
    }

    /// Bytes stored per row of logical input width `k` (must be even for `T4`).
    pub fn row_bytes(self, k: u32) -> u64 {
        match self {
            Tier::T8 => u64::from(k),
            Tier::T4 => u64::from(k) / 2,
        }
    }

    /// Logical input width `K` from stored last dimension.
    pub fn logical_k(self, stored_k: u64) -> Option<u64> {
        match self {
            Tier::T8 => Some(stored_k),
            Tier::T4 => stored_k.checked_mul(2),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Tier::T8 => "T8",
            Tier::T4 => "T4",
        }
    }
}

impl fmt::Display for Tier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One admitted dense quantized linear `<base>` (`in_features -> out_features`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseGroup {
    pub base: String,
    pub tier: Tier,
    pub in_features: u32,
    pub out_features: u32,
    /// `<base>.hrq_w` (`I8 [N, K]` for `T8`, `U8 [N, K/2]` for `T4`).
    pub w: TensorId,
    /// `<base>.hrq_s` (`F16 [N]`).
    pub s: TensorId,
    /// Resolved input rotation scale `F16 [K]` (either `<base>.hrq_su` or shared group `su`).
    pub su: TensorId,
    /// True when `su` comes from a shared group tensor (e.g. `...attn.in.hrq_su`, `q_in`, `k_in`, `v_in`).
    pub shared_su: bool,
}

/// One admitted stacked routed-expert bank `<prefix>` (`gate_up` + `down` across `experts`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertBankGroup {
    /// Bank prefix (e.g. `model.llm.layers.0.mlp.experts`).
    pub prefix: String,
    pub tier: Tier,
    pub codec: BaseExpertCodec,
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    /// `<prefix>.gate_up.hrq_w` (`[E, 2*inter, hidden]` `I8` or `[E, 2*inter, hidden/2]` `U8`).
    pub gate_up_w: TensorId,
    /// `<prefix>.gate_up.hrq_s` (`F16 [E, 2*inter]`).
    pub gate_up_s: TensorId,
    /// `<prefix>.gate_up.hrq_su` (`F16 [hidden]`, shared across all `E` experts).
    pub gate_up_su: TensorId,
    /// `<prefix>.down.hrq_w` (`[E, hidden, inter]` `I8` or `[E, hidden, inter/2]` `U8`).
    pub down_w: TensorId,
    /// `<prefix>.down.hrq_s` (`F16 [E, hidden]`).
    pub down_s: TensorId,
    /// `<prefix>.down.hrq_su` (`F16 [E, inter]`, per-expert).
    pub down_su: TensorId,
}

impl ExpertBankGroup {
    /// All six member tensor IDs of this expert bank.
    pub fn members(&self) -> [TensorId; 6] {
        [
            self.gate_up_w,
            self.gate_up_s,
            self.gate_up_su,
            self.down_w,
            self.down_s,
            self.down_su,
        ]
    }
}

/// Release pass-through expert format (`hrnax-v3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NativeFormat {
    /// E2M1 codes (`U8`, two per byte, low nibble = even `k`) x E4M3 scale per 16 `k` x
    /// per-expert `g[e] = amax[e] / denom` (one IEEE f32 division).
    Nvfp4,
    /// E4M3 codes (`F8_E4M3`) x E8M0 scale per 32 `k` (`U8`, value `2^(e - 127)`).
    Mxfp8,
}

impl NativeFormat {
    pub fn name(self) -> &'static str {
        match self {
            NativeFormat::Nvfp4 => "NVFP4",
            NativeFormat::Mxfp8 => "MXFP8",
        }
    }

    /// Weights per block scale.
    pub fn block(self) -> u64 {
        match self {
            NativeFormat::Nvfp4 => 16,
            NativeFormat::Mxfp8 => 32,
        }
    }
}

impl fmt::Display for NativeFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Role of one tensor in a native expert bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NativeRole {
    /// `*_weight`: the codes.
    Codes,
    /// `*_weight_scale`: E4M3 (NVFP4) or E8M0 (MXFP8) block scales.
    BlockScale,
    /// `*_weight_amax`: `F32 [E]` (NVFP4 only).
    Amax,
    /// `*_weight_outer_scale_denominator`: `F32 [1]` (NVFP4 only).
    Denominator,
}

/// Rows of a stacked `[E, N, K]` matrix (row index `e * N + n`) flagged by a value check.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowSet {
    rows: u64,
    count: u64,
    bits: Vec<u64>,
}

impl RowSet {
    /// Empty set over `rows` rows.
    pub fn new(rows: u64) -> Self {
        Self {
            rows,
            count: 0,
            bits: vec![0; rows.div_ceil(64) as usize],
        }
    }

    pub fn insert(&mut self, row: u64) {
        let (w, b) = ((row / 64) as usize, row % 64);
        if self.bits[w] & (1 << b) == 0 {
            self.bits[w] |= 1 << b;
            self.count += 1;
        }
    }

    pub fn contains(&self, row: u64) -> bool {
        row < self.rows && self.bits[(row / 64) as usize] & (1 << (row % 64)) != 0
    }

    /// Number of flagged rows.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Total rows covered.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Flagged row indices in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        (0..self.rows).filter(|&r| self.contains(r))
    }
}

/// One admitted native (release pass-through) expert bank `<prefix>` (`hrnax-v3`).
///
/// `w13` is `[E, 2*inter, hidden]` logically (rows even = gate, odd = up); `w2` is
/// `[E, hidden, inter]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeBankGroup {
    /// Bank prefix (e.g. `model.llm.layers.0.mlp.experts`).
    pub prefix: String,
    pub format: NativeFormat,
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub w13: TensorId,
    pub w13_scale: TensorId,
    pub w2: TensorId,
    pub w2_scale: TensorId,
    /// NVFP4 only: `w13_weight_amax` / `w13_weight_outer_scale_denominator`.
    pub w13_amax: Option<TensorId>,
    pub w13_denom: Option<TensorId>,
    /// NVFP4 only: `w2_weight_amax` / `w2_weight_outer_scale_denominator`.
    pub w2_amax: Option<TensorId>,
    pub w2_denom: Option<TensorId>,
    /// True when admission read the values (scales, amax, NaN codes).
    pub values_checked: bool,
    /// MXFP8 only, when `values_checked`: `w13` rows whose E8M0 block exponents span more than
    /// [`MXFP8_HALF_TILE_MAX_SPAN`] (the half prefill tile is not exact there; use the bfloat tile).
    pub w13_wide_rows: RowSet,
    /// Same for `w2`.
    pub w2_wide_rows: RowSet,
}

/// Largest per-row E8M0 exponent span (max - min) for which the MXFP8 half prefill tile is exact
/// (Gate N0, `docs/HRNAX-N0-gate.md`).
pub const MXFP8_HALF_TILE_MAX_SPAN: u8 = 15;
/// Smallest and largest E8M0 byte the Gate N0 kernels handle (`10 <= e <= 246`).
pub const E8M0_MIN: u8 = 10;
pub const E8M0_MAX: u8 = 246;

fn f32_at(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("4 bytes"))
}

impl NativeBankGroup {
    /// All member tensor IDs (4 for MXFP8, 8 for NVFP4).
    pub fn members(&self) -> Vec<TensorId> {
        [
            Some(self.w13),
            Some(self.w13_scale),
            self.w13_amax,
            self.w13_denom,
            Some(self.w2),
            Some(self.w2_scale),
            self.w2_amax,
            self.w2_denom,
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// NVFP4 per-expert global scales `g[e] = amax[e] / denom` (one IEEE f32 division each) for
    /// `(w13, w2)`. `None` for MXFP8.
    pub fn global_scales(&self, pack: &Pack) -> Option<(Vec<f32>, Vec<f32>)> {
        let g = |amax: TensorId, denom: TensorId| -> Vec<f32> {
            let d = f32_at(pack.bytes(denom), 0);
            let a = pack.bytes(amax);
            (0..a.len() / 4).map(|i| f32_at(a, i) / d).collect()
        };
        Some((
            g(self.w13_amax?, self.w13_denom?),
            g(self.w2_amax?, self.w2_denom?),
        ))
    }
}

/// One admitted unrotated `BF16` dense linear `<base>.weight` (`hrnax-v3` `attn_tiers = bf16`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseBf16Group {
    pub base: String,
    pub in_features: u32,
    pub out_features: u32,
    /// `<base>.weight` (`BF16 [N, K]`).
    pub w: TensorId,
}

/// Admitted `hrnax-v4` frequency-sorted Zipf unembed head `<base>` (`model.llm.unembed`):
/// top `t8_rows` hot tokens in `T8` (`I8 [t8_rows, hidden]`), remaining `t4_rows` cold tokens in
/// `T4` (`U8 [t4_rows, hidden/2]`), shared pre-rotation `hrq_su` (`F16 [hidden]`), and canonical
/// bijection `hrq_vocab_perm` (`U32 [vocab_size]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZipfHeadGroup {
    pub base: String,
    pub in_features: u32,
    pub vocab_size: u32,
    pub t8_rows: u32,
    pub t4_rows: u32,
    pub tail_codec: BaseExpertCodec,
    pub w_t8: TensorId,
    pub s_t8: TensorId,
    pub w_t4: TensorId,
    pub s_t4: TensorId,
    pub su: TensorId,
    pub vocab_perm: TensorId,
}

impl ZipfHeadGroup {
    /// All six member tensor IDs of this Zipf head group.
    pub fn members(&self) -> [TensorId; 6] {
        [
            self.w_t8,
            self.s_t8,
            self.w_t4,
            self.s_t4,
            self.su,
            self.vocab_perm,
        ]
    }
}

/// One admitted `hrnax-v6` `T6` (`4*q_hi(i4) + q_lo(u2)`) dense quantized linear `<base>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct T6DenseGroup {
    pub base: String,
    pub in_features: u32,
    pub out_features: u32,
    /// `<base>.hrq_w_hi` (`U8 [N, K/2]`, signed 4-bit `q_hi in [-8..7]`, `pack_i4_le`).
    pub w_hi: TensorId,
    /// `<base>.hrq_w_lo` (`U8 [N, K/4]`, unsigned 2-bit `q_lo in [0..3]`, `pack_u2_le`).
    pub w_lo: TensorId,
    /// `<base>.hrq_s` (`F16 [N]`).
    pub s: TensorId,
    /// Resolved input rotation scale `F16 [K]` (own or shared group `su`).
    pub su: TensorId,
    pub shared_su: bool,
}

/// One projection (`gate_up` or `down`) inside a contiguous `hrnax-v6` split expert bank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitProjSlice {
    /// `[n8, n6, n4, n3]` contiguous expert counts (`[0..n8)` = `T8`, `[n8..n8+n6)` = `T6`,
    /// `[n8+n6..n8+n6+n4)` = `t4_codec`, rest = `t3_codec`).
    pub counts: [u32; 4],
    /// `I8 [n8, N, K]`, present iff `counts[0] > 0`.
    pub w_t8: Option<TensorId>,
    /// `U8 [n6, N, K/2]`, present iff `counts[1] > 0`.
    pub w_t6_hi: Option<TensorId>,
    /// `U8 [n6, N, K/4]`, present iff `counts[1] > 0`.
    pub w_t6_lo: Option<TensorId>,
    /// `U8 [n4, N, row_bytes(K)]`, present iff `counts[2] > 0`.
    pub w_t4: Option<TensorId>,
    /// `U8 [n3, N, t3_row_bytes(K)]`, present iff `counts[3] > 0`.
    pub w_t3: Option<TensorId>,
    /// Codec for the `[n8+n6..n8+n6+n4)` experts (`T4`, `Dl1_4b`, `Dl1_3b`, `Dl1_2b`).
    pub t4_codec: BaseExpertCodec,
    /// Optional 4th-tier codec for `[n8+n6+n4..E)` experts (`Dl1_3b`, `Dl1_2b`).
    pub t3_codec: Option<BaseExpertCodec>,
    /// `F16 [E, N]` contiguous per-row scales across all `E = n8 + n6 + n4 + n3` permuted experts.
    pub s: TensorId,
    /// `F16 [K]` (shared for `gate_up`) or `F16 [E, K]` (per-expert for `down`).
    pub su: TensorId,
}

impl SplitProjSlice {
    pub fn members(&self) -> Vec<TensorId> {
        [
            self.w_t8,
            self.w_t6_hi,
            self.w_t6_lo,
            self.w_t4,
            self.w_t3,
            Some(self.s),
            Some(self.su),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// One admitted `hrnax-v6` contiguous per-expert mixed-precision (`split_t8_t6_t4`) routed-expert
/// bank `<prefix>` (`gate_up` + `down`, zero runtime indirection).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitExpertBankGroup {
    pub prefix: String,
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub gate_up: SplitProjSlice,
    pub down: SplitProjSlice,
}

impl SplitExpertBankGroup {
    pub fn members(&self) -> Vec<TensorId> {
        let mut out = self.gate_up.members();
        out.extend(self.down.members());
        out
    }
}

/// Admitted `hrnax-v6` non-rotated block-128 symmetric mid-riser `INT8` input embedding table
/// (`<base>.weight_i8` `I8 [V, H]` + `<base>.scales_f16` `F16 [V, H/128]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Int8EmbedGroup {
    pub base: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub block_size: u32,
    pub w: TensorId,
    pub s: TensorId,
}

impl Int8EmbedGroup {
    pub fn members(&self) -> [TensorId; 2] {
        [self.w, self.s]
    }
}

/// Storage class assigned to each tensor during admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorClass {
    /// Quantized weight matrix (`*.hrq_w`, `*.hrq_w_t8`, `*.hrq_w_t4`) of a given tier (`None` if dtype was invalid).
    Weight(Option<Tier>),
    /// `hrnax-v6` `T6` (`4b+2b`) weight buffer (`*.hrq_w_hi`, `*.hrq_w_lo`, `*.hrq_w_t6_hi`, `*.hrq_w_t6_lo`).
    WeightT6,
    /// Per-row scale vector/matrix (`*.hrq_s`, `*.hrq_s_t8`, `*.hrq_s_t4`).
    Scale,
    /// Pre-rotation input scale/sign vector (`*.hrq_su`).
    Su,
    /// `hrnax-v4`/`v6` Zipf unembed canonical vocab permutation (`*.hrq_vocab_perm`, `U32 [V]`).
    VocabPerm,
    /// `hrnax-v6` block-128 `INT8` input embedding weights (`*.weight_i8`, `I8 [V, H]`).
    Int8EmbedWeight,
    /// `hrnax-v6` block-128 `INT8` input embedding scales (`*.scales_f16`, `F16 [V, H/128]`).
    Int8EmbedScale,
    /// Plain floating-point tensor (`BF16`, `F16`, `F32`, or refused non-hrq dtype). `hrnax-v3`
    /// `BF16` attention weights are plain too (also listed in `Admission::dense_bf16`).
    Plain(Dtype),
    /// Member of a native (release pass-through) expert bank (`hrnax-v3`).
    Native(NativeFormat, NativeRole),
    /// Unrecognized safetensors dtype string.
    Unknown,
}

impl TensorClass {
    pub fn name(self) -> &'static str {
        match self {
            TensorClass::Weight(Some(Tier::T8)) => "hrq-w-t8",
            TensorClass::Weight(Some(Tier::T4)) => "hrq-w-t4",
            TensorClass::Weight(None) => "hrq-w",
            TensorClass::WeightT6 => "hrq-w-t6",
            TensorClass::Scale => "hrq-s",
            TensorClass::Su => "hrq-su",
            TensorClass::VocabPerm => "hrq-vocab-perm",
            TensorClass::Int8EmbedWeight => "embed-i8",
            TensorClass::Int8EmbedScale => "embed-s",
            TensorClass::Plain(_) => "plain",
            TensorClass::Native(NativeFormat::Nvfp4, NativeRole::Codes) => "nvfp4-codes",
            TensorClass::Native(NativeFormat::Nvfp4, NativeRole::BlockScale) => "nvfp4-scale",
            TensorClass::Native(NativeFormat::Nvfp4, NativeRole::Amax) => "nvfp4-amax",
            TensorClass::Native(NativeFormat::Nvfp4, NativeRole::Denominator) => "nvfp4-denom",
            TensorClass::Native(NativeFormat::Mxfp8, NativeRole::Codes) => "mxfp8-codes",
            TensorClass::Native(NativeFormat::Mxfp8, NativeRole::BlockScale) => "mxfp8-scale",
            TensorClass::Native(NativeFormat::Mxfp8, _) => "mxfp8-other",
            TensorClass::Unknown => "unknown",
        }
    }
}

impl fmt::Display for TensorClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Strict refusal reason for an invalid tensor, group, or config.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefusalCode {
    BadWeightDtype,
    BadScaleDtype,
    BadSuDtype,
    BadWeightShape,
    BadScaleShape,
    BadSuShape,
    UnalignedK,
    MissingSibling,
    OrphanSu,
    MixedBankTier,
    UnsupportedPlainDtype,
    BadConfig,
    /// An `hrq_s` scale that is NaN, infinite, zero or negative.
    BadScaleValue,
    /// An `hrq_su` value that is NaN, infinite or zero.
    BadSuValue,
    /// A native bank value outside the kernels' contract (NaN E4M3 byte, E8M0 out of range,
    /// non-finite or non-positive `amax` / denominator / `g`).
    BadNativeValue,
    /// A tensor name under a native expert bank prefix that the format does not define.
    UnexpectedTensor,
    /// `hrq_vocab_perm` has non-U32 dtype, bad shape, or is not a bijection over `0..vocab_size`.
    BadPermValue,
}

impl RefusalCode {
    pub fn name(self) -> &'static str {
        match self {
            RefusalCode::BadWeightDtype => "BadWeightDtype",
            RefusalCode::BadScaleDtype => "BadScaleDtype",
            RefusalCode::BadSuDtype => "BadSuDtype",
            RefusalCode::BadWeightShape => "BadWeightShape",
            RefusalCode::BadScaleShape => "BadScaleShape",
            RefusalCode::BadSuShape => "BadSuShape",
            RefusalCode::UnalignedK => "UnalignedK",
            RefusalCode::MissingSibling => "MissingSibling",
            RefusalCode::OrphanSu => "OrphanSu",
            RefusalCode::MixedBankTier => "MixedBankTier",
            RefusalCode::UnsupportedPlainDtype => "UnsupportedPlainDtype",
            RefusalCode::BadConfig => "BadConfig",
            RefusalCode::BadScaleValue => "BadScaleValue",
            RefusalCode::BadSuValue => "BadSuValue",
            RefusalCode::BadNativeValue => "BadNativeValue",
            RefusalCode::UnexpectedTensor => "UnexpectedTensor",
            RefusalCode::BadPermValue => "BadPermValue",
        }
    }
}

impl fmt::Display for RefusalCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Verdict on one tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Admitted,
    Refused(RefusalCode),
    Unknown,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Admitted => "admitted",
            Verdict::Refused(_) => "refused",
            Verdict::Unknown => "unknown",
        }
    }
}

/// Per-tensor classification, verdict, and diagnostic detail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorVerdict {
    pub id: TensorId,
    pub class: TensorClass,
    pub verdict: Verdict,
    pub detail: String,
}
