//! Public API types for `hrnax-kernels`: [`Phase`], [`HwClass`], [`KernelOpts`],
//! [`HrnaxDenseLinear`], [`HrnaxExpertBank`], [`RotatedInput`], [`HrnaxRouted`], and [`HrnaxKernels`].

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

use gpu_rt::{Backend, BufKind, Elem, PipeCache, ScratchPool, ScratchStats, View};
use hrnax_format::{BaseExpertCodec, Tier};

use crate::error::{KernelError, Result};

/// Maximum input width supported by single-threadgroup `rms_hfull` / `hfull_only` / `mid_softcap_hfull`
/// (32 simdgroups * 128 elements = 4096; threadgroup buffer = 16 KiB).
pub const MAX_ROTATION_K: u32 = 4096;

/// Execution phase controlling kernel family selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Single-token decode and speculative draft verify (strict 0-ULP row invariance).
    Decode,
    /// Prompt prefill chunks (NAX `matmul2d` GEMM on M5+, SIMD fallback on older GPUs).
    Prefill,
}

/// Hardware execution class probed at startup or forced via `KernelOpts` / `HIVE_HRNAX_HW`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HwClass {
    /// Apple M5+ Metal 4 matrix units (`mpp::tensor_ops::matmul2d`).
    Nax,
    /// Vectorized SIMD fallback (no `matmul2d`).
    Simd,
}

impl HwClass {
    pub fn name(self) -> &'static str {
        match self {
            HwClass::Nax => "nax",
            HwClass::Simd => "simd",
        }
    }
}

/// Opt-in Tier-2 block-scaled INT8-activation NAX prefill mode for routed MoE (`SplitT8T6T4`) only.
///
/// Leaves the entire dense trunk (`DeltaNet`, `QSA`, `HC`, `shared_expert`, `router`, `PLE`,
/// `lm_head`) 100% untouched in native BF16/float, and keeps register-fused `gumid` + `F16 dn_sorted`.
/// Configured via `FERRO_PREFILL_MOE_I8=b256|b128|b256_dn128|b256_dnf16|b128_dnf16|row` (default `Off`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PrefillMoeI8Mode {
    /// Default: exact F16-activation NAX MoE prefill (Tier-1 `gumid` + `F16 dn_sorted`).
    #[default]
    Off = 0,
    /// Per-256-element block-scaled INT8 activations for both `gate_up` and `down`.
    B256 = 1,
    /// Per-128-element block-scaled INT8 activations for both `gate_up` and `down`.
    B128 = 2,
    /// Hybrid: `B256` on `gate_up`, finer `B128` on post-SiLU `down`.
    B256Dn128 = 3,
    /// Hybrid: `B256` on `gate_up`, exact `F16` activations on post-SiLU `down`.
    B256DnF16 = 4,
    /// Hybrid: `B128` on `gate_up`, exact `F16` activations on post-SiLU `down`.
    B128DnF16 = 5,
    /// Per-row (`1` scale per row) INT8 activations for both `gate_up` and `down`.
    Row = 6,
}

impl PrefillMoeI8Mode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" | "none" => Some(Self::Off),
            "b256" | "256" => Some(Self::B256),
            "b128" | "128" => Some(Self::B128),
            "b256_dn128" | "b256-dn128" => Some(Self::B256Dn128),
            "b256_dnf16" | "b256-dnf16" => Some(Self::B256DnF16),
            "b128_dnf16" | "b128-dnf16" => Some(Self::B128DnF16),
            "row" | "per_row" | "per-row" => Some(Self::Row),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::B256 => "b256",
            Self::B128 => "b128",
            Self::B256Dn128 => "b256_dn128",
            Self::B256DnF16 => "b256_dnf16",
            Self::B128DnF16 => "b128_dnf16",
            Self::Row => "row",
        }
    }

    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::B256,
            2 => Self::B128,
            3 => Self::B256Dn128,
            4 => Self::B256DnF16,
            5 => Self::B128DnF16,
            6 => Self::Row,
            _ => Self::Off,
        }
    }

    /// Block size (`256`, `128`, or `0` = full row) for `gate_up` (`K = hidden`), or `None` when `Off`.
    pub const fn gate_up_blk(self, k_dim: u32) -> Option<u32> {
        let raw = match self {
            Self::Off => return None,
            Self::B256 | Self::B256Dn128 | Self::B256DnF16 => 256,
            Self::B128 | Self::B128DnF16 => 128,
            Self::Row => 0,
        };
        if raw == 256 && !k_dim.is_multiple_of(256) {
            Some(128)
        } else {
            Some(raw)
        }
    }

    /// Block size (`256`, `128`, or `0` = full row) for `down` (`K = inter`), or `None` for exact F16.
    pub const fn down_blk(self, k_dim: u32) -> Option<u32> {
        let raw = match self {
            Self::Off | Self::B256DnF16 | Self::B128DnF16 => return None,
            Self::B256 => 256,
            Self::B128 | Self::B256Dn128 => 128,
            Self::Row => 0,
        };
        if raw == 256 && !k_dim.is_multiple_of(256) {
            Some(128)
        } else {
            Some(raw)
        }
    }
}

/// Options for [`HrnaxKernels::new`].
#[derive(Clone, Copy, Debug, Default)]
pub struct KernelOpts {
    /// Override hardware class detection (also `HIVE_HRNAX_HW=simd|nax`).
    pub force_class: Option<HwClass>,
}

/// One dense `hrnax-v1` linear layer on device (`T8` or `T4`).
pub struct HrnaxDenseLinear<B: Backend> {
    /// Raw weight bytes (`Elem::U8`): `N * K` bytes for `T8` (signed `int8_t`),
    /// `N * (K / 2)` bytes for `T4` (packed `int4b_format`).
    pub w: View<B>,
    /// Per-row scale (`Elem::F16`, length `N`).
    pub s: View<B>,
    /// Pre-rotation input scale/sign vector (`Elem::F16`, length `K`).
    /// May be cloned across projections that share a group `su`.
    pub su: View<B>,
    pub in_features: u32,
    pub out_features: u32,
    pub tier: Tier,
}

impl<B: Backend> HrnaxDenseLinear<B> {
    /// Validate alignment, non-zero dimensions, and exact view element types/lengths.
    pub fn check(&self) -> Result<()> {
        check_k_128("in_features", self.in_features)?;
        if self.out_features == 0 {
            return Err(KernelError::Shape("out_features must be > 0".into()));
        }
        let n = u64::from(self.out_features);
        let k = u64::from(self.in_features);
        let w_bytes = n * self.tier.row_bytes(self.in_features);
        check_view("w", &self.w, Elem::U8, w_bytes)?;
        check_view("s", &self.s, Elem::F16, n)?;
        check_view("su", &self.su, Elem::F16, k)
    }
}

/// `hrnax-v4` Zipf-split output unembed head (`HeadTier::ZipfT8T4`): top `t8_rows` in `T8`
/// (`I8`), remaining `t4_rows` in `T4` (`U8`), shared `su` (`F16`), and canonical permutation
/// `vocab_perm` (`U32`).
pub struct HrnaxZipfHead<B: Backend> {
    pub w_t8: View<B>,
    pub s_t8: View<B>,
    pub w_t4: View<B>,
    pub s_t4: View<B>,
    pub su: View<B>,
    pub vocab_perm: View<B>,
    pub in_features: u32,
    pub vocab_size: u32,
    pub t8_rows: u32,
    pub t4_rows: u32,
    pub tail_codec: BaseExpertCodec,
}

impl<B: Backend> HrnaxZipfHead<B> {
    /// Validate alignment, dimensions, and exact view element types/lengths.
    pub fn check(&self) -> Result<()> {
        if !matches!(
            self.tail_codec,
            BaseExpertCodec::T4 | BaseExpertCodec::Dl1_4b | BaseExpertCodec::Dl1_4bT12
        ) {
            return Err(KernelError::Shape(format!(
                "zipf head tail_codec '{}' unsupported (only t4, dl1_4b, or dl1_4b_t12)",
                self.tail_codec.name()
            )));
        }
        if matches!(
            self.tail_codec,
            BaseExpertCodec::Dl1_4b | BaseExpertCodec::Dl1_4bT12
        ) {
            check_k_256("in_features", self.in_features)?;
        } else {
            check_k_128("in_features", self.in_features)?;
        }
        if self.t8_rows == 0 || !self.t8_rows.is_multiple_of(128) || self.t4_rows == 0 {
            return Err(KernelError::Shape(format!(
                "zipf head requires t8_rows % 128 == 0 (>0) and t4_rows > 0 (got {}/{})",
                self.t8_rows, self.t4_rows
            )));
        }
        if self.t8_rows.checked_add(self.t4_rows) != Some(self.vocab_size) {
            return Err(KernelError::Shape(format!(
                "zipf head vocab_size {} != t8_rows {} + t4_rows {}",
                self.vocab_size, self.t8_rows, self.t4_rows
            )));
        }
        let k = u64::from(self.in_features);
        let n8 = u64::from(self.t8_rows);
        let n4 = u64::from(self.t4_rows);
        check_view("w_t8", &self.w_t8, Elem::U8, n8 * k)?;
        check_view("s_t8", &self.s_t8, Elem::F16, n8)?;
        check_view("w_t4", &self.w_t4, Elem::U8, n4 * (k / 2))?;
        check_view("s_t4", &self.s_t4, Elem::F16, n4)?;
        check_view("su", &self.su, Elem::F16, k)?;
        check_view(
            "vocab_perm",
            &self.vocab_perm,
            Elem::U32,
            u64::from(self.vocab_size),
        )
    }

    /// Resident weight/perm bytes of the Zipf head.
    pub fn device_bytes(&self) -> u64 {
        self.w_t8.bytes()
            + self.s_t8.bytes()
            + self.w_t4.bytes()
            + self.s_t4.bytes()
            + self.su.bytes()
            + self.vocab_perm.bytes()
    }
}

/// One stacked routed-expert bank on device (`T4` / `Dl1_4b` for Candidate A or `T8` for Candidate B layers).
pub struct HrnaxExpertBank<B: Backend> {
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub tier: Tier,
    pub codec: BaseExpertCodec,
    pub dl1_lut: Option<View<B>>,
    /// `Elem::U8`, `E * (2 * inter) * codec.row_bytes(hidden)` (even rows = gate, odd rows = up).
    pub gate_up_w: View<B>,
    /// `Elem::F16`, `E * (2 * inter)`.
    pub gate_up_s: View<B>,
    /// `Elem::F16`, `hidden` (shared across all experts).
    pub gate_up_su: View<B>,
    /// `Elem::U8`, `E * hidden * tier.row_bytes(inter)`.
    pub down_w: View<B>,
    /// `Elem::F16`, `E * hidden`.
    pub down_s: View<B>,
    /// `Elem::F16`, `E * inter` (per-expert).
    pub down_su: View<B>,
}

impl<B: Backend> HrnaxExpertBank<B> {
    /// Validate geometry and all six stacked views.
    pub fn check(&self) -> Result<()> {
        if self.experts == 0 {
            return Err(KernelError::Shape("expert bank has zero experts".into()));
        }
        if self.codec.is_dl1() {
            if self.tier != Tier::T4 {
                return Err(KernelError::Shape(format!(
                    "expert bank codec '{}' requires Tier::T4",
                    self.codec.name()
                )));
            }
            check_k_256("hidden", self.hidden)?;
            check_k_256("inter", self.inter)?;
        } else {
            check_k_128("hidden", self.hidden)?;
            check_k_128("inter", self.inter)?;
        }
        if let Some(ref lut) = self.dl1_lut {
            check_view("dl1_lut", lut, Elem::U8, 8192)?;
        }
        let e = u64::from(self.experts);
        let h = u64::from(self.hidden);
        let i = u64::from(self.inter);
        let gu_row_bytes = if self.codec.is_dl1() {
            self.codec.row_bytes(h)
        } else {
            self.tier.row_bytes(self.hidden)
        };
        let dn_row_bytes = if self.codec.is_dl1() {
            self.codec.row_bytes(i)
        } else {
            self.tier.row_bytes(self.inter)
        };
        check_view(
            "gate_up_w",
            &self.gate_up_w,
            Elem::U8,
            e * (2 * i) * gu_row_bytes,
        )?;
        check_view("gate_up_s", &self.gate_up_s, Elem::F16, e * (2 * i))?;
        check_view("gate_up_su", &self.gate_up_su, Elem::F16, h)?;
        check_view("down_w", &self.down_w, Elem::U8, e * h * dn_row_bytes)?;
        check_view("down_s", &self.down_s, Elem::F16, e * h)?;
        check_view("down_su", &self.down_su, Elem::F16, e * i)
    }
}

/// One dense `hrnax-v6` `T6` (`q6 = 4*q_hi(i4) + q_lo(u2)`) linear layer on device.
pub struct HrnaxT6DenseLinear<B: Backend> {
    /// High 4 bits (`Elem::U8`, `N * (K / 2)` packed signed `i4` via `pack_i4_le`).
    pub w_hi: View<B>,
    /// Low 2 bits (`Elem::U8`, `N * (K / 4)` packed unsigned `u2` via `pack_u2_le`).
    pub w_lo: View<B>,
    /// Per-row scale (`Elem::F16`, length `N`).
    pub s: View<B>,
    /// Pre-rotation input scale/sign vector (`Elem::F16`, length `K`).
    pub su: View<B>,
    pub in_features: u32,
    pub out_features: u32,
}

impl<B: Backend> HrnaxT6DenseLinear<B> {
    /// Validate alignment, non-zero dimensions, and exact view element types/lengths.
    pub fn check(&self) -> Result<()> {
        check_k_128("in_features", self.in_features)?;
        if self.out_features == 0 {
            return Err(KernelError::Shape("out_features must be > 0".into()));
        }
        let n = u64::from(self.out_features);
        let k = u64::from(self.in_features);
        check_view("w_hi", &self.w_hi, Elem::U8, n * (k / 2))?;
        check_view("w_lo", &self.w_lo, Elem::U8, n * (k / 4))?;
        check_view("s", &self.s, Elem::F16, n)?;
        check_view("su", &self.su, Elem::F16, k)
    }

    /// Total resident device bytes of this `T6` dense linear projection.
    pub fn device_bytes(&self) -> u64 {
        self.w_hi.bytes() + self.w_lo.bytes() + self.s.bytes() + self.su.bytes()
    }
}

/// One contiguous up-to-4-tier (`[0..n8) = T8`, `[n8..n8+n6) = T6`,
/// `[n8+n6..n8+n6+n4) = t4_codec`, `[n8+n6+n4..E) = t3_codec`) projection slice
/// inside an [`HrnaxSplitExpertBank`]. Allows `gate_up` and `down` to carry independent tier splits.
pub struct HrnaxSplitProj<B: Backend> {
    /// `[n8, n6, n4, n3]` contiguous expert counts (`n8 + n6 + n4 + n3 == experts`).
    pub counts: [u32; 4],
    /// Present iff `counts[0] > 0`: `Elem::U8`, `n8 * out_features * in_features`.
    pub w_t8: Option<View<B>>,
    /// Present iff `counts[1] > 0`: `Elem::U8`, `n6 * out_features * (in_features / 2)`.
    pub w_t6_hi: Option<View<B>>,
    /// Present iff `counts[1] > 0`: `Elem::U8`, `n6 * out_features * (in_features / 4)`.
    pub w_t6_lo: Option<View<B>>,
    /// Present iff `counts[2] > 0`: `Elem::U8`, `n4 * out_features * t4_codec.row_bytes(in_features)`.
    pub w_t4: Option<View<B>>,
    /// Present iff `counts[3] > 0`: `Elem::U8`, `n3 * out_features * t3_codec.row_bytes(in_features)`.
    pub w_t3: Option<View<B>>,
    /// Codec for the `[n8+n6..n8+n6+n4)` experts (`T4`, `Dl1_4b`, `Dl1_3b`, `Dl1_2b`).
    pub t4_codec: BaseExpertCodec,
    /// Optional 4th-tier codec for `[n8+n6+n4..E)` experts (`Dl1_3b`, `Dl1_2b`).
    pub t3_codec: Option<BaseExpertCodec>,
    /// Per-row scale across all `E` experts (`Elem::F16`, `E * out_features`).
    pub s: View<B>,
}

impl<B: Backend> HrnaxSplitProj<B> {
    /// Validate tier counts and every optional/required buffer against `(experts, in_features, out_features)`.
    pub fn check(&self, experts: u32, in_features: u32, out_features: u32) -> Result<()> {
        let [n8, n6, n4, n3] = self.counts;
        let sum = u64::from(n8) + u64::from(n6) + u64::from(n4) + u64::from(n3);
        if sum != u64::from(experts) {
            return Err(KernelError::Shape(format!(
                "split proj counts [{n8}, {n6}, {n4}, {n3}] sum to {sum} != experts {experts}"
            )));
        }
        let n = u64::from(out_features);
        let k = u64::from(in_features);
        if n4 > 0 && !k.is_multiple_of(self.t4_codec.k_alignment()) {
            return Err(KernelError::Shape(format!(
                "split proj in_features={in_features} must align to {} for t4_codec {}",
                self.t4_codec.k_alignment(),
                self.t4_codec.name()
            )));
        }
        if let Some(c3) = self.t3_codec
            && !c3.is_sub4_dl1()
        {
            return Err(KernelError::Shape(format!(
                "split proj t3_codec `{}` must be sub-4-bit Direct-L1",
                c3.name()
            )));
        }
        match (n8 > 0, &self.w_t8) {
            (true, Some(v)) => check_view("w_t8", v, Elem::U8, u64::from(n8) * n * k)?,
            (false, None) => {}
            _ => {
                return Err(KernelError::Shape(format!(
                    "split proj w_t8 presence mismatch for n8={n8}"
                )));
            }
        }
        match (n6 > 0, &self.w_t6_hi, &self.w_t6_lo) {
            (true, Some(vh), Some(vl)) => {
                check_view("w_t6_hi", vh, Elem::U8, u64::from(n6) * n * (k / 2))?;
                check_view("w_t6_lo", vl, Elem::U8, u64::from(n6) * n * (k / 4))?;
            }
            (false, None, None) => {}
            _ => {
                return Err(KernelError::Shape(format!(
                    "split proj w_t6_hi/lo presence mismatch for n6={n6}"
                )));
            }
        }
        match (n4 > 0, &self.w_t4) {
            (true, Some(v)) => check_view(
                "w_t4",
                v,
                Elem::U8,
                u64::from(n4) * n * self.t4_codec.row_bytes(k),
            )?,
            (false, None) => {}
            _ => {
                return Err(KernelError::Shape(format!(
                    "split proj w_t4 presence mismatch for n4={n4}"
                )));
            }
        }
        match (n3 > 0, &self.w_t3, self.t3_codec) {
            (true, Some(v), Some(c3)) => {
                if !k.is_multiple_of(c3.k_alignment()) {
                    return Err(KernelError::Shape(format!(
                        "split proj in_features={in_features} must align to {} for t3_codec {}",
                        c3.k_alignment(),
                        c3.name()
                    )));
                }
                check_view("w_t3", v, Elem::U8, u64::from(n3) * n * c3.row_bytes(k))?;
            }
            (false, None, _) => {}
            _ => {
                return Err(KernelError::Shape(format!(
                    "split proj w_t3/t3_codec mismatch for n3={n3}"
                )));
            }
        }
        check_view("s", &self.s, Elem::F16, u64::from(experts) * n)
    }

    /// Resident device bytes for this projection slice.
    pub fn device_bytes(&self) -> u64 {
        self.w_t8.as_ref().map_or(0, View::bytes)
            + self.w_t6_hi.as_ref().map_or(0, View::bytes)
            + self.w_t6_lo.as_ref().map_or(0, View::bytes)
            + self.w_t4.as_ref().map_or(0, View::bytes)
            + self.w_t3.as_ref().map_or(0, View::bytes)
            + self.s.bytes()
    }
}

/// Contiguous 3-tier `hrnax-v6` routed-expert bank (`SplitT8T6T4`) supporting symmetric or
/// asymmetric `gate_up` vs `down` tier allocations (`[0..n8) = T8`, `[n8..n8+n6) = T6`, `[n8+n6..E) = T4`).
pub struct HrnaxSplitExpertBank<B: Backend> {
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    /// Interleaved `[gate, up]` projection (`in_features = hidden`, `out_features = 2 * inter`).
    pub gate_up: HrnaxSplitProj<B>,
    /// Shared input rotation `su` (`Elem::F16`, length `hidden`).
    pub gate_up_su: View<B>,
    /// Down projection (`in_features = inter`, `out_features = hidden`).
    pub down: HrnaxSplitProj<B>,
    /// Per-expert down input rotation `su` (`Elem::F16`, `experts * inter`).
    pub down_su: View<B>,
}

impl<B: Backend> HrnaxSplitExpertBank<B> {
    /// Validate geometry, projection tier counts, and all views.
    pub fn check(&self) -> Result<()> {
        if self.experts == 0 {
            return Err(KernelError::Shape(
                "split expert bank has zero experts".into(),
            ));
        }
        check_k_128("hidden", self.hidden)?;
        check_k_128("inter", self.inter)?;
        self.gate_up
            .check(self.experts, self.hidden, 2 * self.inter)?;
        check_view(
            "gate_up_su",
            &self.gate_up_su,
            Elem::F16,
            u64::from(self.hidden),
        )?;
        self.down.check(self.experts, self.inter, self.hidden)?;
        check_view(
            "down_su",
            &self.down_su,
            Elem::F16,
            u64::from(self.experts) * u64::from(self.inter),
        )
    }

    /// Total resident device bytes of the split expert bank.
    pub fn device_bytes(&self) -> u64 {
        self.gate_up.device_bytes()
            + self.gate_up_su.bytes()
            + self.down.device_bytes()
            + self.down_su.bytes()
    }
}

/// Pre-rotated `F16` activations and per-row `F32` mid-riser scalar `c[m] = 0.5 * sum_k x_rot[m, k]`.
pub struct RotatedInput<'a, B: Backend> {
    /// `Elem::F16`, `[rows, K]`.
    pub x_rot: &'a View<B>,
    /// `Elem::F32`, `[rows]`.
    pub c: &'a View<B>,
}

impl<B: Backend> Clone for RotatedInput<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for RotatedInput<'_, B> {}

/// One projection entry inside [`HrnaxKernels::project_wave_prerotated`].
pub struct WaveProj<'a, B: Backend> {
    pub lin: &'a HrnaxDenseLinear<B>,
    pub rot: RotatedInput<'a, B>,
    pub out: &'a View<B>,
}

impl<B: Backend> Clone for WaveProj<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for WaveProj<'_, B> {}

/// One `(x, su_inv) -> (x_rot_out, c_out)` group inside [`HrnaxKernels::hfull_only_batch`].
pub struct HfullGroup<'a, B: Backend> {
    pub x: &'a View<B>,
    pub su_inv: &'a View<B>,
    pub x_rot_out: &'a View<B>,
    pub c_out: &'a View<B>,
}

impl<B: Backend> Clone for HfullGroup<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for HfullGroup<'_, B> {}

/// Pre-planned decode expert buckets produced by a fused router+bucket kernel (`2 <= rows <= 16`).
pub struct DecodeBuckets<'a, B: Backend> {
    pub b_exp: &'a View<B>,
    pub b_cnt: &'a View<B>,
    pub b_rows: &'a View<B>,
    pub b_slots: &'a View<B>,
    pub max_cnt: u32,
}

/// One slot slice's fused static post-MLP short_conv + residual add parameters for routed decode.
pub struct MoeConvSlice<'a, B: Backend> {
    pub row_off: u32,
    pub rows: u32,
    pub tail: &'a View<B>,
    pub conv_w: &'a View<B>,
    pub resid: &'a View<B>,
    pub pending: Option<&'a View<B>>,
    pub conv_src: Option<&'a View<B>>,
    pub out: &'a View<B>,
    pub conv_k: u32,
    pub conv_div: f32,
}

/// Routed MoE forward call on already-normed (or unrotated) input `x`.
pub struct HrnaxRouted<'a, B: Backend> {
    /// `[rows, hidden]`, `F16`, `BF16`, or `F32`.
    pub x: &'a View<B>,
    pub rows: u32,
    /// `Elem::U32`, `[rows * topk]`.
    pub ids: &'a View<B>,
    /// `Elem::F32`, `[rows * topk]`.
    pub weights: &'a View<B>,
    pub topk: u32,
    /// Gate softcap (`<= 0.0` disables cap -> standard SwiGLU).
    pub gate_cap: f32,
    /// Up softcap (`<= 0.0` disables cap -> plain `u`).
    pub up_cap: f32,
    /// `[rows, hidden]`, `F32`, `BF16`, or `F16`.
    pub out: &'a View<B>,
}

/// `hrnax-v1` kernel runner: hardware class, pipeline cache, scratch pool, and launch counters.
pub struct HrnaxKernels<B: Backend> {
    pub(crate) b: Arc<B>,
    pub(crate) class: HwClass,
    pub(crate) prefill_int8: bool,
    pub(crate) prefill_moe_i8: AtomicU8,
    pub(crate) pool: ScratchPool<B>,
    pub(crate) pipes: PipeCache<B>,
    /// Lazily uploaded synthetic Direct-L1 LUTs (`[dl1_4b .. dl1_4.5b]`).
    pub(crate) dl1_luts: [OnceLock<View<B>>; 9],
    /// Lazily expanded `4 KiB half2` LUT for `dl1_3b_fast` (`V=2, L=10`).
    pub(crate) dl1_lut_3b_fast_h2: OnceLock<View<B>>,
}

fn env_prefill_int8() -> bool {
    std::env::var("FERRO_PREFILL_INT8")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

fn env_prefill_moe_i8() -> PrefillMoeI8Mode {
    std::env::var("FERRO_PREFILL_MOE_I8")
        .ok()
        .and_then(|v| PrefillMoeI8Mode::parse(&v))
        .unwrap_or(PrefillMoeI8Mode::Off)
}

impl<B: Backend> HrnaxKernels<B> {
    pub(crate) fn with_class_and_pool(
        backend: Arc<B>,
        class: HwClass,
        pool: ScratchPool<B>,
    ) -> Self {
        let pipes = PipeCache::new(Arc::clone(&backend));
        let prefill_int8 = class == HwClass::Nax && env_prefill_int8();
        let prefill_moe_i8 = if class == HwClass::Nax {
            env_prefill_moe_i8()
        } else {
            PrefillMoeI8Mode::Off
        };
        Self {
            b: backend,
            class,
            prefill_int8,
            prefill_moe_i8: AtomicU8::new(prefill_moe_i8 as u8),
            pool,
            pipes,
            dl1_luts: std::array::from_fn(|_| OnceLock::new()),
            dl1_lut_3b_fast_h2: OnceLock::new(),
        }
    }

    /// Enable or disable double-narrow INT8-activation NAX prefill (`113–120 TOPS` on M5 Max).
    pub fn with_prefill_int8(mut self, enabled: bool) -> Self {
        self.prefill_int8 = self.class == HwClass::Nax && enabled;
        self
    }

    /// True when double-narrow INT8-activation NAX prefill is active.
    pub fn prefill_int8(&self) -> bool {
        self.prefill_int8
    }

    /// Builder-style override for Tier-2 block-scaled MoE-only INT8-activation NAX prefill.
    pub fn with_prefill_moe_i8(self, mode: PrefillMoeI8Mode) -> Self {
        self.set_prefill_moe_i8(mode);
        self
    }

    /// Runtime override for Tier-2 block-scaled MoE-only INT8-activation NAX prefill (safe across
    /// `Arc<HrnaxKernels<B>>`; no-op on `HwClass::Simd`).
    pub fn set_prefill_moe_i8(&self, mode: PrefillMoeI8Mode) {
        let eff = if self.class == HwClass::Nax {
            mode
        } else {
            PrefillMoeI8Mode::Off
        };
        self.prefill_moe_i8.store(eff as u8, Ordering::Relaxed);
    }

    /// Current Tier-2 block-scaled MoE-only INT8-activation NAX prefill mode.
    pub fn prefill_moe_i8(&self) -> PrefillMoeI8Mode {
        PrefillMoeI8Mode::from_u8(self.prefill_moe_i8.load(Ordering::Relaxed))
    }

    /// Lazily allocate and upload the synthetic `Direct-L1` `int8` codebook for `codec` (once per runner).
    pub(crate) fn dl1_lut(&self, codec: BaseExpertCodec) -> Result<Option<&View<B>>> {
        let Some(idx) = codec.lut_index() else {
            return Ok(None);
        };
        if let Some(v) = self.dl1_luts[idx].get() {
            return Ok(Some(v));
        }
        let bytes = hrnax_ref::dl1_lut_bytes(codec).expect("lut bytes");
        let buf = self.b.alloc(bytes.len() as u64, BufKind::Weights)?;
        self.b.write(&buf, 0, bytes)?;
        let view = View::new(buf, Elem::U8, bytes.len() as u64);
        let _ = self.dl1_luts[idx].set(view);
        Ok(Some(self.dl1_luts[idx].get().expect("initialized")))
    }

    /// Lazily return the decode LUT for `codec` (runtime-expanded `4 KiB half2` for `Dl1_3bFast`,
    /// raw `int8` codebook for all other Direct-L1 codecs).
    pub(crate) fn dl1_lut_decode(&self, codec: BaseExpertCodec) -> Result<Option<&View<B>>> {
        if codec == BaseExpertCodec::Dl1_3bFast {
            if let Some(v) = self.dl1_lut_3b_fast_h2.get() {
                return Ok(Some(v));
            }
            let raw = hrnax_ref::dl1_lut_bytes(codec).expect("dl1_3b_fast lut bytes");
            let vals: Vec<f64> = raw.iter().map(|&b| f64::from(b as i8)).collect();
            let h2_bytes = hrnax_ref::encode_f16_le(&vals);
            let buf = self.b.alloc(h2_bytes.len() as u64, BufKind::Weights)?;
            self.b.write(&buf, 0, &h2_bytes)?;
            let view = View::new(buf, Elem::U8, h2_bytes.len() as u64);
            let _ = self.dl1_lut_3b_fast_h2.set(view);
            return Ok(Some(self.dl1_lut_3b_fast_h2.get().expect("initialized")));
        }
        self.dl1_lut(codec)
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.b
    }

    pub fn hw_class(&self) -> HwClass {
        self.class
    }

    /// Launches per kernel family since creation or the previous call.
    pub fn take_launches(&self) -> BTreeMap<&'static str, u64> {
        self.pipes.take_launches()
    }

    pub fn scratch_stats(&self) -> ScratchStats {
        self.pool.stats()
    }

    /// Number of compiled pipelines held in the cache.
    pub fn compiled_pipelines(&self) -> u64 {
        self.pipes.compiled()
    }

    /// Lease a scratch view from the pool, retained until `batch` completes.
    pub fn scratch(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        Ok(self.pool.view(&self.b, batch, elem, len)?)
    }

    /// Pre-compile pipelines used by [`HrnaxKernels::project`] for `lin` across `rows`
    /// (`BF16` input, `out` output) without executing GPU work.
    pub fn warm_dense(
        &self,
        lin: &HrnaxDenseLinear<B>,
        phase: Phase,
        rows: &[u32],
        out: Elem,
    ) -> Result<()> {
        lin.check()?;
        check_out_type(out)?;
        for &r in rows {
            if r == 0 {
                continue;
            }
            let mut batch = self.b.begin();
            let x = self.scratch(
                &mut batch,
                Elem::BF16,
                u64::from(r) * u64::from(lin.in_features),
            )?;
            let y = self.scratch(&mut batch, out, u64::from(r) * u64::from(lin.out_features))?;
            self.project(&mut batch, lin, &x, r, phase, &y)?;
            drop(batch);
        }
        Ok(())
    }

    /// Pre-compile pipelines used by [`HrnaxKernels::routed`] for `bank` across `rows`
    /// (`BF16` input, `out` output) without executing GPU work.
    pub fn warm_routed(
        &self,
        bank: &HrnaxExpertBank<B>,
        phase: Phase,
        rows: &[u32],
        topk: u32,
        out: Elem,
    ) -> Result<()> {
        bank.check()?;
        check_out_type(out)?;
        for &r in rows {
            if r == 0 {
                continue;
            }
            let mut batch = self.b.begin();
            let h = u64::from(bank.hidden);
            let slots = u64::from(r) * u64::from(topk);
            let x = self.scratch(&mut batch, Elem::BF16, u64::from(r) * h)?;
            let ids = self.scratch(&mut batch, Elem::U32, slots)?;
            self.b
                .write(&ids.buf, ids.offset, &vec![0u8; slots as usize * 4])?;
            let weights = self.scratch(&mut batch, Elem::F32, slots)?;
            let y = self.scratch(&mut batch, out, u64::from(r) * h)?;
            let call = HrnaxRouted {
                x: &x,
                rows: r,
                ids: &ids,
                weights: &weights,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &y,
            };
            self.routed(&mut batch, bank, &call, phase)?;
            drop(batch);
        }
        Ok(())
    }
}

pub(crate) fn check_k_128(what: &'static str, value: u32) -> Result<()> {
    if value == 0 || !value.is_multiple_of(128) {
        return Err(KernelError::NotMultipleOf128 { what, value });
    }
    if value > MAX_ROTATION_K {
        return Err(KernelError::RotationWidthTooLarge {
            what,
            value,
            max: MAX_ROTATION_K,
        });
    }
    Ok(())
}

pub(crate) fn check_k_256(what: &'static str, value: u32) -> Result<()> {
    check_k_128(what, value)?;
    if !value.is_multiple_of(256) {
        return Err(KernelError::Shape(format!(
            "{what}={value} must be a multiple of 256 for dl1_4b"
        )));
    }
    Ok(())
}

pub(crate) fn check_view<B: Backend>(
    what: &'static str,
    v: &View<B>,
    elem: Elem,
    len: u64,
) -> Result<()> {
    if v.elem != elem || v.len != len {
        return Err(KernelError::ViewMismatch {
            what,
            detail: format!("{} x {:?}, want {len} x {elem:?}", v.len, v.elem),
        });
    }
    Ok(())
}

pub(crate) fn check_float_view<B: Backend>(
    what: &'static str,
    v: &View<B>,
    len: u64,
) -> Result<Elem> {
    if !v.elem.is_float() {
        return Err(KernelError::BadInputType(v.elem));
    }
    check_view(what, v, v.elem, len)?;
    Ok(v.elem)
}

pub(crate) fn check_out_type(e: Elem) -> Result<()> {
    if e.is_float() {
        Ok(())
    } else {
        Err(KernelError::BadOutputType(e))
    }
}
