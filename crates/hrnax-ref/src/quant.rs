//! Mid-riser symmetric quantizers (`T8`, `T4`, `T6`), optimal per-row Gaussian clip-ratio search,
//! exact sub-byte packers (`pack_i4_le` / `unpack_i4_le`, `pack_u2_le` / `unpack_u2_le`),
//! dequantizers, and `f64` reference matrix multiplies.

use half::f16;

/// Minimum non-zero FP16 scale floor (`f16(1e-4)` = `0x068e`, exact in IEEE-754 binary16).
pub const MIN_SCALE_F16_BITS: u16 = 0x068e;

/// Round an `f32` value to IEEE-754 binary16 and return as `f32`.
pub fn f16_round_f32(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}

/// Round an `f64` value to IEEE-754 binary16 (via `f32`, matching Metal/PyTorch `float16`) and return as `f64`.
pub fn f16_round_f64(v: f64) -> f64 {
    f64::from(f16::from_f32(v as f32).to_f32())
}

/// Encode an `f64` value as IEEE-754 binary16 raw `u16` bits.
pub fn f16_to_bits(v: f64) -> u16 {
    f16::from_f32(v as f32).to_bits()
}

/// Decode IEEE-754 binary16 raw `u16` bits to `f64`.
pub fn f16_bits_to_f64(bits: u16) -> f64 {
    f64::from(f16::from_bits(bits).to_f32())
}

/// Encode a slice of `f64` values as little-endian IEEE-754 `F16` bytes.
pub fn encode_f16_le(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f16_to_bits(v).to_le_bytes());
    }
    out
}

/// Decode little-endian IEEE-754 `F16` bytes into `f64`.
pub fn decode_f16_le(bytes: &[u8]) -> Vec<f64> {
    assert!(bytes.len().is_multiple_of(2));
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16_bits_to_f64(u16::from_le_bytes(*b)))
        .collect()
}

/// Sanitize a candidate positive scale into a finite positive `F16` value.
#[inline]
fn sanitize_scale_f16(raw: f64) -> f64 {
    if !raw.is_finite() || raw <= 0.0 {
        return f16_bits_to_f64(MIN_SCALE_F16_BITS);
    }
    let s_f16 = f16::from_f32(raw as f32);
    let f = f64::from(s_f16.to_f32());
    if !f.is_finite() || f <= 0.0 {
        f16_bits_to_f64(MIN_SCALE_F16_BITS)
    } else {
        f
    }
}

/// Exact mid-riser integer rounding: `q = clamp(floor(v / s), q_min, q_max)`.
///
/// Because mid-riser bin centers are `q + 0.5`, the exact decision boundaries between bin `q - 1`
/// and bin `q` lie at the integers `q`. Using `floor(v / s)` is unambiguous across Rust, Python,
/// NumPy, and PyTorch (zero half-to-even vs half-away tie-breaking discrepancy, even at `v == 0.0`).
#[inline]
pub fn mid_riser_quant_scalar(v: f64, scale: f64, q_min: i32, q_max: i32) -> i32 {
    let q = (v / scale).floor();
    q.clamp(f64::from(q_min), f64::from(q_max)) as i32
}

/// Per-row mid-riser symmetric `INT8` quantization (`s[n]` in F16, `q in [-128, 127]`).
pub fn quantize_row_i8(w: &[f64], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(w.len(), n * k);
    let mut qs = Vec::with_capacity(n * k);
    let mut scales = Vec::with_capacity(n);
    for row in w.chunks_exact(k) {
        let max_abs = row.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let s_raw = if max_abs == 0.0 { 1.0 } else { max_abs / 127.5 };
        let s_eff = sanitize_scale_f16(s_raw);
        scales.push(s_eff as f32);
        for &v in row {
            qs.push(mid_riser_quant_scalar(v, s_eff, -128, 127) as i8);
        }
    }
    (qs, scales)
}

/// Per-row mid-riser symmetric `INT4` quantization (`s[n]` in F16, `q in [-8, 7]`).
pub fn quantize_row_i4(w: &[f64], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(w.len(), n * k);
    let mut qs = Vec::with_capacity(n * k);
    let mut scales = Vec::with_capacity(n);
    for row in w.chunks_exact(k) {
        let max_abs = row.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let s_raw = if max_abs == 0.0 { 1.0 } else { max_abs / 7.5 };
        let s_eff = sanitize_scale_f16(s_raw);
        scales.push(s_eff as f32);
        for &v in row {
            qs.push(mid_riser_quant_scalar(v, s_eff, -8, 7) as i8);
        }
    }
    (qs, scales)
}

struct ClipSpec {
    q_min: i32,
    q_max: i32,
    max_level: f64,
    clip_min: f64,
    clip_steps: usize,
}

/// Optimal per-row Gaussian clip-ratio search (`clip_ratio in [clip_min, 1.0]`) minimizing
/// Hessian-diagonal-weighted squared error `sum_k h_k * (w_k - s_n * (q_k + 0.5))^2` with `s_n`
/// rounded to `F16`.
fn quantize_row_clipped_impl(
    w: &[f64],
    h_diag: Option<&[f64]>,
    n: usize,
    k: usize,
    spec: ClipSpec,
) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(w.len(), n * k);
    if let Some(h) = h_diag {
        assert_eq!(h.len(), k);
    }
    assert!(spec.clip_steps >= 1);
    let mut qs = Vec::with_capacity(n * k);
    let mut scales = Vec::with_capacity(n);
    for row in w.chunks_exact(k) {
        let max_abs = row.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if max_abs == 0.0 {
            let s_eff = sanitize_scale_f16(1.0);
            scales.push(s_eff as f32);
            qs.extend(std::iter::repeat_n(0i8, k));
            continue;
        }
        let mut best_scale = sanitize_scale_f16(max_abs / spec.max_level);
        let mut best_err = f64::INFINITY;
        let denom = if spec.clip_steps > 1 {
            (spec.clip_steps - 1) as f64
        } else {
            1.0
        };
        for step in 0..spec.clip_steps {
            let ratio = if spec.clip_steps == 1 {
                1.0
            } else {
                spec.clip_min + (1.0 - spec.clip_min) * (step as f64 / denom)
            };
            let cand = sanitize_scale_f16((max_abs * ratio) / spec.max_level);
            let mut err = 0.0f64;
            match h_diag {
                Some(h) => {
                    for (&v, &hk) in row.iter().zip(h.iter()) {
                        let q = mid_riser_quant_scalar(v, cand, spec.q_min, spec.q_max);
                        let diff = v - cand * (f64::from(q) + 0.5);
                        err += hk * diff * diff;
                    }
                }
                None => {
                    for &v in row {
                        let q = mid_riser_quant_scalar(v, cand, spec.q_min, spec.q_max);
                        let diff = v - cand * (f64::from(q) + 0.5);
                        err += diff * diff;
                    }
                }
            }
            if err < best_err {
                best_err = err;
                best_scale = cand;
            }
        }
        scales.push(best_scale as f32);
        for &v in row {
            qs.push(mid_riser_quant_scalar(v, best_scale, spec.q_min, spec.q_max) as i8);
        }
    }
    (qs, scales)
}

/// Optimal per-row clipped mid-riser `INT4` quantization (`clip_ratio in [0.65, 1.00]`).
pub fn quantize_row_i4_clipped(
    w: &[f64],
    h_diag: Option<&[f64]>,
    n: usize,
    k: usize,
    clip_steps: usize,
) -> (Vec<i8>, Vec<f32>) {
    quantize_row_clipped_impl(
        w,
        h_diag,
        n,
        k,
        ClipSpec {
            q_min: -8,
            q_max: 7,
            max_level: 7.5,
            clip_min: 0.65,
            clip_steps,
        },
    )
}

/// Optimal per-row clipped mid-riser `INT8` quantization (`clip_ratio in [0.75, 1.00]`).
pub fn quantize_row_i8_clipped(
    w: &[f64],
    h_diag: Option<&[f64]>,
    n: usize,
    k: usize,
    clip_steps: usize,
) -> (Vec<i8>, Vec<f32>) {
    quantize_row_clipped_impl(
        w,
        h_diag,
        n,
        k,
        ClipSpec {
            q_min: -128,
            q_max: 127,
            max_level: 127.5,
            clip_min: 0.75,
            clip_steps,
        },
    )
}

/// Per-row mid-riser `T6` quantization (`q6 = 4 * q_hi + q_lo in [-32, 31]`, `s[n]` in F16).
pub fn quantize_row_t6(w: &[f64], n: usize, k: usize) -> (Vec<i8>, Vec<u8>, Vec<f32>) {
    assert_eq!(w.len(), n * k);
    let mut q_hi = Vec::with_capacity(n * k);
    let mut q_lo = Vec::with_capacity(n * k);
    let mut scales = Vec::with_capacity(n);
    for row in w.chunks_exact(k) {
        let max_abs = row.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let s_raw = if max_abs == 0.0 { 1.0 } else { max_abs / 31.5 };
        let s_eff = sanitize_scale_f16(s_raw);
        scales.push(s_eff as f32);
        for &v in row {
            let q6 = mid_riser_quant_scalar(v, s_eff, -32, 31);
            let hi = q6.div_euclid(4) as i8;
            let lo = q6.rem_euclid(4) as u8;
            debug_assert!(
                (-8..=7).contains(&hi) && lo <= 3 && 4 * i32::from(hi) + i32::from(lo) == q6
            );
            q_hi.push(hi);
            q_lo.push(lo);
        }
    }
    (q_hi, q_lo, scales)
}

/// Exact per-row clipped mid-riser `T6` quantization (`q6 = 4 * q_hi + q_lo in [-32, 31]`,
/// `clip_ratio in [0.80, 1.00]`, `s[n]` in F16).
pub fn quantize_row_t6_clipped(
    w: &[f64],
    h_diag: Option<&[f64]>,
    n: usize,
    k: usize,
    clip_steps: usize,
) -> (Vec<i8>, Vec<u8>, Vec<f32>) {
    let (q6_all, scales) = quantize_row_clipped_impl(
        w,
        h_diag,
        n,
        k,
        ClipSpec {
            q_min: -32,
            q_max: 31,
            max_level: 31.5,
            clip_min: 0.80,
            clip_steps,
        },
    );
    let mut q_hi = Vec::with_capacity(n * k);
    let mut q_lo = Vec::with_capacity(n * k);
    for q6 in q6_all {
        let q = i32::from(q6);
        let hi = q.div_euclid(4) as i8;
        let lo = q.rem_euclid(4) as u8;
        debug_assert!((-8..=7).contains(&hi) && lo <= 3 && 4 * i32::from(hi) + i32::from(lo) == q);
        q_hi.push(hi);
        q_lo.push(lo);
    }
    (q_hi, q_lo, scales)
}

/// Pack `T6` (`q6 = 4 * q_hi + q_lo`) into `(w_hi, w_lo)`:
/// `w_hi` is `pack_i4_le(q_hi)` (`U8`, 2 weights/byte) and `w_lo` is `pack_u2_le(q_lo)` (`U8`, 4 weights/byte).
pub fn pack_t6_le(q_hi: &[i8], q_lo: &[u8]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(q_hi.len(), q_lo.len());
    (pack_i4_le(q_hi), pack_u2_le(q_lo))
}

/// Unpack `T6` `(w_hi, w_lo)` bytes into signed 6-bit integers `q6 in [-32, 31]` stored as `i8`.
pub fn unpack_t6_le(w_hi: &[u8], w_lo: &[u8]) -> Vec<i8> {
    assert_eq!(w_hi.len(), w_lo.len() * 2);
    let q_hi = unpack_i4_le(w_hi);
    let q_lo = unpack_u2_le(w_lo);
    q_hi.into_iter()
        .zip(q_lo)
        .map(|(hi, lo)| (hi << 2) | (lo as i8))
        .collect()
}

/// Dequantize packed per-row mid-riser `T6` weights `(w_hi, w_lo)` into `f64`:
/// `w_hat[n, k] = scales[n] * (q6[n, k] + 0.5)`.
pub fn dequant_row_t6(w_hi: &[u8], w_lo: &[u8], scales: &[f64], n: usize, k: usize) -> Vec<f64> {
    assert!(k.is_multiple_of(4));
    assert_eq!(w_hi.len(), n * (k / 2));
    assert_eq!(w_lo.len(), n * (k / 4));
    assert_eq!(scales.len(), n);
    let q6 = unpack_t6_le(w_hi, w_lo);
    dequant_row_i8(&q6, scales, n, k)
}

/// Exact `f64` reference matmul directly from packed `T6` buffers `(w_hi, w_lo)`:
/// `y[m, n] = scales[n] * sum_k x_rot[m, k] * (q6[n, k] + 0.5)`.
pub fn matmul_row_t6_packed_f64(
    x_rot: &[f64],
    w_hi: &[u8],
    w_lo: &[u8],
    scales: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    assert!(k.is_multiple_of(4));
    assert_eq!(w_hi.len(), n * (k / 2));
    assert_eq!(w_lo.len(), n * (k / 4));
    let q6 = unpack_t6_le(w_hi, w_lo);
    matmul_row_f64(x_rot, &q6, scales, m, n, k)
}

/// Non-rotated block-`B` symmetric mid-riser `INT8` embedding quantization (`HR-O8` / `hrnax-v6` `int8_embed`),
/// matching `tools/hrnax/quant.py::quantize_embed_int8_np` bit-for-bit.
pub fn quantize_embed_int8(
    w: &[f64],
    vocab: usize,
    hidden: usize,
    block_size: usize,
) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(w.len(), vocab * hidden);
    assert!(block_size > 0 && hidden.is_multiple_of(block_size));
    quantize_mid_i8(w, block_size)
}

/// Dequantize a single token row `token_id` from a non-rotated block-`B` `INT8` embedding table.
pub fn dequant_embed_int8_row(
    q: &[i8],
    scales: &[f64],
    token_id: usize,
    hidden: usize,
    block_size: usize,
) -> Vec<f64> {
    assert!(block_size > 0 && hidden.is_multiple_of(block_size));
    let nb = hidden / block_size;
    let q_row = &q[token_id * hidden..(token_id + 1) * hidden];
    let s_row = &scales[token_id * nb..(token_id + 1) * nb];
    let mut out = Vec::with_capacity(hidden);
    for (blk, &s) in s_row.iter().enumerate() {
        for &qv in &q_row[blk * block_size..(blk + 1) * block_size] {
            out.push(s * (f64::from(qv) + 0.5));
        }
    }
    out
}

/// Per-expert precision tier inside a contiguous `hrnax-v6` split-MoE bank (`[0..n8)` = `T8`,
/// `[n8..n8+n6)` = `T6`, `[n8+n6..n8+n6+n4)` = `T4`, `[n8+n6+n4..E)` = `T3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SplitTier {
    T8,
    T6,
    T4,
    T3,
}

impl SplitTier {
    pub fn bits(self) -> u32 {
        match self {
            Self::T8 => 8,
            Self::T6 => 6,
            Self::T4 => 4,
            Self::T3 => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::T8 => "T8",
            Self::T6 => "T6",
            Self::T4 => "T4",
            Self::T3 => "T3",
        }
    }

    /// Total weight bytes per row of logical width `k` (`k % 128 == 0`, `k % 256 == 0` for `T3`).
    pub fn row_bytes(self, k: u64) -> u64 {
        match self {
            Self::T8 => k,
            Self::T6 => (k / 2) + (k / 4),
            Self::T4 => k / 2,
            Self::T3 => (k * 3) / 8,
        }
    }
}

/// Contiguous per-layer expert tier counts `[n8, n6, n4, n3]` for `hrnax-v6` split experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SplitTierCounts {
    pub n8: u32,
    pub n6: u32,
    pub n4: u32,
    pub n3: u32,
}

impl SplitTierCounts {
    pub const fn new(n8: u32, n6: u32, n4: u32) -> Self {
        Self { n8, n6, n4, n3: 0 }
    }

    pub const fn new4(n8: u32, n6: u32, n4: u32, n3: u32) -> Self {
        Self { n8, n6, n4, n3 }
    }

    pub const fn from_array(a: [u32; 3]) -> Self {
        Self {
            n8: a[0],
            n6: a[1],
            n4: a[2],
            n3: 0,
        }
    }

    pub const fn from_array4(a: [u32; 4]) -> Self {
        Self {
            n8: a[0],
            n6: a[1],
            n4: a[2],
            n3: a[3],
        }
    }

    pub const fn to_array(self) -> [u32; 3] {
        [self.n8, self.n6, self.n4]
    }

    pub const fn to_array4(self) -> [u32; 4] {
        [self.n8, self.n6, self.n4, self.n3]
    }

    pub const fn total(self) -> u32 {
        self.n8 + self.n6 + self.n4 + self.n3
    }

    pub const fn is_zero_t4(self) -> bool {
        self.n4 == 0 && self.n3 == 0
    }

    /// Exact tier and local slice index within that tier for permuted expert `e < self.total()`.
    pub const fn locate(self, e: u32) -> Option<(SplitTier, u32)> {
        if e < self.n8 {
            Some((SplitTier::T8, e))
        } else if e < self.n8 + self.n6 {
            Some((SplitTier::T6, e - self.n8))
        } else if e < self.n8 + self.n6 + self.n4 {
            Some((SplitTier::T4, e - self.n8 - self.n6))
        } else if e < self.n8 + self.n6 + self.n4 + self.n3 {
            Some((SplitTier::T3, e - self.n8 - self.n6 - self.n4))
        } else {
            None
        }
    }
}

/// Exact `f64` reference for one routed expert `e` inside a contiguous `hrnax-v6` `split_t8_t6_t4`
/// projection `[E, N, K]` (`w_t8` `I8 [n8, N, K]`, `w_t6_hi` `U8 [n6, N, K/2]`,
/// `w_t6_lo` `U8 [n6, N, K/4]`, `w_t4` `U8 [n4, N, K/2]`, contiguous `scales` `[E, N]`).
#[allow(clippy::too_many_arguments)]
pub fn matmul_split_expert_f64(
    x_rot: &[f64],
    counts: SplitTierCounts,
    expert: u32,
    w_t8: &[i8],
    w_t6_hi: &[u8],
    w_t6_lo: &[u8],
    w_t4: &[u8],
    scales: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    let e_tot = counts.total() as usize;
    assert_eq!(scales.len(), e_tot * n);
    assert!(k.is_multiple_of(4));
    let (tier, local) = counts
        .locate(expert)
        .expect("expert index out of split tier bounds");
    let local = local as usize;
    let s = &scales[expert as usize * n..(expert as usize + 1) * n];
    match tier {
        SplitTier::T8 => {
            let stride = n * k;
            matmul_row_f64(
                x_rot,
                &w_t8[local * stride..(local + 1) * stride],
                s,
                m,
                n,
                k,
            )
        }
        SplitTier::T6 => {
            let hi_stride = n * (k / 2);
            let lo_stride = n * (k / 4);
            matmul_row_t6_packed_f64(
                x_rot,
                &w_t6_hi[local * hi_stride..(local + 1) * hi_stride],
                &w_t6_lo[local * lo_stride..(local + 1) * lo_stride],
                s,
                m,
                n,
                k,
            )
        }
        SplitTier::T4 => {
            let stride = n * (k / 2);
            let q4 = unpack_i4_le(&w_t4[local * stride..(local + 1) * stride]);
            matmul_row_f64(x_rot, &q4, s, m, n, k)
        }
        SplitTier::T3 => {
            unreachable!("SplitTier::T3 uses Direct-L1 codecs via dl1::matmul_split_expert_v6_f64")
        }
    }
}

/// Block-wise mid-riser symmetric `INT8` quantization (`B`-element blocks, `q in [-128, 127]`).
pub fn quantize_mid_i8(w: &[f64], b: usize) -> (Vec<i8>, Vec<f32>) {
    assert!(b > 0 && w.len().is_multiple_of(b));
    let n_blocks = w.len() / b;
    quantize_row_i8(w, n_blocks, b)
}

/// Block-wise mid-riser symmetric `INT4` quantization (`B`-element blocks, `q in [-8, 7]`).
pub fn quantize_mid_i4(w: &[f64], b: usize) -> (Vec<i8>, Vec<f32>) {
    assert!(b > 0 && w.len().is_multiple_of(b));
    let n_blocks = w.len() / b;
    quantize_row_i4(w, n_blocks, b)
}

/// Pack signed 4-bit two's-complement values (`-8..=7`) 2 per byte:
/// low nibble = even index, high nibble = odd index.
pub fn pack_i4_le(qs: &[i8]) -> Vec<u8> {
    assert!(qs.len().is_multiple_of(2));
    let mut out = Vec::with_capacity(qs.len() / 2);
    for pair in qs.as_chunks::<2>().0 {
        assert!((-8..=7).contains(&pair[0]) && (-8..=7).contains(&pair[1]));
        let lo = (pair[0] as u8) & 0x0F;
        let hi = (pair[1] as u8) & 0x0F;
        out.push(lo | (hi << 4));
    }
    out
}

/// Unpack bytes produced by [`pack_i4_le`] into signed `i8` values in `[-8, 7]`.
pub fn unpack_i4_le(bytes: &[u8]) -> Vec<i8> {
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let lo = ((b & 0x0F) as i8) << 4 >> 4;
        let hi = ((b >> 4) as i8) << 4 >> 4;
        out.push(lo);
        out.push(hi);
    }
    out
}

/// Pack unsigned 2-bit values (`0..=3`) 4 per byte, LSB-first (`k % 4 == 0` in bits `1:0`).
pub fn pack_u2_le(qs: &[u8]) -> Vec<u8> {
    assert!(qs.len().is_multiple_of(4));
    let mut out = Vec::with_capacity(qs.len() / 4);
    for quad in qs.as_chunks::<4>().0 {
        assert!(quad.iter().all(|&v| v <= 3));
        out.push(quad[0] | (quad[1] << 2) | (quad[2] << 4) | (quad[3] << 6));
    }
    out
}

/// Unpack bytes produced by [`pack_u2_le`] into unsigned `u8` values in `0..=3`.
pub fn unpack_u2_le(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() * 4);
    for &b in bytes {
        out.push(b & 0x03);
        out.push((b >> 2) & 0x03);
        out.push((b >> 4) & 0x03);
        out.push((b >> 6) & 0x03);
    }
    out
}

/// Standard OCP / Metal `fp4_e2m1` lookup table for 4-bit codes `0..16`.
pub const FP4_E2M1_LUT: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Pack 4-bit `fp4_e2m1` codes (`0..=15`) 2 per byte: low nibble = even index, high nibble = odd index.
pub fn pack_fp4_e2m1_le(codes: &[u8]) -> Vec<u8> {
    assert!(codes.len().is_multiple_of(2));
    let mut out = Vec::with_capacity(codes.len() / 2);
    for pair in codes.as_chunks::<2>().0 {
        assert!(pair[0] <= 15 && pair[1] <= 15);
        out.push(pair[0] | (pair[1] << 4));
    }
    out
}

/// Dequantize per-row mid-riser `T8` weights `w_hat[n, k] = scales[n] * (q[n, k] + 0.5)`.
pub fn dequant_row_i8(q: &[i8], scales: &[f64], n: usize, k: usize) -> Vec<f64> {
    assert_eq!(q.len(), n * k);
    assert_eq!(scales.len(), n);
    let mut out = Vec::with_capacity(n * k);
    for (row, &s) in q.chunks_exact(k).zip(scales.iter()) {
        for &qv in row {
            out.push(s * (f64::from(qv) + 0.5));
        }
    }
    out
}

/// Dequantize packed per-row mid-riser `T4` weights (`pack_i4_le` bytes) into `f64`.
pub fn dequant_row_i4(packed: &[u8], scales: &[f64], n: usize, k: usize) -> Vec<f64> {
    assert!(k.is_multiple_of(2));
    assert_eq!(packed.len(), n * (k / 2));
    assert_eq!(scales.len(), n);
    let q = unpack_i4_le(packed);
    dequant_row_i8(&q, scales, n, k)
}

/// Exact `f64` reference for per-row HR-NAX matmul:
/// `y[m, n] = scales[n] * sum_k x_rot[m, k] * (q[n, k] + 0.5)`.
pub fn matmul_row_f64(
    x_rot: &[f64],
    q: &[i8],
    scales: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    assert_eq!(x_rot.len(), m * k);
    assert_eq!(q.len(), n * k);
    assert_eq!(scales.len(), n);
    let mut out = vec![0.0f64; m * n];
    for r in 0..m {
        let xr = &x_rot[r * k..(r + 1) * k];
        for col in 0..n {
            let qr = &q[col * k..(col + 1) * k];
            let mut dot = 0.0f64;
            for i in 0..k {
                dot += xr[i] * (f64::from(qr[i]) + 0.5);
            }
            out[r * n + col] = scales[col] * dot;
        }
    }
    out
}

/// Exact `f64` reference `y[m, n] = scales[n] * sum_k x_rot[m, k] * (4*q_hi[n, k] + q_lo[n, k] + 0.5)`.
pub fn matmul_row_t6_f64(
    x_rot: &[f64],
    q_hi: &[i8],
    q_lo: &[u8],
    scales: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    assert_eq!(x_rot.len(), m * k);
    assert_eq!(q_hi.len(), n * k);
    assert_eq!(q_lo.len(), n * k);
    assert_eq!(scales.len(), n);
    let mut out = vec![0.0f64; m * n];
    for r in 0..m {
        let xr = &x_rot[r * k..(r + 1) * k];
        for col in 0..n {
            let qh = &q_hi[col * k..(col + 1) * k];
            let ql = &q_lo[col * k..(col + 1) * k];
            let mut dot = 0.0f64;
            for i in 0..k {
                dot += xr[i] * (4.0 * f64::from(qh[i]) + f64::from(ql[i]) + 0.5);
            }
            out[r * n + col] = scales[col] * dot;
        }
    }
    out
}

/// Exact `f64` reference `Y = X' * W_hat^T` for block-scaled mid-riser HR-NAX weights:
/// `w_hat[n, b*B + i] = scales[n, b] * (q[n, b*B + i] + 0.5)`.
pub fn matmul_hrnax_f64(
    x_rot: &[f64],
    q: &[i8],
    scales: &[f64],
    m: usize,
    n: usize,
    k: usize,
    b: usize,
) -> Vec<f64> {
    assert_eq!(x_rot.len(), m * k);
    assert_eq!(q.len(), n * k);
    assert!(b > 0 && k.is_multiple_of(b));
    let nb = k / b;
    assert_eq!(scales.len(), n * nb);
    let mut out = vec![0.0f64; m * n];
    for row in 0..m {
        let xr = &x_rot[row * k..(row + 1) * k];
        for col in 0..n {
            let qr = &q[col * k..(col + 1) * k];
            let sr = &scales[col * nb..(col + 1) * nb];
            let mut acc = 0.0f64;
            for (blk, &scale) in sr.iter().enumerate() {
                let mut dot = 0.0f64;
                let base = blk * b;
                for i in 0..b {
                    dot += xr[base + i] * (f64::from(qr[base + i]) + 0.5);
                }
                acc += scale * dot;
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// Exact `f64` reference for `FP4 E2M1` (optionally block-scaled) matmul `X * W^T`.
pub fn matmul_fp4_f64(
    x: &[f64],
    codes: &[u8],
    scales: Option<&[f64]>,
    m: usize,
    n: usize,
    k: usize,
    b: usize,
) -> Vec<f64> {
    assert_eq!(x.len(), m * k);
    assert_eq!(codes.len(), n * k);
    let nb = k / b;
    let mut out = vec![0.0f64; m * n];
    for row in 0..m {
        let xr = &x[row * k..(row + 1) * k];
        for col in 0..n {
            let cr = &codes[col * k..(col + 1) * k];
            let mut acc = 0.0f64;
            for blk in 0..nb {
                let mut dot = 0.0f64;
                let base = blk * b;
                for i in 0..b {
                    dot += xr[base + i] * FP4_E2M1_LUT[cr[base + i] as usize];
                }
                let s = scales.map_or(1.0, |sv| sv[col * nb + blk]);
                acc += s * dot;
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// Exact `f64` reference for `UINT2` (optionally block-scaled) matmul `X * W^T`.
pub fn matmul_u2_f64(
    x: &[f64],
    codes: &[u8],
    scales: Option<&[f64]>,
    m: usize,
    n: usize,
    k: usize,
    b: usize,
) -> Vec<f64> {
    assert_eq!(x.len(), m * k);
    assert_eq!(codes.len(), n * k);
    let nb = k / b;
    let mut out = vec![0.0f64; m * n];
    for row in 0..m {
        let xr = &x[row * k..(row + 1) * k];
        for col in 0..n {
            let cr = &codes[col * k..(col + 1) * k];
            let mut acc = 0.0f64;
            for blk in 0..nb {
                let mut dot = 0.0f64;
                let base = blk * b;
                for i in 0..b {
                    dot += xr[base + i] * f64::from(cr[base + i]);
                }
                let s = scales.map_or(1.0, |sv| sv[col * nb + blk]);
                acc += s * dot;
            }
            out[row * n + col] = acc;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::rotate::row_mid_riser_scalar_f64;

    #[test]
    fn pack_unpack_i4_and_u2_roundtrip() {
        let all_i4: Vec<i8> = (-8..=7).collect();
        let packed = pack_i4_le(&all_i4);
        assert_eq!(packed.len(), 8);
        assert_eq!(packed[0], (0x08u8) | (0x09u8 << 4)); // -8 in low nibble, -7 in high nibble
        assert_eq!(unpack_i4_le(&packed), all_i4);

        let all_u2: Vec<u8> = vec![0, 1, 2, 3, 3, 2, 1, 0];
        let p2 = pack_u2_le(&all_u2);
        assert_eq!(p2, vec![0b11_10_01_00, 0b00_01_10_11]);
        assert_eq!(unpack_u2_le(&p2), all_u2);
    }

    #[test]
    fn clipped_i4_beats_naive_max_abs_on_gaussian_k2304() {
        let mut rng = SplitMix64::new(0x434C_4950);
        let n = 16usize;
        let k = 2304usize;
        let w: Vec<f64> = (0..n * k).map(|_| rng.normal_f64() * 0.05).collect();

        let (q_naive, s_naive) = quantize_row_i4(&w, n, k);
        let (q_clip, s_clip) = quantize_row_i4_clipped(&w, None, n, k, 36);

        let mse = |q: &[i8], s: &[f32]| -> f64 {
            let s64: Vec<f64> = s.iter().map(|&v| f64::from(v)).collect();
            let d = dequant_row_i8(q, &s64, n, k);
            w.iter()
                .zip(&d)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                / (n * k) as f64
        };
        let mse_naive = mse(&q_naive, &s_naive);
        let mse_clip = mse(&q_clip, &s_clip);
        let gain_db = 10.0 * (mse_naive / mse_clip).log10();
        assert!(
            gain_db > 1.0,
            "expected >1 dB clipping gain on Gaussian K=2304, got {gain_db:.3} dB"
        );
    }

    #[test]
    fn matmul_row_matches_dequant_and_c_scalar_identity() {
        let mut rng = SplitMix64::new(0x524F_5731);
        let (m, n, k) = (3, 5, 256);
        let x: Vec<f64> = (0..m * k).map(|_| rng.normal_f64()).collect();
        let w: Vec<f64> = (0..n * k).map(|_| rng.normal_f64() * 0.1).collect();
        let (q, s_f32) = quantize_row_i4(&w, n, k);
        let s: Vec<f64> = s_f32.iter().map(|&v| f64::from(v)).collect();
        let packed = pack_i4_le(&q);
        let w_hat = dequant_row_i4(&packed, &s, n, k);

        let y_ref = matmul_row_f64(&x, &q, &s, m, n, k);
        let c = row_mid_riser_scalar_f64(&x, m, k);

        for r in 0..m {
            for col in 0..n {
                let dot_deq: f64 = (0..k).map(|i| x[r * k + i] * w_hat[col * k + i]).sum();
                let dot_int: f64 = (0..k)
                    .map(|i| x[r * k + i] * f64::from(q[col * k + i]))
                    .sum();
                let y_split = s[col] * (dot_int + c[r]);
                assert!((y_ref[r * n + col] - dot_deq).abs() < 1e-12);
                assert!((y_ref[r * n + col] - y_split).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn t6_pack_unpack_clipped_and_split_expert_oracle_exact() {
        let mut rng = SplitMix64::new(0x5436_5636);
        let (m, n, k) = (3, 8, 256);
        let x: Vec<f64> = (0..m * k).map(|_| rng.normal_f64()).collect();
        let w: Vec<f64> = (0..n * k).map(|_| rng.normal_f64() * 0.08).collect();

        // Exhaustive [-32, 31] round-trip for pack_t6_le / unpack_t6_le.
        let all_q6: Vec<i8> = (-32..=31).collect();
        let q_hi: Vec<i8> = all_q6
            .iter()
            .map(|&q| i32::from(q).div_euclid(4) as i8)
            .collect();
        let q_lo: Vec<u8> = all_q6
            .iter()
            .map(|&q| i32::from(q).rem_euclid(4) as u8)
            .collect();
        let (wh, wl) = pack_t6_le(&q_hi, &q_lo);
        assert_eq!(wh.len(), 32);
        assert_eq!(wl.len(), 16);
        assert_eq!(unpack_t6_le(&wh, &wl), all_q6);

        // Clipped T6 improves over naive max-abs and matches packed & unpacked oracles.
        let (hi_n, lo_n, s_n) = quantize_row_t6(&w, n, k);
        let (hi_c, lo_c, s_c) = quantize_row_t6_clipped(&w, None, n, k, 24);
        let (wh_c, wl_c) = pack_t6_le(&hi_c, &lo_c);
        let s_c64: Vec<f64> = s_c.iter().map(|&v| f64::from(v)).collect();
        let s_n64: Vec<f64> = s_n.iter().map(|&v| f64::from(v)).collect();

        let mse_n: f64 = w
            .iter()
            .zip(dequant_row_t6(
                &pack_i4_le(&hi_n),
                &pack_u2_le(&lo_n),
                &s_n64,
                n,
                k,
            ))
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let mse_c: f64 = w
            .iter()
            .zip(dequant_row_t6(&wh_c, &wl_c, &s_c64, n, k))
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(mse_c <= mse_n, "clipped T6 MSE {mse_c} > naive {mse_n}");

        let y_unpacked = matmul_row_t6_f64(&x, &hi_c, &lo_c, &s_c64, m, n, k);
        let y_packed = matmul_row_t6_packed_f64(&x, &wh_c, &wl_c, &s_c64, m, n, k);
        let c = row_mid_riser_scalar_f64(&x, m, k);
        let q6_c = unpack_t6_le(&wh_c, &wl_c);
        for r in 0..m {
            for col in 0..n {
                assert!((y_unpacked[r * n + col] - y_packed[r * n + col]).abs() < 1e-12);
                let dot_int: f64 = (0..k)
                    .map(|i| x[r * k + i] * f64::from(q6_c[col * k + i]))
                    .sum();
                assert!((y_packed[r * n + col] - s_c64[col] * (dot_int + c[r])).abs() < 1e-12);
            }
        }

        // Contiguous SplitT8T6T4 oracle dispatches [0..n8)=T8, [n8..n8+n6)=T6, [n8+n6..E)=T4.
        let counts = SplitTierCounts::new(1, 2, 1);
        let (q8, s8) = quantize_row_i8(&w, n, k);
        let (q4, s4) = quantize_row_i4(&w, n, k);
        let w4_p = pack_i4_le(&q4);
        let mut w6_hi = Vec::new();
        let mut w6_lo = Vec::new();
        w6_hi.extend_from_slice(&wh_c);
        w6_hi.extend_from_slice(&wh_c);
        w6_lo.extend_from_slice(&wl_c);
        w6_lo.extend_from_slice(&wl_c);
        let mut all_s = Vec::new();
        all_s.extend(s8.iter().map(|&v| f64::from(v)));
        all_s.extend_from_slice(&s_c64);
        all_s.extend_from_slice(&s_c64);
        all_s.extend(s4.iter().map(|&v| f64::from(v)));

        let y0 =
            matmul_split_expert_f64(&x, counts, 0, &q8, &w6_hi, &w6_lo, &w4_p, &all_s, m, n, k);
        let y1 =
            matmul_split_expert_f64(&x, counts, 1, &q8, &w6_hi, &w6_lo, &w4_p, &all_s, m, n, k);
        let y2 =
            matmul_split_expert_f64(&x, counts, 2, &q8, &w6_hi, &w6_lo, &w4_p, &all_s, m, n, k);
        let y3 =
            matmul_split_expert_f64(&x, counts, 3, &q8, &w6_hi, &w6_lo, &w4_p, &all_s, m, n, k);
        let s8_64: Vec<f64> = s8.iter().map(|&v| f64::from(v)).collect();
        let s4_64: Vec<f64> = s4.iter().map(|&v| f64::from(v)).collect();
        assert_eq!(y0, matmul_row_f64(&x, &q8, &s8_64, m, n, k));
        assert_eq!(y1, y_packed);
        assert_eq!(y2, y_packed);
        assert_eq!(y3, matmul_row_f64(&x, &q4, &s4_64, m, n, k));
    }
}
