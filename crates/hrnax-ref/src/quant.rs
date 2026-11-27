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
}
