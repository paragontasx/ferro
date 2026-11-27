//! Orthogonal Hadamard rotations (`H_128`, 2-stage full-row `Q = (I_NB ⊗ H_128) · P · (I_NB ⊗ H_128)`)
//! and fused `rms_hfull` CPU `f64` oracle matching `rms_hfull.metal` bit-for-bit.

use crate::quant::{f16_bits_to_f64, f16_to_bits};

/// Inner Sylvester Walsh–Hadamard block size for `hrnax-v1`.
pub const HAD_BLOCK: usize = 128;

/// Normalized Sylvester Walsh–Hadamard transform along contiguous blocks of length `b`.
///
/// Row 0 of `H_b` is `[1, ..., 1] / sqrt(b)`, so `H_b^T = H_b` and `H_b^2 = I_b`.
pub fn fwht_f64(buf: &mut [f64], b: usize) {
    assert!(
        b.is_power_of_two() && b > 0,
        "block size must be power of two"
    );
    assert_eq!(
        buf.len() % b,
        0,
        "buffer length must be divisible by block size"
    );
    let inv_sqrt = 1.0 / (b as f64).sqrt();
    for chunk in buf.chunks_exact_mut(b) {
        let mut len = 1usize;
        while len < b {
            let step = len * 2;
            for base in (0..b).step_by(step) {
                for j in 0..len {
                    let u = chunk[base + j];
                    let v = chunk[base + j + len];
                    chunk[base + j] = u + v;
                    chunk[base + j + len] = u - v;
                }
            }
            len = step;
        }
        for x in chunk.iter_mut() {
            *x *= inv_sqrt;
        }
    }
}

/// Forward 2-stage full-row orthogonal rotation `Q = (I_{NB} ⊗ H_128) · P · (I_{NB} ⊗ H_128)`.
///
/// Cross-block stride bijection `P`: output index `sg * 128 + q` reads input index `q * NB + sg`
/// for `sg in 0..NB`, `q in 0..128`, where `NB = k / 128`.
pub fn full_row_rotate_f64(buf: &mut [f64], k: usize) {
    assert!(
        k > 0 && k.is_multiple_of(HAD_BLOCK),
        "k must be a positive multiple of {HAD_BLOCK}"
    );
    assert!(
        buf.len().is_multiple_of(k),
        "buffer length must be a multiple of k"
    );
    let nb = k / HAD_BLOCK;
    let mut tmp = vec![0.0f64; k];
    for row in buf.chunks_exact_mut(k) {
        fwht_f64(row, HAD_BLOCK);
        for sg in 0..nb {
            for q in 0..HAD_BLOCK {
                tmp[sg * HAD_BLOCK + q] = row[q * nb + sg];
            }
        }
        row.copy_from_slice(&tmp);
        fwht_f64(row, HAD_BLOCK);
    }
}

/// Exact transpose / inverse `Q^T = (I_{NB} ⊗ H_128) · P^{-1} · (I_{NB} ⊗ H_128)`.
pub fn full_row_inv_rotate_f64(buf: &mut [f64], k: usize) {
    assert!(
        k > 0 && k.is_multiple_of(HAD_BLOCK),
        "k must be a positive multiple of {HAD_BLOCK}"
    );
    assert!(
        buf.len().is_multiple_of(k),
        "buffer length must be a multiple of k"
    );
    let nb = k / HAD_BLOCK;
    let mut tmp = vec![0.0f64; k];
    for row in buf.chunks_exact_mut(k) {
        fwht_f64(row, HAD_BLOCK);
        for sg in 0..nb {
            for q in 0..HAD_BLOCK {
                tmp[q * nb + sg] = row[sg * HAD_BLOCK + q];
            }
        }
        row.copy_from_slice(&tmp);
        fwht_f64(row, HAD_BLOCK);
    }
}

/// Exact mid-riser row scalar `c[m] = 0.5 * sum_{k=0}^{K-1} x_rot[m, k]`.
pub fn row_mid_riser_scalar_f64(x_rot: &[f64], m: usize, k: usize) -> Vec<f64> {
    assert_eq!(x_rot.len(), m * k);
    (0..m)
        .map(|r| 0.5 * x_rot[r * k..(r + 1) * k].iter().sum::<f64>())
        .collect()
}

/// CPU `f64` reference for plain `RMSNorm(x, w, eps)`.
pub fn rms_norm_f64(x: &[f64], w: &[f64], m: usize, k: usize, eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), k);
    let mut out = vec![0.0f64; m * k];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        let sq: f64 = xr.iter().map(|v| v * v).sum();
        let inv_rms = 1.0 / (sq / k as f64 + eps).sqrt();
        for c in 0..k {
            out[r * k + c] = xr[c] * inv_rms * w[c];
        }
    }
    out
}

/// CPU `f64` reference for block-128 `RMSNorm + su_inv + H_128` returning `(x_rot, c_blocks)`.
pub fn rms_h128_f64(
    x: &[f64],
    w: &[f64],
    su_inv: &[f64],
    m: usize,
    k: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f64>) {
    assert!(k > 0 && k.is_multiple_of(HAD_BLOCK));
    assert_eq!(su_inv.len(), k);
    let nb = k / HAD_BLOCK;
    let mut y = rms_norm_f64(x, w, m, k, eps);
    let mut c_out = vec![0.0f64; m * nb];
    let half_sqrt_b = 0.5 * (HAD_BLOCK as f64).sqrt();
    for r in 0..m {
        let yr = &mut y[r * k..(r + 1) * k];
        for i in 0..k {
            yr[i] *= su_inv[i];
        }
        for blk in 0..nb {
            c_out[r * nb + blk] = half_sqrt_b * yr[blk * HAD_BLOCK];
        }
        fwht_f64(yr, HAD_BLOCK);
    }
    (y, c_out)
}

/// CPU `f64` reference for fused `rms_hfull`: returns `(x_rot [M, K], c_row [M])`,
/// where `c_row[m] = 0.5 * sum_k x_rot[m, k]`.
pub fn rms_hfull_f64(
    x: &[f64],
    w: &[f64],
    su_inv: &[f64],
    m: usize,
    k: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f64>) {
    assert!(k > 0 && k.is_multiple_of(HAD_BLOCK));
    assert_eq!(su_inv.len(), k);
    let mut y = rms_norm_f64(x, w, m, k, eps);
    for r in 0..m {
        let yr = &mut y[r * k..(r + 1) * k];
        for i in 0..k {
            yr[i] *= su_inv[i];
        }
    }
    full_row_rotate_f64(&mut y, k);
    let c_out = row_mid_riser_scalar_f64(&y, m, k);
    (y, c_out)
}

/// CPU reference for `rms_hfull` with `F16` output activations matching `rms_hfull.metal`:
/// returns `(y_f16_bits [M*K], y_f16_as_f64 [M*K], c_row [M])`.
///
/// Note: `c_row` is computed before rounding `y` to `F16`, matching the hardware kernel.
pub fn rms_hfull_f16(
    x: &[f64],
    w: &[f64],
    su_inv: &[f64],
    m: usize,
    k: usize,
    eps: f64,
) -> (Vec<u16>, Vec<f64>, Vec<f64>) {
    let (y_f64, c_out) = rms_hfull_f64(x, w, su_inv, m, k, eps);
    let bits: Vec<u16> = y_f64.iter().map(|&v| f16_to_bits(v)).collect();
    let y_rounded: Vec<f64> = bits.iter().map(|&b| f16_bits_to_f64(b)).collect();
    (bits, y_rounded, c_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    #[test]
    fn q_is_orthogonal_and_preserves_dot_products() {
        let mut rng = SplitMix64::new(0x1234_5678);
        for k in [128usize, 1152, 2304, 3072] {
            let x: Vec<f64> = (0..k).map(|_| rng.normal_f64()).collect();
            let w: Vec<f64> = (0..k).map(|_| rng.normal_f64()).collect();
            let orig_dot: f64 = x.iter().zip(&w).map(|(a, b)| a * b).sum();

            let mut x_rot = x.clone();
            let mut w_rot = w.clone();
            full_row_rotate_f64(&mut x_rot, k);
            full_row_rotate_f64(&mut w_rot, k);
            let rot_dot: f64 = x_rot.iter().zip(&w_rot).map(|(a, b)| a * b).sum();
            assert!(
                (orig_dot - rot_dot).abs() < 1e-11 * orig_dot.abs().max(1.0),
                "K={k}: dot mismatch {orig_dot} vs {rot_dot}"
            );

            // Q^T (Q x) == x and Q (Q^T x) == x
            let mut x_back = x_rot.clone();
            full_row_inv_rotate_f64(&mut x_back, k);
            for (i, (&a, &b)) in x.iter().zip(&x_back).enumerate() {
                assert!((a - b).abs() < 1e-12, "K={k} idx={i}: {a} vs {b}");
            }
            let mut w_inv = w.clone();
            full_row_inv_rotate_f64(&mut w_inv, k);
            full_row_rotate_f64(&mut w_inv, k);
            for (i, (&a, &b)) in w.iter().zip(&w_inv).enumerate() {
                assert!((a - b).abs() < 1e-12, "K={k} idx={i}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn mid_riser_stage1_identity_matches_direct_sum() {
        let mut rng = SplitMix64::new(0xBEEF_CAFE);
        for k in [128usize, 1152, 2304, 3072] {
            let nb = k / HAD_BLOCK;
            let x: Vec<f64> = (0..k).map(|_| rng.normal_f64()).collect();
            let mut stage1 = x.clone();
            fwht_f64(&mut stage1, HAD_BLOCK);
            let fast_c = 0.5 * (HAD_BLOCK as f64).sqrt() * stage1[..nb].iter().sum::<f64>();

            let mut x_rot = x.clone();
            full_row_rotate_f64(&mut x_rot, k);
            let direct_c = row_mid_riser_scalar_f64(&x_rot, 1, k)[0];
            assert!(
                (fast_c - direct_c).abs() < 1e-12,
                "K={k}: fast_c={fast_c} direct_c={direct_c}"
            );
        }
    }
}
