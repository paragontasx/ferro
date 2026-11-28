//! Reference FP64 oracle and bijection validator for the `hrnax-v4` Zipf-split unembed head
//! (`HeadTier::ZipfT8T4`): exact H_128 -> P -> H_128 rotated F16 activation input, hot `T8`
//! (`I8`) rows `0..N8`, cold `T4` (`U8` packed two's-complement int4) rows `N8..V`, per-row `F16`
//! scales, `c`-row mid-riser correction, canonical `hrq_vocab_perm` scatter, and optional FP32
//! tanh logit softcapping.

/// Returns `true` iff `perm.len() == vocab` and every integer `0..vocab as u32` appears once.
pub fn validate_vocab_perm(perm: &[u32], vocab: usize) -> bool {
    if perm.len() != vocab || vocab > u32::MAX as usize {
        return false;
    }
    let mut seen = vec![0u64; vocab.div_ceil(64)];
    for &v in perm {
        let idx = v as usize;
        if idx >= vocab {
            return false;
        }
        let w = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if (seen[w] & bit) != 0 {
            return false;
        }
        seen[w] |= bit;
    }
    true
}

/// Unpack low/high signed 4-bit two's-complement nibbles from a packed byte (`k` even = low
/// nibble, `k` odd = high nibble; range `[-8, +7]`).
#[inline]
pub fn unpack_t4_pair(byte: u8) -> (i8, i8) {
    let lo = ((byte & 0x0F) as i8) << 4 >> 4;
    let hi = ((byte >> 4) as i8) << 4 >> 4;
    (lo, hi)
}

/// Pack two signed 4-bit two's-complement values in `[-8, +7]` into one `U8` byte (`lo` even `k`,
/// `hi` odd `k`).
#[inline]
pub fn pack_t4_pair(lo: i8, hi: i8) -> u8 {
    ((lo as u8) & 0x0F) | (((hi as u8) & 0x0F) << 4)
}

/// Exact `f64` forward reference for a Zipf-split unembed head from pre-rotated `x_rot` (`[M, K]`)
/// and mid-riser correction `c` (`[M]`).
///
/// Row ordering:
/// - `r in 0..n8`: reads `w_t8[r * K .. (r + 1) * K]` (`i8`) and `s_t8[r]`.
/// - `r in n8..vocab`: reads packed `w_t4[(r - n8) * (K / 2) ..]` (`u8`) and `s_t4[r - n8]`.
/// - Both write `logits[m * keep_vocab + vocab_id]` when `vocab_id = perm[r] < keep_vocab`.
/// - When `cap > 0.0`, applies `tanh(val / cap) * cap` in `f64`.
#[allow(clippy::too_many_arguments)]
pub fn zipf_head_forward_f64(
    x_rot_f64: &[f64],
    c_f64: &[f64],
    w_t8: &[i8],
    s_t8: &[f64],
    w_t4: &[u8],
    s_t4: &[f64],
    perm: &[u32],
    m: usize,
    k: usize,
    n8: usize,
    keep_vocab: usize,
    cap: f64,
) -> Vec<f64> {
    let vocab = perm.len();
    let n4 = vocab - n8;
    assert!(k.is_multiple_of(2));
    assert!(keep_vocab <= vocab);
    assert!(
        validate_vocab_perm(perm, vocab),
        "invalid vocab permutation"
    );
    assert_eq!(x_rot_f64.len(), m * k);
    assert_eq!(c_f64.len(), m);
    assert_eq!(w_t8.len(), n8 * k);
    assert_eq!(s_t8.len(), n8);
    assert_eq!(w_t4.len(), n4 * (k / 2));
    assert_eq!(s_t4.len(), n4);

    let mut out = vec![0.0f64; m * keep_vocab];
    for row in 0..m {
        let xr = &x_rot_f64[row * k..(row + 1) * k];
        let c = c_f64[row];
        let dst = &mut out[row * keep_vocab..(row + 1) * keep_vocab];
        for r in 0..n8 {
            let wr = &w_t8[r * k..(r + 1) * k];
            let mut dot = 0.0f64;
            for j in 0..k {
                dot += f64::from(wr[j]) * xr[j];
            }
            let mut val = s_t8[r] * (dot + c);
            if cap > 0.0 {
                val = (val / cap).tanh() * cap;
            }
            let vid = perm[r] as usize;
            if vid < keep_vocab {
                dst[vid] = val;
            }
        }
        let k2 = k / 2;
        for r4 in 0..n4 {
            let wr = &w_t4[r4 * k2..(r4 + 1) * k2];
            let mut dot = 0.0f64;
            for j2 in 0..k2 {
                let (lo, hi) = unpack_t4_pair(wr[j2]);
                dot += f64::from(lo) * xr[2 * j2] + f64::from(hi) * xr[2 * j2 + 1];
            }
            let mut val = s_t4[r4] * (dot + c);
            if cap > 0.0 {
                val = (val / cap).tanh() * cap;
            }
            let vid = perm[n8 + r4] as usize;
            if vid < keep_vocab {
                dst[vid] = val;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perm_validation_catches_duplicates_and_oob() {
        assert!(validate_vocab_perm(&[2, 0, 3, 1], 4));
        assert!(!validate_vocab_perm(&[0, 1, 1, 3], 4));
        assert!(!validate_vocab_perm(&[0, 1, 2, 4], 4));
        assert!(!validate_vocab_perm(&[0, 1], 4));
    }

    #[test]
    fn t4_pair_roundtrip_and_zipf_oracle_scatter() {
        for a in -8i8..=7 {
            for b in -8i8..=7 {
                assert_eq!(unpack_t4_pair(pack_t4_pair(a, b)), (a, b));
            }
        }
        let perm = [3u32, 1, 0, 2];
        let x = [1.0, -2.0, 0.5, 0.25];
        let c = [0.5];
        let w_t8 = [1i8, 2, 3, 4, -1, 0, 2, -2];
        let s_t8 = [0.5, 2.0];
        let w_t4 = [
            pack_t4_pair(2, -1),
            pack_t4_pair(0, 4),
            pack_t4_pair(-3, 1),
            pack_t4_pair(2, -4),
        ];
        let s_t4 = [1.5, 0.25];
        let out = zipf_head_forward_f64(&x, &c, &w_t8, &s_t8, &w_t4, &s_t4, &perm, 1, 4, 2, 4, 0.0);
        // r=0 -> vid 3: 0.5 * ((1 - 4 + 1.5 + 1) + 0.5) = 0.0
        // r=1 -> vid 1: 2.0 * ((-1 + 0 + 1 - 0.5) + 0.5) = 0.0
        // r4=0 (r=2) -> vid 0: 1.5 * ((2 + 2 + 0 + 1) + 0.5) = 8.25
        // r4=1 (r=3) -> vid 2: 0.25 * ((-3 - 2 + 1 - 1) + 0.5) = -1.125
        assert!((out[0] - 8.25).abs() < 1e-12);
        assert!(out[1].abs() < 1e-12);
        assert!((out[2] + 1.125).abs() < 1e-12);
        assert!(out[3].abs() < 1e-12);
    }
}
