//! Multiply-free `Direct-L1` Vector Trellis CPU `f64` reference decoder and purely synthetic
//! `N(0, 1)` Trellis-EM codebooks (`dl1_4b`, `dl1_3b`, `dl1_2b`).
//!
//! Zero real weights ever used: the three `8 KiB` `int8` codebooks are trained purely on i.i.d.
//! `N(0, 1)` Gaussian draws (Gate C1-0) and permuted into Metal bit-sliding order
//! `q = (pf << S_bits) | ps`, `next_state = q >> fresh_bits`.
//!
//! `Direct-L1` codes are exact zero-centered `int8` values (`w_rot_hat[n, k] = s[n] * q[n, k]`)
//! with **NO `+0.5` mid-riser offset**.

use crate::spec::BaseExpertCodec;

/// Purely synthetic `N(0,1)` Trellis-EM codebook for `dl1_4b` (`V=2, L=12, 4 bpw -> 4096 x 2 int8`).
pub const DL1_V2_L12_K4_BYTES: &[u8; 8192] = include_bytes!("../data/dl1_v2_l12_k4.bin");

/// Purely synthetic `N(0,1)` Trellis-EM codebook for `dl1_3b` (`V=2, L=12, 3 bpw -> 4096 x 2 int8`).
pub const DL1_V2_L12_K3_BYTES: &[u8; 8192] = include_bytes!("../data/dl1_v2_l12_k3.bin");

/// Purely synthetic `N(0,1)` Trellis-EM codebook for `dl1_2b` (`V=4, L=11, 2 bpw -> 2048 x 4 int8`).
pub const DL1_V4_L11_K2_BYTES: &[u8; 8192] = include_bytes!("../data/dl1_v4_l11_k2.bin");

/// Purely synthetic `N(0,1)` Trellis-EM codebook for `dl1_2.5b` (`V=2, L=12, fresh=5, 2.5 bpw -> 4096 x 2 int8`).
pub const DL1_V2_L12_F5_BYTES: &[u8; 8192] = include_bytes!("../data/dl1_v2_l12_f5.bin");

/// Purely synthetic `N(0,1)` Trellis-EM codebook for `dl1_3b_fast` (`V=2, L=10, 3 bpw -> 1024 x 2 int8`).
pub const DL1_V2_L10_K3_BYTES: &[u8; 2048] = include_bytes!("../data/dl1_v2_l10_k3.bin");

/// Purely synthetic `N(0,1)` Trellis-EM codebook for `dl1_3.5b` (`V=2, L=12, fresh=7, 3.5 bpw -> 4096 x 2 int8`).
pub const DL1_V2_L12_F7_BYTES: &[u8; 8192] = include_bytes!("../data/dl1_v2_l12_f7.bin");

/// Purely synthetic Student-t(12) Trellis-EM codebook for `dl1_4b_t12` (`V=2, L=12, 4 bpw -> 4096 x 2 int8`).
pub const DL1_V2_L12_K4_T12_BYTES: &[u8; 8192] = include_bytes!("../data/dl1_v2_l12_k4_t12.bin");

/// Purely synthetic Student-t(8) Trellis-EM codebook for `dl1_4b_l13` (`V=2, L=13, 4 bpw -> 8192 x 2 int8`).
pub const DL1_V2_L13_K4_T8_BYTES: &[u8; 16384] = include_bytes!("../data/dl1_v2_l13_k4_t8.bin");

/// Purely synthetic `N(0,1)` Trellis-EM codebook for `dl1_4.5b` (`V=2, L=12, fresh=9, 4.5 bpw -> 4096 x 2 int8`).
pub const DL1_V2_L12_F9_BYTES: &[u8; 8192] = include_bytes!("../data/dl1_v2_l12_f9.bin");

/// Return the raw `int8` codebook bytes for a `Direct-L1` codec, or `None` for `T4`.
pub fn dl1_lut_bytes(codec: BaseExpertCodec) -> Option<&'static [u8]> {
    match codec {
        BaseExpertCodec::T4 => None,
        BaseExpertCodec::Dl1_4b => Some(DL1_V2_L12_K4_BYTES),
        BaseExpertCodec::Dl1_3b => Some(DL1_V2_L12_K3_BYTES),
        BaseExpertCodec::Dl1_2b => Some(DL1_V4_L11_K2_BYTES),
        BaseExpertCodec::Dl1_2p5b => Some(DL1_V2_L12_F5_BYTES),
        BaseExpertCodec::Dl1_3bFast => Some(DL1_V2_L10_K3_BYTES),
        BaseExpertCodec::Dl1_3p5b => Some(DL1_V2_L12_F7_BYTES),
        BaseExpertCodec::Dl1_4bT12 => Some(DL1_V2_L12_K4_T12_BYTES),
        BaseExpertCodec::Dl1_4bL13 => Some(DL1_V2_L13_K4_T8_BYTES),
        BaseExpertCodec::Dl1_4p5b => Some(DL1_V2_L12_F9_BYTES),
    }
}

#[derive(Clone, Copy)]
struct Dl1Params {
    v: usize,
    l_bits: usize,
    fresh_bits: usize,
    bytes_per_blk: usize,
    lut: &'static [u8],
}

fn dl1_params(codec: BaseExpertCodec) -> Dl1Params {
    match codec {
        BaseExpertCodec::Dl1_4b => Dl1Params {
            v: 2,
            l_bits: 12,
            fresh_bits: 8,
            bytes_per_blk: 128,
            lut: DL1_V2_L12_K4_BYTES,
        },
        BaseExpertCodec::Dl1_3b => Dl1Params {
            v: 2,
            l_bits: 12,
            fresh_bits: 6,
            bytes_per_blk: 96,
            lut: DL1_V2_L12_K3_BYTES,
        },
        BaseExpertCodec::Dl1_2b => Dl1Params {
            v: 4,
            l_bits: 11,
            fresh_bits: 8,
            bytes_per_blk: 64,
            lut: DL1_V4_L11_K2_BYTES,
        },
        BaseExpertCodec::Dl1_2p5b => Dl1Params {
            v: 2,
            l_bits: 12,
            fresh_bits: 5,
            bytes_per_blk: 80,
            lut: DL1_V2_L12_F5_BYTES,
        },
        BaseExpertCodec::Dl1_3bFast => Dl1Params {
            v: 2,
            l_bits: 10,
            fresh_bits: 6,
            bytes_per_blk: 96,
            lut: DL1_V2_L10_K3_BYTES,
        },
        BaseExpertCodec::Dl1_3p5b => Dl1Params {
            v: 2,
            l_bits: 12,
            fresh_bits: 7,
            bytes_per_blk: 112,
            lut: DL1_V2_L12_F7_BYTES,
        },
        BaseExpertCodec::Dl1_4bT12 => Dl1Params {
            v: 2,
            l_bits: 12,
            fresh_bits: 8,
            bytes_per_blk: 128,
            lut: DL1_V2_L12_K4_T12_BYTES,
        },
        BaseExpertCodec::Dl1_4bL13 => Dl1Params {
            v: 2,
            l_bits: 13,
            fresh_bits: 8,
            bytes_per_blk: 128,
            lut: DL1_V2_L13_K4_T8_BYTES,
        },
        BaseExpertCodec::Dl1_4p5b => Dl1Params {
            v: 2,
            l_bits: 12,
            fresh_bits: 9,
            bytes_per_blk: 144,
            lut: DL1_V2_L12_F9_BYTES,
        },
        BaseExpertCodec::T4 => panic!("dl1_params called with T4 codec"),
    }
}

/// Read `n_bits` LSB-first from circular `blk` bytes starting at bit `start_bit` modulo `total_bits`.
#[inline]
fn read_circ_bits(blk: &[u8], start_bit: usize, n_bits: usize, total_bits: usize) -> usize {
    let mut val = 0usize;
    for b in 0..n_bits {
        let bit_pos = (start_bit + b) % total_bits;
        let bit = (blk[bit_pos >> 3] >> (bit_pos & 7)) & 1;
        val |= usize::from(bit) << b;
    }
    val
}

/// Unpack one packed `Direct-L1` row (`row_bytes`) of width `k` (`k % 256 == 0`) into signed `i8` codes.
pub fn unpack_dl1_row_i8(codec: BaseExpertCodec, row_bytes: &[u8], k: usize) -> Vec<i8> {
    assert!(codec.is_dl1(), "unpack_dl1_row_i8 requires Direct-L1 codec");
    assert!(
        k > 0 && k.is_multiple_of(256),
        "k={k} must be a non-zero multiple of 256"
    );
    let want_bytes = codec.row_bytes(k as u64) as usize;
    assert_eq!(
        row_bytes.len(),
        want_bytes,
        "row_bytes len {} != expected {want_bytes}",
        row_bytes.len()
    );

    let p = dl1_params(codec);
    let n_blks = k / 256;
    let steps_per_blk = 256 / p.v;
    let total_bits = p.bytes_per_blk * 8;
    let mut out = Vec::with_capacity(k);

    for blk_idx in 0..n_blks {
        let blk = &row_bytes[blk_idx * p.bytes_per_blk..(blk_idx + 1) * p.bytes_per_blk];
        for step in 0..steps_per_blk {
            let start_bit = ((step + 1) * p.fresh_bits + total_bits - p.l_bits) % total_bits;
            let q = read_circ_bits(blk, start_bit, p.l_bits, total_bits);
            let base = q * p.v;
            for j in 0..p.v {
                out.push(p.lut[base + j] as i8);
            }
        }
    }
    out
}

/// Dequantize `[rows, k]` packed `Direct-L1` weights into rotated `f64` values (NO `+0.5` offset).
pub fn dequant_dl1_rows_f64(
    codec: BaseExpertCodec,
    w_bytes: &[u8],
    scales: &[f64],
    rows: usize,
    k: usize,
) -> Vec<f64> {
    assert_eq!(scales.len(), rows);
    let rb = codec.row_bytes(k as u64) as usize;
    assert_eq!(w_bytes.len(), rows * rb);
    let mut out = vec![0.0f64; rows * k];
    for r in 0..rows {
        let s = scales[r];
        let q_row = unpack_dl1_row_i8(codec, &w_bytes[r * rb..(r + 1) * rb], k);
        let dst = &mut out[r * k..(r + 1) * k];
        for c in 0..k {
            dst[c] = s * f64::from(q_row[c]);
        }
    }
    out
}

/// Pure `f64` matrix multiply reference for `Direct-L1` (`out[m, n] = s[n] * sum_k x_rot[m, k] * q[n, k]`).
///
/// No `+ c[m]` mid-riser correction is added because `Direct-L1` codes are zero-centered `int8`.
pub fn matmul_dl1_row_f64(
    codec: BaseExpertCodec,
    x_rot: &[f64],
    w_bytes: &[u8],
    scales: &[f64],
    rows_m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    assert_eq!(x_rot.len(), rows_m * k);
    let w_deq = dequant_dl1_rows_f64(codec, w_bytes, scales, n, k);
    let mut out = vec![0.0f64; rows_m * n];
    for m in 0..rows_m {
        let xr = &x_rot[m * k..(m + 1) * k];
        for r in 0..n {
            let wr = &w_deq[r * k..(r + 1) * k];
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += xr[c] * wr[c];
            }
            out[m * n + r] = acc;
        }
    }
    out
}

/// Exact `f64` reference for one routed expert `e` inside a contiguous 4-tier `hrnax-v6`
/// projection `[E, N, K]` (`T8`, `T6`, `t4_codec`, and optional `t3_codec`).
#[allow(clippy::too_many_arguments)]
pub fn matmul_split_expert_v6_f64(
    x_rot: &[f64],
    counts: crate::SplitTierCounts,
    expert: u32,
    w_t8: &[i8],
    w_t6_hi: &[u8],
    w_t6_lo: &[u8],
    w_t4: &[u8],
    t4_codec: BaseExpertCodec,
    w_t3: &[u8],
    t3_codec: Option<BaseExpertCodec>,
    scales: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    use crate::{SplitTier, matmul_row_f64, matmul_row_t6_packed_f64, unpack_i4_le};

    let e_tot = counts.total() as usize;
    assert_eq!(scales.len(), e_tot * n);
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
            let rb = t4_codec.row_bytes(k as u64) as usize;
            let stride = n * rb;
            let slice = &w_t4[local * stride..(local + 1) * stride];
            if t4_codec.is_dl1() {
                matmul_dl1_row_f64(t4_codec, x_rot, slice, s, m, n, k)
            } else {
                let q4 = unpack_i4_le(slice);
                matmul_row_f64(x_rot, &q4, s, m, n, k)
            }
        }
        SplitTier::T3 => {
            let c3 = t3_codec.expect("t3_codec required for SplitTier::T3");
            assert!(c3.is_sub4_dl1(), "t3_codec must be Direct-L1 sub-4-bit");
            let rb = c3.row_bytes(k as u64) as usize;
            let stride = n * rb;
            let slice = &w_t3[local * stride..(local + 1) * stride];
            matmul_dl1_row_f64(c3, x_rot, slice, s, m, n, k)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a_bytes(data: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    #[test]
    fn dl1_tables_valid_and_nonzero_variance() {
        for (codec, want_len) in [
            (BaseExpertCodec::Dl1_4b, 8192usize),
            (BaseExpertCodec::Dl1_3b, 8192),
            (BaseExpertCodec::Dl1_2b, 8192),
            (BaseExpertCodec::Dl1_2p5b, 8192),
            (BaseExpertCodec::Dl1_3bFast, 2048),
            (BaseExpertCodec::Dl1_3p5b, 8192),
            (BaseExpertCodec::Dl1_4bT12, 8192),
            (BaseExpertCodec::Dl1_4bL13, 16384),
            (BaseExpertCodec::Dl1_4p5b, 8192),
        ] {
            let lut = dl1_lut_bytes(codec).expect("lut");
            assert_eq!(lut.len(), want_len);
            // Sanity check: table hashes are distinct & values span symmetric int8 range.
            assert_ne!(fnv1a_bytes(lut), 0);
            let min_v = lut.iter().map(|&b| b as i8).min().unwrap();
            let max_v = lut.iter().map(|&b| b as i8).max().unwrap();
            assert!(min_v <= -55 && max_v >= 55, "{codec:?}: [{min_v}, {max_v}]");
        }
        assert_ne!(
            fnv1a_bytes(DL1_V2_L12_K4_BYTES),
            fnv1a_bytes(DL1_V2_L12_K3_BYTES)
        );
        assert_ne!(
            fnv1a_bytes(DL1_V2_L12_K4_BYTES),
            fnv1a_bytes(DL1_V4_L11_K2_BYTES)
        );
    }

    #[test]
    fn dl1_unpack_and_matmul_zero_bytes_exact() {
        // Zero bitstream -> always indexes LUT entry q = 0 for every step across all 3 codecs.
        let k = 256usize;
        let n = 4usize;
        for codec in [
            BaseExpertCodec::Dl1_4b,
            BaseExpertCodec::Dl1_3b,
            BaseExpertCodec::Dl1_2b,
            BaseExpertCodec::Dl1_2p5b,
            BaseExpertCodec::Dl1_3bFast,
            BaseExpertCodec::Dl1_3p5b,
            BaseExpertCodec::Dl1_4bT12,
            BaseExpertCodec::Dl1_4bL13,
            BaseExpertCodec::Dl1_4p5b,
        ] {
            let p = dl1_params(codec);
            let rb = codec.row_bytes(k as u64) as usize;
            let row = vec![0u8; rb];
            let q = unpack_dl1_row_i8(codec, &row, k);
            assert_eq!(q.len(), k);
            for (idx, &val) in q.iter().enumerate() {
                assert_eq!(val, p.lut[idx % p.v] as i8, "{codec:?} at {idx}");
            }

            let scales = vec![0.25f64; n];
            let x_rot = vec![1.0f64; k];
            let w_all = vec![0u8; n * rb];
            let y = matmul_dl1_row_f64(codec, &x_rot, &w_all, &scales, 1, n, k);
            let expected_sum: f64 = q.iter().map(|&v| f64::from(v) * 0.25).sum();
            for &val in &y {
                assert!((val - expected_sum).abs() < 1e-12);
            }
        }
    }
}
