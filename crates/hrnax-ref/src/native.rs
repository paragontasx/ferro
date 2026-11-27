//! Exact `f64` decoders and reference matmuls for the release's own expert formats and for
//! dense BF16 / BF12 attention (Plan N, Gate N0). Every decoder works from raw bytes by bit
//! fields (no lookup tables), so it can check both the Metal kernels and the existing
//! [`crate::FP4_E2M1_LUT`].
//!
//! | tier | value | stored |
//! |---|---|---|
//! | NVFP4 | `code × scale × g` | OCP E2M1 codes, 2 per byte (low nibble = even k); OCP E4M3 scale per 16 consecutive k; FP32 `g` per matrix |
//! | MXFP8 | `code × 2^(e − 127)` | OCP E4M3 codes; E8M0 `e` per 32 consecutive k |
//! | BF16 | as stored | `[N, K]` BF16 |
//! | BF12 | BF16 with a per-row exponent base | sign + 4-bit exponent field + 7 mantissa bits (8-bit hi plane + 4-bit lo plane) |

/// Weights per NVFP4 scale block.
pub const NVFP4_BLOCK: usize = 16;
/// Weights per MXFP8 scale block.
pub const MXFP8_BLOCK: usize = 32;

/// OCP E2M1 (FP4) code `0..=15` to `f64`: sign bit 3, exponent bits 2:1 (bias 1), mantissa bit 0.
/// Exponent 0 is subnormal (`m × 0.5`). Code 8 is negative zero. Panics on codes above 15.
pub fn e2m1_to_f64(code: u8) -> f64 {
    assert!(code <= 15, "E2M1 code {code} out of range");
    let sign = if code & 0x8 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((code >> 1) & 0x3);
    let m = f64::from(code & 0x1);
    let mag = if e == 0 {
        m * 0.5
    } else {
        (1.0 + m * 0.5) * 2f64.powi(e - 1)
    };
    sign * mag
}

/// OCP E4M3 (`float8_e4m3fn`) byte to `f64`: sign bit 7, exponent bits 6:3 (bias 7), mantissa
/// bits 2:0. Exponent 0 is subnormal (`m/8 × 2^-6`). No infinities; `S.1111.111` is NaN.
/// `0x80` is negative zero. Largest finite magnitude 448.
pub fn e4m3_to_f64(byte: u8) -> f64 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((byte >> 3) & 0xF);
    let m = f64::from(byte & 0x7);
    if e == 0xF && (byte & 0x7) == 0x7 {
        return f64::NAN;
    }
    let mag = if e == 0 {
        m / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f64.powi(e - 7)
    };
    sign * mag
}

/// OCP E8M0 shared scale byte to `f64`: `2^(e − 127)`; `0xFF` is NaN. `0x00` is `2^-127`.
pub fn e8m0_to_f64(byte: u8) -> f64 {
    if byte == 0xFF {
        return f64::NAN;
    }
    2f64.powi(i32::from(byte) - 127)
}

/// BF16 bits to `f64` (exact; subnormals, signed zeros, infinities and NaN kept).
pub fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Round an `f32` to BF16 bits (round to nearest even; NaN stays NaN).
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return ((b >> 16) as u16) | 0x0040;
    }
    let lsb = (b >> 16) & 1;
    ((b.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

/// Round an `f64` to the nearest BF16 value (via `f32`, as the hardware converts) and return it as `f64`.
pub fn bf16_round_f64(v: f64) -> f64 {
    bf16_to_f64(f32_to_bf16_bits(v as f32))
}

/// Decode an NVFP4 matrix `[n, k]` from raw bytes: `codes` holds `n * k / 2` bytes (low nibble =
/// even k), `scales` holds `n * k / 16` E4M3 bytes (row-major, one per 16 consecutive k), `g` is
/// the matrix's FP32 global scale. Returns `code × scale × g` row-major.
pub fn decode_nvfp4(codes: &[u8], scales: &[u8], g: f32, n: usize, k: usize) -> Vec<f64> {
    assert!(k.is_multiple_of(NVFP4_BLOCK), "k={k} not a multiple of 16");
    assert_eq!(codes.len(), n * k / 2, "NVFP4 code bytes");
    assert_eq!(scales.len(), n * k / NVFP4_BLOCK, "NVFP4 scale bytes");
    let gf = f64::from(g);
    let mut out = Vec::with_capacity(n * k);
    for row in 0..n {
        for col in 0..k {
            let byte = codes[(row * k + col) / 2];
            let code = if col.is_multiple_of(2) {
                byte & 0xF
            } else {
                byte >> 4
            };
            let s = e4m3_to_f64(scales[(row * k + col) / NVFP4_BLOCK]);
            out.push(e2m1_to_f64(code) * s * gf);
        }
    }
    out
}

/// Decode an MXFP8 matrix `[n, k]` from raw bytes: `codes` holds `n * k` E4M3 bytes, `scales`
/// holds `n * k / 32` E8M0 bytes (one per 32 consecutive k). Returns `code × 2^(e − 127)`.
pub fn decode_mxfp8(codes: &[u8], scales: &[u8], n: usize, k: usize) -> Vec<f64> {
    assert!(k.is_multiple_of(MXFP8_BLOCK), "k={k} not a multiple of 32");
    assert_eq!(codes.len(), n * k, "MXFP8 code bytes");
    assert_eq!(scales.len(), n * k / MXFP8_BLOCK, "MXFP8 scale bytes");
    codes
        .iter()
        .enumerate()
        .map(|(i, &c)| e4m3_to_f64(c) * e8m0_to_f64(scales[i / MXFP8_BLOCK]))
        .collect()
}

/// Decode a BF16 matrix from little-endian bytes.
pub fn decode_bf16_le(bytes: &[u8]) -> Vec<f64> {
    assert!(bytes.len().is_multiple_of(2));
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f64(u16::from_le_bytes(*b)))
        .collect()
}

/// Per-row largest MXFP8 E8M0 exponent byte (`[n]`), the base a lossless half-precision tile
/// decode folds out (`code × 2^(e − e_row)` in half, `2^(e_row − 127)` applied per output column).
pub fn mxfp8_row_max_exp(scales: &[u8], n: usize, k: usize) -> Vec<u8> {
    let nb = k / MXFP8_BLOCK;
    assert_eq!(scales.len(), n * nb);
    (0..n)
        .map(|r| *scales[r * nb..(r + 1) * nb].iter().max().unwrap_or(&0))
        .collect()
}

/// Whether every weight of an MXFP8 matrix is exactly representable in IEEE half after folding
/// out the per-row base `e_row` (needs `e_row − e ≤ 15` for every block holding a non-zero code
/// whose lowest set bit would otherwise fall below half's 2^-24 grid).
pub fn mxfp8_half_fold_exact(codes: &[u8], scales: &[u8], n: usize, k: usize) -> bool {
    let rows_e = mxfp8_row_max_exp(scales, n, k);
    let nb = k / MXFP8_BLOCK;
    for r in 0..n {
        for b in 0..nb {
            let shift = i32::from(scales[r * nb + b]) - i32::from(rows_e[r]);
            for &c in &codes[(r * k + b * MXFP8_BLOCK)..(r * k + (b + 1) * MXFP8_BLOCK)] {
                let v = e4m3_to_f64(c) * 2f64.powi(shift);
                if v.is_nan() || f64::from(half::f16::from_f64(v).to_f32()) != v {
                    return false;
                }
            }
        }
    }
    true
}

/// BF12 row encoding (Plan N §9.2): per row a base exponent `e_top` (largest BF16 biased exponent
/// in the row); per weight `hi = sign<<7 | f<<3 | mant7>>4` and a `lo` nibble `mant7 & 0xF`, where
/// `f = e − e_top + 15` for `e ≥ e_top − 14` (exact) and `f = 0` below (rounded onto the 2^-21 grid
/// relative to `2^(e_top − 127)`). Decoding by bit placement gives the half `h = sign<<15 | f<<10 |
/// mant7<<3` and `w = h × 2^(e_top − 127)`. `lo` is packed 2 per byte, low nibble = even k.
pub struct Bf12Row {
    pub e_top: u8,
    pub hi: Vec<u8>,
    pub lo: Vec<u8>,
}

/// Encode one row of BF16 bits as BF12. Panics on infinities or NaN.
pub fn bf12_encode_row(bits: &[u16]) -> Bf12Row {
    assert!(bits.len().is_multiple_of(2));
    let e_top = bits
        .iter()
        .map(|&b| {
            assert!((b >> 7) & 0xFF != 0xFF, "BF12 cannot hold inf/NaN");
            ((b >> 7) & 0xFF) as u8
        })
        .max()
        .unwrap_or(0);
    let row_scale = 2f64.powi(i32::from(e_top) - 127);
    let mut hi = Vec::with_capacity(bits.len());
    let mut lo = vec![0u8; bits.len() / 2];
    for (i, &b) in bits.iter().enumerate() {
        let sign = ((b >> 15) & 1) as u8;
        let e = i32::from((b >> 7) & 0xFF);
        let (f, mant7) = if e >= i32::from(e_top) - 14 && e != 0 {
            ((e - i32::from(e_top) + 15) as u8, (b & 0x7F) as u8)
        } else {
            // Below the exact range: nearest multiple of 2^-21 × row_scale (ties to even).
            let mag = bf16_to_f64(b & 0x7FFF) / row_scale;
            let q = (mag * 2f64.powi(21)).round_ties_even();
            if q >= 128.0 {
                (1u8, 0u8) // rounds up into the smallest exact binade (2^-14 × row_scale)
            } else {
                (0u8, q as u8)
            }
        };
        hi.push((sign << 7) | (f << 3) | (mant7 >> 4));
        if i.is_multiple_of(2) {
            lo[i / 2] |= mant7 & 0xF;
        } else {
            lo[i / 2] |= (mant7 & 0xF) << 4;
        }
    }
    Bf12Row { e_top, hi, lo }
}

/// Decode one BF12 row to `f64`.
pub fn bf12_decode_row(row: &Bf12Row) -> Vec<f64> {
    let row_scale = 2f64.powi(i32::from(row.e_top) - 127);
    row.hi
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            let lo = if i.is_multiple_of(2) {
                row.lo[i / 2] & 0xF
            } else {
                row.lo[i / 2] >> 4
            };
            let half_bits =
                (u16::from(h & 0x80) << 8) | (u16::from(h & 0x7F) << 7) | (u16::from(lo) << 3);
            f64::from(half::f16::from_bits(half_bits).to_f32()) * row_scale
        })
        .collect()
}

/// Exact `f64` `out[m, n] = Σ_k x[m, k] · w[n, k]` for an already decoded weight matrix.
pub fn matmul_dense_f64(x: &[f64], w: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), n * k);
    let mut out = vec![0.0f64; m * n];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let wr = &w[c * k..(c + 1) * k];
            out[r * n + c] = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
        }
    }
    out
}

/// Encode an `f64` as the nearest OCP E4M3 byte (ties to even, saturating at ±448, NaN → `0x7F`).
/// Used only to build synthetic fixtures.
pub fn f64_to_e4m3(v: f64) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0 };
    let mut best = 0u8;
    let mut best_err = f64::INFINITY;
    for b in 0u8..=0x7E {
        let err = (e4m3_to_f64(b) - v.abs()).abs();
        if err < best_err || (err == best_err && b & 1 == 0) {
            best_err = err;
            best = b;
        }
    }
    sign | best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::FP4_E2M1_LUT;

    #[test]
    fn e2m1_all_codes_match_ocp_table() {
        for c in 0u8..16 {
            let v = e2m1_to_f64(c);
            assert_eq!(v.to_bits(), FP4_E2M1_LUT[c as usize].to_bits(), "code {c}");
        }
        assert!(e2m1_to_f64(8).is_sign_negative() && e2m1_to_f64(8) == 0.0);
        assert_eq!(e2m1_to_f64(7), 6.0);
        assert_eq!(e2m1_to_f64(15), -6.0);
        assert_eq!(e2m1_to_f64(1), 0.5);
    }

    #[test]
    fn e4m3_edges() {
        assert_eq!(e4m3_to_f64(0x00), 0.0);
        assert!(e4m3_to_f64(0x80).is_sign_negative() && e4m3_to_f64(0x80) == 0.0);
        assert_eq!(e4m3_to_f64(0x01), 2f64.powi(-9)); // smallest subnormal
        assert_eq!(e4m3_to_f64(0x07), 7.0 * 2f64.powi(-9)); // largest subnormal
        assert_eq!(e4m3_to_f64(0x08), 2f64.powi(-6)); // smallest normal
        assert_eq!(e4m3_to_f64(0x7E), 448.0); // max
        assert_eq!(e4m3_to_f64(0xFE), -448.0);
        assert!(e4m3_to_f64(0x7F).is_nan() && e4m3_to_f64(0xFF).is_nan());
        assert_eq!(e4m3_to_f64(0x38), 1.0);
        assert_eq!(e4m3_to_f64(0x78), 256.0);
        // All finite values are distinct and strictly increasing over 0x00..=0x7E.
        for b in 0u8..0x7E {
            assert!(e4m3_to_f64(b) < e4m3_to_f64(b + 1), "byte {b:#x}");
        }
        // Every finite E4M3 value is exact in IEEE half and in f32 (the kernels decode through both).
        for b in 0u8..=0xFE {
            let v = e4m3_to_f64(b);
            if v.is_nan() {
                continue;
            }
            assert_eq!(f64::from(half::f16::from_f64(v).to_f32()), v, "byte {b:#x}");
        }
    }

    #[test]
    fn e4m3_encoder_round_trips() {
        for b in 0u8..=0xFE {
            if b & 0x7F == 0x7F {
                continue;
            }
            let v = e4m3_to_f64(b);
            let back = f64_to_e4m3(v);
            assert_eq!(e4m3_to_f64(back).to_bits(), v.to_bits(), "byte {b:#x}");
        }
        assert_eq!(f64_to_e4m3(1e9), 0x7E);
        assert_eq!(f64_to_e4m3(-1e9), 0xFE);
    }

    #[test]
    fn e8m0_edges() {
        assert_eq!(e8m0_to_f64(127), 1.0);
        assert_eq!(e8m0_to_f64(0), 2f64.powi(-127));
        assert_eq!(e8m0_to_f64(254), 2f64.powi(127));
        assert!(e8m0_to_f64(255).is_nan());
    }

    #[test]
    fn e2m1_times_e4m3_is_exact_in_half_and_bf16() {
        for c in 0u8..16 {
            for s in 0u8..=0xFE {
                let v = e2m1_to_f64(c) * e4m3_to_f64(s);
                if v.is_nan() {
                    continue;
                }
                assert_eq!(
                    f64::from(half::f16::from_f64(v).to_f32()),
                    v,
                    "c={c} s={s:#x}"
                );
                assert_eq!(bf16_round_f64(v), v, "bf16 c={c} s={s:#x}");
            }
        }
    }

    #[test]
    fn nvfp4_decode_layout_and_edges() {
        // One row of 32: block 0 scale 1.0, block 1 subnormal scale 2^-9; g = 0.25.
        let codes: Vec<u8> = (0..32u8).map(|i| i % 16).collect();
        let packed = crate::quant::pack_fp4_e2m1_le(&codes);
        assert_eq!(packed[0], 0x10); // low nibble = even k
        let scales = [0x38u8, 0x01];
        let w = decode_nvfp4(&packed, &scales, 0.25, 1, 32);
        for (i, &c) in codes.iter().enumerate() {
            let s = if i < 16 { 1.0 } else { 2f64.powi(-9) };
            assert_eq!(
                w[i].to_bits(),
                (FP4_E2M1_LUT[c as usize] * s * 0.25).to_bits()
            );
        }
        // Negative zero code with a negative scale gives +0.
        let w = decode_nvfp4(&[0x88; 8], &[0xB8], 1.0, 1, 16);
        assert!(w.iter().all(|v| *v == 0.0 && !v.is_sign_negative()));
        // Max magnitude: 6 × 448 × g.
        let w = decode_nvfp4(&[0x77; 8], &[0x7E], 2.0, 1, 16);
        assert!(w.iter().all(|&v| v == 6.0 * 448.0 * 2.0));
    }

    #[test]
    fn mxfp8_decode_layout_and_edges() {
        let codes: Vec<u8> = (0..64u32).map(|i| (i * 5) as u8).collect();
        let scales = [127u8, 0];
        let w = decode_mxfp8(&codes, &scales, 1, 64);
        for (i, &c) in codes.iter().enumerate() {
            let want = e4m3_to_f64(c) * if i < 32 { 1.0 } else { 2f64.powi(-127) };
            assert!(w[i].to_bits() == want.to_bits() || (w[i].is_nan() && want.is_nan()));
        }
        let w = decode_mxfp8(&[0x7E; 32], &[254], 1, 32);
        assert!(w.iter().all(|&v| v == 448.0 * 2f64.powi(127)));
        assert!(
            decode_mxfp8(&[0x80; 32], &[127], 1, 32)
                .iter()
                .all(|v| *v == 0.0 && v.is_sign_negative())
        );
    }

    #[test]
    fn mxfp8_half_fold_detects_wide_rows() {
        let codes = vec![0x01u8; 64]; // smallest subnormal code everywhere
        assert!(mxfp8_half_fold_exact(&codes, &[120, 105], 1, 64)); // spread 15: 2^-9·2^-15 = 2^-24 ok
        assert!(!mxfp8_half_fold_exact(&codes, &[120, 104], 1, 64)); // spread 16 underflows
        assert_eq!(mxfp8_row_max_exp(&[3, 9, 7, 1], 2, 64), vec![9, 7]);
    }

    #[test]
    fn bf16_rounding_and_decode() {
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(bf16_to_f64(0x8000).to_bits(), (-0.0f64).to_bits());
        assert_eq!(bf16_to_f64(0x0001), f64::from(f32::from_bits(0x0001_0000)));
        // Ties to even: 1 + 2^-8 is halfway between 1 and 1 + 2^-7.
        assert_eq!(f32_to_bf16_bits(1.0 + 2f32.powi(-8)), 0x3F80);
        assert_eq!(f32_to_bf16_bits(1.0 + 3.0 * 2f32.powi(-8)), 0x3F82);
        assert_eq!(decode_bf16_le(&[0x80, 0x3F, 0x00, 0xC0]), vec![1.0, -2.0]);
    }

    #[test]
    fn bf12_exact_in_range_and_bounded_below() {
        let mut rng = crate::rng::SplitMix64::new(0xBF12);
        let bits: Vec<u16> = (0..4096)
            .map(|_| {
                f32_to_bf16_bits(
                    (rng.normal_f64() * 0.02 * 2f64.powf(rng.normal_f64() * 3.0)) as f32,
                )
            })
            .collect();
        let row = bf12_encode_row(&bits);
        let dec = bf12_decode_row(&row);
        let top = 2f64.powi(i32::from(row.e_top) - 127);
        for (i, &b) in bits.iter().enumerate() {
            let w = bf16_to_f64(b);
            let e = i32::from((b >> 7) & 0xFF);
            if e >= i32::from(row.e_top) - 14 && e != 0 {
                assert_eq!(dec[i].to_bits(), w.to_bits(), "exact range, i={i}");
            } else {
                assert!((dec[i] - w).abs() <= 2f64.powi(-22) * top, "i={i}");
            }
        }
        // Edge cases: zeros, a BF16 subnormal and the largest finite value in one row.
        let edge = [0x0000u16, 0x8000, 0x0001, 0x7F7F, 0xFF7F, 0x3F80];
        let row = bf12_encode_row(&edge);
        let dec = bf12_decode_row(&row);
        assert_eq!(row.e_top, 0xFE);
        assert_eq!(dec[0], 0.0);
        assert_eq!(dec[1], 0.0);
        assert_eq!(dec[3], bf16_to_f64(0x7F7F));
        assert_eq!(dec[4], bf16_to_f64(0xFF7F));
        assert_eq!(dec[2], 0.0); // far below the row's range
        assert_eq!(dec[5], 0.0); // 1.0 is 2^-127 of the row max
    }

    #[test]
    fn matmul_dense_small() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let w = [1.0, 0.5, -1.0, 2.0];
        assert_eq!(matmul_dense_f64(&x, &w, 2, 2, 2), vec![2.0, 3.0, 5.0, 5.0]);
    }
}
