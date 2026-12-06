//! Bit-ring extraction and `tensor_core_perm` 16x16 tile decoding.

use half::f16;

use crate::codebook::{Codebook, decode_codeword_e4m3_bits, decode_codeword_f16};

/// Maps tile stream slot `t` in `0..256` to `(row, col)` inside a `16x16` weight tile.
#[inline]
pub const fn slot_to_rc(t: usize) -> (usize, usize) {
    let q = t >> 3;
    let j = t & 7;
    let row = (q & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
    let col = (q >> 2) + 8 * ((j >> 2) & 1);
    (row, col)
}

/// Extracts the 16-bit codeword for `slot` (`0..256`) from a tile's `n` `u16` halfwords.
///
/// The `n` (`n` even, `16 <= n <= 128`, `K = n / 16`) little-endian `u16` halfwords form
/// `n / 2` little-endian `u32` words read MSB-first as a ring of `R = 16 * n` bits.
/// Slot `t` ends at ring bit `E(t) = ((t + 1) * n) >> 4` and occupies `[E(t) - 16, E(t)) mod R`.
#[inline]
pub fn extract_codeword(tile_u16: &[u16], n: usize, slot: usize) -> u16 {
    debug_assert_eq!(tile_u16.len(), n);
    debug_assert!((16..=128).contains(&n) && n.is_multiple_of(2));
    debug_assert!(slot < 256);

    let ring_bits = 16 * n;
    let end = ((slot + 1) * n) >> 4;
    let start = (end + ring_bits - 16) % ring_bits;

    let read_ring_bit = |pos: usize| -> u16 {
        let p = pos % ring_bits;
        let word_idx = p >> 5;
        let bit_in_word = p & 31; // 0 = MSB (bit 31) of the u32 word
        let w = u32::from(tile_u16[2 * word_idx]) | (u32::from(tile_u16[2 * word_idx + 1]) << 16);
        ((w >> (31 - bit_in_word)) & 1) as u16
    };

    let mut cw = 0u16;
    for b in 0..16 {
        cw = (cw << 1) | read_ring_bit(start + b);
    }
    cw
}

/// Decodes a single `16x16` tile into `[row * 16 + col]` (`row` = input feature, `col` = output feature).
pub fn decode_tile_f16(tile_u16: &[u16], n: usize, cb: Codebook) -> [f16; 256] {
    let mut out = [f16::ZERO; 256];
    for t in 0..256 {
        let cw = extract_codeword(tile_u16, n, t);
        let (r, c) = slot_to_rc(t);
        out[r * 16 + c] = decode_codeword_f16(cb, cw);
    }
    out
}

/// Decodes an entire trellis tensor `[in_f/16][out_f/16][n]` into row-major inner weights `[in_f][out_f]`.
pub fn decode_matrix_inner_f16(
    trellis: &[u16],
    in_f: usize,
    out_f: usize,
    n: usize,
    cb: Codebook,
) -> Vec<f16> {
    assert!(in_f.is_multiple_of(16) && out_f.is_multiple_of(16));
    let it = in_f / 16;
    let ot = out_f / 16;
    assert_eq!(trellis.len(), it * ot * n);

    let mut inner = vec![f16::ZERO; in_f * out_f];
    for ti in 0..it {
        for to in 0..ot {
            let tile_off = (ti * ot + to) * n;
            let tile = decode_tile_f16(&trellis[tile_off..tile_off + n], n, cb);
            for r in 0..16 {
                let dst_row = ti * 16 + r;
                let dst_col = to * 16;
                inner[dst_row * out_f + dst_col..dst_row * out_f + dst_col + 16]
                    .copy_from_slice(&tile[r * 16..r * 16 + 16]);
            }
        }
    }
    inner
}

/// Decodes an entire trellis tensor `[in_f/16][out_f/16][n]` into transposed FP8 E4M3FN bytes `[out_f][in_f]`.
pub fn decode_matrix_inner_t_e4m3(
    trellis: &[u16],
    in_f: usize,
    out_f: usize,
    n: usize,
    cb: Codebook,
) -> Vec<u8> {
    assert!(in_f.is_multiple_of(16) && out_f.is_multiple_of(16));
    let it = in_f / 16;
    let ot = out_f / 16;
    assert_eq!(trellis.len(), it * ot * n);

    let mut inner_t = vec![0u8; out_f * in_f];
    for ti in 0..it {
        for to in 0..ot {
            let tile_off = (ti * ot + to) * n;
            let slice = &trellis[tile_off..tile_off + n];
            for t in 0..256 {
                let cw = extract_codeword(slice, n, t);
                let (r, c) = slot_to_rc(t);
                let row = ti * 16 + r;
                let col = to * 16 + c;
                inner_t[col * in_f + row] = decode_codeword_e4m3_bits(cb, cw);
            }
        }
    }
    inner_t
}
