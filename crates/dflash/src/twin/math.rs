//! The twin's arithmetic for the drafter's fresh kernels (notes §8): the two-tap grouped conv, RoPE, the block
//! attention, the soft cap. Linears, norms, SiLU and adds are `ops::cpu`'s twins, called from `forward`.
#![allow(clippy::needless_range_loop)] // index loops over parallel buffers read clearer here

use gpu_rt::Elem;
use ops::cpu::{fadd, fdiv, fmul, round};

const BF: Elem = Elem::BF16;

/// `ops::cpu::matmul` for one weight `[out][inp]` over `rows` rows, BF16 out.
pub fn linear(w: &[f32], out: usize, inp: usize, x: &[f32], rows: usize) -> Vec<f32> {
    debug_assert_eq!(w.len(), out * inp);
    debug_assert_eq!(x.len(), rows * inp);
    ops::cpu::matmul(w, 1, out, inp, x, rows, BF)
}

/// RMS norm with weight over rows of `d`, BF16 out.
pub fn rms(x: &[f32], d: usize, w: &[f32], eps: f32) -> Vec<f32> {
    ops::cpu::rms_norm(x, x.len() / d, d, Some(w), eps, BF)
}

/// One side of a two-tap grouped conv over a block's rows (notes §4.3). `delta` is the sublayer's kernel projection,
/// `[rows][2 sides][2 taps][groups]`; `base` is `base_kernel`, `[2 sides][2 taps][hidden]`. Row 0 is the block's
/// first row: its tap 1 reads zero.
///
/// `c = BF16(base + delta)`; `out = BF16(c0 · x_t)`; for t ≥ 1 `out = BF16(out + BF16(c1 · x_{t−1}))`.
pub fn conv2tap(
    x: &[f32],
    rows: usize,
    hidden: usize,
    group: usize,
    delta: &[f32],
    base: &[f32],
    side: usize,
) -> Vec<f32> {
    let groups = hidden / group;
    let per_row = 2 * 2 * groups;
    debug_assert_eq!(delta.len(), rows * per_row);
    debug_assert_eq!(base.len(), 2 * 2 * hidden);
    let mut out = vec![0f32; rows * hidden];
    for t in 0..rows {
        for ch in 0..hidden {
            let g = ch / group;
            let coef = |tap: usize| {
                let b = base[(side * 2 + tap) * hidden + ch];
                let d = delta[t * per_row + (side * 2 + tap) * groups + g];
                round(BF, fadd(b, d))
            };
            let mut o = round(BF, fmul(coef(0), x[t * hidden + ch]));
            if t >= 1 {
                let p = round(BF, fmul(coef(1), x[(t - 1) * hidden + ch]));
                o = round(BF, fadd(o, p));
            }
            out[t * hidden + ch] = o;
        }
    }
    out
}

/// The host's RoPE table for one position: `cos`, `sin` of `pos · θ^(−2i/d)` for `i < d/2`, computed in f64 and
/// rounded to f32 once (the GPU reads the same table).
pub fn rope_table(theta: f64, head_dim: usize, pos: u64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut c = Vec::with_capacity(half);
    let mut s = Vec::with_capacity(half);
    for i in 0..half {
        let inv = theta.powf(-((2 * i) as f64) / head_dim as f64);
        let a = pos as f64 * inv;
        c.push(a.cos() as f32);
        s.push(a.sin() as f32);
    }
    (c, s)
}

/// NeoX ("rotate half") RoPE in place on `heads` heads of `head_dim` at one position:
/// `x_i ← BF16(x_i·c − x_j·s)`, `x_j ← BF16(x_j·c + x_i·s)` with `j = i + d/2`.
pub fn rope(x: &mut [f32], heads: usize, head_dim: usize, table: &(Vec<f32>, Vec<f32>)) {
    let half = head_dim / 2;
    for h in 0..heads {
        let base = h * head_dim;
        for i in 0..half {
            let (a, b) = (x[base + i], x[base + i + half]);
            let (c, s) = (table.0[i], table.1[i]);
            x[base + i] = round(BF, fadd(fmul(a, c), -fmul(b, s)));
            x[base + i + half] = round(BF, fadd(fmul(b, c), fmul(a, s)));
        }
    }
}

/// Keys and values one block row attends to, in order: visible ring rows oldest first, then the block's rows.
pub struct Keys<'a> {
    /// `[n][kv_width]` each.
    pub k: Vec<&'a [f32]>,
    pub v: Vec<&'a [f32]>,
}

/// One query row's attention over `keys` (notes §8): per head an FP32 dot ascending over `head_dim`, `× scale`, a max,
/// `exp(s − max)` as f64 `exp` rounded to f32, sums ascending, `BF16(Σ e·v / Σ e)`. GQA: query head `h` reads key
/// head `h / (heads / kv_heads)`.
pub fn attend_row(
    q: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    keys: &Keys<'_>,
) -> Vec<f32> {
    let per = heads / kv_heads;
    let scale = (1.0f64 / (head_dim as f64).sqrt()) as f32;
    let n = keys.k.len();
    let mut out = vec![0f32; heads * head_dim];
    let mut s = vec![0f32; n];
    for h in 0..heads {
        let kh = h / per;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        for j in 0..n {
            let kr = &keys.k[j][kh * head_dim..(kh + 1) * head_dim];
            let mut dot = 0f32;
            for d in 0..head_dim {
                dot = fadd(dot, fmul(qh[d], kr[d]));
            }
            s[j] = fmul(dot, scale);
        }
        let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = s
            .iter()
            .map(|&v| (f64::from(fadd(v, -mx))).exp() as f32)
            .collect();
        let mut sum = 0f32;
        for &x in &e {
            sum = fadd(sum, x);
        }
        for d in 0..head_dim {
            let mut acc = 0f32;
            for j in 0..n {
                acc = fadd(acc, fmul(e[j], keys.v[j][kh * head_dim + d]));
            }
            out[h * head_dim + d] = round(BF, fdiv(acc, sum));
        }
    }
    out
}

/// `cap · tanh(x / cap)`, computed in f64 from the f32 value and rounded to f32 once.
pub fn softcap(x: f32, cap: f32) -> f32 {
    let c = f64::from(cap);
    (c * (f64::from(x) / c).tanh()) as f32
}
