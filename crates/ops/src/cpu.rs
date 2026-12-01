//! The CPU twins: every operation's arithmetic in plain Rust, with FP32 intermediates and the
//! same rounding points as its kernel. Values cross as `f32` holding exactly a value of their stored type; outputs are
//! `f32` holding exactly a value of the output type, so `gpu_rt::elem::host::encode_f32` gives the bytes a kernel
//! must write. No GPU.

use std::sync::OnceLock;

use gpu_rt::Elem;
use half::{bf16, f16};

/// `v` rounded to `elem` (F16, BF16 or F32), as the GPU rounds (A12): to BF16 an FP32 subnormal first becomes a signed
/// zero, then round to nearest even; to F16 round to nearest even; F32 unchanged.
pub fn round(elem: Elem, v: f32) -> f32 {
    match elem {
        Elem::BF16 => {
            let v = if v != 0.0 && v.is_subnormal() {
                0.0f32.copysign(v)
            } else {
                v
            };
            bf16::from_f32(v).to_f32()
        }
        Elem::F16 => f16::from_f32(v).to_f32(),
        Elem::F32 => v,
        other => panic!("round: {other:?} is not a float type"),
    }
}

/// `v` with an FP32 subnormal replaced by a zero of its sign. The GPU's FP32 arithmetic treats a subnormal operand as
/// zero and flushes a subnormal result (for example BF16 sigmoid subnormals for x < −87); the twins model every FP32
/// operation through [`fmul`], [`fadd`] and [`fdiv`].
pub fn daz(v: f32) -> f32 {
    if v != 0.0 && v.is_subnormal() {
        0.0f32.copysign(v)
    } else {
        v
    }
}

/// The GPU's FP32 product: subnormal operands and results flushed.
pub fn fmul(a: f32, b: f32) -> f32 {
    daz(daz(a) * daz(b))
}

/// The GPU's FP32 sum: subnormal operands and results flushed.
pub fn fadd(a: f32, b: f32) -> f32 {
    daz(daz(a) + daz(b))
}

/// The GPU's FP32 quotient: subnormal operands and results flushed.
pub fn fdiv(a: f32, b: f32) -> f32 {
    daz(daz(a) / daz(b))
}

/// BF16 bits of `v`, rounded to nearest even from the exact `f64` value (one rounding, no detour through FP32).
pub fn bf16_bits_from_f64(v: f64) -> u16 {
    if v.is_nan() {
        return 0x7FC0;
    }
    let sign: u16 = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = v.abs();
    if a.is_infinite() {
        return sign | 0x7F80;
    }
    if a < f64::from(f32::MIN_POSITIVE) {
        // BF16 subnormal range: units of 2^-133.
        let u = a * 2f64.powi(133);
        let f = u.floor();
        let frac = u - f;
        let mut q = f as u32;
        if frac > 0.5 || (frac == 0.5 && q & 1 == 1) {
            q += 1;
        }
        return sign | q as u16; // q = 128 is the smallest normal's encoding
    }
    let bits = a.to_bits();
    let mut e = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let m = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let mut q = m >> 45;
    let rem = m & ((1u64 << 45) - 1);
    let half = 1u64 << 44;
    if rem > half || (rem == half && q & 1 == 1) {
        q += 1;
    }
    if q == 1 << 8 {
        q >>= 1;
        e += 1;
    }
    if e > 127 {
        return sign | 0x7F80;
    }
    sign | (((e + 127) as u16) << 7) | (q as u16 & 0x7F)
}

fn bf(v: f64) -> f64 {
    f64::from(bf16::from_bits(bf16_bits_from_f64(v)).to_f32())
}

/// Which formula built the BF16 sigmoid table (§4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SigmoidCandidate {
    /// MLX's text with one rounding per step: `e = BF16(exp(|x|))`, `d = BF16(1 + e)`, `y = BF16(1/d)`; `y` for
    /// `x < 0`, else `BF16(1 − y)`.
    A,
    /// `BF16(1/(1 + exp(−x)))`, rounded once.
    B,
}

impl SigmoidCandidate {
    pub fn name(self) -> &'static str {
        match self {
            SigmoidCandidate::A => "A",
            SigmoidCandidate::B => "B",
        }
    }
}

/// The BF16 sigmoid candidate the engine uses: Candidate A (stepwise BF16 rounding matching MLX).
pub const SIGMOID_CANDIDATE: SigmoidCandidate = SigmoidCandidate::A;

/// One entry of a candidate table: the BF16 sigmoid of the BF16 value with bits `bits`.
pub fn sigmoid_entry(c: SigmoidCandidate, bits: u16) -> u16 {
    let x = f64::from(bf16::from_bits(bits).to_f32());
    if x.is_nan() {
        return 0x7FC0;
    }
    match c {
        SigmoidCandidate::A => {
            let e = bf(x.abs().exp());
            let d = bf(1.0 + e);
            let y = bf(1.0 / d);
            bf16_bits_from_f64(if x < 0.0 { y } else { 1.0 - y })
        }
        SigmoidCandidate::B => bf16_bits_from_f64(1.0 / (1.0 + (-x).exp())),
    }
}

/// A whole candidate table, indexed by the input's BF16 bits.
pub fn sigmoid_table_of(c: SigmoidCandidate) -> Vec<u16> {
    (0..=u16::MAX).map(|b| sigmoid_entry(c, b)).collect()
}

/// The engine's BF16 sigmoid table (65,536 entries, `SIGMOID_CANDIDATE`), built once.
pub fn sigmoid_table() -> &'static [u16] {
    static T: OnceLock<Vec<u16>> = OnceLock::new();
    T.get_or_init(|| sigmoid_table_of(SIGMOID_CANDIDATE))
}

fn bits(v: f32) -> u16 {
    bf16::from_f32(v).to_bits()
}

fn from_bits(b: u16) -> f32 {
    bf16::from_bits(b).to_f32()
}

/// `table[bits(x)]` for BF16 `x`.
pub fn sigmoid_bf16(x: &[f32]) -> Vec<f32> {
    let t = sigmoid_table();
    x.iter().map(|&v| from_bits(t[bits(v) as usize])).collect()
}

/// `BF16(x · table[bits(x)])`: the sigmoid rounded to BF16, then one rounding of the (exact) product.
pub fn silu_bf16(x: &[f32]) -> Vec<f32> {
    let t = sigmoid_table();
    x.iter()
        .map(|&v| round(Elem::BF16, fmul(v, from_bits(t[bits(v) as usize]))))
        .collect()
}

/// `OutT(x)`. Between equal types it is the identity (the kernel copies bits: a BF16 subnormal survives).
pub fn cast(x: &[f32], x_elem: Elem, out: Elem) -> Vec<f32> {
    if x_elem == out {
        return x.to_vec();
    }
    x.iter().map(|&v| round(out, v)).collect()
}

pub fn add(a: &[f32], b: &[f32], out: Elem) -> Vec<f32> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| round(out, fadd(x, y)))
        .collect()
}

pub fn scale(x: &[f32], s: f32, out: Elem) -> Vec<f32> {
    x.iter().map(|&v| round(out, fmul(v, s))).collect()
}

/// `out[i][r][:] = table[ids[i]][:]` for `r < repeat`; an id at or past the table's rows gives a zero row.
pub fn gather_rows(table: &[f32], width: usize, ids: &[u32], repeat: usize) -> Vec<f32> {
    let rows = table.len() / width;
    let mut out = Vec::with_capacity(ids.len() * repeat * width);
    for &id in ids {
        for _ in 0..repeat {
            if (id as usize) < rows {
                out.extend_from_slice(&table[id as usize * width..(id as usize + 1) * width]);
            } else {
                out.extend(std::iter::repeat_n(0.0, width));
            }
        }
    }
    out
}

/// The scalar `mean_axis` multiplies by: `1/m` rounded to the output type (MLX's BF16 mean multiplies by `BF16(1/N)`,
/// X7; exact for m = 4).
pub fn mean_inv(m: u32, out: Elem) -> f32 {
    round(out, 1.0 / m as f32)
}

/// `x [rows][m][d] → [rows][d]`: `s = OutT(x0)`, then `s = OutT(s + x_j)` for j = 1..m−1, `out = OutT(s · inv)`.
pub fn mean_axis(x: &[f32], rows: usize, m: usize, d: usize, out: Elem) -> Vec<f32> {
    let inv = mean_inv(m as u32, out);
    let mut o = Vec::with_capacity(rows * d);
    for r in 0..rows {
        for c in 0..d {
            let mut s = round(out, x[(r * m) * d + c]);
            for j in 1..m {
                s = round(out, fadd(s, x[(r * m + j) * d + c]));
            }
            o.push(round(out, fmul(s, inv)));
        }
    }
    o
}

/// The f64 truth of `matmul` and the magnitude `Σ|w·x|` per output: `w` `[groups][out][in]`, `x` `[rows][groups][in]`.
pub fn matmul_f64(
    w: &[f32],
    groups: usize,
    outf: usize,
    inf: usize,
    x: &[f32],
    rows: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut t = Vec::with_capacity(rows * groups * outf);
    let mut m = Vec::with_capacity(rows * groups * outf);
    for r in 0..rows {
        for g in 0..groups {
            let xr = &x[(r * groups + g) * inf..(r * groups + g + 1) * inf];
            for o in 0..outf {
                let wr = &w[(g * outf + o) * inf..(g * outf + o + 1) * inf];
                let (mut s, mut a) = (0f64, 0f64);
                for i in 0..inf {
                    let p = f64::from(wr[i]) * f64::from(xr[i]);
                    s += p;
                    a += p.abs();
                }
                t.push(s);
                m.push(a);
            }
        }
    }
    (t, m)
}

/// The GPU's `simd_sum` over 32 lanes: an xor butterfly with strides 1, 2, 4, 8, 16 (measured in E2 T3: it reproduces
/// the GPU's FP32 sums bit for bit), each step a GPU FP32 add.
pub fn simd_sum(lanes: &[f32; 32]) -> f32 {
    let mut p = *lanes;
    let mut s = 1;
    while s < 32 {
        let q = p;
        for (i, v) in p.iter_mut().enumerate() {
            *v = fadd(q[i], q[i ^ s]);
        }
        s <<= 1;
    }
    p[0]
}

/// FP32 `1/sqrt(v)` correctly rounded, which is what `metal::precise::rsqrt` gave in E2 T3's measurements.
pub fn rsqrt(v: f32) -> f32 {
    (1.0 / f64::from(daz(v)).sqrt()) as f32
}

/// `matmul`'s twin, operation for operation: lane `l` of 32 sums `w·x` over the columns `i ≡ l (mod 32)` ascending in
/// FP32, then [`simd_sum`]; one rounding to the output type.
pub fn matmul(
    w: &[f32],
    groups: usize,
    outf: usize,
    inf: usize,
    x: &[f32],
    rows: usize,
    out: Elem,
) -> Vec<f32> {
    let mut o = Vec::with_capacity(rows * groups * outf);
    for r in 0..rows {
        for g in 0..groups {
            let xr = &x[(r * groups + g) * inf..(r * groups + g + 1) * inf];
            for oo in 0..outf {
                let wr = &w[(g * outf + oo) * inf..(g * outf + oo + 1) * inf];
                let lanes: [f32; 32] = std::array::from_fn(|l| {
                    let mut a = 0.0f32;
                    let mut i = l;
                    while i < inf {
                        a = fadd(a, fmul(wr[i], xr[i]));
                        i += 32;
                    }
                    a
                });
                o.push(round(out, simd_sum(&lanes)));
            }
        }
    }
    o
}

/// The row reduction of the norm kernels: 256 threads each summing `f(x[i])` over `i ≡ tid (mod 256)` ascending, a
/// [`simd_sum`] per simdgroup, then the 8 partials in order.
pub fn row_sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut th = [0f32; 256];
    for (t, v) in th.iter_mut().enumerate() {
        let mut i = t;
        while i < x.len() {
            *v = fadd(*v, f(x[i]));
            i += 256;
        }
    }
    let mut total = 0.0f32;
    for s in 0..8 {
        let lanes: [f32; 32] = std::array::from_fn(|l| th[s * 32 + l]);
        total = fadd(total, simd_sum(&lanes));
    }
    total
}

/// RMS norm over rows of `d`: with a weight `OutT(w · OutT(x · inv))`, without `OutT(x · inv)`;
/// `inv = rsqrt(Σx²/d + eps)` with the kernel's reduction order.
pub fn rms_norm(
    x: &[f32],
    rows: usize,
    d: usize,
    w: Option<&[f32]>,
    eps: f32,
    out: Elem,
) -> Vec<f32> {
    let mut o = Vec::with_capacity(rows * d);
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let total = row_sum(xr, |v| fmul(v, v));
        let inv = rsqrt(fadd(fdiv(total, d as f32), eps));
        for i in 0..d {
            let n = fmul(xr[i], inv);
            o.push(match w {
                Some(w) => round(out, fmul(w[i], round(out, n))),
                None => round(out, n),
            });
        }
    }
    o
}

/// Layer norm over rows of `d`: `OutT(OutT(w · OutT((x − mean) · n)) + b)`, FP32 mean and biased variance with the
/// kernel's reduction order.
pub fn layer_norm(
    x: &[f32],
    rows: usize,
    d: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
    out: Elem,
) -> Vec<f32> {
    let mut o = Vec::with_capacity(rows * d);
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let mean = fdiv(row_sum(xr, |v| v), d as f32);
        let var = row_sum(xr, |v| {
            let c = fadd(v, -mean);
            fmul(c, c)
        });
        let n = rsqrt(fadd(fdiv(var, d as f32), eps));
        for i in 0..d {
            let c = round(out, fmul(fadd(xr[i], -mean), n));
            let p = round(out, fmul(w[i], c));
            o.push(round(out, fadd(p, b[i])));
        }
    }
    o
}

/// The causal conv over `[state (K−1 rows); x (T rows)]`: `OutT(Σ_j win[t+j][c] · w[c][j])`, j ascending from 0.
pub fn conv1d_causal(
    state: &[f32],
    x: &[f32],
    t: usize,
    c: usize,
    k: usize,
    w: &[f32],
    out: Elem,
) -> Vec<f32> {
    let keep = k - 1;
    let mut o = Vec::with_capacity(t * c);
    for tt in 0..t {
        for cc in 0..c {
            let mut acc = 0.0f32;
            for j in 0..k {
                let s = tt + j;
                let v = if s < keep {
                    state[s * c + cc]
                } else {
                    x[(s - keep) * c + cc]
                };
                acc = fadd(acc, fmul(v, w[cc * k + j]));
            }
            o.push(round(out, acc));
        }
    }
    o
}

/// The last `K−1` rows of `[state; x]`.
pub fn conv_state_next(state: &[f32], x: &[f32], t: usize, c: usize, k: usize) -> Vec<f32> {
    let keep = k - 1;
    let mut o = Vec::with_capacity(keep * c);
    for r in 0..keep {
        let s = t + r;
        for cc in 0..c {
            o.push(if s < keep {
                state[s * c + cc]
            } else {
                x[(s - keep) * c + cc]
            });
        }
    }
    o
}

/// The order key of the selection kernels: NaN lowest, −0 equal to +0, otherwise the float order.
pub fn order_key(v: f32) -> u32 {
    if v.is_nan() {
        return 0;
    }
    let b = if v == 0.0 { 0 } else { v.to_bits() };
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// `topk_small`'s twin: per row the indices of the `k` largest by (key descending, index ascending).
pub fn topk_small(x: &[f32], rows: usize, n: usize, k: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let mut idx: Vec<u32> = (0..n as u32).collect();
        let row = &x[r * n..(r + 1) * n];
        idx.sort_by(|&a, &b| {
            order_key(row[b as usize])
                .cmp(&order_key(row[a as usize]))
                .then(a.cmp(&b))
        });
        out.extend_from_slice(&idx[..k]);
    }
    out
}

/// `argmax`'s twin: per row the largest value's index, lowest on ties, NaN ignored (all NaN gives 0).
pub fn argmax(x: &[f32], rows: usize, n: usize) -> Vec<u32> {
    (0..rows)
        .map(|r| {
            let row = &x[r * n..(r + 1) * n];
            let mut best: Option<(u32, u32)> = None;
            for (i, &v) in row.iter().enumerate() {
                if v.is_nan() {
                    continue;
                }
                let k = order_key(v);
                if best.is_none_or(|(bk, _)| k > bk) {
                    best = Some((k, i as u32));
                }
            }
            best.map_or(0, |(_, i)| i)
        })
        .collect()
}

/// `topk_vocab_with_stats`'s FP64 oracle twin: per row over columns `0..n` of `x [rows][stride]`,
/// returns exact sorted `(ids, vals)` (`[rows][k]`) by `(order_key descending, index ascending)`
/// and per-row partition statistics `[max_logit, sum_exp_t1, sum_exp_t2]` over all finite values
/// (`[-inf, 0.0, 0.0]` when no finite/positive-inf values exist; `[+inf, +inf, +inf]` if any `+inf`).
pub fn topk_vocab_stats(
    x: &[f32],
    rows: usize,
    stride: usize,
    n: usize,
    k: usize,
) -> (Vec<u32>, Vec<f32>, Vec<[f32; 3]>) {
    let mut ids = Vec::with_capacity(rows * k);
    let mut vals = Vec::with_capacity(rows * k);
    let mut stats = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &x[r * stride..r * stride + n];
        let mut idx: Vec<u32> = (0..n as u32).collect();
        idx.sort_by(|&a, &b| {
            order_key(row[b as usize])
                .cmp(&order_key(row[a as usize]))
                .then(a.cmp(&b))
        });
        for &i in &idx[..k] {
            ids.push(i);
            vals.push(row[i as usize]);
        }
        let mut max_v = f32::NEG_INFINITY;
        let mut has_finite = false;
        let mut has_pos_inf = false;
        for &v in row {
            if v.is_finite() {
                if !has_finite || v > max_v {
                    max_v = v;
                    has_finite = true;
                }
            } else if v.is_infinite() && v > 0.0 {
                has_pos_inf = true;
            }
        }
        if has_pos_inf {
            stats.push([f32::INFINITY, f32::INFINITY, f32::INFINITY]);
        } else if !has_finite {
            stats.push([f32::NEG_INFINITY, 0.0, 0.0]);
        } else {
            let m = f64::from(max_v);
            let mut l1 = 0.0_f64;
            let mut l2 = 0.0_f64;
            for &v in row {
                if v.is_finite() {
                    let d = f64::from(v) - m;
                    l1 += d.exp();
                    l2 += (d * 0.5).exp();
                }
            }
            stats.push([max_v, l1 as f32, l2 as f32]);
        }
    }
    (ids, vals, stats)
}

/// `sort_slots`'s twin: a stable sort by id; `(sorted, order)` with `sorted[i] = ids[order[i]]`.
pub fn sort_slots(ids: &[u32]) -> (Vec<u32>, Vec<i32>) {
    let mut order: Vec<i32> = (0..ids.len() as i32).collect();
    order.sort_by_key(|&i| ids[i as usize]);
    (order.iter().map(|&i| ids[i as usize]).collect(), order)
}
