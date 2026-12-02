//! MLX-compatible 8-bit group-64 affine quantized linear and embedding operations.
//!
//! Format:
//! - `weight`: `[N, K / 4]` of `Elem::U32` (4 unsigned bytes little-endian per `u32`: byte 0 =
//!   bits `0..8`, byte 1 = bits `8..16`, byte 2 = bits `16..24`, byte 3 = bits `24..32`)
//! - `scales`: `[N, K / 64]` of `Elem::BF16` or `Elem::F32`
//! - `biases`: `[N, K / 64]` of `Elem::BF16` or `Elem::F32`
//! - Dequantized weight: `w[n, k] = (q[n, k] as f32) * float(scales[n, k / 64]) + float(biases[n, k / 64])`

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::cpu;
use crate::ctx::{Kdef, Ops, check, check_float, count, only, ty};
use crate::error::{OpsError, Result};

/// Quantization group size (elements per scale/bias pair).
pub const Q8_G64_GROUP_SIZE: u32 = 64;

pub(crate) const LINEAR_Q8_G64: Kdef = Kdef {
    name: "ops_linear_q8_g64",
    header: "",
    body: include_str!("../msl/q8_g64.metal"),
    inputs: &[
        "weight",
        "scales",
        "biases",
        "x",
        "rows",
        "out_features",
        "in_features",
    ],
    outputs: &["y"],
};

pub(crate) const EMBED_Q8_G64: Kdef = Kdef {
    name: "ops_embed_q8_g64",
    header: "#define Q8_G64_EMBED 1\n",
    body: include_str!("../msl/q8_g64.metal"),
    inputs: &["weight", "scales", "biases", "ids", "vocab", "dim", "rows"],
    outputs: &["out"],
};

fn int(v: u32) -> TemplateValue {
    TemplateValue::Int(v as i32)
}

/// An MLX-compatible 8-bit group-64 affine weight matrix on the device: `[out_features, in_features]`.
pub struct Q8G64Weight<B: Backend> {
    /// Packed 4x`u8` little-endian words: `U32 [out_features, in_features / 4]`.
    pub weight: View<B>,
    /// Per-group affine scale: `BF16` or `F32 [out_features, in_features / 64]`.
    pub scales: View<B>,
    /// Per-group affine bias: `BF16` or `F32 [out_features, in_features / 64]`.
    pub biases: View<B>,
    pub out_features: u32,
    pub in_features: u32,
}

impl<B: Backend> Clone for Q8G64Weight<B> {
    fn clone(&self) -> Self {
        Q8G64Weight {
            weight: self.weight.clone(),
            scales: self.scales.clone(),
            biases: self.biases.clone(),
            out_features: self.out_features,
            in_features: self.in_features,
        }
    }
}

impl<B: Backend> Q8G64Weight<B> {
    /// Validates shapes and element types of `weight`, `scales`, and `biases`.
    pub fn check(&self) -> Result<()> {
        if self.out_features == 0
            || self.in_features == 0
            || !self.in_features.is_multiple_of(Q8_G64_GROUP_SIZE)
        {
            return Err(OpsError::Shape(format!(
                "q8_g64 weight {}x{} (in_features must be a nonzero multiple of {Q8_G64_GROUP_SIZE})",
                self.out_features, self.in_features
            )));
        }
        let n = u64::from(self.out_features);
        let words = u64::from(self.in_features / 4);
        let groups = u64::from(self.in_features / Q8_G64_GROUP_SIZE);
        check("weight", &self.weight, Elem::U32, n * words)?;
        let se = check_float("scales", &self.scales, n * groups)?;
        only("scales", se, &[Elem::BF16, Elem::F32])?;
        let be = check_float("biases", &self.biases, n * groups)?;
        only("biases", be, &[Elem::BF16, Elem::F32])?;
        Ok(())
    }
}

/// The `(rows, outputs)` tile one simdgroup owns in `linear_q8_g64`, chosen by row count.
pub fn q8_g64_tile(rows: u32) -> (u32, u32) {
    match rows {
        1 => (1, 4),
        2 => (2, 4),
        3 | 4 => (4, 4),
        _ => (8, 4),
    }
}

impl<B: Backend> Ops<B> {
    /// Quantized affine linear layer: `y[m, n] = OutT(sum_k x[m, k] * w[n, k])` in FP32.
    ///
    /// - `w`: 8-bit group-64 weight `[out_features, in_features]` (`scales`/`biases` in `BF16` or `F32`)
    /// - `x`: `[rows, in_features]` (`F32` or `BF16`)
    /// - `y`: `[rows, out_features]` (`F32` or `BF16`)
    pub fn linear_q8_g64(
        &self,
        batch: &mut B::Batch,
        w: &Q8G64Weight<B>,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<()> {
        w.check()?;
        if rows == 0 {
            return Err(OpsError::Shape("linear_q8_g64 of zero rows".into()));
        }
        let xe = check_float("x", x, u64::from(rows) * u64::from(w.in_features))?;
        only("x", xe, &[Elem::BF16, Elem::F32])?;
        let ye = check_float("y", y, u64::from(rows) * u64::from(w.out_features))?;
        only("y", ye, &[Elem::BF16, Elem::F32])?;
        let (tr, to) = q8_g64_tile(rows);
        let gx = count(
            "linear_q8_g64 outputs",
            u64::from(w.out_features.div_ceil(to)) * 32,
        )?;
        let p = self.pipe(
            &LINEAR_Q8_G64,
            &[("OutT", ty(ye)), ("TR", int(tr)), ("TO", int(to))],
            &[
                (Elem::U32, false),
                (w.scales.elem, false),
                (w.biases.elem, false),
                (xe, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[ye],
        )?;
        self.launch(
            batch,
            &LINEAR_Q8_G64,
            &p,
            &[
                Arg::Buf(&w.weight),
                Arg::Buf(&w.scales),
                Arg::Buf(&w.biases),
                Arg::Buf(x),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(w.out_features),
                Arg::scalar_u32(w.in_features),
            ],
            &[y],
            [gx, rows.div_ceil(tr), 1],
            [256, 1, 1],
        )
    }

    /// Quantized embedding lookup: `out[m, d] = OutT(w[ids[m], d])`.
    ///
    /// - `table`: 8-bit group-64 weight with `out_features = vocab_size`, `in_features = dim`
    /// - `ids`: `U32 [rows]` (ids `>= vocab_size` write a zero row)
    /// - `out`: `[rows, dim]` (`F32` or `BF16`)
    pub fn embed_q8_g64(
        &self,
        batch: &mut B::Batch,
        table: &Q8G64Weight<B>,
        ids: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        table.check()?;
        let rows = count("embed_q8_g64 rows", ids.len)?;
        check("ids", ids, Elem::U32, ids.len)?;
        let oe = check_float("out", out, u64::from(rows) * u64::from(table.in_features))?;
        only("out", oe, &[Elem::BF16, Elem::F32])?;
        let words = table.in_features / 4;
        let p = self.pipe(
            &EMBED_Q8_G64,
            &[("OutT", ty(oe))],
            &[
                (Elem::U32, false),
                (table.scales.elem, false),
                (table.biases.elem, false),
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[oe],
        )?;
        self.launch(
            batch,
            &EMBED_Q8_G64,
            &p,
            &[
                Arg::Buf(&table.weight),
                Arg::Buf(&table.scales),
                Arg::Buf(&table.biases),
                Arg::Buf(ids),
                Arg::scalar_u32(table.out_features),
                Arg::scalar_u32(table.in_features),
                Arg::scalar_u32(rows),
            ],
            &[out],
            [words, rows, 1],
            [256, 1, 1],
        )
    }
}

/// Host-side packed 8-bit group-64 affine weight matrix (for deterministic testing and CPU twins).
#[derive(Clone, Debug)]
pub struct PackedQ8G64 {
    /// Packed `u32` words `[out_features, in_features / 4]`.
    pub weight: Vec<u32>,
    /// Scales `[out_features, in_features / 64]`, exact values of `param_elem`.
    pub scales: Vec<f32>,
    /// Biases `[out_features, in_features / 64]`, exact values of `param_elem`.
    pub biases: Vec<f32>,
    pub out_features: usize,
    pub in_features: usize,
    pub param_elem: Elem,
}

/// Packs a dense FP32 matrix `[out_features, in_features]` into MLX-compatible 8-bit group-64
/// affine format (`param_elem` must be `Elem::BF16` or `Elem::F32`).
pub fn pack_q8_g64_cpu(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    param_elem: Elem,
) -> PackedQ8G64 {
    assert!(
        out_features > 0 && in_features > 0 && in_features.is_multiple_of(64),
        "pack_q8_g64_cpu: invalid shape {out_features}x{in_features}"
    );
    assert!(
        matches!(param_elem, Elem::BF16 | Elem::F32),
        "pack_q8_g64_cpu: unsupported param_elem {param_elem:?}"
    );
    assert_eq!(
        weights.len(),
        out_features * in_features,
        "pack_q8_g64_cpu: weight length mismatch"
    );

    let words_per_row = in_features / 4;
    let groups_per_row = in_features / 64;
    let mut weight = Vec::with_capacity(out_features * words_per_row);
    let mut scales = Vec::with_capacity(out_features * groups_per_row);
    let mut biases = Vec::with_capacity(out_features * groups_per_row);

    for n in 0..out_features {
        let row = &weights[n * in_features..(n + 1) * in_features];
        for g in 0..groups_per_row {
            let grp = &row[g * 64..(g + 1) * 64];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in grp {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let span = max_v - min_v;
            let raw_scale = if span == 0.0 { 0.0 } else { span / 255.0 };
            let scale = cpu::round(param_elem, raw_scale);
            let bias = cpu::round(param_elem, min_v);
            scales.push(scale);
            biases.push(bias);

            for w in 0..16 {
                let mut packed = 0u32;
                for b in 0..4 {
                    let v = grp[w * 4 + b];
                    let q = if scale == 0.0 {
                        0u32
                    } else {
                        ((v - bias) / scale).round().clamp(0.0, 255.0) as u32
                    };
                    packed |= (q & 0xFF) << (b * 8);
                }
                weight.push(packed);
            }
        }
    }

    PackedQ8G64 {
        weight,
        scales,
        biases,
        out_features,
        in_features,
        param_elem,
    }
}

/// Dequantizes an 8-bit group-64 affine weight matrix to FP32 `[out_features, in_features]`.
pub fn dequant_q8_g64_cpu(
    weight: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    assert!(out_features > 0 && in_features > 0 && in_features.is_multiple_of(64));
    let words_per_row = in_features / 4;
    let groups_per_row = in_features / 64;
    assert_eq!(weight.len(), out_features * words_per_row);
    assert_eq!(scales.len(), out_features * groups_per_row);
    assert_eq!(biases.len(), out_features * groups_per_row);

    let mut out = Vec::with_capacity(out_features * in_features);
    for n in 0..out_features {
        for w_idx in 0..words_per_row {
            let g = w_idx / 16;
            let packed = weight[n * words_per_row + w_idx];
            let sc = scales[n * groups_per_row + g];
            let bi = biases[n * groups_per_row + g];
            for b in 0..4 {
                let q = ((packed >> (b * 8)) & 0xFF) as f32;
                out.push(cpu::fadd(cpu::fmul(q, sc), bi));
            }
        }
    }
    out
}

/// CPU twin for [`Ops::linear_q8_g64`]: exact FP32 dequantization and 32-lane `simd_sum` order.
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_g64_cpu(
    weight: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    rows: usize,
    out_elem: Elem,
) -> Vec<f32> {
    assert!(out_features > 0 && in_features > 0 && in_features.is_multiple_of(64));
    let words_per_row = in_features / 4;
    let groups_per_row = in_features / 64;
    assert_eq!(weight.len(), out_features * words_per_row);
    assert_eq!(scales.len(), out_features * groups_per_row);
    assert_eq!(biases.len(), out_features * groups_per_row);
    assert_eq!(x.len(), rows * in_features);

    let mut out = Vec::with_capacity(rows * out_features);
    for r in 0..rows {
        let xr = &x[r * in_features..(r + 1) * in_features];
        for n in 0..out_features {
            let wb = n * words_per_row;
            let sb = n * groups_per_row;
            let lanes: [f32; 32] = std::array::from_fn(|lane| {
                let mut acc = 0.0f32;
                let mut w_idx = lane;
                while w_idx < words_per_row {
                    let g = w_idx >> 4;
                    let packed = weight[wb + w_idx];
                    let sc = scales[sb + g];
                    let bi = biases[sb + g];
                    let k0 = w_idx * 4;
                    for b in 0..4 {
                        let q = ((packed >> (b * 8)) & 0xFF) as f32;
                        let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                        acc = cpu::fadd(acc, cpu::fmul(wv, xr[k0 + b]));
                    }
                    w_idx += 32;
                }
                acc
            });
            out.push(cpu::round(out_elem, cpu::simd_sum(&lanes)));
        }
    }
    out
}

/// CPU twin for [`Ops::embed_q8_g64`]: dequantizes rows indexed by `ids` (`id >= vocab_size` -> 0).
pub fn embed_q8_g64_cpu(
    weight: &[u32],
    scales: &[f32],
    biases: &[f32],
    vocab_size: usize,
    dim: usize,
    ids: &[u32],
    out_elem: Elem,
) -> Vec<f32> {
    assert!(vocab_size > 0 && dim > 0 && dim.is_multiple_of(64));
    let words_per_row = dim / 4;
    let groups_per_row = dim / 64;
    assert_eq!(weight.len(), vocab_size * words_per_row);
    assert_eq!(scales.len(), vocab_size * groups_per_row);
    assert_eq!(biases.len(), vocab_size * groups_per_row);

    let mut out = Vec::with_capacity(ids.len() * dim);
    for &id in ids {
        let idx = id as usize;
        if idx >= vocab_size {
            out.extend(std::iter::repeat_n(0.0f32, dim));
            continue;
        }
        let wb = idx * words_per_row;
        let sb = idx * groups_per_row;
        for w_idx in 0..words_per_row {
            let g = w_idx >> 4;
            let packed = weight[wb + w_idx];
            let sc = scales[sb + g];
            let bi = biases[sb + g];
            for b in 0..4 {
                let q = ((packed >> (b * 8)) & 0xFF) as f32;
                let wv = cpu::fadd(cpu::fmul(q, sc), bi);
                out.push(cpu::round(out_elem, wv));
            }
        }
    }
    out
}
