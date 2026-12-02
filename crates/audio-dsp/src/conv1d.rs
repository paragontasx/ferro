//! Clean-room weight-norm folding, 1D convolution (`Conv1d`), and 1D transposed convolution
//! (`ConvTranspose1d`) with CPU twins and Metal kernels.
//!
//! Layout convention (PyTorch channel-first):
//! - Activations: `[C, T]` row-major (`x[c * T + t]`).
//! - `Conv1d` weight: `[C_out, C_in / groups, K]`.
//! - `ConvTranspose1d` weight: `[C_in, C_out / groups, K]`.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::ctx::{AudioDsp, Kdef, check_float, count_u32, ty};
use crate::error::{DspError, Result};
use crate::stft::reflect_index;

const CONV1D_KERNEL: Kdef = Kdef {
    name: "audio_dsp_conv1d",
    header: "",
    body: include_str!("../msl/conv1d.metal"),
    inputs: &[
        "x",
        "w",
        "bias",
        "c_in_per_group",
        "c_out_per_group",
        "t_in",
        "t_out",
        "k_size",
        "stride",
        "dilation",
        "pad_left",
        "c_out",
    ],
    outputs: &["out"],
};

const CONV_TRANSPOSE1D_KERNEL: Kdef = Kdef {
    name: "audio_dsp_conv_transpose1d",
    header: "",
    body: include_str!("../msl/conv_transpose1d.metal"),
    inputs: &[
        "x",
        "w",
        "bias",
        "c_in_per_group",
        "c_out_per_group",
        "t_in",
        "t_out",
        "k_size",
        "stride",
        "dilation",
        "padding",
        "c_out",
    ],
    outputs: &["out"],
};

/// Default epsilon for weight-norm denominator clamping (`max(||v||_2, eps)`).
pub const WEIGHT_NORM_DEFAULT_EPS: f32 = 1e-12;

/// Folds PyTorch `weight_norm` parameters `(weight_g, weight_v)` into a dense 3D weight tensor:
/// `W = g * v / max(||v||_2, eps)`, where the L2 norm is computed over all axes except
/// `out_dim_axis`.
///
/// Works for both:
/// - `Conv1d` `[C_out, C_in / groups, K]` (`out_dim_axis = 0`, `weight_g.len() == C_out`).
/// - `ConvTranspose1d` `[C_in, C_out / groups, K]` (`out_dim_axis = 0` for PyTorch default
///   `weight_norm(..., dim=0)` with `weight_g.len() == C_in`, or `out_dim_axis = 1` with
///   `weight_g.len() == C_out / groups`).
pub fn fold_weight_norm_conv1d(
    weight_g: &[f32],
    weight_v: &[f32],
    shape: [usize; 3],
    out_dim_axis: usize,
) -> Result<Vec<f32>> {
    fold_weight_norm_conv1d_with_eps(
        weight_g,
        weight_v,
        shape,
        out_dim_axis,
        WEIGHT_NORM_DEFAULT_EPS,
    )
}

/// Same as [`fold_weight_norm_conv1d`] with an explicit denominator floor `eps`.
pub fn fold_weight_norm_conv1d_with_eps(
    weight_g: &[f32],
    weight_v: &[f32],
    shape: [usize; 3],
    out_dim_axis: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    if out_dim_axis >= 3 {
        return Err(DspError::InvalidParam(format!(
            "out_dim_axis must be 0, 1, or 2; got {out_dim_axis}"
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(DspError::InvalidParam(format!(
            "eps must be finite and > 0; got {eps}"
        )));
    }
    let [d0, d1, d2] = shape;
    if d0 == 0 || d1 == 0 || d2 == 0 {
        return Err(DspError::Shape(format!(
            "weight_v shape must be non-zero: {shape:?}"
        )));
    }
    let total = d0
        .checked_mul(d1)
        .and_then(|x| x.checked_mul(d2))
        .ok_or_else(|| DspError::Shape(format!("weight_v shape overflow: {shape:?}")))?;
    if weight_v.len() != total {
        return Err(DspError::Shape(format!(
            "weight_v length {} != product of shape {shape:?} ({total})",
            weight_v.len()
        )));
    }
    let dim_len = shape[out_dim_axis];
    if weight_g.len() != dim_len {
        return Err(DspError::Shape(format!(
            "weight_g length {} != shape[{out_dim_axis}] ({dim_len})",
            weight_g.len()
        )));
    }

    let mut norm_sq = vec![0.0_f64; dim_len];
    for i0 in 0..d0 {
        for i1 in 0..d1 {
            let row_base = (i0 * d1 + i1) * d2;
            for i2 in 0..d2 {
                let axis_idx = match out_dim_axis {
                    0 => i0,
                    1 => i1,
                    _ => i2,
                };
                let v = f64::from(weight_v[row_base + i2]);
                norm_sq[axis_idx] += v * v;
            }
        }
    }

    let eps_f64 = f64::from(eps);
    let scale: Vec<f64> = weight_g
        .iter()
        .zip(norm_sq.iter())
        .map(|(&g, &ns)| f64::from(g) / ns.sqrt().max(eps_f64))
        .collect();

    let mut out = vec![0.0_f32; total];
    for i0 in 0..d0 {
        for i1 in 0..d1 {
            let row_base = (i0 * d1 + i1) * d2;
            for i2 in 0..d2 {
                let axis_idx = match out_dim_axis {
                    0 => i0,
                    1 => i1,
                    _ => i2,
                };
                out[row_base + i2] = (f64::from(weight_v[row_base + i2]) * scale[axis_idx]) as f32;
            }
        }
    }
    Ok(out)
}

/// Padding mode for `Conv1d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conv1dPadding {
    /// Asymmetric or symmetric zero padding (`Zero { left: (K-1)*dilation, right: 0 }` is causal).
    Zero { left: usize, right: usize },
    /// Symmetric reflect padding of `pad` samples on both ends (`padding_mode='reflect'`).
    Reflect(usize),
}

impl Conv1dPadding {
    /// Symmetric zero padding (`left = pad, right = pad`).
    pub const fn same_zero(pad: usize) -> Self {
        Conv1dPadding::Zero {
            left: pad,
            right: pad,
        }
    }

    /// Causal left-only zero padding (`left = (kernel_size - 1) * dilation, right = 0`).
    pub const fn causal(kernel_size: usize, dilation: usize) -> Self {
        Conv1dPadding::Zero {
            left: kernel_size.saturating_sub(1) * dilation,
            right: 0,
        }
    }

    pub const fn pad_left(self) -> usize {
        match self {
            Conv1dPadding::Zero { left, .. } => left,
            Conv1dPadding::Reflect(p) => p,
        }
    }

    pub const fn pad_total(self) -> usize {
        match self {
            Conv1dPadding::Zero { left, right } => left + right,
            Conv1dPadding::Reflect(p) => 2 * p,
        }
    }

    pub const fn is_reflect(self) -> bool {
        matches!(self, Conv1dPadding::Reflect(_))
    }
}

/// Shape and stride parameters for `Conv1d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv1dParams {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
    pub padding: Conv1dPadding,
}

impl Conv1dParams {
    /// Validates parameters and computes output time length `T_out` for input length `t_in`.
    pub fn output_len(&self, t_in: usize) -> Result<usize> {
        if self.c_in == 0 || self.c_out == 0 || self.kernel_size == 0 {
            return Err(DspError::Shape(format!("conv1d zero dim: {self:?}")));
        }
        if self.stride == 0 || self.dilation == 0 || self.groups == 0 {
            return Err(DspError::InvalidParam(format!(
                "conv1d stride/dilation/groups must be >= 1: {self:?}"
            )));
        }
        if !self.c_in.is_multiple_of(self.groups) || !self.c_out.is_multiple_of(self.groups) {
            return Err(DspError::Shape(format!(
                "conv1d c_in ({}) and c_out ({}) must be divisible by groups ({})",
                self.c_in, self.c_out, self.groups
            )));
        }
        if t_in == 0 {
            return Err(DspError::Shape("conv1d t_in must be >= 1".into()));
        }
        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        let padded = t_in + self.padding.pad_total();
        if padded < eff_k {
            return Err(DspError::Shape(format!(
                "conv1d padded length {padded} < effective kernel {eff_k}"
            )));
        }
        Ok((padded - eff_k) / self.stride + 1)
    }
}

/// CPU twin for `Conv1d`: `x [C_in, T_in]`, `w [C_out, C_in / groups, K]`, `bias Option<[C_out]>`
/// -> `out [C_out, T_out]`. Uses FP32 accumulation in the exact same order as `conv1d.metal`.
pub fn conv1d_cpu(
    x: &[f32],
    t_in: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    params: &Conv1dParams,
) -> Result<Vec<f32>> {
    let t_out = params.output_len(t_in)?;
    let c_in_g = params.c_in / params.groups;
    let c_out_g = params.c_out / params.groups;

    if x.len() != params.c_in * t_in {
        return Err(DspError::Shape(format!(
            "conv1d x len {} != c_in({}) * t_in({t_in})",
            x.len(),
            params.c_in
        )));
    }
    let w_expected = params.c_out * c_in_g * params.kernel_size;
    if w.len() != w_expected {
        return Err(DspError::Shape(format!(
            "conv1d w len {} != {w_expected}",
            w.len()
        )));
    }
    if let Some(b) = bias
        && b.len() != params.c_out
    {
        return Err(DspError::Shape(format!(
            "conv1d bias len {} != c_out({})",
            b.len(),
            params.c_out
        )));
    }

    let pad_left = params.padding.pad_left() as isize;
    let is_reflect = params.padding.is_reflect();
    let t_in_i = t_in as isize;
    let mut out = vec![0.0_f32; params.c_out * t_out];

    for co in 0..params.c_out {
        let g = co / c_out_g;
        let ci_base = g * c_in_g;
        let w_co_base = co * c_in_g * params.kernel_size;
        let b_val = bias.map_or(0.0_f32, |b| b[co]);

        for to in 0..t_out {
            let base_src = (to * params.stride) as isize - pad_left;
            let mut acc = b_val;
            for ci in 0..c_in_g {
                let x_row = (ci_base + ci) * t_in;
                let w_row = w_co_base + ci * params.kernel_size;
                for k in 0..params.kernel_size {
                    let src = base_src + (k * params.dilation) as isize;
                    if is_reflect {
                        let idx = reflect_index(src, t_in);
                        acc += x[x_row + idx] * w[w_row + k];
                    } else if src >= 0 && src < t_in_i {
                        acc += x[x_row + src as usize] * w[w_row + k];
                    }
                }
            }
            out[co * t_out + to] = acc;
        }
    }
    Ok(out)
}

/// Shape and stride parameters for `ConvTranspose1d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvTranspose1dParams {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl ConvTranspose1dParams {
    /// Validates parameters and computes output time length `T_out` for input length `t_in`.
    pub fn output_len(&self, t_in: usize) -> Result<usize> {
        if self.c_in == 0 || self.c_out == 0 || self.kernel_size == 0 {
            return Err(DspError::Shape(format!(
                "conv_transpose1d zero dim: {self:?}"
            )));
        }
        if self.stride == 0 || self.dilation == 0 || self.groups == 0 {
            return Err(DspError::InvalidParam(format!(
                "conv_transpose1d stride/dilation/groups must be >= 1: {self:?}"
            )));
        }
        if !self.c_in.is_multiple_of(self.groups) || !self.c_out.is_multiple_of(self.groups) {
            return Err(DspError::Shape(format!(
                "conv_transpose1d c_in ({}) and c_out ({}) must be divisible by groups ({})",
                self.c_in, self.c_out, self.groups
            )));
        }
        if self.output_padding >= self.stride.max(self.dilation) {
            return Err(DspError::InvalidParam(format!(
                "conv_transpose1d output_padding ({}) must be < max(stride {}, dilation {})",
                self.output_padding, self.stride, self.dilation
            )));
        }
        if t_in == 0 {
            return Err(DspError::Shape("conv_transpose1d t_in must be >= 1".into()));
        }
        let pos = (t_in - 1) * self.stride
            + self.dilation * (self.kernel_size - 1)
            + self.output_padding
            + 1;
        let sub = 2 * self.padding;
        if pos <= sub {
            return Err(DspError::Shape(format!(
                "conv_transpose1d output length would be <= 0 (pos={pos}, 2*padding={sub})"
            )));
        }
        Ok(pos - sub)
    }
}

/// CPU twin for `ConvTranspose1d`: `x [C_in, T_in]`, `w [C_in, C_out / groups, K]`,
/// `bias Option<[C_out]>` -> `out [C_out, T_out]`. Uses FP32 gather accumulation matching
/// `conv_transpose1d.metal`.
pub fn conv_transpose1d_cpu(
    x: &[f32],
    t_in: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    params: &ConvTranspose1dParams,
) -> Result<Vec<f32>> {
    let t_out = params.output_len(t_in)?;
    let c_in_g = params.c_in / params.groups;
    let c_out_g = params.c_out / params.groups;

    if x.len() != params.c_in * t_in {
        return Err(DspError::Shape(format!(
            "conv_transpose1d x len {} != c_in({}) * t_in({t_in})",
            x.len(),
            params.c_in
        )));
    }
    let w_expected = params.c_in * c_out_g * params.kernel_size;
    if w.len() != w_expected {
        return Err(DspError::Shape(format!(
            "conv_transpose1d w len {} != {w_expected}",
            w.len()
        )));
    }
    if let Some(b) = bias
        && b.len() != params.c_out
    {
        return Err(DspError::Shape(format!(
            "conv_transpose1d bias len {} != c_out({})",
            b.len(),
            params.c_out
        )));
    }

    let mut out = vec![0.0_f32; params.c_out * t_out];
    let stride_i = params.stride as isize;
    let t_in_i = t_in as isize;

    for co in 0..params.c_out {
        let g = co / c_out_g;
        let co_local = co % c_out_g;
        let ci_base = g * c_in_g;
        let b_val = bias.map_or(0.0_f32, |b| b[co]);

        for to in 0..t_out {
            let numer_base = (to + params.padding) as isize;
            let mut acc = b_val;
            for ci in 0..c_in_g {
                let ci_abs = ci_base + ci;
                let x_row = ci_abs * t_in;
                let w_row = (ci_abs * c_out_g + co_local) * params.kernel_size;
                for k in 0..params.kernel_size {
                    let num = numer_base - (k * params.dilation) as isize;
                    if num >= 0 && num % stride_i == 0 {
                        let ti = num / stride_i;
                        if ti < t_in_i {
                            acc += x[x_row + ti as usize] * w[w_row + k];
                        }
                    }
                }
            }
            out[co * t_out + to] = acc;
        }
    }
    Ok(out)
}

impl<B: Backend> AudioDsp<B> {
    /// Metal `Conv1d`: `x [C_in, T_in]`, `w [C_out, C_in / groups, K]`, `bias Option<[C_out]>`
    /// -> `out [C_out, T_out]`. Supports any combination of `F32`, `F16`, `BF16` with FP32
    /// accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        t_in: usize,
        w: &View<B>,
        bias: Option<&View<B>>,
        params: &Conv1dParams,
        out: &View<B>,
    ) -> Result<()> {
        let t_out = params.output_len(t_in)?;
        let c_in_g = params.c_in / params.groups;
        let c_out_g = params.c_out / params.groups;

        let xe = check_float("x", x, (params.c_in * t_in) as u64)?;
        let we = check_float("w", w, (params.c_out * c_in_g * params.kernel_size) as u64)?;
        let oe = check_float("out", out, (params.c_out * t_out) as u64)?;
        let (has_bias, bias_view, be) = match bias {
            Some(b) => (true, b, check_float("bias", b, params.c_out as u64)?),
            None => (false, x, xe),
        };

        let c_in_g_u = count_u32("conv1d c_in_per_group", c_in_g as u64)?;
        let c_out_g_u = count_u32("conv1d c_out_per_group", c_out_g as u64)?;
        let t_in_u = count_u32("conv1d t_in", t_in as u64)?;
        let t_out_u = count_u32("conv1d t_out", t_out as u64)?;
        let k_u = count_u32("conv1d kernel_size", params.kernel_size as u64)?;
        let stride_u = count_u32("conv1d stride", params.stride as u64)?;
        let dil_u = count_u32("conv1d dilation", params.dilation as u64)?;
        let pad_left_u = u32::try_from(params.padding.pad_left())
            .map_err(|_| DspError::Shape("conv1d pad_left overflow".into()))?;
        let c_out_u = count_u32("conv1d c_out", params.c_out as u64)?;

        let p = self.pipe(
            &CONV1D_KERNEL,
            &[
                ("OutT", ty(oe)),
                ("HAS_BIAS", TemplateValue::Bool(has_bias)),
                (
                    "PAD_REFLECT",
                    TemplateValue::Bool(params.padding.is_reflect()),
                ),
            ],
            &[
                (xe, false),
                (we, false),
                (be, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[oe],
        )?;

        self.launch(
            batch,
            &CONV1D_KERNEL,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(w),
                Arg::Buf(bias_view),
                Arg::scalar_u32(c_in_g_u),
                Arg::scalar_u32(c_out_g_u),
                Arg::scalar_u32(t_in_u),
                Arg::scalar_u32(t_out_u),
                Arg::scalar_u32(k_u),
                Arg::scalar_u32(stride_u),
                Arg::scalar_u32(dil_u),
                Arg::scalar_u32(pad_left_u),
                Arg::scalar_u32(c_out_u),
            ],
            &[out],
            [t_out_u, c_out_u, 1],
            [64, 4, 1],
        )
    }

    /// Metal `ConvTranspose1d`: `x [C_in, T_in]`, `w [C_in, C_out / groups, K]`,
    /// `bias Option<[C_out]>` -> `out [C_out, T_out]`. Supports `F32`, `F16`, `BF16` with FP32
    /// accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        t_in: usize,
        w: &View<B>,
        bias: Option<&View<B>>,
        params: &ConvTranspose1dParams,
        out: &View<B>,
    ) -> Result<()> {
        let t_out = params.output_len(t_in)?;
        let c_in_g = params.c_in / params.groups;
        let c_out_g = params.c_out / params.groups;

        let xe = check_float("x", x, (params.c_in * t_in) as u64)?;
        let we = check_float("w", w, (params.c_in * c_out_g * params.kernel_size) as u64)?;
        let oe = check_float("out", out, (params.c_out * t_out) as u64)?;
        let (has_bias, bias_view, be) = match bias {
            Some(b) => (true, b, check_float("bias", b, params.c_out as u64)?),
            None => (false, x, xe),
        };

        let c_in_g_u = count_u32("conv_transpose1d c_in_per_group", c_in_g as u64)?;
        let c_out_g_u = count_u32("conv_transpose1d c_out_per_group", c_out_g as u64)?;
        let t_in_u = count_u32("conv_transpose1d t_in", t_in as u64)?;
        let t_out_u = count_u32("conv_transpose1d t_out", t_out as u64)?;
        let k_u = count_u32("conv_transpose1d kernel_size", params.kernel_size as u64)?;
        let stride_u = count_u32("conv_transpose1d stride", params.stride as u64)?;
        let dil_u = count_u32("conv_transpose1d dilation", params.dilation as u64)?;
        let pad_u = u32::try_from(params.padding)
            .map_err(|_| DspError::Shape("conv_transpose1d padding overflow".into()))?;
        let c_out_u = count_u32("conv_transpose1d c_out", params.c_out as u64)?;

        let p = self.pipe(
            &CONV_TRANSPOSE1D_KERNEL,
            &[
                ("OutT", ty(oe)),
                ("HAS_BIAS", TemplateValue::Bool(has_bias)),
            ],
            &[
                (xe, false),
                (we, false),
                (be, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[oe],
        )?;

        self.launch(
            batch,
            &CONV_TRANSPOSE1D_KERNEL,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(w),
                Arg::Buf(bias_view),
                Arg::scalar_u32(c_in_g_u),
                Arg::scalar_u32(c_out_g_u),
                Arg::scalar_u32(t_in_u),
                Arg::scalar_u32(t_out_u),
                Arg::scalar_u32(k_u),
                Arg::scalar_u32(stride_u),
                Arg::scalar_u32(dil_u),
                Arg::scalar_u32(pad_u),
                Arg::scalar_u32(c_out_u),
            ],
            &[out],
            [t_out_u, c_out_u, 1],
            [64, 4, 1],
        )
    }
}
