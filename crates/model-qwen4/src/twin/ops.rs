//! Primitive FP32 math operations for the Qwen4 CPU reference twin (`PLAN-qwen4-35b-a3b.md §3.2–§3.5`).

use crate::config::OutputGateType;

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    let e = (-x.abs()).exp();
    if x < 0.0 {
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + e)
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    let e = (-x.abs()).exp();
    if x < 0.0 {
        (x * e) / (1.0 + e)
    } else {
        x / (1.0 + e)
    }
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// `Qwen4MoeTextRMSNorm`: `out[i] = (x[i] * rsqrt(mean(x^2) + eps)) * (1.0 + weight[i])`.
pub fn rmsnorm_plus1(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(out.len(), n);
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] * inv) * (1.0 + weight[i]);
    }
}

/// Grouped `Qwen4MoeTextRMSNorm` (`group_size = hidden_size`): normalizes each stream independently.
pub fn grouped_rmsnorm_plus1(
    x: &[f32],
    weight: &[f32],
    group_size: usize,
    eps: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    debug_assert!(x.len().is_multiple_of(group_size));
    for g in 0..(x.len() / group_size) {
        let s = g * group_size;
        let e = s + group_size;
        rmsnorm_plus1(&x[s..e], &weight[s..e], eps, &mut out[s..e]);
    }
}

/// `Qwen4MoeTextRMSNormGated` (NO `+1.0` on weight! `PLAN §3.3`):
/// `out[i] = (y[i] * rsqrt(mean(y^2) + eps)) * weight[i] * gate_act(z[i])`.
pub fn rmsnorm_gated(
    y: &[f32],
    z: &[f32],
    weight: &[f32],
    eps: f32,
    gate_type: OutputGateType,
    out: &mut [f32],
) {
    let n = y.len();
    debug_assert_eq!(z.len(), n);
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(out.len(), n);
    let mut ss = 0.0f32;
    for &v in y {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        let normed = (y[i] * inv) * weight[i];
        let g = match gate_type {
            OutputGateType::Sigmoid => sigmoid(z[i]),
            OutputGateType::Silu => silu(z[i]),
        };
        out[i] = normed * g;
    }
}

/// FP32 L2 normalization in place: `x *= rsqrt(sum(x^2) + eps)`.
pub fn l2norm_inplace(x: &mut [f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Applies partial NeoX split-half RoPE to `vec[0..rotary_dim]` at 1D text position `pos`.
/// Dimensions `rotary_dim..vec.len()` are passed through unchanged.
pub fn apply_partial_rope_inplace(vec: &mut [f32], rotary_dim: usize, pos: usize, rope_theta: f32) {
    debug_assert!(rotary_dim <= vec.len());
    debug_assert!(rotary_dim.is_multiple_of(2));
    let half = rotary_dim / 2;
    let pos_f64 = pos as f64;
    let theta_f64 = f64::from(rope_theta);
    let rdim_f64 = rotary_dim as f64;
    for j in 0..half {
        let exp = (2 * j) as f64 / rdim_f64;
        let angle = pos_f64 / theta_f64.powf(exp);
        let (sin_d, cos_d) = angle.sin_cos();
        let sin = sin_d as f32;
        let cos = cos_d as f32;
        let x0 = vec[j];
        let x1 = vec[j + half];
        vec[j] = x0 * cos - x1 * sin;
        vec[j + half] = x1 * cos + x0 * sin;
    }
}

/// Applies interleaved 3D partial NeoX mRoPE to `vec[0..rotary_dim]` using 3D position
/// `[pos_t, pos_h, pos_w]` and `mrope_section = [st, sh, sw]` (e.g. `[11, 11, 10]`).
///
/// When `pos3[0] == pos3[1] == pos3[2] == p`, this collapses identically to
/// [`apply_partial_rope_inplace`].
pub fn apply_partial_mrope_inplace(
    vec: &mut [f32],
    rotary_dim: usize,
    pos3: [usize; 3],
    mrope_section: [u32; 3],
    rope_theta: f32,
) {
    debug_assert!(rotary_dim <= vec.len());
    debug_assert!(rotary_dim.is_multiple_of(2));
    let half = rotary_dim / 2;
    let axes = crate::vision::rope::mrope_axis_map(mrope_section, half);
    let theta_f64 = f64::from(rope_theta);
    let rdim_f64 = rotary_dim as f64;
    for j in 0..half {
        let axis = axes[j] as usize;
        let pos_f64 = pos3[axis] as f64;
        let exp = (2 * j) as f64 / rdim_f64;
        let angle = pos_f64 / theta_f64.powf(exp);
        let (sin_d, cos_d) = angle.sin_cos();
        let sin = sin_d as f32;
        let cos = cos_d as f32;
        let x0 = vec[j];
        let x1 = vec[j + half];
        vec[j] = x0 * cos - x1 * sin;
        vec[j + half] = x1 * cos + x0 * sin;
    }
}

/// Numerically stable FP32 softmax in place.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}
