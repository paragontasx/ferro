//! `8x` `DwStridingSubsampling` (`128 -> 16` freq, `T -> T_enc`) on Metal and CPU.
//!
//! Stages (all `k=3, s=2, p=1` for stride-2 convs, MLX `[C_out, Kh, Kw, C_in]` weight layout):
//! 1. `conv.0`: `Conv2d(1 -> C_sub, k=3, s=2, p=1)` + ReLU
//! 2. `conv.2`: `DWConv2d(C_sub, k=3, s=2, p=1)` + `conv.3`: `PWConv2d(C_sub -> C_sub, k=1)` + ReLU
//! 3. `conv.5`: `DWConv2d(C_sub, k=3, s=2, p=1)` + `conv.6`: `PWConv2d(C_sub -> C_sub, k=1)` + ReLU
//! 4. Transpose `[T_enc, F_enc, C_sub]` -> `[T_enc, C_sub, F_enc]` (`C` outer, `F` inner!)
//! 5. `out`: `Linear(C_sub * F_enc -> d_model, bias=true)`

use gpu_rt::{Arg, Backend, Elem, KernelDef, Lang, PipeCache, TemplateValue, View};
use ops::{Ops, PlainWeight};

use crate::config::subsampling_out_len;
use crate::conformer::launch_nax_matmul_bias;
use crate::error::{ConformerError, Result};

const CONV2D_SUB_BODY: &str = include_str!("../msl/conv2d_sub.metal");
const BIAS_ADD_BODY: &str = include_str!("../msl/bias_add.metal");
const TRANSPOSE_TFC_BODY: &str = include_str!("../msl/transpose_tfc_to_tcf.metal");

fn conv2d_sub_def() -> KernelDef {
    KernelDef {
        name: "sc_conv2d_sub",
        lang: Lang::Msl,
        header: String::new(),
        body: CONV2D_SUB_BODY.to_string(),
        inputs: vec!["x", "w", "bias", "h_in", "w_in", "h_out", "w_out", "c_out"],
        outputs: vec!["out"],
    }
}

pub(crate) fn bias_add_def() -> KernelDef {
    KernelDef {
        name: "sc_bias_add",
        lang: Lang::Msl,
        header: String::new(),
        body: BIAS_ADD_BODY.to_string(),
        inputs: vec!["x", "bias", "rows", "cols"],
        outputs: vec!["out"],
    }
}

fn transpose_tfc_def() -> KernelDef {
    KernelDef {
        name: "sc_transpose_tfc_to_tcf",
        lang: Lang::Msl,
        header: String::new(),
        body: TRANSPOSE_TFC_BODY.to_string(),
        inputs: vec!["x", "t_dim", "f_dim", "c_dim"],
        outputs: vec!["out"],
    }
}

/// Device weights for `encoder.pre_encode.*` (all BF16 on Metal).
pub struct SubsamplingWeights<B: Backend> {
    pub c_sub: u32,
    pub feat_in: u32,
    pub d_model: u32,
    pub conv0_w: View<B>,
    pub conv0_b: View<B>,
    pub conv2_w: View<B>,
    pub conv2_b: View<B>,
    pub conv3_w: PlainWeight<B>,
    pub conv3_b: View<B>,
    pub conv5_w: View<B>,
    pub conv5_b: View<B>,
    pub conv6_w: PlainWeight<B>,
    pub conv6_b: View<B>,
    pub out_w: PlainWeight<B>,
    pub out_b: View<B>,
}

/// Helper to launch `sc_bias_add` (in-place or out-of-place, optional ReLU).
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_bias_add<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    bias: &View<B>,
    rows: u32,
    cols: u32,
    relu: bool,
    out: &View<B>,
) -> Result<()> {
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| ConformerError::Shape("bias_add element count overflow".into()))?;
    let p = pipes.pipe(
        "sc_bias_add",
        None,
        bias_add_def,
        &[
            ("OutT", TemplateValue::Type(out.elem)),
            ("RELU", TemplateValue::Bool(relu)),
        ],
        &[
            (x.elem, false),
            (bias.elem, false),
            (Elem::U32, true),
            (Elem::U32, true),
        ],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_bias_add",
        &p,
        &[
            Arg::Buf(x),
            Arg::Buf(bias),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(cols),
        ],
        &[out],
        [total, 1, 1],
        [256, 1, 1],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_conv2d_sub<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    w: &View<B>,
    bias: &View<B>,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    c_out: u32,
    depthwise: bool,
    relu: bool,
    out: &View<B>,
) -> Result<()> {
    let p = pipes.pipe(
        "sc_conv2d_sub",
        None,
        conv2d_sub_def,
        &[
            ("OutT", TemplateValue::Type(out.elem)),
            ("DEPTHWISE", TemplateValue::Bool(depthwise)),
            ("RELU", TemplateValue::Bool(relu)),
        ],
        &[
            (x.elem, false),
            (w.elem, false),
            (bias.elem, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
        ],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_conv2d_sub",
        &p,
        &[
            Arg::Buf(x),
            Arg::Buf(w),
            Arg::Buf(bias),
            Arg::scalar_u32(h_in),
            Arg::scalar_u32(w_in),
            Arg::scalar_u32(h_out),
            Arg::scalar_u32(w_out),
            Arg::scalar_u32(c_out),
        ],
        &[out],
        [c_out, w_out, h_out],
        [32, 4, 2],
    )?;
    Ok(())
}

/// Runs `DwStridingSubsampling` on Metal: `mel_f32 [T, feat_in]` -> `out_f32 [T_enc, d_model]`.
///
/// Returns `(out_view, t_enc)`.
pub fn subsampling_metal<B: Backend>(
    ops: &Ops<B>,
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    w: &SubsamplingWeights<B>,
    mel: &View<B>,
    t0: u32,
) -> Result<(View<B>, u32)> {
    if t0 == 0 {
        return Err(ConformerError::Shape("subsampling T must be >= 1".into()));
    }
    let f0 = w.feat_in;
    let c = w.c_sub;

    let t1 = subsampling_out_len(t0 as usize, 1) as u32;
    let f1 = subsampling_out_len(f0 as usize, 1) as u32;
    let t2 = subsampling_out_len(t1 as usize, 1) as u32;
    let f2 = subsampling_out_len(f1 as usize, 1) as u32;
    let t3 = subsampling_out_len(t2 as usize, 1) as u32;
    let f3 = subsampling_out_len(f2 as usize, 1) as u32;

    // Stage 1: conv.0 (1 -> C, k=3, s=2, p=1) + ReLU -> [t1, f1, c]
    let s1 = ops.scratch(
        batch,
        Elem::F32,
        u64::from(t1) * u64::from(f1) * u64::from(c),
    )?;
    launch_conv2d_sub(
        pipes, batch, mel, &w.conv0_w, &w.conv0_b, t0, f0, t1, f1, c, false, true, &s1,
    )?;

    // Stage 2: conv.2 (DW k=3, s=2, p=1) -> conv.3 (PW C->C) + ReLU -> [t2, f2, c]
    let s2_dw = ops.scratch(
        batch,
        Elem::F32,
        u64::from(t2) * u64::from(f2) * u64::from(c),
    )?;
    launch_conv2d_sub(
        pipes, batch, &s1, &w.conv2_w, &w.conv2_b, t1, f1, t2, f2, c, true, false, &s2_dw,
    )?;
    let s2_pw = ops.scratch(
        batch,
        Elem::F32,
        u64::from(t2) * u64::from(f2) * u64::from(c),
    )?;
    ops.matmul(batch, &w.conv3_w, &s2_dw, t2 * f2, &s2_pw)?;
    launch_bias_add(pipes, batch, &s2_pw, &w.conv3_b, t2 * f2, c, true, &s2_dw)?;

    // Stage 3: conv.5 (DW k=3, s=2, p=1) -> conv.6 (PW C->C) + ReLU -> [t3, f3, c]
    let s3_dw = ops.scratch(
        batch,
        Elem::F32,
        u64::from(t3) * u64::from(f3) * u64::from(c),
    )?;
    launch_conv2d_sub(
        pipes, batch, &s2_dw, &w.conv5_w, &w.conv5_b, t2, f2, t3, f3, c, true, false, &s3_dw,
    )?;
    let s3_pw = ops.scratch(
        batch,
        Elem::F32,
        u64::from(t3) * u64::from(f3) * u64::from(c),
    )?;
    ops.matmul(batch, &w.conv6_w, &s3_dw, t3 * f3, &s3_pw)?;
    launch_bias_add(pipes, batch, &s3_pw, &w.conv6_b, t3 * f3, c, true, &s3_dw)?;

    // Transpose [t3, f3, c] -> [t3, c, f3] (C outer, F inner)
    let flat_in = ops.scratch(
        batch,
        Elem::F32,
        u64::from(t3) * u64::from(c) * u64::from(f3),
    )?;
    let p_tr = pipes.pipe(
        "sc_transpose_tfc_to_tcf",
        None,
        transpose_tfc_def,
        &[("OutT", TemplateValue::Type(Elem::F32))],
        &[
            (Elem::F32, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
        ],
        &[Elem::F32],
    )?;
    pipes.launch(
        batch,
        "sc_transpose_tfc_to_tcf",
        &p_tr,
        &[
            Arg::Buf(&s3_dw),
            Arg::scalar_u32(t3),
            Arg::scalar_u32(f3),
            Arg::scalar_u32(c),
        ],
        &[&flat_in],
        [t3 * c * f3, 1, 1],
        [256, 1, 1],
    )?;

    // Linear out: [t3, c * f3] -> [t3, d_model] + bias
    let lin = ops.scratch(batch, Elem::F32, u64::from(t3) * u64::from(w.d_model))?;
    ops.matmul(batch, &w.out_w, &flat_in, t3, &lin)?;
    let out = ops.scratch(batch, Elem::F32, u64::from(t3) * u64::from(w.d_model))?;
    launch_bias_add(pipes, batch, &lin, &w.out_b, t3, w.d_model, false, &out)?;

    Ok((out, t3))
}

/// Fast Metal 4 NAX `DwStridingSubsampling`: uses fused NAX `matmul2d + bias (+ ReLU)` for
/// `conv.3`, `conv.6`, and `out`, writing directly into `out_f32 [T_enc, d_model]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn subsampling_metal_nax<B: Backend>(
    ops: &Ops<B>,
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    w: &SubsamplingWeights<B>,
    mel: &View<B>,
    t0: u32,
    act_elem: Elem,
    out: &View<B>,
) -> Result<u32> {
    if t0 == 0 {
        return Err(ConformerError::Shape("subsampling T must be >= 1".into()));
    }
    let f0 = w.feat_in;
    let c = w.c_sub;

    let t1 = subsampling_out_len(t0 as usize, 1) as u32;
    let f1 = subsampling_out_len(f0 as usize, 1) as u32;
    let t2 = subsampling_out_len(t1 as usize, 1) as u32;
    let f2 = subsampling_out_len(f1 as usize, 1) as u32;
    let t3 = subsampling_out_len(t2 as usize, 1) as u32;
    let f3 = subsampling_out_len(f2 as usize, 1) as u32;

    // Stage 1: conv.0 (1 -> C, k=3, s=2, p=1) + ReLU -> [t1, f1, c]
    let s1 = ops.scratch(
        batch,
        act_elem,
        u64::from(t1) * u64::from(f1) * u64::from(c),
    )?;
    launch_conv2d_sub(
        pipes, batch, mel, &w.conv0_w, &w.conv0_b, t0, f0, t1, f1, c, false, true, &s1,
    )?;

    // Stage 2: conv.2 (DW) -> conv.3 (NAX PW + bias + ReLU) -> [t2, f2, c]
    let s2_dw = ops.scratch(
        batch,
        act_elem,
        u64::from(t2) * u64::from(f2) * u64::from(c),
    )?;
    launch_conv2d_sub(
        pipes, batch, &s1, &w.conv2_w, &w.conv2_b, t1, f1, t2, f2, c, true, false, &s2_dw,
    )?;
    let s2_pw = ops.scratch(
        batch,
        act_elem,
        u64::from(t2) * u64::from(f2) * u64::from(c),
    )?;
    launch_nax_matmul_bias(
        pipes,
        batch,
        &w.conv3_w,
        &s2_dw,
        &w.conv3_b,
        t2 * f2,
        true,
        &s2_pw,
    )?;

    // Stage 3: conv.5 (DW) -> conv.6 (NAX PW + bias + ReLU) -> [t3, f3, c]
    let s3_dw = ops.scratch(
        batch,
        act_elem,
        u64::from(t3) * u64::from(f3) * u64::from(c),
    )?;
    launch_conv2d_sub(
        pipes, batch, &s2_pw, &w.conv5_w, &w.conv5_b, t2, f2, t3, f3, c, true, false, &s3_dw,
    )?;
    let s3_pw = ops.scratch(
        batch,
        act_elem,
        u64::from(t3) * u64::from(f3) * u64::from(c),
    )?;
    launch_nax_matmul_bias(
        pipes,
        batch,
        &w.conv6_w,
        &s3_dw,
        &w.conv6_b,
        t3 * f3,
        true,
        &s3_pw,
    )?;

    // Transpose [t3, f3, c] -> [t3, c, f3]
    let flat_in = ops.scratch(
        batch,
        act_elem,
        u64::from(t3) * u64::from(c) * u64::from(f3),
    )?;
    let p_tr = pipes.pipe(
        "sc_transpose_tfc_to_tcf",
        None,
        transpose_tfc_def,
        &[("OutT", TemplateValue::Type(act_elem))],
        &[
            (act_elem, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
        ],
        &[act_elem],
    )?;
    pipes.launch(
        batch,
        "sc_transpose_tfc_to_tcf",
        &p_tr,
        &[
            Arg::Buf(&s3_pw),
            Arg::scalar_u32(t3),
            Arg::scalar_u32(f3),
            Arg::scalar_u32(c),
        ],
        &[&flat_in],
        [t3 * c * f3, 1, 1],
        [256, 1, 1],
    )?;

    // Linear out: [t3, c * f3] -> [t3, d_model] + bias (written directly to F32 `out`)
    launch_nax_matmul_bias(pipes, batch, &w.out_w, &flat_in, &w.out_b, t3, false, out)?;

    Ok(t3)
}

/// CPU weights for `DwStridingSubsampling` (for unit tests and CPU/Metal parity verification).
#[derive(Clone, Debug)]
pub struct SubsamplingWeightsCpu {
    pub c_sub: usize,
    pub feat_in: usize,
    pub d_model: usize,
    pub conv0_w: Vec<f32>,
    pub conv0_b: Vec<f32>,
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    pub conv3_w: Vec<f32>,
    pub conv3_b: Vec<f32>,
    pub conv5_w: Vec<f32>,
    pub conv5_b: Vec<f32>,
    pub conv6_w: Vec<f32>,
    pub conv6_b: Vec<f32>,
    pub out_w: Vec<f32>,
    pub out_b: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn conv2d_sub_cpu(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    h_in: usize,
    w_in: usize,
    c_out: usize,
    depthwise: bool,
    relu: bool,
) -> (Vec<f32>, usize, usize) {
    let h_out = subsampling_out_len(h_in, 1);
    let w_out = subsampling_out_len(w_in, 1);
    let c_in = if depthwise { c_out } else { 1 };
    let mut out = vec![0.0_f32; h_out * w_out * c_out];
    for oh in 0..h_out {
        for ow in 0..w_out {
            for co in 0..c_out {
                let ic = if depthwise { co } else { 0 };
                let mut acc = bias[co];
                for kh in 0..3 {
                    let ih = (oh as isize) * 2 + (kh as isize) - 1;
                    if ih < 0 || (ih as usize) >= h_in {
                        continue;
                    }
                    for kw in 0..3 {
                        let iw = (ow as isize) * 2 + (kw as isize) - 1;
                        if iw < 0 || (iw as usize) >= w_in {
                            continue;
                        }
                        let xv = x[((ih as usize) * w_in + (iw as usize)) * c_in + ic];
                        let wv = w[co * 9 + kh * 3 + kw];
                        acc += xv * wv;
                    }
                }
                if relu && acc < 0.0 {
                    acc = 0.0;
                }
                out[(oh * w_out + ow) * c_out + co] = acc;
            }
        }
    }
    (out, h_out, w_out)
}

fn linear_bias_cpu(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    relu: bool,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias[o];
            for i in 0..in_dim {
                acc += xr[i] * wr[i];
            }
            if relu && acc < 0.0 {
                acc = 0.0;
            }
            out[r * out_dim + o] = acc;
        }
    }
    out
}

/// CPU twin of `DwStridingSubsampling`: `mel [t0, feat_in]` -> `(out [t_enc, d_model], t_enc)`.
pub fn subsampling_cpu(
    w: &SubsamplingWeightsCpu,
    mel: &[f32],
    t0: usize,
) -> Result<(Vec<f32>, usize)> {
    if t0 == 0 || mel.len() != t0 * w.feat_in {
        return Err(ConformerError::Shape(format!(
            "subsampling_cpu mel len {} != t0({t0}) * feat_in({})",
            mel.len(),
            w.feat_in
        )));
    }
    let c = w.c_sub;
    let (s1, t1, f1) = conv2d_sub_cpu(mel, &w.conv0_w, &w.conv0_b, t0, w.feat_in, c, false, true);
    let (s2_dw, t2, f2) = conv2d_sub_cpu(&s1, &w.conv2_w, &w.conv2_b, t1, f1, c, true, false);
    let s2 = linear_bias_cpu(&s2_dw, &w.conv3_w, &w.conv3_b, t2 * f2, c, c, true);
    let (s3_dw, t3, f3) = conv2d_sub_cpu(&s2, &w.conv5_w, &w.conv5_b, t2, f2, c, true, false);
    let s3 = linear_bias_cpu(&s3_dw, &w.conv6_w, &w.conv6_b, t3 * f3, c, c, true);

    // Transpose [t3, f3, c] -> [t3, c, f3]
    let mut flat = vec![0.0_f32; t3 * c * f3];
    for t in 0..t3 {
        for f in 0..f3 {
            for ch in 0..c {
                flat[(t * c + ch) * f3 + f] = s3[(t * f3 + f) * c + ch];
            }
        }
    }
    let out = linear_bias_cpu(&flat, &w.out_w, &w.out_b, t3, c * f3, w.d_model, false);
    Ok((out, t3))
}
