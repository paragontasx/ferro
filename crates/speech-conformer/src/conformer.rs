//! `24L` FastConformer encoder (`d = 1024, 8H, head_dim = 128, ff = 4096, conv_k = 9`) on Metal
//! and CPU twin.
//!
//! Block order per layer (matching NeMo / `mlx-community/parakeet-tdt-0.6b-v2`):
//! 1. `x += 0.5 * FFN1(LayerNorm(x))` (`d -> ff -> SiLU -> d`, no bias)
//! 2. `x += RelPosMHA(LayerNorm(x), pos_emb)` (`q_u = q + pos_bias_u`, `q_v = q + pos_bias_v`,
//!    `p = linear_pos(pos_emb)`, `rel_shift(q_v @ p^T)[:, :, :, :T] / sqrt(head_dim)`, no bias)
//! 3. `x += ConvModule(LayerNorm(x))` (`PW1(d->2d) -> GLU -> DWConv1d(k=9, pad=4, folded BN) -> SiLU -> PW2(d->d)`)
//! 4. `x += 0.5 * FFN2(LayerNorm(x))`
//! 5. `x = norm_out(x)` (`LayerNorm(d, eps=1e-5)`)

use gpu_rt::{Arg, Backend, Elem, KernelDef, Lang, PipeCache, TemplateValue, View};
use ops::{Ops, PlainWeight};

use crate::config::DEFAULT_LAYER_NORM_EPS;
use crate::error::{ConformerError, Result};

const SILU_BODY: &str = include_str!("../msl/silu.metal");
const GLU_BODY: &str = include_str!("../msl/glu.metal");
const RESIDUAL_ADD_BODY: &str = include_str!("../msl/residual_add.metal");
const DW_CONV1D_SILU_BODY: &str = include_str!("../msl/dw_conv1d_silu.metal");
const GLU_DW_CONV1D_SILU_BODY: &str = include_str!("../msl/glu_dw_conv1d_silu.metal");
const DUAL_LAYER_NORM_BODY: &str = include_str!("../msl/dual_layer_norm.metal");
const REL_POS_ATTN_BODY: &str = include_str!("../msl/rel_pos_attn.metal");
const NAX_MATMUL_BODY: &str = include_str!("../msl/nax_matmul.metal");
const NAX_MATMUL_RESID_BODY: &str = include_str!("../msl/nax_matmul_resid.metal");
const NAX_MATMUL_BIAS_BODY: &str = include_str!("../msl/nax_matmul_bias.metal");
const MPP_HEADER: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";

/// Returns `true` when the device supports Metal 4 NAX `matmul2d` (Apple GPU generation >= 17,
/// or >= 18 for phone `p`, on macOS >= 26.2).
pub(crate) fn supports_nax(caps: &gpu_rt::Caps) -> bool {
    let lower = caps.arch_name.to_ascii_lowercase();
    let Some(tail) = lower
        .strip_prefix("applegpu_g")
        .or_else(|| lower.strip_prefix('g'))
    else {
        return false;
    };
    let digits = tail.chars().take_while(char::is_ascii_digit).count();
    if digits == 0 || tail.len() - digits > 1 {
        return false;
    }
    let Ok(generation) = tail[..digits].parse::<u32>() else {
        return false;
    };
    let letter = tail[digits..].chars().next();
    if letter.is_some_and(|c| !c.is_ascii_alphabetic()) {
        return false;
    }
    let first = if letter == Some('p') { 18 } else { 17 };
    generation >= first && (caps.os_version.0, caps.os_version.1) >= (26, 2)
}

fn nax_matmul_def() -> KernelDef {
    KernelDef {
        name: "sc_nax_matmul",
        lang: Lang::Msl,
        header: MPP_HEADER.to_string(),
        body: NAX_MATMUL_BODY.to_string(),
        inputs: vec!["x", "w", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

fn nax_matmul_resid_def() -> KernelDef {
    KernelDef {
        name: "sc_nax_matmul_resid",
        lang: Lang::Msl,
        header: MPP_HEADER.to_string(),
        body: NAX_MATMUL_RESID_BODY.to_string(),
        inputs: vec!["x", "w", "resid", "alpha", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

fn nax_matmul_bias_def() -> KernelDef {
    KernelDef {
        name: "sc_nax_matmul_bias",
        lang: Lang::Msl,
        header: MPP_HEADER.to_string(),
        body: NAX_MATMUL_BIAS_BODY.to_string(),
        inputs: vec!["x", "w", "bias", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

#[inline]
fn nax_tile(rows: u32, out_features: u32) -> (u32, u32, u32) {
    if rows <= 32 {
        if out_features >= 2048 {
            (32, 64, 2)
        } else {
            (32, 32, 2)
        }
    } else if out_features >= 2048 {
        (64, 128, 4)
    } else {
        (64, 64, 4)
    }
}

/// Launches Metal 4 NAX BF16 GEMM (`x [rows, K] @ w [N, K]^T`) with optional fused SiLU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_nax_matmul<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    w: &PlainWeight<B>,
    x: &View<B>,
    rows: u32,
    silu: bool,
    out: &View<B>,
) -> Result<()> {
    let n = w.out_features;
    let k = w.in_features;
    let (tm, tn, nsg) = nax_tile(rows, n);
    let tg = nsg * 32;
    let pipe = pipes.pipe(
        "sc_nax_matmul",
        None,
        nax_matmul_def,
        &[
            ("TM", TemplateValue::Int(tm as i32)),
            ("TN", TemplateValue::Int(tn as i32)),
            ("NSG", TemplateValue::Int(nsg as i32)),
            ("SILU", TemplateValue::Bool(silu)),
            ("AT", TemplateValue::Type(x.elem)),
            ("OutT", TemplateValue::Type(out.elem)),
        ],
        &[
            (x.elem, false),
            (w.w.elem, false),
            (Elem::I32, true),
            (Elem::I32, true),
            (Elem::I32, true),
        ],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_nax_matmul",
        &pipe,
        &[
            Arg::Buf(x),
            Arg::Buf(&w.w),
            Arg::scalar_i32(rows as i32),
            Arg::scalar_i32(n as i32),
            Arg::scalar_i32(k as i32),
        ],
        &[out],
        [n.div_ceil(tn) * tg, rows.div_ceil(tm), 1],
        [tg, 1, 1],
    )?;
    Ok(())
}

/// Launches fused Metal 4 NAX BF16 GEMM + scaled residual add (`resid + alpha * (x @ w^T)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_nax_matmul_resid<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    w: &PlainWeight<B>,
    x: &View<B>,
    resid: &View<B>,
    alpha: f32,
    rows: u32,
    out: &View<B>,
) -> Result<()> {
    let n = w.out_features;
    let k = w.in_features;
    let (tm, tn, nsg) = nax_tile(rows, n);
    let tg = nsg * 32;
    let pipe = pipes.pipe(
        "sc_nax_matmul_resid",
        None,
        nax_matmul_resid_def,
        &[
            ("TM", TemplateValue::Int(tm as i32)),
            ("TN", TemplateValue::Int(tn as i32)),
            ("NSG", TemplateValue::Int(nsg as i32)),
            ("AT", TemplateValue::Type(x.elem)),
            ("OutT", TemplateValue::Type(out.elem)),
        ],
        &[
            (x.elem, false),
            (w.w.elem, false),
            (resid.elem, false),
            (Elem::F32, true),
            (Elem::I32, true),
            (Elem::I32, true),
            (Elem::I32, true),
        ],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_nax_matmul_resid",
        &pipe,
        &[
            Arg::Buf(x),
            Arg::Buf(&w.w),
            Arg::Buf(resid),
            Arg::scalar_f32(alpha),
            Arg::scalar_i32(rows as i32),
            Arg::scalar_i32(n as i32),
            Arg::scalar_i32(k as i32),
        ],
        &[out],
        [n.div_ceil(tn) * tg, rows.div_ceil(tm), 1],
        [tg, 1, 1],
    )?;
    Ok(())
}

/// Launches fused Metal 4 NAX BF16 GEMM + 1D bias + optional ReLU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_nax_matmul_bias<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    w: &PlainWeight<B>,
    x: &View<B>,
    bias: &View<B>,
    rows: u32,
    relu: bool,
    out: &View<B>,
) -> Result<()> {
    let n = w.out_features;
    let k = w.in_features;
    let (tm, tn, nsg) = nax_tile(rows, n);
    let tg = nsg * 32;
    let pipe = pipes.pipe(
        "sc_nax_matmul_bias",
        None,
        nax_matmul_bias_def,
        &[
            ("TM", TemplateValue::Int(tm as i32)),
            ("TN", TemplateValue::Int(tn as i32)),
            ("NSG", TemplateValue::Int(nsg as i32)),
            ("RELU", TemplateValue::Bool(relu)),
            ("AT", TemplateValue::Type(x.elem)),
            ("OutT", TemplateValue::Type(out.elem)),
        ],
        &[
            (x.elem, false),
            (w.w.elem, false),
            (bias.elem, false),
            (Elem::I32, true),
            (Elem::I32, true),
            (Elem::I32, true),
        ],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_nax_matmul_bias",
        &pipe,
        &[
            Arg::Buf(x),
            Arg::Buf(&w.w),
            Arg::Buf(bias),
            Arg::scalar_i32(rows as i32),
            Arg::scalar_i32(n as i32),
            Arg::scalar_i32(k as i32),
        ],
        &[out],
        [n.div_ceil(tn) * tg, rows.div_ceil(tm), 1],
        [tg, 1, 1],
    )?;
    Ok(())
}

fn silu_def() -> KernelDef {
    KernelDef {
        name: "sc_silu",
        lang: Lang::Msl,
        header: String::new(),
        body: SILU_BODY.to_string(),
        inputs: vec!["x", "n"],
        outputs: vec!["out"],
    }
}

fn glu_def() -> KernelDef {
    KernelDef {
        name: "sc_glu",
        lang: Lang::Msl,
        header: String::new(),
        body: GLU_BODY.to_string(),
        inputs: vec!["x", "rows", "half_dim"],
        outputs: vec!["out"],
    }
}

fn residual_add_def() -> KernelDef {
    KernelDef {
        name: "sc_residual_add",
        lang: Lang::Msl,
        header: String::new(),
        body: RESIDUAL_ADD_BODY.to_string(),
        inputs: vec!["x", "y", "alpha", "n"],
        outputs: vec!["out"],
    }
}

fn dw_conv1d_silu_def() -> KernelDef {
    KernelDef {
        name: "sc_dw_conv1d_silu",
        lang: Lang::Msl,
        header: String::new(),
        body: DW_CONV1D_SILU_BODY.to_string(),
        inputs: vec![
            "x",
            "w",
            "bias",
            "seq_len",
            "channels",
            "kernel_size",
            "pad",
        ],
        outputs: vec!["out"],
    }
}

fn glu_dw_conv1d_silu_def() -> KernelDef {
    KernelDef {
        name: "sc_glu_dw_conv1d_silu",
        lang: Lang::Msl,
        header: String::new(),
        body: GLU_DW_CONV1D_SILU_BODY.to_string(),
        inputs: vec![
            "x",
            "w",
            "bias",
            "seq_len",
            "channels",
            "kernel_size",
            "pad",
        ],
        outputs: vec!["out"],
    }
}

fn dual_layer_norm_def() -> KernelDef {
    KernelDef {
        name: "sc_dual_layer_norm",
        lang: Lang::Msl,
        header: String::new(),
        body: DUAL_LAYER_NORM_BODY.to_string(),
        inputs: vec!["x", "w1", "b1", "w2", "b2", "d", "eps"],
        outputs: vec!["out1", "out2"],
    }
}

fn rel_pos_attn_def() -> KernelDef {
    KernelDef {
        name: "sc_rel_pos_attn",
        lang: Lang::Msl,
        header: String::new(),
        body: REL_POS_ATTN_BODY.to_string(),
        inputs: vec![
            "q",
            "k",
            "v",
            "p",
            "pos_bias_u",
            "pos_bias_v",
            "seq_len",
            "n_heads",
            "head_dim",
            "scale",
        ],
        outputs: vec!["out"],
    }
}

/// Generates the sinusoidal `RelPositionalEncoding` table of shape `[2 * seq_len - 1, d_model]`.
///
/// Relative offsets run `[seq_len - 1, ..., 0, ..., -(seq_len - 1)]` with `sin` on even dims and
/// `cos` on odd dims, `div_term[k] = exp(2k * (-ln(10000) / d_model))`.
pub fn rel_pos_encoding(seq_len: usize, d_model: usize) -> Vec<f32> {
    assert!(seq_len >= 1 && d_model >= 2 && d_model.is_multiple_of(2));
    let pos_len = 2 * seq_len - 1;
    let half = d_model / 2;
    let factor = -(10_000.0_f64.ln()) / (d_model as f64);
    let div_term: Vec<f64> = (0..half).map(|k| ((2 * k) as f64 * factor).exp()).collect();

    let mut pe = vec![0.0_f32; pos_len * d_model];
    for i in 0..pos_len {
        let pos = (seq_len as i64 - 1) - (i as i64);
        let pos_f = pos as f64;
        let row = &mut pe[i * d_model..(i + 1) * d_model];
        for k in 0..half {
            let ang = pos_f * div_term[k];
            let (s, c) = ang.sin_cos();
            row[2 * k] = s as f32;
            row[2 * k + 1] = c as f32;
        }
    }
    pe
}

/// Exact NeMo / Transformer-XL `rel_shift` operation on `[n_heads, seq_len, 2 * seq_len - 1]`.
///
/// Procedure:
/// 1. Left-pad `1` zero along the last dimension -> `[n_heads, seq_len, 2 * seq_len]`.
/// 2. Reshape to `[n_heads, 2 * seq_len, seq_len]`.
/// 3. Drop row `0` along dim 1 -> `[n_heads, 2 * seq_len - 1, seq_len]`.
/// 4. Reshape back to `[n_heads, seq_len, 2 * seq_len - 1]`.
///
/// Note that for all `h`, `t in 0..seq_len`, `k in 0..seq_len`, the first `seq_len` columns satisfy
/// `rel_shift(x)[h, t, k] == x[h, t, (seq_len - 1) - t + k]`.
pub fn rel_shift(x: &[f32], n_heads: usize, seq_len: usize) -> Result<Vec<f32>> {
    if seq_len == 0 || n_heads == 0 {
        return Err(ConformerError::Shape(
            "rel_shift requires non-empty dims".into(),
        ));
    }
    let pos_len = 2 * seq_len - 1;
    if x.len() != n_heads * seq_len * pos_len {
        return Err(ConformerError::Shape(format!(
            "rel_shift len {} != H({n_heads}) * T({seq_len}) * (2T-1)({pos_len})",
            x.len()
        )));
    }
    let padded_cols = pos_len + 1; // 2 * seq_len
    let head_in = seq_len * pos_len;
    let head_pad = seq_len * padded_cols;
    let mut out = vec![0.0_f32; x.len()];

    for h in 0..n_heads {
        let mut padded = vec![0.0_f32; head_pad];
        for t in 0..seq_len {
            let src = &x[h * head_in + t * pos_len..h * head_in + (t + 1) * pos_len];
            let dst = &mut padded[t * padded_cols + 1..(t + 1) * padded_cols];
            dst.copy_from_slice(src);
        }
        // Reshape [2T, T], drop index 0 (first `seq_len` elements), reshape [T, 2T-1].
        out[h * head_in..(h + 1) * head_in].copy_from_slice(&padded[seq_len..]);
    }
    Ok(out)
}

/// Device weights for one FastConformer encoder layer (BF16 on Metal, BatchNorm already folded).
pub struct ConformerLayerWeights<B: Backend> {
    pub norm_ff1_w: View<B>,
    pub norm_ff1_b: View<B>,
    pub ff1_l1: PlainWeight<B>,
    pub ff1_l2: PlainWeight<B>,

    pub norm_attn_w: View<B>,
    pub norm_attn_b: View<B>,
    pub attn_q: PlainWeight<B>,
    pub attn_k: PlainWeight<B>,
    pub attn_v: PlainWeight<B>,
    pub attn_pos: PlainWeight<B>,
    pub attn_out: PlainWeight<B>,
    pub pos_bias_u: View<B>,
    pub pos_bias_v: View<B>,

    pub norm_conv_w: View<B>,
    pub norm_conv_b: View<B>,
    pub conv_pw1: PlainWeight<B>,
    pub conv_dw_w: View<B>,
    pub conv_dw_b: View<B>,
    pub conv_pw2: PlainWeight<B>,

    pub norm_ff2_w: View<B>,
    pub norm_ff2_b: View<B>,
    pub ff2_l1: PlainWeight<B>,
    pub ff2_l2: PlainWeight<B>,

    pub norm_out_w: View<B>,
    pub norm_out_b: View<B>,
}

/// Reusable scratch views allocated once per forward batch for the 24-layer loop.
pub struct ConformerScratch<B: Backend> {
    pub x_a: View<B>,
    pub x_b: View<B>,
    pub norm: View<B>,
    pub ff_wide: View<B>,
    pub ff_act: View<B>,
    pub q: View<B>,
    pub k: View<B>,
    pub v: View<B>,
    pub p: View<B>,
    pub attn_out: View<B>,
    pub tmp_d: View<B>,
}

impl<B: Backend> ConformerScratch<B> {
    pub fn alloc(
        ops: &Ops<B>,
        batch: &mut B::Batch,
        seq_len: u32,
        d_model: u32,
        ff_dim: u32,
    ) -> Result<Self> {
        let td = u64::from(seq_len) * u64::from(d_model);
        let pos_d = u64::from(2 * seq_len - 1) * u64::from(d_model);
        let wide = u64::from(seq_len) * u64::from(ff_dim.max(2 * d_model));
        Ok(ConformerScratch {
            x_a: ops.scratch(batch, Elem::F32, td)?,
            x_b: ops.scratch(batch, Elem::F32, td)?,
            norm: ops.scratch(batch, Elem::F32, td)?,
            ff_wide: ops.scratch(batch, Elem::F32, wide)?,
            ff_act: ops.scratch(batch, Elem::F32, wide)?,
            q: ops.scratch(batch, Elem::F32, td)?,
            k: ops.scratch(batch, Elem::F32, td)?,
            v: ops.scratch(batch, Elem::F32, td)?,
            p: ops.scratch(batch, Elem::F32, pos_d)?,
            attn_out: ops.scratch(batch, Elem::F32, td)?,
            tmp_d: ops.scratch(batch, Elem::F32, td)?,
        })
    }

    /// Allocates scratch for the Metal 4 NAX fast path: `x_a`/`x_b` stay `F32` (residual stream),
    /// while GEMM inputs (`norm`, `ff_act`, `q/k/v/p`, `attn_out`, `ff_wide`) use `act_elem`
    /// (`BF16` or `F16`).
    pub(crate) fn alloc_nax(
        ops: &Ops<B>,
        batch: &mut B::Batch,
        seq_len: u32,
        d_model: u32,
        ff_dim: u32,
        act_elem: Elem,
    ) -> Result<Self> {
        let td = u64::from(seq_len) * u64::from(d_model);
        let pos_d = u64::from(2 * seq_len - 1) * u64::from(d_model);
        let wide = u64::from(seq_len) * u64::from(ff_dim.max(3 * d_model));
        Ok(ConformerScratch {
            x_a: ops.scratch(batch, Elem::F32, td)?,
            x_b: ops.scratch(batch, Elem::F32, td)?,
            norm: ops.scratch(batch, act_elem, td)?,
            ff_wide: ops.scratch(batch, act_elem, u64::from(seq_len) * u64::from(2 * d_model))?,
            ff_act: ops.scratch(batch, act_elem, wide)?,
            q: ops.scratch(batch, act_elem, 1)?,
            k: ops.scratch(batch, act_elem, 1)?,
            v: ops.scratch(batch, act_elem, 1)?,
            p: ops.scratch(batch, act_elem, pos_d)?,
            attn_out: ops.scratch(batch, act_elem, td)?,
            tmp_d: ops.scratch(batch, act_elem, 1)?,
        })
    }
}

fn launch_silu<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    n: u32,
    out: &View<B>,
) -> Result<()> {
    let p = pipes.pipe(
        "sc_silu",
        None,
        silu_def,
        &[("OutT", TemplateValue::Type(out.elem))],
        &[(x.elem, false), (Elem::U32, true)],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_silu",
        &p,
        &[Arg::Buf(x), Arg::scalar_u32(n)],
        &[out],
        [n, 1, 1],
        [256, 1, 1],
    )?;
    Ok(())
}

fn launch_glu<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    half_dim: u32,
    out: &View<B>,
) -> Result<()> {
    let total = rows * half_dim;
    let p = pipes.pipe(
        "sc_glu",
        None,
        glu_def,
        &[("OutT", TemplateValue::Type(out.elem))],
        &[(x.elem, false), (Elem::U32, true), (Elem::U32, true)],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_glu",
        &p,
        &[
            Arg::Buf(x),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(half_dim),
        ],
        &[out],
        [total, 1, 1],
        [256, 1, 1],
    )?;
    Ok(())
}

fn launch_residual_add<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    y: &View<B>,
    alpha: f32,
    n: u32,
    out: &View<B>,
) -> Result<()> {
    let p = pipes.pipe(
        "sc_residual_add",
        None,
        residual_add_def,
        &[("OutT", TemplateValue::Type(out.elem))],
        &[
            (x.elem, false),
            (y.elem, false),
            (Elem::F32, true),
            (Elem::U32, true),
        ],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_residual_add",
        &p,
        &[
            Arg::Buf(x),
            Arg::Buf(y),
            Arg::scalar_f32(alpha),
            Arg::scalar_u32(n),
        ],
        &[out],
        [n, 1, 1],
        [256, 1, 1],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_dw_conv1d_silu<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    w: &View<B>,
    bias: &View<B>,
    seq_len: u32,
    channels: u32,
    kernel_size: u32,
    pad: u32,
    out: &View<B>,
) -> Result<()> {
    let p = pipes.pipe(
        "sc_dw_conv1d_silu",
        None,
        dw_conv1d_silu_def,
        &[("OutT", TemplateValue::Type(out.elem))],
        &[
            (x.elem, false),
            (w.elem, false),
            (bias.elem, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
        ],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_dw_conv1d_silu",
        &p,
        &[
            Arg::Buf(x),
            Arg::Buf(w),
            Arg::Buf(bias),
            Arg::scalar_u32(seq_len),
            Arg::scalar_u32(channels),
            Arg::scalar_u32(kernel_size),
            Arg::scalar_u32(pad),
        ],
        &[out],
        [channels, seq_len, 1],
        [64, 4, 1],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_glu_dw_conv1d_silu<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    w: &View<B>,
    bias: &View<B>,
    seq_len: u32,
    channels: u32,
    kernel_size: u32,
    pad: u32,
    out: &View<B>,
) -> Result<()> {
    let p = pipes.pipe(
        "sc_glu_dw_conv1d_silu",
        None,
        glu_dw_conv1d_silu_def,
        &[("OutT", TemplateValue::Type(out.elem))],
        &[
            (x.elem, false),
            (w.elem, false),
            (bias.elem, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
        ],
        &[out.elem],
    )?;
    pipes.launch(
        batch,
        "sc_glu_dw_conv1d_silu",
        &p,
        &[
            Arg::Buf(x),
            Arg::Buf(w),
            Arg::Buf(bias),
            Arg::scalar_u32(seq_len),
            Arg::scalar_u32(channels),
            Arg::scalar_u32(kernel_size),
            Arg::scalar_u32(pad),
        ],
        &[out],
        [channels, seq_len, 1],
        [64, 4, 1],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_dual_layer_norm<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    d: u32,
    w1: &View<B>,
    b1: &View<B>,
    w2: &View<B>,
    b2: &View<B>,
    eps: f32,
    out1: &View<B>,
    out2: &View<B>,
) -> Result<()> {
    let p = pipes.pipe(
        "sc_dual_layer_norm",
        None,
        dual_layer_norm_def,
        &[("Out2T", TemplateValue::Type(out2.elem))],
        &[
            (x.elem, false),
            (w1.elem, false),
            (b1.elem, false),
            (w2.elem, false),
            (b2.elem, false),
            (Elem::U32, true),
            (Elem::F32, true),
        ],
        &[out1.elem, out2.elem],
    )?;
    pipes.launch(
        batch,
        "sc_dual_layer_norm",
        &p,
        &[
            Arg::Buf(x),
            Arg::Buf(w1),
            Arg::Buf(b1),
            Arg::Buf(w2),
            Arg::Buf(b2),
            Arg::scalar_u32(d),
            Arg::scalar_f32(eps),
        ],
        &[out1, out2],
        [rows * 256, 1, 1],
        [256, 1, 1],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_rel_pos_attn<B: Backend>(
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    q: &View<B>,
    k: &View<B>,
    v: &View<B>,
    p_emb: &View<B>,
    pos_bias_u: &View<B>,
    pos_bias_v: &View<B>,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    qkv_fused: bool,
    out: &View<B>,
) -> Result<()> {
    let epl = head_dim.div_ceil(32).max(1);
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let pipe = pipes.pipe(
        "sc_rel_pos_attn",
        None,
        rel_pos_attn_def,
        &[
            ("OutT", TemplateValue::Type(out.elem)),
            ("EPL", TemplateValue::Int(epl as i32)),
            ("QKV_FUSED", TemplateValue::Bool(qkv_fused)),
        ],
        &[
            (q.elem, false),
            (k.elem, false),
            (v.elem, false),
            (p_emb.elem, false),
            (pos_bias_u.elem, false),
            (pos_bias_v.elem, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::F32, true),
        ],
        &[out.elem],
    )?;
    let gx = n_heads
        .checked_mul(32)
        .ok_or_else(|| ConformerError::Shape("rel_pos_attn grid overflow".into()))?;
    pipes.launch(
        batch,
        "sc_rel_pos_attn",
        &pipe,
        &[
            Arg::Buf(q),
            Arg::Buf(k),
            Arg::Buf(v),
            Arg::Buf(p_emb),
            Arg::Buf(pos_bias_u),
            Arg::Buf(pos_bias_v),
            Arg::scalar_u32(seq_len),
            Arg::scalar_u32(n_heads),
            Arg::scalar_u32(head_dim),
            Arg::scalar_f32(scale),
        ],
        &[out],
        [gx, seq_len, 1],
        [256, 1, 1],
    )?;
    Ok(())
}

/// Runs one FastConformer layer on Metal: reads `x_in [seq_len, d_model]`, writes final
/// `norm_out` result into `x_out [seq_len, d_model]` (`x_in` and `x_out` may be the same or
/// ping-ponged via `sc.x_a` / `sc.x_b`).
#[allow(clippy::too_many_arguments)]
pub fn conformer_layer_metal<B: Backend>(
    ops: &Ops<B>,
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    layer: &ConformerLayerWeights<B>,
    pos_emb: &View<B>,
    seq_len: u32,
    d_model: u32,
    n_heads: u32,
    ff_dim: u32,
    conv_k: u32,
    sc: &ConformerScratch<B>,
) -> Result<()> {
    let head_dim = d_model / n_heads;
    let td = seq_len * d_model;
    let t_ff = seq_len * ff_dim;
    let t_2d = seq_len * 2 * d_model;
    let pos_len = 2 * seq_len - 1;
    let pad = conv_k / 2;

    let ff_w_view = sc.ff_wide.slice(0, u64::from(t_ff));
    let ff_a_view = sc.ff_act.slice(0, u64::from(t_ff));
    let pw1_view = sc.ff_wide.slice(0, u64::from(t_2d));

    // 1. x_b = x_a + 0.5 * FFN1(LayerNorm(x_a))
    ops.layer_norm(
        batch,
        &sc.x_a,
        seq_len,
        d_model,
        &layer.norm_ff1_w,
        &layer.norm_ff1_b,
        DEFAULT_LAYER_NORM_EPS,
        &sc.norm,
    )?;
    ops.matmul(batch, &layer.ff1_l1, &sc.norm, seq_len, &ff_w_view)?;
    launch_silu(pipes, batch, &ff_w_view, t_ff, &ff_a_view)?;
    ops.matmul(batch, &layer.ff1_l2, &ff_a_view, seq_len, &sc.tmp_d)?;
    launch_residual_add(pipes, batch, &sc.x_a, &sc.tmp_d, 0.5, td, &sc.x_b)?;

    // 2. x_a = x_b + RelPosMHA(LayerNorm(x_b), pos_emb)
    ops.layer_norm(
        batch,
        &sc.x_b,
        seq_len,
        d_model,
        &layer.norm_attn_w,
        &layer.norm_attn_b,
        DEFAULT_LAYER_NORM_EPS,
        &sc.norm,
    )?;
    ops.matmul(batch, &layer.attn_q, &sc.norm, seq_len, &sc.q)?;
    ops.matmul(batch, &layer.attn_k, &sc.norm, seq_len, &sc.k)?;
    ops.matmul(batch, &layer.attn_v, &sc.norm, seq_len, &sc.v)?;
    ops.matmul(batch, &layer.attn_pos, pos_emb, pos_len, &sc.p)?;
    launch_rel_pos_attn(
        pipes,
        batch,
        &sc.q,
        &sc.k,
        &sc.v,
        &sc.p,
        &layer.pos_bias_u,
        &layer.pos_bias_v,
        seq_len,
        n_heads,
        head_dim,
        false,
        &sc.attn_out,
    )?;
    ops.matmul(batch, &layer.attn_out, &sc.attn_out, seq_len, &sc.tmp_d)?;
    launch_residual_add(pipes, batch, &sc.x_b, &sc.tmp_d, 1.0, td, &sc.x_a)?;

    // 3. x_b = x_a + ConvModule(LayerNorm(x_a))
    ops.layer_norm(
        batch,
        &sc.x_a,
        seq_len,
        d_model,
        &layer.norm_conv_w,
        &layer.norm_conv_b,
        DEFAULT_LAYER_NORM_EPS,
        &sc.norm,
    )?;
    ops.matmul(batch, &layer.conv_pw1, &sc.norm, seq_len, &pw1_view)?;
    launch_glu(pipes, batch, &pw1_view, seq_len, d_model, &sc.attn_out)?;
    launch_dw_conv1d_silu(
        pipes,
        batch,
        &sc.attn_out,
        &layer.conv_dw_w,
        &layer.conv_dw_b,
        seq_len,
        d_model,
        conv_k,
        pad,
        &sc.norm,
    )?;
    ops.matmul(batch, &layer.conv_pw2, &sc.norm, seq_len, &sc.tmp_d)?;
    launch_residual_add(pipes, batch, &sc.x_a, &sc.tmp_d, 1.0, td, &sc.x_b)?;

    // 4. x_a = x_b + 0.5 * FFN2(LayerNorm(x_b))
    ops.layer_norm(
        batch,
        &sc.x_b,
        seq_len,
        d_model,
        &layer.norm_ff2_w,
        &layer.norm_ff2_b,
        DEFAULT_LAYER_NORM_EPS,
        &sc.norm,
    )?;
    ops.matmul(batch, &layer.ff2_l1, &sc.norm, seq_len, &ff_w_view)?;
    launch_silu(pipes, batch, &ff_w_view, t_ff, &ff_a_view)?;
    ops.matmul(batch, &layer.ff2_l2, &ff_a_view, seq_len, &sc.tmp_d)?;
    launch_residual_add(pipes, batch, &sc.x_b, &sc.tmp_d, 0.5, td, &sc.x_a)?;

    // 5. x_a = norm_out(x_a) (via x_b -> x_a to avoid aliasing)
    ops.layer_norm(
        batch,
        &sc.x_a,
        seq_len,
        d_model,
        &layer.norm_out_w,
        &layer.norm_out_b,
        DEFAULT_LAYER_NORM_EPS,
        &sc.x_b,
    )?;
    ops.copy(batch, &sc.x_b, &sc.x_a)?;

    Ok(())
}

/// Fast Metal 4 NAX FastConformer layer: reads `x_in [seq_len, d_model]` (`F32`), uses `x_tmp`
/// (`F32`) for residual ping-pong, and writes final `norm_out` into `x_out` (`F32` or `act_elem`).
///
/// Fuses FFN SiLU into `ff{1,2}_l1` and all four residual adds into `ff1_l2`, `attn_out`,
/// `conv_pw2`, and `ff2_l2`, eliminating 7 dispatches/barriers per layer vs the SIMD path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conformer_layer_metal_nax<B: Backend>(
    ops: &Ops<B>,
    pipes: &PipeCache<B>,
    batch: &mut B::Batch,
    layer: &ConformerLayerWeights<B>,
    attn_qkv: &PlainWeight<B>,
    pos_emb: &View<B>,
    seq_len: u32,
    d_model: u32,
    n_heads: u32,
    ff_dim: u32,
    conv_k: u32,
    x_in: &View<B>,
    x_tmp: &View<B>,
    x_out: &View<B>,
    skip_ff1_norm: bool,
    next_ff1_norm: Option<(&View<B>, &View<B>)>,
    sc: &ConformerScratch<B>,
) -> Result<()> {
    let head_dim = d_model / n_heads;
    let t_ff = seq_len * ff_dim;
    let t_2d = seq_len * 2 * d_model;
    let t_3d = seq_len * 3 * d_model;
    let pos_len = 2 * seq_len - 1;
    let pad = conv_k / 2;

    let ff_a_view = sc.ff_act.slice(0, u64::from(t_ff));
    let pw1_view = sc.ff_wide.slice(0, u64::from(t_2d));
    let qkv_view = sc.ff_act.slice(0, u64::from(t_3d));

    // 1. x_tmp = x_in + 0.5 * FFN1(LayerNorm(x_in))
    if !skip_ff1_norm {
        ops.layer_norm(
            batch,
            x_in,
            seq_len,
            d_model,
            &layer.norm_ff1_w,
            &layer.norm_ff1_b,
            DEFAULT_LAYER_NORM_EPS,
            &sc.norm,
        )?;
    }
    launch_nax_matmul(
        pipes,
        batch,
        &layer.ff1_l1,
        &sc.norm,
        seq_len,
        true,
        &ff_a_view,
    )?;
    launch_nax_matmul_resid(
        pipes,
        batch,
        &layer.ff1_l2,
        &ff_a_view,
        x_in,
        0.5,
        seq_len,
        x_tmp,
    )?;

    // 2. x_in = x_tmp + RelPosMHA(LayerNorm(x_tmp), pos_emb) with fused QKV projection
    ops.layer_norm(
        batch,
        x_tmp,
        seq_len,
        d_model,
        &layer.norm_attn_w,
        &layer.norm_attn_b,
        DEFAULT_LAYER_NORM_EPS,
        &sc.norm,
    )?;
    launch_nax_matmul(pipes, batch, attn_qkv, &sc.norm, seq_len, false, &qkv_view)?;
    launch_nax_matmul(
        pipes,
        batch,
        &layer.attn_pos,
        pos_emb,
        pos_len,
        false,
        &sc.p,
    )?;
    launch_rel_pos_attn(
        pipes,
        batch,
        &qkv_view,
        &qkv_view,
        &qkv_view,
        &sc.p,
        &layer.pos_bias_u,
        &layer.pos_bias_v,
        seq_len,
        n_heads,
        head_dim,
        true,
        &sc.attn_out,
    )?;
    launch_nax_matmul_resid(
        pipes,
        batch,
        &layer.attn_out,
        &sc.attn_out,
        x_tmp,
        1.0,
        seq_len,
        x_in,
    )?;

    // 3. x_tmp = x_in + ConvModule(LayerNorm(x_in)) with fused GLU + DWConv1d + SiLU
    ops.layer_norm(
        batch,
        x_in,
        seq_len,
        d_model,
        &layer.norm_conv_w,
        &layer.norm_conv_b,
        DEFAULT_LAYER_NORM_EPS,
        &sc.norm,
    )?;
    launch_nax_matmul(
        pipes,
        batch,
        &layer.conv_pw1,
        &sc.norm,
        seq_len,
        false,
        &pw1_view,
    )?;
    launch_glu_dw_conv1d_silu(
        pipes,
        batch,
        &pw1_view,
        &layer.conv_dw_w,
        &layer.conv_dw_b,
        seq_len,
        d_model,
        conv_k,
        pad,
        &sc.norm,
    )?;
    launch_nax_matmul_resid(
        pipes,
        batch,
        &layer.conv_pw2,
        &sc.norm,
        x_in,
        1.0,
        seq_len,
        x_tmp,
    )?;

    // 4. x_in = x_tmp + 0.5 * FFN2(LayerNorm(x_tmp))
    ops.layer_norm(
        batch,
        x_tmp,
        seq_len,
        d_model,
        &layer.norm_ff2_w,
        &layer.norm_ff2_b,
        DEFAULT_LAYER_NORM_EPS,
        &sc.norm,
    )?;
    launch_nax_matmul(
        pipes,
        batch,
        &layer.ff2_l1,
        &sc.norm,
        seq_len,
        true,
        &ff_a_view,
    )?;
    launch_nax_matmul_resid(
        pipes,
        batch,
        &layer.ff2_l2,
        &ff_a_view,
        x_tmp,
        0.5,
        seq_len,
        x_in,
    )?;

    // 5. x_out = norm_out(x_in), fused with next layer's norm_ff1 when available!
    if let Some((w2, b2)) = next_ff1_norm {
        launch_dual_layer_norm(
            pipes,
            batch,
            x_in,
            seq_len,
            d_model,
            &layer.norm_out_w,
            &layer.norm_out_b,
            w2,
            b2,
            DEFAULT_LAYER_NORM_EPS,
            x_out,
            &sc.norm,
        )?;
    } else {
        ops.layer_norm(
            batch,
            x_in,
            seq_len,
            d_model,
            &layer.norm_out_w,
            &layer.norm_out_b,
            DEFAULT_LAYER_NORM_EPS,
            x_out,
        )?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// CPU twin for synthetic parity tests
// ---------------------------------------------------------------------------

/// CPU weights for one FastConformer layer (with BatchNorm already folded into `conv_dw_w/b`).
#[derive(Clone, Debug)]
pub struct ConformerLayerWeightsCpu {
    pub d_model: usize,
    pub n_heads: usize,
    pub ff_dim: usize,
    pub conv_k: usize,

    pub norm_ff1_w: Vec<f32>,
    pub norm_ff1_b: Vec<f32>,
    pub ff1_l1: Vec<f32>,
    pub ff1_l2: Vec<f32>,

    pub norm_attn_w: Vec<f32>,
    pub norm_attn_b: Vec<f32>,
    pub attn_q: Vec<f32>,
    pub attn_k: Vec<f32>,
    pub attn_v: Vec<f32>,
    pub attn_pos: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub pos_bias_u: Vec<f32>,
    pub pos_bias_v: Vec<f32>,

    pub norm_conv_w: Vec<f32>,
    pub norm_conv_b: Vec<f32>,
    pub conv_pw1: Vec<f32>,
    pub conv_dw_w: Vec<f32>,
    pub conv_dw_b: Vec<f32>,
    pub conv_pw2: Vec<f32>,

    pub norm_ff2_w: Vec<f32>,
    pub norm_ff2_b: Vec<f32>,
    pub ff2_l1: Vec<f32>,
    pub ff2_l2: Vec<f32>,

    pub norm_out_w: Vec<f32>,
    pub norm_out_b: Vec<f32>,
}

fn layer_norm_cpu(x: &[f32], rows: usize, d: usize, w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mean: f32 = row.iter().sum::<f32>() / (d as f32);
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv = 1.0_f32 / (var + eps).sqrt();
        for c in 0..d {
            out[r * d + c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    }
    out
}

fn matmul_cpu(x: &[f32], w: &[f32], rows: usize, in_d: usize, out_d: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_d];
    for r in 0..rows {
        let xr = &x[r * in_d..(r + 1) * in_d];
        for o in 0..out_d {
            let wr = &w[o * in_d..(o + 1) * in_d];
            let mut acc = 0.0_f32;
            for i in 0..in_d {
                acc += xr[i] * wr[i];
            }
            out[r * out_d + o] = acc;
        }
    }
    out
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// CPU twin of one FastConformer layer (using explicit `rel_shift` for independent verification).
pub fn conformer_layer_cpu(
    layer: &ConformerLayerWeightsCpu,
    x: &[f32],
    pos_emb: &[f32],
    seq_len: usize,
) -> Result<Vec<f32>> {
    let d = layer.d_model;
    let h = layer.n_heads;
    let hd = d / h;
    let ff = layer.ff_dim;
    let pos_len = 2 * seq_len - 1;
    let scale = 1.0_f32 / (hd as f32).sqrt();

    let mut cur = x.to_vec();

    // 1. FFN1
    {
        let n = layer_norm_cpu(
            &cur,
            seq_len,
            d,
            &layer.norm_ff1_w,
            &layer.norm_ff1_b,
            DEFAULT_LAYER_NORM_EPS,
        );
        let mut h1 = matmul_cpu(&n, &layer.ff1_l1, seq_len, d, ff);
        for v in &mut h1 {
            *v = silu_f32(*v);
        }
        let h2 = matmul_cpu(&h1, &layer.ff1_l2, seq_len, ff, d);
        for i in 0..cur.len() {
            cur[i] += 0.5 * h2[i];
        }
    }

    // 2. RelPosMHA using explicit rel_shift(q_v @ p^T)[:, :, :, :T]
    {
        let n = layer_norm_cpu(
            &cur,
            seq_len,
            d,
            &layer.norm_attn_w,
            &layer.norm_attn_b,
            DEFAULT_LAYER_NORM_EPS,
        );
        let q = matmul_cpu(&n, &layer.attn_q, seq_len, d, d);
        let k = matmul_cpu(&n, &layer.attn_k, seq_len, d, d);
        let v = matmul_cpu(&n, &layer.attn_v, seq_len, d, d);
        let p = matmul_cpu(pos_emb, &layer.attn_pos, pos_len, d, d);

        let mut bd_raw = vec![0.0_f32; h * seq_len * pos_len];
        for hi in 0..h {
            for t in 0..seq_len {
                for j in 0..pos_len {
                    let mut dot = 0.0_f32;
                    for di in 0..hd {
                        let qv = q[t * d + hi * hd + di] + layer.pos_bias_v[hi * hd + di];
                        let pv = p[j * d + hi * hd + di];
                        dot += qv * pv;
                    }
                    bd_raw[(hi * seq_len + t) * pos_len + j] = dot;
                }
            }
        }
        let bd_shifted = rel_shift(&bd_raw, h, seq_len)?;

        let mut attn = vec![0.0_f32; seq_len * d];
        for hi in 0..h {
            for t in 0..seq_len {
                let mut scores = vec![0.0_f32; seq_len];
                let mut max_s = f32::NEG_INFINITY;
                for ks in 0..seq_len {
                    let mut ac = 0.0_f32;
                    for di in 0..hd {
                        let qu = q[t * d + hi * hd + di] + layer.pos_bias_u[hi * hd + di];
                        ac += qu * k[ks * d + hi * hd + di];
                    }
                    let bd = bd_shifted[(hi * seq_len + t) * pos_len + ks];
                    let s = (ac + bd) * scale;
                    scores[ks] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                for di in 0..hd {
                    let mut acc = 0.0_f32;
                    for ks in 0..seq_len {
                        acc += (scores[ks] / sum_e) * v[ks * d + hi * hd + di];
                    }
                    attn[t * d + hi * hd + di] = acc;
                }
            }
        }
        let out = matmul_cpu(&attn, &layer.attn_out, seq_len, d, d);
        for i in 0..cur.len() {
            cur[i] += out[i];
        }
    }

    // 3. ConvModule
    {
        let n = layer_norm_cpu(
            &cur,
            seq_len,
            d,
            &layer.norm_conv_w,
            &layer.norm_conv_b,
            DEFAULT_LAYER_NORM_EPS,
        );
        let pw1 = matmul_cpu(&n, &layer.conv_pw1, seq_len, d, 2 * d);
        let mut gated = vec![0.0_f32; seq_len * d];
        for t in 0..seq_len {
            for c in 0..d {
                let a = pw1[t * 2 * d + c];
                let b = pw1[t * 2 * d + d + c];
                gated[t * d + c] = a * sigmoid_f32(b);
            }
        }
        let pad = layer.conv_k / 2;
        let mut dw = vec![0.0_f32; seq_len * d];
        for t in 0..seq_len {
            for c in 0..d {
                let mut acc = layer.conv_dw_b[c];
                for ki in 0..layer.conv_k {
                    let src = t as isize + ki as isize - pad as isize;
                    if src >= 0 && (src as usize) < seq_len {
                        acc += gated[src as usize * d + c] * layer.conv_dw_w[c * layer.conv_k + ki];
                    }
                }
                dw[t * d + c] = silu_f32(acc);
            }
        }
        let pw2 = matmul_cpu(&dw, &layer.conv_pw2, seq_len, d, d);
        for i in 0..cur.len() {
            cur[i] += pw2[i];
        }
    }

    // 4. FFN2
    {
        let n = layer_norm_cpu(
            &cur,
            seq_len,
            d,
            &layer.norm_ff2_w,
            &layer.norm_ff2_b,
            DEFAULT_LAYER_NORM_EPS,
        );
        let mut h1 = matmul_cpu(&n, &layer.ff2_l1, seq_len, d, ff);
        for v in &mut h1 {
            *v = silu_f32(*v);
        }
        let h2 = matmul_cpu(&h1, &layer.ff2_l2, seq_len, ff, d);
        for i in 0..cur.len() {
            cur[i] += 0.5 * h2[i];
        }
    }

    // 5. norm_out
    Ok(layer_norm_cpu(
        &cur,
        seq_len,
        d,
        &layer.norm_out_w,
        &layer.norm_out_b,
        DEFAULT_LAYER_NORM_EPS,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rel_shift_exact_index_identity() {
        for seq_len in [1usize, 3, 7, 16] {
            let h = 2;
            let pos_len = 2 * seq_len - 1;
            let x: Vec<f32> = (0..h * seq_len * pos_len)
                .map(|i| (i as f32) * 0.25 - 3.0)
                .collect();
            let shifted = rel_shift(&x, h, seq_len).expect("rel_shift");
            for hi in 0..h {
                for t in 0..seq_len {
                    for k in 0..seq_len {
                        let got = shifted[(hi * seq_len + t) * pos_len + k];
                        let want = x[(hi * seq_len + t) * pos_len + ((seq_len - 1) - t + k)];
                        assert_eq!(
                            got, want,
                            "rel_shift mismatch at T={seq_len} h={hi} t={t} k={k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rel_pos_encoding_symmetry() {
        let pe = rel_pos_encoding(5, 8);
        assert_eq!(pe.len(), 9 * 8);
        // Center row (index 4 -> pos = 0): sin(0) = 0, cos(0) = 1
        for k in 0..4 {
            assert!(pe[4 * 8 + 2 * k].abs() < 1e-7);
            assert!((pe[4 * 8 + 2 * k + 1] - 1.0).abs() < 1e-7);
        }
        // Opposite offsets (+d at index 4-d, -d at index 4+d): sin is odd, cos is even
        for d in 1..=4 {
            for k in 0..4 {
                assert!((pe[(4 - d) * 8 + 2 * k] + pe[(4 + d) * 8 + 2 * k]).abs() < 1e-6);
                assert!((pe[(4 - d) * 8 + 2 * k + 1] - pe[(4 + d) * 8 + 2 * k + 1]).abs() < 1e-6);
            }
        }
    }
}
