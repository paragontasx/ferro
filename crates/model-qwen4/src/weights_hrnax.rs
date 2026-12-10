//! Clean-room `hrnax-v6` weight validation, CPU `f64 -> f32` dequantization (for `TwinModel`),
//! GPU `INT8 block_128` embedding gather, and deterministic `hrnax-v6` toy-pack quantizers.

use gpu_rt::{Arg, Backend, View};
use hrnax_format::{BaseExpertCodec, Tier};
use hrnax_ref::{
    decode_f16_le, dequant_dl1_rows_f64, dequant_embed_int8_row, dequant_row_t6, encode_f16_le,
    full_row_inv_rotate_f64, full_row_rotate_f64, pack_i4_le, pack_t6_le, quantize_embed_int8,
    quantize_row_i4, quantize_row_i8, quantize_row_t6, unpack_i4_le, validate_vocab_perm,
};

use crate::error::{Qwen4Error, Result};
use crate::gpu::{K, Kit, ty};
use crate::weights::{ExpertBank, Linear2d};

const HC_MSL: &str = include_str!("../msl/qwen4_hc.metal");

const EMBED_INT8_B128: K = K {
    name: "qwen4_embed_int8_b128",
    header: "#define QWEN4_EMBED_INT8_B128 1\n",
    body: HC_MSL,
    inputs: &["weight_i8", "scales_f16", "ids", "rows", "repeat", "hidden"],
    outputs: &["out"],
};

/// Returns the canonical shared `in.hrq_su` tensor key for dense projection groups that share one
/// pre-rotation vector (`linear_attn.{in_proj_qkv,in_proj_z}`, `self_attn.{q,k,v}_proj`,
/// `shared_expert.{gate,up}_proj`).
pub(crate) fn shared_su_key_for_prefix(prefix: &str) -> Option<String> {
    for (suffix, group_suffix) in [
        (".linear_attn.in_proj_qkv", ".linear_attn.in.hrq_su"),
        (".linear_attn.in_proj_z", ".linear_attn.in.hrq_su"),
        (".self_attn.q_proj", ".self_attn.in.hrq_su"),
        (".self_attn.k_proj", ".self_attn.in.hrq_su"),
        (".self_attn.v_proj", ".self_attn.in.hrq_su"),
        (
            ".mlp.shared_expert.gate_proj",
            ".mlp.shared_expert.in.hrq_su",
        ),
        (".mlp.shared_expert.up_proj", ".mlp.shared_expert.in.hrq_su"),
    ] {
        if let Some(stem) = prefix.strip_suffix(suffix) {
            return Some(format!("{stem}{group_suffix}"));
        }
    }
    None
}

/// Validates that an `F16` scale tensor contains only finite, strictly positive values.
pub(crate) fn validate_f16_scales(
    label: &str,
    bytes: &[u8],
    expected_len: usize,
) -> Result<Vec<f64>> {
    if bytes.len() != expected_len * 2 {
        return Err(Qwen4Error::Weight(format!(
            "`{label}` F16 byte len {} != {}",
            bytes.len(),
            expected_len * 2
        )));
    }
    let vals = decode_f16_le(bytes);
    if let Some((idx, &v)) = vals
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite() || **v <= 0.0)
    {
        return Err(Qwen4Error::Weight(format!(
            "`{label}` scale[{idx}] = {v} is not finite positive"
        )));
    }
    Ok(vals)
}

/// Validates that an `F16` `hrq_su` vector contains only finite, non-zero values.
pub(crate) fn validate_f16_su(label: &str, bytes: &[u8], expected_len: usize) -> Result<Vec<f64>> {
    if bytes.len() != expected_len * 2 {
        return Err(Qwen4Error::Weight(format!(
            "`{label}` F16 byte len {} != {}",
            bytes.len(),
            expected_len * 2
        )));
    }
    let vals = decode_f16_le(bytes);
    if let Some((idx, &v)) = vals
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite() || **v == 0.0)
    {
        return Err(Qwen4Error::Weight(format!(
            "`{label}` su[{idx}] = {v} is not finite non-zero"
        )));
    }
    Ok(vals)
}

/// Validates a `U32` `lm_head.hrq_vocab_perm` byte buffer is a valid bijection on `0..vocab_size`.
pub(crate) fn validate_vocab_perm_bytes(bytes: &[u8], vocab_size: usize) -> Result<Vec<u32>> {
    if bytes.len() != vocab_size * 4 {
        return Err(Qwen4Error::Weight(format!(
            "`lm_head.hrq_vocab_perm` byte len {} != {}",
            bytes.len(),
            vocab_size * 4
        )));
    }
    let perm: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    if !validate_vocab_perm(&perm, vocab_size) {
        return Err(Qwen4Error::Weight(format!(
            "invalid lm_head.hrq_vocab_perm (not a bijection on 0..{vocab_size})"
        )));
    }
    Ok(perm)
}

/// Dequantizes a rotated `hrnax` `T8` or `T4` matrix `[rows, k]` in `f64` back to unrotated FP32:
/// `W_eff[n, :] = Q^T(s[n] * (q[n, :] + 0.5)) ⊙ su_inv[:]`, matching `x_rot @ W_q^T = x @ W_eff^T`.
pub(crate) fn dequant_hrnax_t8_or_t4_f32(
    label: &str,
    tier: Tier,
    w_bytes: &[u8],
    s_bytes: &[u8],
    su_bytes: &[u8],
    rows: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let row_bytes = tier.row_bytes(k as u32) as usize;
    if w_bytes.len() != rows * row_bytes {
        return Err(Qwen4Error::Weight(format!(
            "`{label}` weight bytes {} != {}",
            w_bytes.len(),
            rows * row_bytes
        )));
    }
    let s_f64 = validate_f16_scales(label, s_bytes, rows)?;
    let su_f64 = validate_f16_su(label, su_bytes, k)?;
    let mat = dequant_hrnax_t8_or_t4_f64(tier, w_bytes, &s_f64, &su_f64, rows, k);
    Ok(mat.into_iter().map(|v| v as f32).collect())
}

fn dequant_hrnax_t8_or_t4_f64(
    tier: Tier,
    w_bytes: &[u8],
    s_f64: &[f64],
    su_f64: &[f64],
    rows: usize,
    k: usize,
) -> Vec<f64> {
    let row_bytes = tier.row_bytes(k as u32) as usize;
    let mut mat = vec![0.0f64; rows * k];
    for r in 0..rows {
        let s = s_f64[r];
        let src = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        let dst = &mut mat[r * k..(r + 1) * k];
        match tier {
            Tier::T8 => {
                for c in 0..k {
                    dst[c] = s * (f64::from(src[c] as i8) + 0.5);
                }
            }
            Tier::T4 => {
                let q = unpack_i4_le(src);
                for c in 0..k {
                    dst[c] = s * (f64::from(q[c]) + 0.5);
                }
            }
        }
    }
    full_row_inv_rotate_f64(&mut mat, k);
    for r in 0..rows {
        let dst = &mut mat[r * k..(r + 1) * k];
        for c in 0..k {
            dst[c] *= su_f64[c];
        }
    }
    mat
}

/// Dequantizes a rotated `hrnax-v6` `T6` matrix (`w_hi` packed i4 + `w_lo` packed u2) into FP32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_hrnax_t6_f32(
    label: &str,
    w_hi: &[u8],
    w_lo: &[u8],
    s_bytes: &[u8],
    su_bytes: &[u8],
    rows: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if w_hi.len() != rows * (k / 2) || w_lo.len() != rows * (k / 4) {
        return Err(Qwen4Error::Weight(format!(
            "`{label}` T6 weight bytes ({}, {}) != ({}, {})",
            w_hi.len(),
            w_lo.len(),
            rows * (k / 2),
            rows * (k / 4)
        )));
    }
    let s_f64 = validate_f16_scales(label, s_bytes, rows)?;
    let su_f64 = validate_f16_su(label, su_bytes, k)?;
    let mat = dequant_hrnax_t6_f64(w_hi, w_lo, &s_f64, &su_f64, rows, k);
    Ok(mat.into_iter().map(|v| v as f32).collect())
}

fn dequant_hrnax_t6_f64(
    w_hi: &[u8],
    w_lo: &[u8],
    s_f64: &[f64],
    su_f64: &[f64],
    rows: usize,
    k: usize,
) -> Vec<f64> {
    let mut mat = dequant_row_t6(w_hi, w_lo, s_f64, rows, k);
    full_row_inv_rotate_f64(&mut mat, k);
    for r in 0..rows {
        let dst = &mut mat[r * k..(r + 1) * k];
        for c in 0..k {
            dst[c] *= su_f64[c];
        }
    }
    mat
}

/// Dequantizes an `hrnax-v6` Zipf-split `lm_head` (`T8` hot rows + `T4` tail rows scattered into
/// canonical vocab order via `vocab_perm`) into a dense FP32 `[vocab_size, hidden]` matrix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_hrnax_zipf_head_f32(
    w_t8: &[u8],
    s_t8: &[u8],
    w_t4: &[u8],
    s_t4: &[u8],
    su: &[u8],
    vocab_perm: &[u8],
    vocab_size: usize,
    t8_rows: usize,
    in_features: usize,
    tail_codec: BaseExpertCodec,
) -> Result<Vec<f32>> {
    let t4_rows = vocab_size - t8_rows;
    let perm = validate_vocab_perm_bytes(vocab_perm, vocab_size)?;
    let s8_f64 = validate_f16_scales("lm_head.hrq_s_t8", s_t8, t8_rows)?;
    let s4_f64 = validate_f16_scales("lm_head.hrq_s_t4", s_t4, t4_rows)?;
    let su_f64 = validate_f16_su("lm_head.hrq_su", su, in_features)?;

    let w8 = dequant_hrnax_t8_or_t4_f64(Tier::T8, w_t8, &s8_f64, &su_f64, t8_rows, in_features);
    let w4 = match tail_codec {
        BaseExpertCodec::T4 => {
            dequant_hrnax_t8_or_t4_f64(Tier::T4, w_t4, &s4_f64, &su_f64, t4_rows, in_features)
        }
        BaseExpertCodec::Dl1_4b | BaseExpertCodec::Dl1_4bT12 => {
            let mut mat = dequant_dl1_rows_f64(tail_codec, w_t4, &s4_f64, t4_rows, in_features);
            full_row_inv_rotate_f64(&mut mat, in_features);
            for r in 0..t4_rows {
                let dst = &mut mat[r * in_features..(r + 1) * in_features];
                for c in 0..in_features {
                    dst[c] *= su_f64[c];
                }
            }
            mat
        }
        other => {
            return Err(Qwen4Error::Weight(format!(
                "lm_head tail_codec '{}' unsupported",
                other.name()
            )));
        }
    };

    let mut full = vec![0.0f32; vocab_size * in_features];
    for (r, &vid_u32) in perm.iter().enumerate() {
        let vid = vid_u32 as usize;
        let src = if r < t8_rows {
            &w8[r * in_features..(r + 1) * in_features]
        } else {
            let r4 = r - t8_rows;
            &w4[r4 * in_features..(r4 + 1) * in_features]
        };
        let dst = &mut full[vid * in_features..(vid + 1) * in_features];
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = v as f32;
        }
    }
    Ok(full)
}

/// Dequantizes a non-rotated `INT8 block_128` embedding table (`weight_i8`, `scales_f16`) into FP32.
pub(crate) fn dequant_embed_int8_block128_f32(
    w_i8_bytes: &[u8],
    s_f16_bytes: &[u8],
    vocab_size: usize,
    hidden_size: usize,
) -> Result<Vec<f32>> {
    if !hidden_size.is_multiple_of(128) {
        return Err(Qwen4Error::Weight(format!(
            "int8_embed hidden_size={hidden_size} must be divisible by 128"
        )));
    }
    let nb = hidden_size / 128;
    if w_i8_bytes.len() != vocab_size * hidden_size {
        return Err(Qwen4Error::Weight(format!(
            "embed_tokens.weight_i8 bytes {} != {}",
            w_i8_bytes.len(),
            vocab_size * hidden_size
        )));
    }
    let scales_f64 = validate_f16_scales("embed_tokens.scales_f16", s_f16_bytes, vocab_size * nb)?;
    let q_i8: Vec<i8> = w_i8_bytes.iter().map(|&b| b as i8).collect();
    let mut out = Vec::with_capacity(vocab_size * hidden_size);
    for vid in 0..vocab_size {
        let row = dequant_embed_int8_row(&q_i8, &scales_f64, vid, hidden_size, 128);
        out.extend(row.into_iter().map(|v| v as f32));
    }
    Ok(out)
}

/// Dequantizes a rotated `Direct-L1` matrix into unrotated `f64` (NO `+0.5` offset).
fn dequant_hrnax_dl1_f64(
    codec: BaseExpertCodec,
    w_bytes: &[u8],
    s_f64: &[f64],
    su_f64: &[f64],
    rows: usize,
    k: usize,
) -> Vec<f64> {
    let mut mat = dequant_dl1_rows_f64(codec, w_bytes, s_f64, rows, k);
    full_row_inv_rotate_f64(&mut mat, k);
    for r in 0..rows {
        let dst = &mut mat[r * k..(r + 1) * k];
        for c in 0..k {
            dst[c] *= su_f64[c];
        }
    }
    mat
}

/// Contiguous up-to-4-tier raw byte slices for one expert projection (`gate_up` or `down`).
pub(crate) struct SplitProjBytes<'a> {
    pub counts: [u32; 4],
    pub w_t8: Option<&'a [u8]>,
    pub w_t6_hi: Option<&'a [u8]>,
    pub w_t6_lo: Option<&'a [u8]>,
    pub w_t4: Option<&'a [u8]>,
    pub w_t3: Option<&'a [u8]>,
    pub t4_codec: BaseExpertCodec,
    pub t3_codec: Option<BaseExpertCodec>,
    pub s: &'a [u8],
}

/// Dequantizes a contiguous `hrnax-v6` `SplitT8T6T4` routed-expert bank into CPU FP32 [`ExpertBank`].
///
/// De-interleaves `gate_up` rows (`even 2*i = gate[i]`, `odd 2*i+1 = up[i]`) to match
/// `hrnax-kernels`'s `mid_softcap_hfull.metal` layout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_split_experts_f32(
    label: &str,
    num_experts: usize,
    hidden: usize,
    inter: usize,
    gu: &SplitProjBytes<'_>,
    gu_su: &[u8],
    dn: &SplitProjBytes<'_>,
    dn_su: &[u8],
) -> Result<ExpertBank> {
    let gu_s_all = validate_f16_scales(
        &format!("{label}.gate_up.hrq_s"),
        gu.s,
        num_experts * 2 * inter,
    )?;
    let gu_su_f64 = validate_f16_su(&format!("{label}.gate_up.hrq_su"), gu_su, hidden)?;
    let dn_s_all = validate_f16_scales(&format!("{label}.down.hrq_s"), dn.s, num_experts * hidden)?;
    let dn_su_all = validate_f16_su(&format!("{label}.down.hrq_su"), dn_su, num_experts * inter)?;

    let [gu_n8, gu_n6, gu_n4, _gu_n3] = [
        gu.counts[0] as usize,
        gu.counts[1] as usize,
        gu.counts[2] as usize,
        gu.counts[3] as usize,
    ];
    let [dn_n8, dn_n6, dn_n4, _dn_n3] = [
        dn.counts[0] as usize,
        dn.counts[1] as usize,
        dn.counts[2] as usize,
        dn.counts[3] as usize,
    ];

    let mut gate = Vec::with_capacity(num_experts);
    let mut up = Vec::with_capacity(num_experts);
    let mut down = Vec::with_capacity(num_experts);

    let gu_rows = 2 * inter;
    for e in 0..num_experts {
        let s_slice = &gu_s_all[e * gu_rows..(e + 1) * gu_rows];
        let gu_mat = if e < gu_n8 {
            let stride = gu_rows * hidden;
            let w = gu.w_t8.expect("w_t8 present");
            dequant_hrnax_t8_or_t4_f64(
                Tier::T8,
                &w[e * stride..(e + 1) * stride],
                s_slice,
                &gu_su_f64,
                gu_rows,
                hidden,
            )
        } else if e < gu_n8 + gu_n6 {
            let idx = e - gu_n8;
            let hi_stride = gu_rows * (hidden / 2);
            let lo_stride = gu_rows * (hidden / 4);
            let wh = gu.w_t6_hi.expect("w_t6_hi present");
            let wl = gu.w_t6_lo.expect("w_t6_lo present");
            dequant_hrnax_t6_f64(
                &wh[idx * hi_stride..(idx + 1) * hi_stride],
                &wl[idx * lo_stride..(idx + 1) * lo_stride],
                s_slice,
                &gu_su_f64,
                gu_rows,
                hidden,
            )
        } else if e < gu_n8 + gu_n6 + gu_n4 {
            let idx = e - gu_n8 - gu_n6;
            let stride = gu_rows * (gu.t4_codec.row_bytes(hidden as u64) as usize);
            let w = gu.w_t4.expect("w_t4 present");
            if gu.t4_codec.is_dl1() {
                dequant_hrnax_dl1_f64(
                    gu.t4_codec,
                    &w[idx * stride..(idx + 1) * stride],
                    s_slice,
                    &gu_su_f64,
                    gu_rows,
                    hidden,
                )
            } else {
                dequant_hrnax_t8_or_t4_f64(
                    Tier::T4,
                    &w[idx * stride..(idx + 1) * stride],
                    s_slice,
                    &gu_su_f64,
                    gu_rows,
                    hidden,
                )
            }
        } else {
            let c3 = gu.t3_codec.expect("t3_codec present");
            let idx = e - gu_n8 - gu_n6 - gu_n4;
            let stride = gu_rows * (c3.row_bytes(hidden as u64) as usize);
            let w = gu.w_t3.expect("w_t3 present");
            dequant_hrnax_dl1_f64(
                c3,
                &w[idx * stride..(idx + 1) * stride],
                s_slice,
                &gu_su_f64,
                gu_rows,
                hidden,
            )
        };

        // De-interleave even rows -> gate, odd rows -> up.
        let mut g_data = Vec::with_capacity(inter * hidden);
        let mut u_data = Vec::with_capacity(inter * hidden);
        for j in 0..inter {
            let even_row = &gu_mat[(2 * j) * hidden..(2 * j + 1) * hidden];
            let odd_row = &gu_mat[(2 * j + 1) * hidden..(2 * j + 2) * hidden];
            g_data.extend(even_row.iter().map(|&v| v as f32));
            u_data.extend(odd_row.iter().map(|&v| v as f32));
        }
        gate.push(Linear2d::new(inter, hidden, g_data)?);
        up.push(Linear2d::new(inter, hidden, u_data)?);

        // Down projection with per-expert `down_su`.
        let dn_s_slice = &dn_s_all[e * hidden..(e + 1) * hidden];
        let dn_su_slice = &dn_su_all[e * inter..(e + 1) * inter];
        let dn_mat = if e < dn_n8 {
            let stride = hidden * inter;
            let w = dn.w_t8.expect("dn w_t8 present");
            dequant_hrnax_t8_or_t4_f64(
                Tier::T8,
                &w[e * stride..(e + 1) * stride],
                dn_s_slice,
                dn_su_slice,
                hidden,
                inter,
            )
        } else if e < dn_n8 + dn_n6 {
            let idx = e - dn_n8;
            let hi_stride = hidden * (inter / 2);
            let lo_stride = hidden * (inter / 4);
            let wh = dn.w_t6_hi.expect("dn w_t6_hi present");
            let wl = dn.w_t6_lo.expect("dn w_t6_lo present");
            dequant_hrnax_t6_f64(
                &wh[idx * hi_stride..(idx + 1) * hi_stride],
                &wl[idx * lo_stride..(idx + 1) * lo_stride],
                dn_s_slice,
                dn_su_slice,
                hidden,
                inter,
            )
        } else if e < dn_n8 + dn_n6 + dn_n4 {
            let idx = e - dn_n8 - dn_n6;
            let stride = hidden * (dn.t4_codec.row_bytes(inter as u64) as usize);
            let w = dn.w_t4.expect("dn w_t4 present");
            if dn.t4_codec.is_dl1() {
                dequant_hrnax_dl1_f64(
                    dn.t4_codec,
                    &w[idx * stride..(idx + 1) * stride],
                    dn_s_slice,
                    dn_su_slice,
                    hidden,
                    inter,
                )
            } else {
                dequant_hrnax_t8_or_t4_f64(
                    Tier::T4,
                    &w[idx * stride..(idx + 1) * stride],
                    dn_s_slice,
                    dn_su_slice,
                    hidden,
                    inter,
                )
            }
        } else {
            let c3 = dn.t3_codec.expect("dn t3_codec present");
            let idx = e - dn_n8 - dn_n6 - dn_n4;
            let stride = hidden * (c3.row_bytes(inter as u64) as usize);
            let w = dn.w_t3.expect("dn w_t3 present");
            dequant_hrnax_dl1_f64(
                c3,
                &w[idx * stride..(idx + 1) * stride],
                dn_s_slice,
                dn_su_slice,
                hidden,
                inter,
            )
        };
        let d_data: Vec<f32> = dn_mat.into_iter().map(|v| v as f32).collect();
        down.push(Linear2d::new(hidden, inter, d_data)?);
    }

    Ok(ExpertBank { gate, up, down })
}

/// GPU gather + mid-riser block-128 `INT8` dequantization (`w = s[vid, j/128] * (q[vid, j] + 0.5)`),
/// optionally replicated `repeat` times (e.g. `hc_count = 4` streams directly into `H`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn embed_int8_block128<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    weight_i8: &View<B>,
    scales_f16: &View<B>,
    ids: &View<B>,
    rows: u32,
    repeat: u32,
    hidden_size: u32,
    out: &View<B>,
) -> Result<()> {
    EMBED_INT8_B128.run(
        kit,
        batch,
        &[("OutT", ty(out.elem))],
        &[
            Arg::Buf(weight_i8),
            Arg::Buf(scales_f16),
            Arg::Buf(ids),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(repeat),
            Arg::scalar_u32(hidden_size),
        ],
        &[out],
        [hidden_size, repeat, rows],
        [256, 1, 1],
    )
}

// ---------------------------------------------------------------------------
// Toy-pack `hrnax-v6` quantizers (used by `toypack.rs` & tests; zero real weights)
// ---------------------------------------------------------------------------

fn rotate_weight_for_hrnax(w_f32: &[f32], su_inv: &[f64], rows: usize, k: usize) -> Vec<f64> {
    assert_eq!(w_f32.len(), rows * k);
    assert_eq!(su_inv.len(), k);
    let mut w_rot = vec![0.0f64; rows * k];
    for r in 0..rows {
        let src = &w_f32[r * k..(r + 1) * k];
        let dst = &mut w_rot[r * k..(r + 1) * k];
        for c in 0..k {
            dst[c] = f64::from(src[c]) / su_inv[c];
        }
    }
    full_row_rotate_f64(&mut w_rot, k);
    w_rot
}

/// Rotates and mid-riser quantizes a dense FP32 `[rows, k]` matrix into `T8` `(w_i8, s_f16)` bytes.
pub(crate) fn pack_hrnax_t8_f32(
    w_f32: &[f32],
    su_inv: &[f64],
    rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    let w_rot = rotate_weight_for_hrnax(w_f32, su_inv, rows, k);
    let (qs, scales) = quantize_row_i8(&w_rot, rows, k);
    let w_bytes: Vec<u8> = qs.into_iter().map(|q| q as u8).collect();
    let s_f64: Vec<f64> = scales.into_iter().map(f64::from).collect();
    (w_bytes, encode_f16_le(&s_f64))
}

/// Rotates and mid-riser quantizes a dense FP32 `[rows, k]` matrix into `T6` `(w_hi, w_lo, s_f16)` bytes.
pub(crate) fn pack_hrnax_t6_f32(
    w_f32: &[f32],
    su_inv: &[f64],
    rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let w_rot = rotate_weight_for_hrnax(w_f32, su_inv, rows, k);
    let (q_hi, q_lo, scales) = quantize_row_t6(&w_rot, rows, k);
    let (w_hi, w_lo) = pack_t6_le(&q_hi, &q_lo);
    let s_f64: Vec<f64> = scales.into_iter().map(f64::from).collect();
    (w_hi, w_lo, encode_f16_le(&s_f64))
}

/// Rotates and mid-riser quantizes a dense FP32 `[rows, k]` matrix into `T4` `(w_u8_packed, s_f16)` bytes.
pub(crate) fn pack_hrnax_t4_f32(
    w_f32: &[f32],
    su_inv: &[f64],
    rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    let w_rot = rotate_weight_for_hrnax(w_f32, su_inv, rows, k);
    let (qs, scales) = quantize_row_i4(&w_rot, rows, k);
    let w_packed = pack_i4_le(&qs);
    let s_f64: Vec<f64> = scales.into_iter().map(f64::from).collect();
    (w_packed, encode_f16_le(&s_f64))
}

/// Quantizes a dense FP32 `[vocab, hidden]` embedding table into `INT8 block_128` `(weight_i8, scales_f16)` bytes.
pub(crate) fn pack_embed_int8_block128_f32(
    w_f32: &[f32],
    vocab: usize,
    hidden: usize,
) -> (Vec<u8>, Vec<u8>) {
    let w_f64: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
    let (qs, scales) = quantize_embed_int8(&w_f64, vocab, hidden, 128);
    let w_bytes: Vec<u8> = qs.into_iter().map(|q| q as u8).collect();
    let s_f64: Vec<f64> = scales.into_iter().map(f64::from).collect();
    (w_bytes, encode_f16_le(&s_f64))
}
