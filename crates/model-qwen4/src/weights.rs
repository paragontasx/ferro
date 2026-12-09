//! Weight loader and MLX affine pack/dequant utilities for `model-qwen4`.
//!
//! Decouples forward math from storage format (`Bf16`/`F16`/`F32` dense tensors,
//! `MlxAffine` `bits ∈ {4, 6, 8}` with `group_size ∈ {16, 32, 64, 128}`, and
//! lossless Q8/BF16 or external `--ple-path` PLE n-gram tables).

use std::collections::BTreeMap;
use std::path::Path;

use exl3_format::unpack_sign_bitfield;
use exl3_ref::{Codebook, reconstruct_public_weight_f64};
use half::{bf16, f16};
use hrnax_format::Tier;
use safetensors_mmap::{Dtype, Pack, Shard, TensorEntry};

use crate::admit::{
    AdmissionReport, ExpertLayout, PleSource, PleTableLayout, normalize_name,
    validate_mlx_affine_nd,
};
use crate::config::TextConfig;
use crate::error::{Qwen4Error, Result};
use crate::ple_hash::PleHashParams;
use crate::weights_hrnax::{
    SplitProjBytes, dequant_embed_int8_block128_f32, dequant_hrnax_t6_f32,
    dequant_hrnax_t8_or_t4_f32, dequant_hrnax_zipf_head_f32, dequant_split_experts_f32,
    shared_su_key_for_prefix,
};

/// Dense FP32 2D weight matrix `[out_features, in_features]` (row-major) for the CPU twin.
#[derive(Clone, Debug)]
pub struct Linear2d {
    pub out_features: usize,
    pub in_features: usize,
    pub data: Vec<f32>,
}

impl Linear2d {
    pub fn new(out_features: usize, in_features: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != out_features * in_features {
            return Err(Qwen4Error::Weight(format!(
                "Linear2d length {} != {out_features} * {in_features}",
                data.len()
            )));
        }
        Ok(Self {
            out_features,
            in_features,
            data,
        })
    }

    /// Computes `out = W @ x` (`[out_features]`) in FP32.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_features);
        debug_assert_eq!(out.len(), self.out_features);
        for (r, dst) in out.iter_mut().enumerate() {
            let row = &self.data[r * self.in_features..(r + 1) * self.in_features];
            let mut acc = 0.0f32;
            for (&w, &xv) in row.iter().zip(x.iter()) {
                acc += w * xv;
            }
            *dst = acc;
        }
    }

    /// Returns row `r` (`[in_features]`).
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.in_features..(r + 1) * self.in_features]
    }
}

/// Decoded FP32 routed experts for one MoE layer (unified across HF fused and MLX split layouts).
#[derive(Clone, Debug)]
pub struct ExpertBank {
    pub gate: Vec<Linear2d>,
    pub up: Vec<Linear2d>,
    pub down: Vec<Linear2d>,
}

/// Decoded FP32 PLE n-gram embedding table supporting sharded, per-head, and consolidated layouts.
#[derive(Clone, Debug)]
pub struct PleTable {
    pub head_dim: usize,
    /// Rows concatenated in logical global row order `[total_rows, head_dim]`.
    pub rows: Vec<f32>,
    pub total_rows: usize,
}

impl PleTable {
    /// Looks up logical row `row_id` (`[head_dim]`). Out-of-range IDs return zeros.
    pub fn row(&self, row_id: u64) -> &[f32] {
        let idx = row_id as usize;
        assert!(
            idx < self.total_rows,
            "PLE row_id {idx} out of bounds (total_rows={})",
            self.total_rows
        );
        &self.rows[idx * self.head_dim..(idx + 1) * self.head_dim]
    }
}

/// Reads raw floating-point (`BF16`, `F16`, or `F32`) tensor bytes into a `Vec<f32>`.
pub fn decode_float_bytes(bytes: &[u8], dtype: Dtype) -> Result<Vec<f32>> {
    match dtype {
        Dtype::BF16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(Qwen4Error::Weight(
                    "BF16 tensor byte length not even".into(),
                ));
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for &chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                out.push(bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Dtype::F16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(Qwen4Error::Weight("F16 tensor byte length not even".into()));
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for &chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                out.push(f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Dtype::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(Qwen4Error::Weight(
                    "F32 tensor byte length not multiple of 4".into(),
                ));
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for &chunk in bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            Ok(out)
        }
        other => Err(Qwen4Error::Weight(format!(
            "expected BF16/F16/F32 tensor, got {other}"
        ))),
    }
}

/// Reads `I64` tensor bytes into `Vec<i64>`.
pub fn decode_i64_bytes(bytes: &[u8]) -> Result<Vec<i64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(Qwen4Error::Weight(
            "I64 tensor byte length not multiple of 8".into(),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for &chunk in bytes.as_chunks::<8>().0 {
        out.push(i64::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Packs a dense FP32 matrix `[rows, in_features]` into MLX-compatible affine quantization
/// (`bits ∈ {4, 6, 8}`, `group_size ∈ {16, 32, 64, 128}`) with BF16 scales and biases.
///
/// Uses the universal little-endian packed bitstream stored as `u32` words:
/// element `k` occupies bits `[k * bits .. (k + 1) * bits)` of the row byte stream.
pub fn pack_mlx_affine_f32(
    weights: &[f32],
    rows: usize,
    in_features: usize,
    bits: u32,
    group_size: u32,
) -> Result<(Vec<u32>, Vec<bf16>, Vec<bf16>)> {
    if !matches!(bits, 4 | 6 | 8) {
        return Err(Qwen4Error::Weight(format!(
            "pack_mlx_affine_f32: unsupported bits={bits}"
        )));
    }
    let gs = group_size as usize;
    if gs == 0 || !in_features.is_multiple_of(gs) {
        return Err(Qwen4Error::Weight(format!(
            "pack_mlx_affine_f32: in_features={in_features} not divisible by group_size={group_size}"
        )));
    }
    if !(in_features * bits as usize).is_multiple_of(32) {
        return Err(Qwen4Error::Weight(format!(
            "pack_mlx_affine_f32: in_features={in_features} * bits={bits} not divisible by 32"
        )));
    }
    if weights.len() != rows * in_features {
        return Err(Qwen4Error::Weight(format!(
            "pack_mlx_affine_f32: len {} != {rows} * {in_features}",
            weights.len()
        )));
    }

    let words_per_row = (in_features * bits as usize) / 32;
    let bytes_per_row = words_per_row * 4;
    let groups_per_row = in_features / gs;
    let q_max = ((1u32 << bits) - 1) as f32;

    let mut out_words = Vec::with_capacity(rows * words_per_row);
    let mut out_scales = Vec::with_capacity(rows * groups_per_row);
    let mut out_biases = Vec::with_capacity(rows * groups_per_row);

    let mut row_bytes = vec![0u8; bytes_per_row];
    for r in 0..rows {
        row_bytes.fill(0);
        let row = &weights[r * in_features..(r + 1) * in_features];
        for g in 0..groups_per_row {
            let grp = &row[g * gs..(g + 1) * gs];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in grp {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let span = max_v - min_v;
            let raw_scale = if span == 0.0 { 0.0 } else { span / q_max };
            let scale_bf = bf16::from_f32(raw_scale);
            let bias_bf = bf16::from_f32(min_v);
            let scale = scale_bf.to_f32();
            let bias = bias_bf.to_f32();
            out_scales.push(scale_bf);
            out_biases.push(bias_bf);

            for (i, &v) in grp.iter().enumerate() {
                let k = g * gs + i;
                let q = if scale == 0.0 {
                    0u32
                } else {
                    ((v - bias) / scale).round().clamp(0.0, q_max) as u32
                };
                let bit_pos = k * bits as usize;
                let byte_idx = bit_pos / 8;
                let bit_off = bit_pos % 8;
                let shifted = (q as u16) << bit_off;
                row_bytes[byte_idx] |= (shifted & 0xFF) as u8;
                if bit_off + bits as usize > 8 {
                    row_bytes[byte_idx + 1] |= ((shifted >> 8) & 0xFF) as u8;
                }
            }
        }
        for &w_chunk in row_bytes.as_chunks::<4>().0 {
            out_words.push(u32::from_le_bytes(w_chunk));
        }
    }

    Ok((out_words, out_scales, out_biases))
}

/// Dequantizes MLX affine bytes (`U32` weight, float `scales`/`biases`) into FP32 `[rows, in_features]`.
#[allow(clippy::too_many_arguments)]
pub fn dequant_mlx_affine_bytes(
    w_bytes: &[u8],
    s_bytes: &[u8],
    s_dtype: Dtype,
    b_bytes: &[u8],
    b_dtype: Dtype,
    rows: usize,
    in_features: usize,
    bits: u32,
    group_size: u32,
) -> Result<Vec<f32>> {
    let gs = group_size as usize;
    let words_per_row = (in_features * bits as usize) / 32;
    let bytes_per_row = words_per_row * 4;
    let groups_per_row = in_features / gs;
    if w_bytes.len() != rows * bytes_per_row {
        return Err(Qwen4Error::Weight(format!(
            "dequant_mlx_affine: weight bytes {} != {}",
            w_bytes.len(),
            rows * bytes_per_row
        )));
    }
    let scales = decode_float_bytes(s_bytes, s_dtype)?;
    let biases = decode_float_bytes(b_bytes, b_dtype)?;
    if scales.len() != rows * groups_per_row || biases.len() != rows * groups_per_row {
        return Err(Qwen4Error::Weight(format!(
            "dequant_mlx_affine: scales/biases len ({}/{}) != {}",
            scales.len(),
            biases.len(),
            rows * groups_per_row
        )));
    }

    let mask = (1u16 << bits) - 1;
    let mut out = Vec::with_capacity(rows * in_features);
    for r in 0..rows {
        let rb = &w_bytes[r * bytes_per_row..(r + 1) * bytes_per_row];
        let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let b_row = &biases[r * groups_per_row..(r + 1) * groups_per_row];
        for k in 0..in_features {
            let bit_pos = k * bits as usize;
            let byte_idx = bit_pos / 8;
            let bit_off = bit_pos % 8;
            let lo = u16::from(rb[byte_idx]);
            let hi = if byte_idx + 1 < bytes_per_row {
                u16::from(rb[byte_idx + 1])
            } else {
                0
            };
            let raw = ((lo | (hi << 8)) >> bit_off) & mask;
            let g = k / gs;
            out.push((raw as f32) * s_row[g] + b_row[g]);
        }
    }
    Ok(out)
}

/// Dequantizes a standalone symmetric Q8 PLE table (`I8 [rows, dim]` + per-row float `scales [rows]`).
pub fn dequant_ple_q8_bytes(
    w_bytes: &[u8],
    s_bytes: &[u8],
    s_dtype: Dtype,
    rows: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    if w_bytes.len() != rows * dim {
        return Err(Qwen4Error::Weight(format!(
            "PLE Q8 weight bytes {} != {}",
            w_bytes.len(),
            rows * dim
        )));
    }
    let scales = decode_float_bytes(s_bytes, s_dtype)?;
    if scales.len() != rows {
        return Err(Qwen4Error::Weight(format!(
            "PLE Q8 scales len {} != {rows}",
            scales.len()
        )));
    }
    let mut out = Vec::with_capacity(rows * dim);
    for (r, &sc) in scales.iter().enumerate() {
        let row = &w_bytes[r * dim..(r + 1) * dim];
        for &byte in row {
            let q = byte as i8;
            out.push(f32::from(q) * sc);
        }
    }
    Ok(out)
}

/// Storage convention for the 8 non-gated `Qwen4MoeTextRMSNorm` weight vectors.
///
/// - Official HF BF16 & `mlx-vlm` (`oQ4e-mtp`) store zero-centered `gamma` (`scale = 1.0 + gamma`).
/// - `mlx-lm` converted checkpoints (`model.layers.*`) pre-fold `+1.0` (`scale = weight`).
/// - `linear_attn.norm.weight` (`RMSNormGated`) is NEVER zero-centered and never shifted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormWeightMode {
    DeltaZeroCentered,
    FoldedScale,
}

/// Empirically detects whether a pack's non-gated RMSNorm weights are zero-centered (`1 + w`) or
/// pre-folded (`w`), voting across anchor `hc_norm` and `indexer.{q,k}_layernorm` tensors (never
/// `linear_attn.norm` or MTP norms). Refuses ambiguous mixed packs loudly.
pub fn detect_norm_weight_mode(pack: &Pack, report: &AdmissionReport) -> Result<NormWeightMode> {
    let mut means: Vec<f64> = Vec::new();
    for (canon, raw) in &report.canonical_to_raw {
        let is_anchor = canon.ends_with(".hc_norm.weight")
            || canon == "hyper_connection_mixer.hc_norm.weight"
            || canon.ends_with(".indexer.q_layernorm.weight")
            || canon.ends_with(".indexer.k_layernorm.weight");
        if !is_anchor {
            continue;
        }
        let Some(id) = pack.find(raw) else {
            continue;
        };
        let entry = pack.entry(id);
        let Some(dt) = entry.dtype else {
            continue;
        };
        let vals = decode_float_bytes(pack.bytes(id), dt)?;
        if vals.is_empty() {
            continue;
        }
        let sum: f64 = vals.iter().map(|&v| f64::from(v)).sum();
        means.push(sum / (vals.len() as f64));
    }
    if means.is_empty() {
        return Ok(NormWeightMode::DeltaZeroCentered);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let median = means[means.len() / 2];
    let hi = means.iter().filter(|&&m| m > 0.5).count();
    let lo = means.len() - hi;

    if median < 0.5 {
        let clearly_folded = means.iter().filter(|&&m| m > 0.75).count();
        if clearly_folded * 10 > means.len() {
            return Err(Qwen4Error::Weight(format!(
                "ambiguous mixed RMSNorm convention: median={median:.4}, {clearly_folded}/{} anchors > 0.75",
                means.len()
            )));
        }
        Ok(NormWeightMode::DeltaZeroCentered)
    } else if median <= 1.5 {
        let clearly_delta = means.iter().filter(|&&m| m < 0.25).count();
        if clearly_delta * 10 > means.len() {
            return Err(Qwen4Error::Weight(format!(
                "ambiguous mixed RMSNorm convention: median={median:.4}, {clearly_delta}/{} anchors < 0.25",
                means.len()
            )));
        }
        if hi * 10 >= means.len() * 9 || lo == 0 {
            Ok(NormWeightMode::FoldedScale)
        } else {
            Err(Qwen4Error::Weight(format!(
                "ambiguous mixed RMSNorm convention: median={median:.4}, hi={hi}/{}",
                means.len()
            )))
        }
    } else {
        Err(Qwen4Error::Weight(format!(
            "unexpected RMSNorm anchor median={median:.4} (expected ~0.0 for delta or ~1.0 for folded)"
        )))
    }
}

/// Helper for reading normalized canonical tensors out of an opened [`Pack`].
pub(crate) struct PackReader<'a> {
    pub pack: &'a Pack,
    pub report: &'a AdmissionReport,
    pub norm_mode: NormWeightMode,
}

impl<'a> PackReader<'a> {
    pub fn open(pack: &'a Pack, report: &'a AdmissionReport) -> Result<Self> {
        let norm_mode = detect_norm_weight_mode(pack, report)?;
        Ok(Self {
            pack,
            report,
            norm_mode,
        })
    }

    pub fn with_mode(
        pack: &'a Pack,
        report: &'a AdmissionReport,
        norm_mode: NormWeightMode,
    ) -> Self {
        Self {
            pack,
            report,
            norm_mode,
        }
    }

    fn get_raw(&self, canonical: &str) -> Result<(&TensorEntry, &[u8])> {
        let raw = self
            .report
            .canonical_to_raw
            .get(canonical)
            .ok_or_else(|| Qwen4Error::Weight(format!("missing tensor `{canonical}`")))?;
        let id = self
            .pack
            .find(raw)
            .ok_or_else(|| Qwen4Error::Weight(format!("pack missing raw tensor `{raw}`")))?;
        Ok((self.pack.entry(id), self.pack.bytes(id)))
    }

    fn get_opt(&self, canonical: &str) -> Option<(&TensorEntry, &[u8])> {
        let raw = self.report.canonical_to_raw.get(canonical)?;
        let id = self.pack.find(raw)?;
        Some((self.pack.entry(id), self.pack.bytes(id)))
    }

    pub fn load_1d_f32(&self, canonical: &str, expected_len: usize) -> Result<Vec<f32>> {
        let (e, bytes) = self.get_raw(canonical)?;
        let dt = e
            .dtype
            .ok_or_else(|| Qwen4Error::Weight(format!("unknown dtype on `{canonical}`")))?;
        let vals = decode_float_bytes(bytes, dt)?;
        if vals.len() != expected_len {
            return Err(Qwen4Error::Weight(format!(
                "`{canonical}` len {} != {expected_len}",
                vals.len()
            )));
        }
        Ok(vals)
    }

    /// Loads one of the 8 non-gated `Qwen4MoeTextRMSNorm` weights in FP32, recentering pre-folded
    /// (`mlx-lm`) norms by `- 1.0f32` so downstream `(1.0 + weight)` math is exact.
    pub fn load_delta_norm_f32(&self, canonical: &str, expected_len: usize) -> Result<Vec<f32>> {
        let mut vals = self.load_1d_f32(canonical, expected_len)?;
        if self.norm_mode == NormWeightMode::FoldedScale {
            for v in &mut vals {
                *v -= 1.0;
            }
        }
        Ok(vals)
    }

    /// Loads Hyper-Connection `input_mix_weight_down` (`[lowrank, hc_w]`) and optional
    /// `block_inject_weight` (`[hc_count, hc_w]`), automatically splitting fused
    /// `[lowrank + hc_count, hc_w]` tensors when `block_inject_weight` is absent.
    pub fn load_hc_down_and_inject(
        &self,
        prefix: &str,
        lowrank: usize,
        hc_count: usize,
        hc_w: usize,
        with_inject: bool,
    ) -> Result<(Linear2d, Option<Linear2d>)> {
        let down_prefix = format!("{prefix}.input_mix_weight_down");
        if !with_inject {
            return Ok((self.load_linear_2d(&down_prefix, lowrank, hc_w)?, None));
        }
        let inj_prefix = format!("{prefix}.block_inject_weight");
        let has_separate = self.get_opt(&format!("{inj_prefix}.weight")).is_some()
            || self.get_opt(&inj_prefix).is_some();
        if has_separate {
            let down = self.load_linear_2d(&down_prefix, lowrank, hc_w)?;
            let inj = self.load_linear_2d(&inj_prefix, hc_count, hc_w)?;
            Ok((down, Some(inj)))
        } else {
            let fused = self.load_linear_2d(&down_prefix, lowrank + hc_count, hc_w)?;
            let split_at = lowrank * hc_w;
            let down = Linear2d::new(lowrank, hc_w, fused.data[..split_at].to_vec())?;
            let inj = Linear2d::new(hc_count, hc_w, fused.data[split_at..].to_vec())?;
            Ok((down, Some(inj)))
        }
    }

    pub fn load_1d_i64_opt(&self, canonical: &str) -> Result<Option<Vec<i64>>> {
        let Some((e, bytes)) = self.get_opt(canonical) else {
            return Ok(None);
        };
        if e.dtype != Some(Dtype::I64) {
            return Err(Qwen4Error::Weight(format!("`{canonical}` expected I64")));
        }
        Ok(Some(decode_i64_bytes(bytes)?))
    }

    /// Loads depthwise conv1d weight into canonical row-major `[channels, kernel]`.
    pub fn load_conv1d(&self, canonical: &str, channels: usize, kernel: usize) -> Result<Vec<f32>> {
        let (e, bytes) = self.get_raw(canonical)?;
        let dt = e
            .dtype
            .ok_or_else(|| Qwen4Error::Weight(format!("unknown dtype on `{canonical}`")))?;
        let vals = decode_float_bytes(bytes, dt)?;
        if vals.len() != channels * kernel {
            return Err(Qwen4Error::Weight(format!(
                "`{canonical}` conv1d len {} != {channels} * {kernel}",
                vals.len()
            )));
        }
        // Both HF `[C, 1, K]` and MLX `[C, K, 1]` have identical contiguous row-major order `[c * K + k]`.
        Ok(vals)
    }

    /// Loads a 2D linear or embedding matrix `[out_features, in_features]` into FP32 [`Linear2d`],
    /// automatically dequantizing MLX affine (`4/6/8`-bit) or `hrnax-v6` (`T8`/`T6`/`T4`,
    /// `ZipfT8T4` `lm_head`, or `INT8 block_128` `embed_tokens`) weights.
    pub fn load_linear_2d(
        &self,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Linear2d> {
        // 1. `hrnax-v6` non-rotated `INT8 block_128` embedding table.
        if let (Some((_, w_b)), Some((_, s_b))) = (
            self.get_opt(&format!("{prefix}.weight_i8")),
            self.get_opt(&format!("{prefix}.scales_f16")),
        ) {
            let data = dequant_embed_int8_block128_f32(w_b, s_b, out_features, in_features)?;
            return Linear2d::new(out_features, in_features, data);
        }

        // 2. `hrnax-v6` Zipf-split T8/T4 `lm_head`.
        if let (
            Some((w8_e, w8_b)),
            Some((_, s8_b)),
            Some((_, w4_b)),
            Some((_, s4_b)),
            Some((_, su_b)),
            Some((_, perm_b)),
        ) = (
            self.get_opt(&format!("{prefix}.hrq_w_t8")),
            self.get_opt(&format!("{prefix}.hrq_s_t8")),
            self.get_opt(&format!("{prefix}.hrq_w_t4")),
            self.get_opt(&format!("{prefix}.hrq_s_t4")),
            self.get_opt(&format!("{prefix}.hrq_su")),
            self.get_opt(&format!("{prefix}.hrq_vocab_perm")),
        ) {
            let tail_codec = self
                .report
                .config
                .hrnax_config()?
                .map(|hc| hc.head_tail_codec)
                .unwrap_or_default();
            let t8_rows = w8_e.shape.first().copied().unwrap_or(0) as usize;
            let data = dequant_hrnax_zipf_head_f32(
                w8_b,
                s8_b,
                w4_b,
                s4_b,
                su_b,
                perm_b,
                out_features,
                t8_rows,
                in_features,
                tail_codec,
            )?;
            return Linear2d::new(out_features, in_features, data);
        }

        // 3. `hrnax-v6` dense `T6` linear (`hrq_w_hi`, `hrq_w_lo`, `hrq_s`, own or shared `hrq_su`).
        if let (Some((_, wh_b)), Some((_, wl_b)), Some((_, s_b))) = (
            self.get_opt(&format!("{prefix}.hrq_w_hi")),
            self.get_opt(&format!("{prefix}.hrq_w_lo")),
            self.get_opt(&format!("{prefix}.hrq_s")),
        ) {
            let (_, su_b) = self.resolve_hrnax_su(prefix)?;
            let data =
                dequant_hrnax_t6_f32(prefix, wh_b, wl_b, s_b, su_b, out_features, in_features)?;
            return Linear2d::new(out_features, in_features, data);
        }

        // 4. `hrnax-v6` dense `T8` or `T4` linear (`hrq_w`, `hrq_s`, own or shared `hrq_su`).
        if let (Some((w_e, w_b)), Some((_, s_b))) = (
            self.get_opt(&format!("{prefix}.hrq_w")),
            self.get_opt(&format!("{prefix}.hrq_s")),
        ) {
            let tier = match w_e.dtype {
                Some(Dtype::I8) => Tier::T8,
                Some(Dtype::U8) => Tier::T4,
                other => {
                    return Err(Qwen4Error::Weight(format!(
                        "`{prefix}.hrq_w` unsupported dtype {other:?}"
                    )));
                }
            };
            let (_, su_b) = self.resolve_hrnax_su(prefix)?;
            let data = dequant_hrnax_t8_or_t4_f32(
                prefix,
                tier,
                w_b,
                s_b,
                su_b,
                out_features,
                in_features,
            )?;
            return Linear2d::new(out_features, in_features, data);
        }

        if self.get_opt(&format!("{prefix}.trellis")).is_some() {
            let (k_bpw, trellis_u16, suh, svh, cb) =
                self.read_exl3_linear_parts(prefix, out_features, in_features)?;
            let w_in_out = reconstruct_public_weight_f64(
                &trellis_u16,
                in_features,
                out_features,
                k_bpw * 16,
                cb,
                &suh,
                &svh,
            );
            let mut data = vec![0.0f32; out_features * in_features];
            for r in 0..in_features {
                for c in 0..out_features {
                    data[c * in_features + r] = w_in_out[r * out_features + c] as f32;
                }
            }
            return Linear2d::new(out_features, in_features, data);
        }

        let w_key = format!("{prefix}.weight");
        let (w_entry, w_bytes) = if let Some(pair) = self.get_opt(&w_key) {
            pair
        } else {
            self.get_raw(prefix)?
        };
        let s_opt = self.get_opt(&format!("{prefix}.scales"));
        let b_opt = self.get_opt(&format!("{prefix}.biases"));

        let data = match (w_entry.dtype, s_opt, b_opt) {
            (Some(Dtype::U32), Some((s_e, s_b)), Some((b_e, b_b))) => {
                let (bits, gs) = validate_mlx_affine_nd(
                    prefix,
                    w_entry,
                    s_e,
                    b_e,
                    &[out_features as u64],
                    in_features as u64,
                )?;
                dequant_mlx_affine_bytes(
                    w_bytes,
                    s_b,
                    s_e.dtype.expect("validated"),
                    b_b,
                    b_e.dtype.expect("validated"),
                    out_features,
                    in_features,
                    bits,
                    gs,
                )?
            }
            (Some(dt), None, None) => decode_float_bytes(w_bytes, dt)?,
            _ => {
                return Err(Qwen4Error::Weight(format!(
                    "`{prefix}` unsupported weight storage"
                )));
            }
        };
        Linear2d::new(out_features, in_features, data)
    }

    fn resolve_hrnax_su(&self, prefix: &str) -> Result<(&TensorEntry, &[u8])> {
        let own = format!("{prefix}.hrq_su");
        if let Some(pair) = self.get_opt(&own) {
            return Ok(pair);
        }
        if let Some(shared) = shared_su_key_for_prefix(prefix)
            && let Some(pair) = self.get_opt(&shared)
        {
            return Ok(pair);
        }
        Err(Qwen4Error::Weight(format!(
            "missing hrnax input rotation `{own}`"
        )))
    }

    fn read_exl3_linear_parts(
        &self,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Exl3LinearParts> {
        let (tr_e, tr_b) = self.get_raw(&format!("{prefix}.trellis"))?;
        let (k_bpw, trellis_u16) = exl3_infer_trellis_u16(tr_e, tr_b, in_features, out_features)?;
        let suh = exl3_side_f16(
            prefix,
            self.get_opt(&format!("{prefix}.suh")),
            self.get_opt(&format!("{prefix}.su")),
            in_features,
        )?;
        let svh = exl3_side_f16(
            prefix,
            self.get_opt(&format!("{prefix}.svh")),
            self.get_opt(&format!("{prefix}.sv")),
            out_features,
        )?;
        let cb = exl3_codebook_for(
            self.get_opt(&format!("{prefix}.mul1")).is_some(),
            self.get_opt(&format!("{prefix}.mcg")).is_some(),
            self.report.config.exlr8_e4m3,
        );
        Ok((k_bpw, trellis_u16, suh, svh, cb))
    }

    /// Loads a 3D batched expert tensor `[num_experts, out_features, in_features]` into `num_experts` [`Linear2d`]s.
    fn load_batched_3d(
        &self,
        prefix: &str,
        num_experts: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<Vec<Linear2d>> {
        let w_key = format!("{prefix}.weight");
        let (w_entry, w_bytes) = if let Some(pair) = self.get_opt(&w_key) {
            pair
        } else {
            self.get_raw(prefix)?
        };
        let s_opt = self.get_opt(&format!("{prefix}.scales"));
        let b_opt = self.get_opt(&format!("{prefix}.biases"));

        let flat = match (w_entry.dtype, s_opt, b_opt) {
            (Some(Dtype::U32), Some((s_e, s_b)), Some((b_e, b_b))) => {
                let (bits, gs) = validate_mlx_affine_nd(
                    prefix,
                    w_entry,
                    s_e,
                    b_e,
                    &[num_experts as u64, out_features as u64],
                    in_features as u64,
                )?;
                dequant_mlx_affine_bytes(
                    w_bytes,
                    s_b,
                    s_e.dtype.expect("validated"),
                    b_b,
                    b_e.dtype.expect("validated"),
                    num_experts * out_features,
                    in_features,
                    bits,
                    gs,
                )?
            }
            (Some(dt), None, None) => decode_float_bytes(w_bytes, dt)?,
            _ => {
                return Err(Qwen4Error::Weight(format!(
                    "`{prefix}` unsupported batched expert storage"
                )));
            }
        };

        let stride = out_features * in_features;
        let mut out = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            out.push(Linear2d::new(
                out_features,
                in_features,
                flat[e * stride..(e + 1) * stride].to_vec(),
            )?);
        }
        Ok(out)
    }

    /// Loads routed experts for layer `layer_idx`, normalizing both HF fused and MLX split layouts.
    pub fn load_experts(&self, layer_idx: usize, tc: &TextConfig) -> Result<ExpertBank> {
        let num_e = tc.num_experts as usize;
        let h = tc.hidden_size as usize;
        let inter = tc.moe_intermediate_size as usize;
        let mlp = format!("layers.{layer_idx}.mlp");

        match self.report.expert_layout {
            ExpertLayout::FusedGateUp => {
                let gate_up = self.load_batched_3d(
                    &format!("{mlp}.experts.gate_up_proj"),
                    num_e,
                    2 * inter,
                    h,
                )?;
                let down =
                    self.load_batched_3d(&format!("{mlp}.experts.down_proj"), num_e, h, inter)?;
                let mut gate = Vec::with_capacity(num_e);
                let mut up = Vec::with_capacity(num_e);
                let half_elems = inter * h;
                for gu in gate_up {
                    gate.push(Linear2d::new(inter, h, gu.data[..half_elems].to_vec())?);
                    up.push(Linear2d::new(inter, h, gu.data[half_elems..].to_vec())?);
                }
                Ok(ExpertBank { gate, up, down })
            }
            ExpertLayout::SplitSwitchMlp => {
                let gate =
                    self.load_batched_3d(&format!("{mlp}.switch_mlp.gate_proj"), num_e, inter, h)?;
                let up =
                    self.load_batched_3d(&format!("{mlp}.switch_mlp.up_proj"), num_e, inter, h)?;
                let down =
                    self.load_batched_3d(&format!("{mlp}.switch_mlp.down_proj"), num_e, h, inter)?;
                Ok(ExpertBank { gate, up, down })
            }
            ExpertLayout::Exl3PerExpert => {
                let mut gate = Vec::with_capacity(num_e);
                let mut up = Vec::with_capacity(num_e);
                let mut down = Vec::with_capacity(num_e);
                for e in 0..num_e {
                    let ep = format!("{mlp}.experts.{e}");
                    gate.push(self.load_linear_2d(&format!("{ep}.gate_proj"), inter, h)?);
                    up.push(self.load_linear_2d(&format!("{ep}.up_proj"), inter, h)?);
                    down.push(self.load_linear_2d(&format!("{ep}.down_proj"), h, inter)?);
                }
                Ok(ExpertBank { gate, up, down })
            }
            ExpertLayout::HrnaxSplit => {
                let hc = self.report.config.hrnax_config()?.ok_or_else(|| {
                    Qwen4Error::Weight(
                        "HrnaxSplit experts require hrnax quantization_config".into(),
                    )
                })?;
                let gu_c = hc.gu_tier_counts(layer_idx as u32).ok_or_else(|| {
                    Qwen4Error::Weight(format!("missing hrnax gate_up counts at layer {layer_idx}"))
                })?;
                let dn_c = hc.dn_tier_counts(layer_idx as u32).ok_or_else(|| {
                    Qwen4Error::Weight(format!("missing hrnax down counts at layer {layer_idx}"))
                })?;
                let exp = format!("{mlp}.experts");
                let gu_p = format!("{exp}.gate_up");
                let dn_p = format!("{exp}.down");
                let gu = SplitProjBytes {
                    counts: gu_c,
                    w_t8: if gu_c[0] > 0 {
                        Some(self.get_raw(&format!("{gu_p}.hrq_w_t8"))?.1)
                    } else {
                        None
                    },
                    w_t6_hi: if gu_c[1] > 0 {
                        Some(self.get_raw(&format!("{gu_p}.hrq_w_t6_hi"))?.1)
                    } else {
                        None
                    },
                    w_t6_lo: if gu_c[1] > 0 {
                        Some(self.get_raw(&format!("{gu_p}.hrq_w_t6_lo"))?.1)
                    } else {
                        None
                    },
                    w_t4: if gu_c[2] > 0 {
                        Some(self.get_raw(&format!("{gu_p}.hrq_w_t4"))?.1)
                    } else {
                        None
                    },
                    w_t3: if gu_c[3] > 0 {
                        Some(self.get_raw(&format!("{gu_p}.hrq_w_t3"))?.1)
                    } else {
                        None
                    },
                    t4_codec: hc.t4_codec,
                    t3_codec: hc.t3_codec,
                    s: self.get_raw(&format!("{gu_p}.hrq_s"))?.1,
                };
                let gu_su = self.get_raw(&format!("{gu_p}.hrq_su"))?.1;
                let dn = SplitProjBytes {
                    counts: dn_c,
                    w_t8: if dn_c[0] > 0 {
                        Some(self.get_raw(&format!("{dn_p}.hrq_w_t8"))?.1)
                    } else {
                        None
                    },
                    w_t6_hi: if dn_c[1] > 0 {
                        Some(self.get_raw(&format!("{dn_p}.hrq_w_t6_hi"))?.1)
                    } else {
                        None
                    },
                    w_t6_lo: if dn_c[1] > 0 {
                        Some(self.get_raw(&format!("{dn_p}.hrq_w_t6_lo"))?.1)
                    } else {
                        None
                    },
                    w_t4: if dn_c[2] > 0 {
                        Some(self.get_raw(&format!("{dn_p}.hrq_w_t4"))?.1)
                    } else {
                        None
                    },
                    w_t3: if dn_c[3] > 0 {
                        Some(self.get_raw(&format!("{dn_p}.hrq_w_t3"))?.1)
                    } else {
                        None
                    },
                    t4_codec: hc.t4_codec,
                    t3_codec: hc.t3_codec,
                    s: self.get_raw(&format!("{dn_p}.hrq_s"))?.1,
                };
                let dn_su = self.get_raw(&format!("{dn_p}.hrq_su"))?.1;
                dequant_split_experts_f32(&exp, num_e, h, inter, &gu, gu_su, &dn, dn_su)
            }
        }
    }

    /// Loads the PLE hash parameters (stored `I64` buffers from main pack or external `--ple-path`
    /// if present, else deterministically computed via exact Qwen4 SplitMix64 + prime formula).
    pub fn load_ple_hash_params(
        &self,
        layer_idx: usize,
        ple_ordinal: usize,
    ) -> Result<PleHashParams> {
        let tc = &self.report.config.text_config;
        let eos = self.report.config.ple_eos_token_id;
        let p = format!("layers.{layer_idx}.ple");
        if let (Some(m), Some(v), Some(o)) = (
            self.load_1d_i64_opt(&format!("{p}.layer_multipliers"))?,
            self.load_1d_i64_opt(&format!("{p}.ngram_heads_vocab_sizes"))?,
            self.load_1d_i64_opt(&format!("{p}.ngram_heads_offsets"))?,
        ) {
            return PleHashParams::from_buffers(tc.ngram_size, tc.heads_per_ngram, eos, m, v, o);
        }
        // Check external `--ple-path` (e.g. `ple_ngram_q8.safetensors` from `qwen4_pack_ple.py`)
        // for preserved `I64` hash buffers before falling back to deterministic computation.
        let ext_bufs = match &self.report.ple_source {
            PleSource::ExternalFile(path) => load_ple_hash_buffers_from_file(path)?,
            PleSource::ExternalDir(dir) => load_ple_hash_buffers_from_dir(dir, layer_idx)?,
            PleSource::Bundled | PleSource::None => None,
        };
        if let Some((m, v, o)) = ext_bufs {
            return PleHashParams::from_buffers(tc.ngram_size, tc.heads_per_ngram, eos, m, v, o);
        }
        PleHashParams::compute(
            tc.vocab_size,
            tc.ngram_size,
            tc.heads_per_ngram,
            tc.ngram_vocab_size_base,
            ple_ordinal,
            tc.ple_seed,
            eos,
        )
    }

    /// Loads the PLE n-gram embedding table for `layer_idx` (from external `--ple-path` or bundled pack).
    pub fn load_ple_table(&self, layer_idx: usize, tc: &TextConfig) -> Result<PleTable> {
        let head_dim = tc.ple_head_dim() as usize;
        match &self.report.ple_source {
            PleSource::ExternalFile(path) => load_ple_table_from_file(path, head_dim),
            PleSource::ExternalDir(dir) => load_ple_table_from_dir(dir, head_dim),
            PleSource::Bundled => self.load_bundled_ple_table(layer_idx, tc),
            PleSource::None => Err(Qwen4Error::Weight(
                "load_ple_table called when PleSource::None".into(),
            )),
        }
    }

    fn load_bundled_ple_table(&self, layer_idx: usize, tc: &TextConfig) -> Result<PleTable> {
        let head_dim = tc.ple_head_dim() as usize;
        let p = format!("layers.{layer_idx}.ple");
        let mut rows_f32 = Vec::new();
        let mut total_rows = 0usize;

        match self.report.ple_layout {
            PleTableLayout::Sharded { num_shards } => {
                let prefix = if self
                    .get_opt(&format!("{p}.ngram_embedding.shard_0.weight"))
                    .is_some()
                {
                    format!("{p}.ngram_embedding.shard_")
                } else if self.get_opt(&format!("{p}.shard_0.weight")).is_some() {
                    format!("{p}.shard_")
                } else if self
                    .get_opt(&format!("{p}.ngram_embedding.shards.0.weight"))
                    .is_some()
                {
                    format!("{p}.ngram_embedding.shards.")
                } else {
                    format!("{p}.shards.")
                };
                for s in 0..num_shards {
                    let mod_prefix = format!("{prefix}{s}");
                    let (chunk, n_rows) = self.decode_ple_module(&mod_prefix, head_dim)?;
                    rows_f32.extend_from_slice(&chunk);
                    total_rows += n_rows;
                }
            }
            PleTableLayout::PerHead { num_heads } => {
                for h in 0..num_heads {
                    let mod_prefix = format!("{p}.ngram_embedding.{h}");
                    let (chunk, n_rows) = self.decode_ple_module(&mod_prefix, head_dim)?;
                    rows_f32.extend_from_slice(&chunk);
                    total_rows += n_rows;
                }
            }
            PleTableLayout::Consolidated => {
                let (chunk, n_rows) =
                    self.decode_ple_module(&format!("{p}.ngram_embedding"), head_dim)?;
                rows_f32.extend_from_slice(&chunk);
                total_rows += n_rows;
            }
            PleTableLayout::None => {
                return Err(Qwen4Error::Weight("no PLE layout in report".into()));
            }
        }

        Ok(PleTable {
            head_dim,
            rows: rows_f32,
            total_rows,
        })
    }

    fn decode_ple_module(&self, mod_prefix: &str, head_dim: usize) -> Result<(Vec<f32>, usize)> {
        let (w_e, w_b) = self.get_raw(&format!("{mod_prefix}.weight"))?;
        let s_opt = self.get_opt(&format!("{mod_prefix}.scales"));
        let b_opt = self.get_opt(&format!("{mod_prefix}.biases"));
        decode_ple_module_entries(mod_prefix, w_e, w_b, s_opt, b_opt, head_dim)
    }
}

fn decode_ple_module_entries(
    label: &str,
    w_e: &TensorEntry,
    w_b: &[u8],
    s_opt: Option<(&TensorEntry, &[u8])>,
    b_opt: Option<(&TensorEntry, &[u8])>,
    head_dim: usize,
) -> Result<(Vec<f32>, usize)> {
    let rows = w_e.shape[0] as usize;
    let data = match (w_e.dtype, s_opt, b_opt) {
        (Some(Dtype::I8), Some((s_e, s_b)), None) => {
            dequant_ple_q8_bytes(w_b, s_b, s_e.dtype.expect("validated"), rows, head_dim)?
        }
        (Some(Dtype::U32), Some((s_e, s_b)), Some((b_e, b_b))) => {
            let (bits, gs) =
                validate_mlx_affine_nd(label, w_e, s_e, b_e, &[rows as u64], head_dim as u64)?;
            dequant_mlx_affine_bytes(
                w_b,
                s_b,
                s_e.dtype.expect("validated"),
                b_b,
                b_e.dtype.expect("validated"),
                rows,
                head_dim,
                bits,
                gs,
            )?
        }
        (Some(dt), None, None) => decode_float_bytes(w_b, dt)?,
        _ => {
            return Err(Qwen4Error::Weight(format!(
                "unsupported PLE storage on `{label}`"
            )));
        }
    };
    Ok((data, rows))
}

type PleHashBuffers = (Vec<i64>, Vec<i64>, Vec<i64>);

fn load_ple_hash_buffers_from_file(path: &Path) -> Result<Option<PleHashBuffers>> {
    let shard = Shard::open(path)?;
    let find_suffix = |suffix: &str| -> Result<Option<Vec<i64>>> {
        let dotted = format!(".{suffix}");
        let entry = shard
            .tensors()
            .iter()
            .find(|t| t.name == suffix || t.name.ends_with(&dotted));
        let Some(e) = entry else {
            return Ok(None);
        };
        if e.dtype != Some(Dtype::I64) {
            return Err(Qwen4Error::Weight(format!(
                "external PLE hash buffer `{}` expected I64",
                e.name
            )));
        }
        Ok(Some(decode_i64_bytes(shard.bytes(e))?))
    };
    let m = find_suffix("layer_multipliers")?;
    let v = find_suffix("ngram_heads_vocab_sizes")?;
    let o = find_suffix("ngram_heads_offsets")?;
    match (m, v, o) {
        (Some(m), Some(v), Some(o)) => Ok(Some((m, v, o))),
        (None, None, None) => Ok(None),
        (m, v, o) => Err(Qwen4Error::Weight(format!(
            "external PLE file {} has partial I64 hash buffers (multipliers={}, vocab_sizes={}, offsets={})",
            path.display(),
            m.is_some(),
            v.is_some(),
            o.is_some()
        ))),
    }
}

fn load_ple_hash_buffers_from_dir(dir: &Path, layer_idx: usize) -> Result<Option<PleHashBuffers>> {
    let pack = Pack::open(dir)?;
    let preferred_prefix = format!("layers.{layer_idx}.ple.");
    let find_suffix = |suffix: &str| -> Result<Option<Vec<i64>>> {
        let dotted = format!(".{suffix}");
        let preferred_key = format!("{preferred_prefix}{suffix}");
        let mut fallback = None;
        for id in pack.ids() {
            let e = pack.entry(id);
            let (_, canon, _) = normalize_name(&e.name);
            if canon == preferred_key {
                if e.dtype != Some(Dtype::I64) {
                    return Err(Qwen4Error::Weight(format!(
                        "external PLE hash buffer `{}` expected I64",
                        e.name
                    )));
                }
                return Ok(Some(decode_i64_bytes(pack.bytes(id))?));
            }
            if fallback.is_none() && (canon == suffix || canon.ends_with(&dotted)) {
                fallback = Some(id);
            }
        }
        if let Some(id) = fallback {
            let e = pack.entry(id);
            if e.dtype != Some(Dtype::I64) {
                return Err(Qwen4Error::Weight(format!(
                    "external PLE hash buffer `{}` expected I64",
                    e.name
                )));
            }
            Ok(Some(decode_i64_bytes(pack.bytes(id))?))
        } else {
            Ok(None)
        }
    };
    let m = find_suffix("layer_multipliers")?;
    let v = find_suffix("ngram_heads_vocab_sizes")?;
    let o = find_suffix("ngram_heads_offsets")?;
    match (m, v, o) {
        (Some(m), Some(v), Some(o)) => Ok(Some((m, v, o))),
        (None, None, None) => Ok(None),
        (m, v, o) => Err(Qwen4Error::Weight(format!(
            "external PLE dir {} has partial I64 hash buffers (multipliers={}, vocab_sizes={}, offsets={})",
            dir.display(),
            m.is_some(),
            v.is_some(),
            o.is_some()
        ))),
    }
}

fn load_ple_table_from_file(path: &Path, head_dim: usize) -> Result<PleTable> {
    let shard = Shard::open(path)?;
    let mut by_name: BTreeMap<&str, &TensorEntry> = BTreeMap::new();
    for t in shard.tensors() {
        by_name.insert(t.name.as_str(), t);
    }
    let weight_entries: Vec<&TensorEntry> = if let Some(w_e) = by_name
        .get("weight")
        .or_else(|| by_name.get("ple.ngram_embedding.weight"))
        .or_else(|| by_name.get("ngram_embedding.weight"))
        .copied()
    {
        vec![w_e]
    } else {
        let mut sharded: Vec<(usize, &TensorEntry)> = by_name
            .iter()
            .filter_map(|(&name, &e)| {
                let prefix = name.strip_suffix(".weight")?;
                let (_, idx_str) = prefix
                    .rsplit_once(".shard_")
                    .or_else(|| prefix.rsplit_once(".shards."))?;
                let idx = idx_str.parse::<usize>().ok()?;
                Some((idx, e))
            })
            .collect();
        if sharded.is_empty() {
            return Err(Qwen4Error::Weight(format!(
                "external PLE shard {} missing `weight` or `*.shard_*.weight`",
                path.display()
            )));
        }
        sharded.sort_by_key(|(idx, _)| *idx);
        sharded.into_iter().map(|(_, e)| e).collect()
    };

    let mut rows = Vec::new();
    let mut total_rows = 0usize;
    for w_e in weight_entries {
        let prefix = w_e.name.strip_suffix(".weight").unwrap_or("");
        let s_key = if prefix.is_empty() {
            "scales".to_string()
        } else {
            format!("{prefix}.scales")
        };
        let b_key = if prefix.is_empty() {
            "biases".to_string()
        } else {
            format!("{prefix}.biases")
        };
        let s_opt = by_name
            .get(s_key.as_str())
            .copied()
            .map(|e| (e, shard.bytes(e)));
        let b_opt = by_name
            .get(b_key.as_str())
            .copied()
            .map(|e| (e, shard.bytes(e)));
        let (chunk, n_rows) =
            decode_ple_module_entries(&w_e.name, w_e, shard.bytes(w_e), s_opt, b_opt, head_dim)?;
        rows.extend_from_slice(&chunk);
        total_rows += n_rows;
    }
    Ok(PleTable {
        head_dim,
        rows,
        total_rows,
    })
}

type Exl3LinearParts = (usize, Vec<u16>, Vec<f16>, Vec<f16>, Codebook);

pub(crate) fn exl3_codebook_for(_has_mul1: bool, has_mcg: bool, e4m3: bool) -> Codebook {
    match (has_mcg, e4m3) {
        (true, true) => Codebook::McgE4m3,
        (true, false) => Codebook::Mcg,
        (false, true) => Codebook::Mul1E4m3,
        (false, false) => Codebook::Mul1,
    }
}

pub(crate) fn exl3_infer_trellis_u16(
    entry: &TensorEntry,
    bytes: &[u8],
    in_features: usize,
    out_features: usize,
) -> Result<(usize, Vec<u16>)> {
    if !matches!(entry.dtype, Some(Dtype::I16 | Dtype::U16)) {
        return Err(Qwen4Error::Weight(format!(
            "`{}` expected I16/U16 trellis, got {:?}",
            entry.name, entry.dtype
        )));
    }
    let tiles = (in_features / 16) * (out_features / 16);
    if tiles == 0 || !bytes.len().is_multiple_of(tiles * 16 * 2) {
        return Err(Qwen4Error::Weight(format!(
            "`{}` trellis byte len {} invalid for {out_features}x{in_features}",
            entry.name,
            bytes.len()
        )));
    }
    let k_bpw = bytes.len() / (tiles * 16 * 2);
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &c in bytes.as_chunks::<2>().0 {
        out.push(u16::from_le_bytes(c));
    }
    Ok((k_bpw, out))
}

pub(crate) fn exl3_side_f16(
    prefix: &str,
    h_opt: Option<(&TensorEntry, &[u8])>,
    p_opt: Option<(&TensorEntry, &[u8])>,
    expected_len: usize,
) -> Result<Vec<f16>> {
    if let Some((e, b)) = h_opt {
        let dt = e.dtype.ok_or_else(|| {
            Qwen4Error::Weight(format!("missing dtype on EXL3 side `{}`", e.name))
        })?;
        let out = if dt == Dtype::F16 {
            let mut v = Vec::with_capacity(b.len() / 2);
            for &c in b.as_chunks::<2>().0 {
                v.push(f16::from_bits(u16::from_le_bytes(c)));
            }
            v
        } else {
            decode_float_bytes(b, dt)?
                .into_iter()
                .map(f16::from_f32)
                .collect()
        };
        if out.len() != expected_len {
            return Err(Qwen4Error::Weight(format!(
                "`{}` len {} != {expected_len}",
                e.name,
                out.len()
            )));
        }
        return Ok(out);
    }
    if let Some((_, b)) = p_opt {
        if b.len() * 8 < expected_len {
            return Err(Qwen4Error::Weight(format!(
                "`{prefix}` packed sign buffer too short ({} bytes for {expected_len})",
                b.len()
            )));
        }
        return Ok(unpack_sign_bitfield(b, expected_len));
    }
    Err(Qwen4Error::Weight(format!(
        "EXL3 linear `{prefix}` missing suh/su or svh/sv"
    )))
}

fn load_ple_table_from_dir(dir: &Path, head_dim: usize) -> Result<PleTable> {
    let pack = Pack::open(dir)?;
    let mut by_canon: BTreeMap<String, (&TensorEntry, &[u8])> = BTreeMap::new();
    for id in pack.ids() {
        let e = pack.entry(id);
        let (_, canon, _) = normalize_name(&e.name);
        by_canon.insert(canon, (e, pack.bytes(id)));
    }
    // Sort weight keys by numeric shard/head index when present so shard_2 precedes shard_10.
    let mut weight_keys: Vec<String> = by_canon
        .keys()
        .filter(|k| k.ends_with(".weight") || k.as_str() == "weight")
        .cloned()
        .collect();
    weight_keys.sort_by_key(|k| extract_trailing_index(k));

    let mut rows = Vec::new();
    let mut total_rows = 0usize;
    for wk in &weight_keys {
        let prefix = wk.strip_suffix(".weight").unwrap_or("");
        let (w_e, w_b) = by_canon[wk];
        let s_opt = if prefix.is_empty() {
            by_canon.get("scales").copied()
        } else {
            by_canon.get(&format!("{prefix}.scales")).copied()
        };
        let b_opt = if prefix.is_empty() {
            by_canon.get("biases").copied()
        } else {
            by_canon.get(&format!("{prefix}.biases")).copied()
        };
        let (chunk, n_rows) = decode_ple_module_entries(wk, w_e, w_b, s_opt, b_opt, head_dim)?;
        rows.extend_from_slice(&chunk);
        total_rows += n_rows;
    }
    Ok(PleTable {
        head_dim,
        rows,
        total_rows,
    })
}

fn extract_trailing_index(key: &str) -> (usize, String) {
    let stem = key.strip_suffix(".weight").unwrap_or(key);
    let tail = stem
        .rsplit(['.', '_'])
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    (tail, key.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_affine_roundtrip_4_6_8_bits() {
        let rows = 4;
        let in_features = 64;
        let mut src = Vec::with_capacity(rows * in_features);
        for i in 0..(rows * in_features) {
            src.push(((i as f32) * 0.137).sin() * 0.5);
        }

        for &(bits, tol) in &[(8u32, 0.01f32), (6u32, 0.03f32), (4u32, 0.08f32)] {
            for &gs in &[16u32, 32, 64] {
                let (w, s, b) = pack_mlx_affine_f32(&src, rows, in_features, bits, gs).unwrap();
                let w_bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                let s_bytes: Vec<u8> = s.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
                let b_bytes: Vec<u8> = b.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
                let dec = dequant_mlx_affine_bytes(
                    &w_bytes,
                    &s_bytes,
                    Dtype::BF16,
                    &b_bytes,
                    Dtype::BF16,
                    rows,
                    in_features,
                    bits,
                    gs,
                )
                .unwrap();
                let max_err = src
                    .iter()
                    .zip(&dec)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < tol,
                    "bits={bits} gs={gs} max_err={max_err} >= tol={tol}"
                );
            }
        }
    }
}
