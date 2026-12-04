//! Clean-room FP32 CPU reference twin for `Qwen4MoeVisionModel` (`depth = 27` on `Qwen4-35B-A3B`).
//!
//! Used as the exact zero-approximation oracle for verifying the Metal GPU [`super::Qwen4VisionTower`]
//! across square and non-square images, BF16 and MLX affine weights, and HF vs MLX Conv3d patch layouts.

use std::collections::BTreeMap;

use safetensors_mmap::{Dtype, Pack, TensorEntry};

use crate::admit::{AdmissionReport, validate_mlx_affine_nd};
use crate::config::VisionConfig;
use crate::error::{Qwen4Error, Result};
use crate::twin::ops::softmax_inplace;
use crate::vision::preprocess::VisionPatches;
use crate::vision::rope::{axial_2d_rope_cos_sin, bilinear_pos_embed_interp};
use crate::weights::{Linear2d, decode_float_bytes, dequant_mlx_affine_bytes};

const VISION_LN_EPS: f32 = 1e-6;

/// One ViT transformer block in the FP32 CPU vision twin.
#[derive(Clone, Debug)]
pub struct VisionTwinBlock {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub qkv: Linear2d,
    pub qkv_b: Vec<f32>,
    pub proj: Linear2d,
    pub proj_b: Vec<f32>,
    pub fc1: Linear2d,
    pub fc1_b: Vec<f32>,
    pub fc2: Linear2d,
    pub fc2_b: Vec<f32>,
}

/// Complete FP32 CPU reference twin of `Qwen4MoeVisionModel`.
#[derive(Clone, Debug)]
pub struct VisionTwin {
    pub config: VisionConfig,
    /// Flattened Conv3d weight in canonical `[hidden, C, T_p, P, P]` order (`[hidden, patch_in_dim]`).
    pub patch_proj: Linear2d,
    pub patch_bias: Vec<f32>,
    /// Learned square position table `[num_position_embeddings, hidden_size]`.
    pub pos_embed: Vec<f32>,
    pub blocks: Vec<VisionTwinBlock>,
    pub merger_norm_w: Vec<f32>,
    pub merger_norm_b: Vec<f32>,
    pub merger_fc1: Linear2d,
    pub merger_fc1_b: Vec<f32>,
    pub merger_fc2: Linear2d,
    pub merger_fc2_b: Vec<f32>,
}

/// Standard affine LayerNorm (`eps = 1e-6`, NO `+1.0` on weight).
pub fn layernorm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(bias.len(), n);
    debug_assert_eq!(out.len(), n);
    let mean = x.iter().copied().sum::<f32>() / (n as f32);
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / (n as f32);
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = ((x[i] - mean) * inv) * weight[i] + bias[i];
    }
}

/// `gelu_pytorch_tanh`: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).clamp(-20.0, 20.0);
    0.5 * x * (1.0 + inner.tanh())
}

/// Exact `GELU` (`0.5 * x * (1 + erf(x / sqrt(2)))`), using Abramowitz & Stegun 7.1.26
/// (max error `< 1.5e-7`, matching `qwen4_vision.metal`).
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let z = (x * INV_SQRT_2).abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf_abs = 1.0 - poly * (-z * z).exp();
    let erf_val = if x >= 0.0 { erf_abs } else { -erf_abs };
    0.5 * x * (1.0 + erf_val)
}

/// Transposes an MLX Conv3d weight `[O, T, P, P, C]` into canonical HF `[O, C, T, P, P]` order.
pub(crate) fn transpose_mlx_conv3d_to_hf(
    mlx: &[f32],
    out_c: usize,
    in_c: usize,
    tp: usize,
    ps: usize,
) -> Vec<f32> {
    let mut hf = vec![0.0f32; mlx.len()];
    for o in 0..out_c {
        for ci in 0..in_c {
            for ti in 0..tp {
                for py in 0..ps {
                    for px in 0..ps {
                        let mlx_idx = ((((o * tp + ti) * ps + py) * ps + px) * in_c) + ci;
                        let hf_idx = ((((o * in_c + ci) * tp + ti) * ps + py) * ps) + px;
                        hf[hf_idx] = mlx[mlx_idx];
                    }
                }
            }
        }
    }
    hf
}

struct VisPackReader<'a> {
    pack: &'a Pack,
    map: &'a BTreeMap<String, String>,
}

impl<'a> VisPackReader<'a> {
    fn get_raw(&self, canon: &str) -> Result<(&'a TensorEntry, &'a [u8])> {
        let raw = self
            .map
            .get(canon)
            .ok_or_else(|| Qwen4Error::Weight(format!("missing vision tensor `{canon}`")))?;
        let id = self
            .pack
            .find(raw)
            .ok_or_else(|| Qwen4Error::Weight(format!("pack missing raw tensor `{raw}`")))?;
        Ok((self.pack.entry(id), self.pack.bytes(id)))
    }

    fn get_opt(&self, canon: &str) -> Option<(&'a TensorEntry, &'a [u8])> {
        let raw = self.map.get(canon)?;
        let id = self.pack.find(raw)?;
        Some((self.pack.entry(id), self.pack.bytes(id)))
    }

    fn load_1d_f32(&self, canon: &str, expected: usize) -> Result<Vec<f32>> {
        let (e, bytes) = self.get_raw(canon)?;
        let dt = e
            .dtype
            .ok_or_else(|| Qwen4Error::Weight(format!("unknown dtype on vision `{canon}`")))?;
        let vals = decode_float_bytes(bytes, dt)?;
        if vals.len() != expected {
            return Err(Qwen4Error::Weight(format!(
                "vision `{canon}` len {} != {expected}",
                vals.len()
            )));
        }
        Ok(vals)
    }

    fn load_linear_2d(&self, prefix: &str, out_f: usize, in_f: usize) -> Result<Linear2d> {
        let w_key = format!("{prefix}.weight");
        let (w_e, w_b) = self.get_raw(&w_key)?;
        let s_opt = self.get_opt(&format!("{prefix}.scales"));
        let b_opt = self.get_opt(&format!("{prefix}.biases"));
        match (w_e.dtype, s_opt, b_opt) {
            (Some(Dtype::U32), Some((s_e, s_b)), Some((b_e, b_b))) => {
                let (bits, gs) =
                    validate_mlx_affine_nd(prefix, w_e, s_e, b_e, &[out_f as u64], in_f as u64)?;
                let data = dequant_mlx_affine_bytes(
                    w_b,
                    s_b,
                    s_e.dtype.expect("validated"),
                    b_b,
                    b_e.dtype.expect("validated"),
                    out_f,
                    in_f,
                    bits,
                    gs,
                )?;
                Ok(Linear2d {
                    out_features: out_f,
                    in_features: in_f,
                    data,
                })
            }
            (Some(dt), None, None) => {
                let data = decode_float_bytes(w_b, dt)?;
                if data.len() != out_f * in_f {
                    return Err(Qwen4Error::Weight(format!(
                        "vision `{w_key}` elems {} != {out_f}*{in_f}",
                        data.len()
                    )));
                }
                Ok(Linear2d {
                    out_features: out_f,
                    in_features: in_f,
                    data,
                })
            }
            _ => Err(Qwen4Error::Weight(format!(
                "vision `{prefix}` unsupported weight layout"
            ))),
        }
    }
}

impl VisionTwin {
    /// Loads the FP32 CPU vision twin from an already-admitted multimodal [`Pack`].
    pub fn load_pack(pack: &Pack, report: &AdmissionReport) -> Result<Self> {
        if !report.has_vision {
            return Err(Qwen4Error::Weight(
                "pack does not contain an admitted vision tower".into(),
            ));
        }
        let vc = report
            .config
            .vision_config
            .as_ref()
            .ok_or_else(|| Qwen4Error::Config("missing vision_config".into()))?
            .clone();
        let reader = VisPackReader {
            pack,
            map: &report.vision_canonical_to_raw,
        };

        let h = vc.hidden_size as usize;
        let inter = vc.intermediate_size as usize;
        let merged_h = vc.merged_hidden_size() as usize;
        let out_h = vc.out_hidden_size as usize;
        let c = vc.in_channels() as usize;
        let tp = vc.temporal_patch_size as usize;
        let ps = vc.patch_size as usize;
        let patch_in = vc.patch_in_dim() as usize;

        // 1. patch_embed.proj.{weight,bias} (handles HF [O,C,T,P,P], MLX [O,T,P,P,C], and flat 2D).
        let (pe_e, pe_b) = reader.get_raw("patch_embed.proj.weight")?;
        let pe_dt = pe_e
            .dtype
            .ok_or_else(|| Qwen4Error::Weight("unknown patch_embed.proj.weight dtype".into()))?;
        let raw_pe = decode_float_bytes(pe_b, pe_dt)?;
        let mlx_shape = [h as u64, tp as u64, ps as u64, ps as u64, c as u64];
        let pe_data = if pe_e.shape == mlx_shape {
            transpose_mlx_conv3d_to_hf(&raw_pe, h, c, tp, ps)
        } else {
            raw_pe
        };
        if pe_data.len() != h * patch_in {
            return Err(Qwen4Error::Weight(format!(
                "patch_embed.proj.weight elems {} != {h}*{patch_in}",
                pe_data.len()
            )));
        }
        let patch_proj = Linear2d {
            out_features: h,
            in_features: patch_in,
            data: pe_data,
        };
        let patch_bias = reader.load_1d_f32("patch_embed.proj.bias", h)?;

        // 2. pos_embed.weight [num_pos, hidden]
        let pos_embed =
            reader.load_1d_f32("pos_embed.weight", vc.num_position_embeddings as usize * h)?;

        // 3. ViT blocks
        let mut blocks = Vec::with_capacity(vc.depth as usize);
        for i in 0..vc.depth {
            let b = format!("blocks.{i}");
            blocks.push(VisionTwinBlock {
                norm1_w: reader.load_1d_f32(&format!("{b}.norm1.weight"), h)?,
                norm1_b: reader.load_1d_f32(&format!("{b}.norm1.bias"), h)?,
                norm2_w: reader.load_1d_f32(&format!("{b}.norm2.weight"), h)?,
                norm2_b: reader.load_1d_f32(&format!("{b}.norm2.bias"), h)?,
                qkv: reader.load_linear_2d(&format!("{b}.attn.qkv"), 3 * h, h)?,
                qkv_b: reader.load_1d_f32(&format!("{b}.attn.qkv.bias"), 3 * h)?,
                proj: reader.load_linear_2d(&format!("{b}.attn.proj"), h, h)?,
                proj_b: reader.load_1d_f32(&format!("{b}.attn.proj.bias"), h)?,
                fc1: reader.load_linear_2d(&format!("{b}.mlp.linear_fc1"), inter, h)?,
                fc1_b: reader.load_1d_f32(&format!("{b}.mlp.linear_fc1.bias"), inter)?,
                fc2: reader.load_linear_2d(&format!("{b}.mlp.linear_fc2"), h, inter)?,
                fc2_b: reader.load_1d_f32(&format!("{b}.mlp.linear_fc2.bias"), h)?,
            });
        }

        // 4. Merger
        let merger_norm_w = reader.load_1d_f32("merger.norm.weight", h)?;
        let merger_norm_b = reader.load_1d_f32("merger.norm.bias", h)?;
        let merger_fc1 = reader.load_linear_2d("merger.linear_fc1", merged_h, merged_h)?;
        let merger_fc1_b = reader.load_1d_f32("merger.linear_fc1.bias", merged_h)?;
        let merger_fc2 = reader.load_linear_2d("merger.linear_fc2", out_h, merged_h)?;
        let merger_fc2_b = reader.load_1d_f32("merger.linear_fc2.bias", out_h)?;

        Ok(Self {
            config: vc,
            patch_proj,
            patch_bias,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1,
            merger_fc1_b,
            merger_fc2,
            merger_fc2_b,
        })
    }

    /// Runs the full FP32 vision forward pass on preprocessed `patches`, returning merged LLM
    /// visual embeddings `[N_merged, out_hidden_size]` flattened row-major.
    pub fn forward(&self, patches: &VisionPatches) -> Result<Vec<f32>> {
        let vc = &self.config;
        let h = vc.hidden_size as usize;
        let inter = vc.intermediate_size as usize;
        let nh = vc.num_heads as usize;
        let hd = vc.head_dim() as usize;
        let half_d = hd / 2;
        let n_patches = patches.num_patches() as usize;
        let patch_in = vc.patch_in_dim() as usize;
        if patches.patch_dim != patch_in || patches.patches.len() != n_patches * patch_in {
            return Err(Qwen4Error::InvalidInput(format!(
                "VisionTwin patch shape mismatch: got {} elems (patch_dim {}), expected {}*{}",
                patches.patches.len(),
                patches.patch_dim,
                n_patches,
                patch_in
            )));
        }

        let interp = bilinear_pos_embed_interp(
            patches.grid_thw,
            vc.num_grid_per_side(),
            vc.spatial_merge_size,
        )?;
        let rope = axial_2d_rope_cos_sin(patches.grid_thw, vc.spatial_merge_size, vc.head_dim())?;

        // 1. Patch linear projection + bias + bilinear interpolated pos_embed.
        let mut x = vec![0.0f32; n_patches * h];
        for p in 0..n_patches {
            let src = &patches.patches[p * patch_in..(p + 1) * patch_in];
            let dst = &mut x[p * h..(p + 1) * h];
            self.patch_proj.matvec(src, dst);
            let ib = p * 4;
            let i0 = interp.indices[ib] as usize;
            let i1 = interp.indices[ib + 1] as usize;
            let i2 = interp.indices[ib + 2] as usize;
            let i3 = interp.indices[ib + 3] as usize;
            let w0 = interp.weights[ib];
            let w1 = interp.weights[ib + 1];
            let w2 = interp.weights[ib + 2];
            let w3 = interp.weights[ib + 3];
            for (d, dst_d) in dst.iter_mut().enumerate().take(h) {
                let pos_val = w0 * self.pos_embed[i0 * h + d]
                    + w1 * self.pos_embed[i1 * h + d]
                    + w2 * self.pos_embed[i2 * h + d]
                    + w3 * self.pos_embed[i3 * h + d];
                *dst_d += self.patch_bias[d] + pos_val;
            }
        }

        // 2. ViT blocks (LayerNorm + QKV + axial 2D RoPE + bidirectional attention + MLP).
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut normed = vec![0.0f32; n_patches * h];
        let mut q = vec![0.0f32; n_patches * h];
        let mut k = vec![0.0f32; n_patches * h];
        let mut v = vec![0.0f32; n_patches * h];
        let mut attn_out = vec![0.0f32; n_patches * h];
        let mut qkv_row = vec![0.0f32; 3 * h];
        let mut proj_row = vec![0.0f32; h];
        let mut fc1_row = vec![0.0f32; inter];
        let mut fc2_row = vec![0.0f32; h];
        let mut scores = vec![0.0f32; n_patches];

        for blk in &self.blocks {
            // 2a. norm1 + QKV + axial 2D RoPE
            for p in 0..n_patches {
                layernorm(
                    &x[p * h..(p + 1) * h],
                    &blk.norm1_w,
                    &blk.norm1_b,
                    VISION_LN_EPS,
                    &mut normed[p * h..(p + 1) * h],
                );
                blk.qkv.matvec(&normed[p * h..(p + 1) * h], &mut qkv_row);
                for (v, &b) in qkv_row.iter_mut().zip(blk.qkv_b.iter()) {
                    *v += b;
                }
                let cos_p = &rope.cos[p * half_d..(p + 1) * half_d];
                let sin_p = &rope.sin[p * half_d..(p + 1) * half_d];
                for head in 0..nh {
                    let h_off = head * hd;
                    let dst_base = p * h + h_off;
                    for j in 0..half_d {
                        let c = cos_p[j];
                        let s = sin_p[j];
                        let q0 = qkv_row[h_off + j];
                        let q1 = qkv_row[h_off + j + half_d];
                        q[dst_base + j] = q0 * c - q1 * s;
                        q[dst_base + j + half_d] = q1 * c + q0 * s;

                        let k0 = qkv_row[h + h_off + j];
                        let k1 = qkv_row[h + h_off + j + half_d];
                        k[dst_base + j] = k0 * c - k1 * s;
                        k[dst_base + j + half_d] = k1 * c + k0 * s;

                        v[dst_base + j] = qkv_row[2 * h + h_off + j];
                        v[dst_base + j + half_d] = qkv_row[2 * h + h_off + j + half_d];
                    }
                }
            }

            // 2b. Bidirectional full self-attention
            attn_out.fill(0.0);
            for head in 0..nh {
                let h_off = head * hd;
                for qt in 0..n_patches {
                    let qv = &q[qt * h + h_off..qt * h + h_off + hd];
                    for kt in 0..n_patches {
                        let kv = &k[kt * h + h_off..kt * h + h_off + hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qv[d] * kv[d];
                        }
                        scores[kt] = dot * scale;
                    }
                    softmax_inplace(&mut scores);
                    let dst = &mut attn_out[qt * h + h_off..qt * h + h_off + hd];
                    for kt in 0..n_patches {
                        let w = scores[kt];
                        let vv = &v[kt * h + h_off..kt * h + h_off + hd];
                        for d in 0..hd {
                            dst[d] += w * vv[d];
                        }
                    }
                }
            }

            // 2c. Output proj + bias + residual
            for p in 0..n_patches {
                blk.proj
                    .matvec(&attn_out[p * h..(p + 1) * h], &mut proj_row);
                let dst = &mut x[p * h..(p + 1) * h];
                for d in 0..h {
                    dst[d] += proj_row[d] + blk.proj_b[d];
                }
            }

            // 2d. norm2 + MLP (fc1 + gelu_pytorch_tanh + fc2) + residual
            for p in 0..n_patches {
                layernorm(
                    &x[p * h..(p + 1) * h],
                    &blk.norm2_w,
                    &blk.norm2_b,
                    VISION_LN_EPS,
                    &mut normed[p * h..(p + 1) * h],
                );
                blk.fc1.matvec(&normed[p * h..(p + 1) * h], &mut fc1_row);
                for (v, &b) in fc1_row.iter_mut().zip(blk.fc1_b.iter()) {
                    *v = gelu_pytorch_tanh(*v + b);
                }
                blk.fc2.matvec(&fc1_row, &mut fc2_row);
                let dst = &mut x[p * h..(p + 1) * h];
                for d in 0..h {
                    dst[d] += fc2_row[d] + blk.fc2_b[d];
                }
            }
        }

        // 3. PatchMerger (use_postshuffle_norm = false: LayerNorm on [N, H], then reshape to [N_merged, merged_h]).
        for p in 0..n_patches {
            layernorm(
                &x[p * h..(p + 1) * h],
                &self.merger_norm_w,
                &self.merger_norm_b,
                VISION_LN_EPS,
                &mut normed[p * h..(p + 1) * h],
            );
        }

        let merge_unit = vc.merge_unit() as usize;
        let merged_h = vc.merged_hidden_size() as usize;
        let out_h = vc.out_hidden_size as usize;
        let n_merged = n_patches / merge_unit;
        let mut out = vec![0.0f32; n_merged * out_h];
        let mut m_fc1_row = vec![0.0f32; merged_h];

        for m in 0..n_merged {
            let m_in = &normed[m * merged_h..(m + 1) * merged_h];
            self.merger_fc1.matvec(m_in, &mut m_fc1_row);
            for (v, &b) in m_fc1_row.iter_mut().zip(self.merger_fc1_b.iter()) {
                *v = gelu_exact(*v + b);
            }
            let m_out = &mut out[m * out_h..(m + 1) * out_h];
            self.merger_fc2.matvec(&m_fc1_row, m_out);
            for (v, &b) in m_out.iter_mut().zip(self.merger_fc2_b.iter()) {
                *v += b;
            }
        }

        Ok(out)
    }
}
