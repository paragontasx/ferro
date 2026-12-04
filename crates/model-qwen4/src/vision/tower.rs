//! Metal GPU vision tower (`Qwen4VisionTower<B>`) for `Qwen4MoeVisionModel` (`msl/qwen4_vision.metal`).
//!
//! Supports both BF16/F16/F32 and MLX affine quantized linear projections, plus both HF
//! `[O, C, T, P, P]` and MLX `[O, T, P, P, C]` Conv3d patch embedding layouts.

use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, Elem, View};
use half::bf16;
use ops::PlainWeight;
use safetensors_mmap::{Dtype, Pack};

use crate::admit::AdmissionReport;
use crate::config::VisionConfig;
use crate::error::{Qwen4Error, Result};
use crate::gpu::{K, Kit, count, int};
use crate::gpu_weights::{GpuLinear, GpuPackLoader};
use crate::vision::preprocess::VisionPatches;
use crate::vision::rope::{axial_2d_rope_cos_sin, bilinear_pos_embed_interp};
use crate::vision::twin::transpose_mlx_conv3d_to_hf;
use crate::weights::decode_float_bytes;

const VISION_MSL: &str = include_str!("../../msl/qwen4_vision.metal");
const VISION_LN_EPS: f32 = 1e-6;

const VIS_ADD_BIAS_POS: K = K {
    name: "qwen4_vis_add_bias_pos",
    header: "#define QWEN4_VIS_ADD_BIAS_POS 1\n",
    body: VISION_MSL,
    inputs: &[
        "x",
        "bias",
        "pos_embed",
        "interp_idx",
        "interp_w",
        "rows",
        "hidden",
    ],
    outputs: &["out"],
};

const VIS_LAYERNORM: K = K {
    name: "qwen4_vis_layernorm",
    header: "#define QWEN4_VIS_LAYERNORM 1\n",
    body: VISION_MSL,
    inputs: &["x", "weight", "bias", "rows", "dim", "eps"],
    outputs: &["out"],
};

const VIS_QKV_BIAS_ROPE: K = K {
    name: "qwen4_vis_qkv_bias_rope",
    header: "#define QWEN4_VIS_QKV_BIAS_ROPE 1\n",
    body: VISION_MSL,
    inputs: &[
        "qkv",
        "qkv_bias",
        "rope_cos",
        "rope_sin",
        "rows",
        "num_heads",
        "head_dim",
    ],
    outputs: &["q_out", "k_out", "v_out"],
};

const VIS_ATTEND: K = K {
    name: "qwen4_vis_attend",
    header: "#define QWEN4_VIS_ATTEND 1\n",
    body: VISION_MSL,
    inputs: &[
        "q",
        "k",
        "v",
        "rows",
        "num_heads",
        "head_dim",
        "seg_start",
        "seg_end",
        "scale",
    ],
    outputs: &["out"],
};

const VIS_ADD_BIAS_RESIDUAL: K = K {
    name: "qwen4_vis_add_bias_residual",
    header: "#define QWEN4_VIS_ADD_BIAS_RESIDUAL 1\n",
    body: VISION_MSL,
    inputs: &["residual", "delta", "bias", "rows", "dim"],
    outputs: &["out"],
};

const VIS_BIAS_GELU_TANH: K = K {
    name: "qwen4_vis_bias_gelu_tanh",
    header: "#define QWEN4_VIS_BIAS_GELU_TANH 1\n",
    body: VISION_MSL,
    inputs: &["x", "bias", "rows", "dim"],
    outputs: &["out"],
};

const VIS_BIAS_GELU_EXACT: K = K {
    name: "qwen4_vis_bias_gelu_exact",
    header: "#define QWEN4_VIS_BIAS_GELU_EXACT 1\n",
    body: VISION_MSL,
    inputs: &["x", "bias", "rows", "dim"],
    outputs: &["out"],
};

const VIS_ADD_BIAS: K = K {
    name: "qwen4_vis_add_bias",
    header: "#define QWEN4_VIS_ADD_BIAS 1\n",
    body: VISION_MSL,
    inputs: &["x", "bias", "rows", "dim"],
    outputs: &["out"],
};

struct VisionBlockGpu<B: Backend> {
    norm1_w: View<B>,
    norm1_b: View<B>,
    norm2_w: View<B>,
    norm2_b: View<B>,
    qkv: GpuLinear<B>,
    qkv_b: View<B>,
    proj: GpuLinear<B>,
    proj_b: View<B>,
    fc1: GpuLinear<B>,
    fc1_b: View<B>,
    fc2: GpuLinear<B>,
    fc2_b: View<B>,
}

/// GPU-resident `Qwen4MoeVisionModel` (`27` ViT blocks on `Qwen4-35B-A3B`).
pub struct Qwen4VisionTower<B: Backend> {
    config: VisionConfig,
    patch_proj: GpuLinear<B>,
    patch_bias: View<B>,
    pos_embed: View<B>,
    blocks: Vec<VisionBlockGpu<B>>,
    merger_norm_w: View<B>,
    merger_norm_b: View<B>,
    merger_fc1: GpuLinear<B>,
    merger_fc1_b: View<B>,
    merger_fc2: GpuLinear<B>,
    merger_fc2_b: View<B>,
}

fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

impl<B: Backend> Qwen4VisionTower<B> {
    /// Streams all admitted vision tower weights from `pack` onto `kit`'s GPU backend.
    pub(crate) fn load(kit: &Kit<B>, pack: &Pack, report: &AdmissionReport) -> Result<Self> {
        if !report.has_vision {
            return Err(Qwen4Error::Weight(
                "cannot load Qwen4VisionTower: pack has no admitted vision weights".into(),
            ));
        }
        let vc = report
            .config
            .vision_config
            .as_ref()
            .ok_or_else(|| Qwen4Error::Config("missing vision_config".into()))?
            .clone();
        let loader = GpuPackLoader::new_vision(pack, report, kit);

        let h = vc.hidden_size;
        let inter = vc.intermediate_size;
        let merged_h = vc.merged_hidden_size();
        let out_h = vc.out_hidden_size;
        let c = vc.in_channels() as usize;
        let tp = vc.temporal_patch_size as usize;
        let ps = vc.patch_size as usize;
        let patch_in = vc.patch_in_dim();

        // 1. patch_embed.proj.{weight,bias} -> canonical [hidden, patch_in_dim] GpuLinear::Bf16.
        let (pe_e, pe_b) = loader.get_raw("patch_embed.proj.weight")?;
        let mlx_shape = [h as u64, tp as u64, ps as u64, ps as u64, c as u64];
        let pe_view = if pe_e.shape == mlx_shape {
            let dt = pe_e.dtype.ok_or_else(|| {
                Qwen4Error::Weight("unknown patch_embed.proj.weight dtype".into())
            })?;
            let raw = decode_float_bytes(pe_b, dt)?;
            let hf = transpose_mlx_conv3d_to_hf(&raw, h as usize, c, tp, ps);
            let bytes = encode_bf16_bytes(&hf);
            kit.upload_weights(Elem::BF16, u64::from(h) * u64::from(patch_in), &bytes)?
        } else {
            let elem = match pe_e.dtype {
                Some(Dtype::BF16) => Elem::BF16,
                Some(Dtype::F16) => Elem::F16,
                Some(Dtype::F32) => Elem::F32,
                other => {
                    return Err(Qwen4Error::Weight(format!(
                        "patch_embed.proj.weight unexpected dtype {other:?}"
                    )));
                }
            };
            kit.upload_weights(elem, u64::from(h) * u64::from(patch_in), pe_b)?
        };
        let patch_pw = PlainWeight {
            w: pe_view,
            groups: 1,
            out_features: h,
            in_features: patch_in,
        };
        patch_pw.check()?;
        let patch_proj = GpuLinear::Bf16(patch_pw);
        let patch_bias = loader.load_1d_f32("patch_embed.proj.bias", h as usize)?;

        // 2. pos_embed.weight [num_pos, hidden] as F32 weights.
        let pos_embed = loader.load_1d_f32(
            "pos_embed.weight",
            vc.num_position_embeddings as usize * h as usize,
        )?;

        // 3. ViT blocks
        let mut blocks = Vec::with_capacity(vc.depth as usize);
        for i in 0..vc.depth {
            let b = format!("blocks.{i}");
            blocks.push(VisionBlockGpu {
                norm1_w: loader.load_1d_f32(&format!("{b}.norm1.weight"), h as usize)?,
                norm1_b: loader.load_1d_f32(&format!("{b}.norm1.bias"), h as usize)?,
                norm2_w: loader.load_1d_f32(&format!("{b}.norm2.weight"), h as usize)?,
                norm2_b: loader.load_1d_f32(&format!("{b}.norm2.bias"), h as usize)?,
                qkv: loader.load_linear_2d(&format!("{b}.attn.qkv"), 3 * h, h)?,
                qkv_b: loader.load_1d_f32(&format!("{b}.attn.qkv.bias"), (3 * h) as usize)?,
                proj: loader.load_linear_2d(&format!("{b}.attn.proj"), h, h)?,
                proj_b: loader.load_1d_f32(&format!("{b}.attn.proj.bias"), h as usize)?,
                fc1: loader.load_linear_2d(&format!("{b}.mlp.linear_fc1"), inter, h)?,
                fc1_b: loader.load_1d_f32(&format!("{b}.mlp.linear_fc1.bias"), inter as usize)?,
                fc2: loader.load_linear_2d(&format!("{b}.mlp.linear_fc2"), h, inter)?,
                fc2_b: loader.load_1d_f32(&format!("{b}.mlp.linear_fc2.bias"), h as usize)?,
            });
        }

        // 4. PatchMerger
        let merger_norm_w = loader.load_1d_f32("merger.norm.weight", h as usize)?;
        let merger_norm_b = loader.load_1d_f32("merger.norm.bias", h as usize)?;
        let merger_fc1 = loader.load_linear_2d("merger.linear_fc1", merged_h, merged_h)?;
        let merger_fc1_b = loader.load_1d_f32("merger.linear_fc1.bias", merged_h as usize)?;
        let merger_fc2 = loader.load_linear_2d("merger.linear_fc2", out_h, merged_h)?;
        let merger_fc2_b = loader.load_1d_f32("merger.linear_fc2.bias", out_h as usize)?;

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

    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Encodes preprocessed [`VisionPatches`] into a GPU F32 buffer `[N_merged, out_hidden_size]`.
    pub(crate) fn encode_patches(&self, kit: &Kit<B>, patches: &VisionPatches) -> Result<View<B>> {
        let vc = &self.config;
        let n_patches = patches.num_patches();
        let h = vc.hidden_size;
        let inter = vc.intermediate_size;
        let nh = vc.num_heads;
        let hd = vc.head_dim();
        let half_d = hd / 2;
        let patch_in = vc.patch_in_dim();
        let merge_unit = vc.merge_unit();
        let merged_h = vc.merged_hidden_size();
        let out_h = vc.out_hidden_size;
        let n_merged = n_patches / merge_unit;

        if n_patches == 0
            || patches.patch_dim != patch_in as usize
            || patches.patches.len() != (n_patches as usize) * (patch_in as usize)
        {
            return Err(Qwen4Error::InvalidInput(format!(
                "vision patches mismatch: n_patches={n_patches}, patch_dim={}, expected {}",
                patches.patch_dim, patch_in
            )));
        }

        let interp = bilinear_pos_embed_interp(
            patches.grid_thw,
            vc.num_grid_per_side(),
            vc.spatial_merge_size,
        )?;
        let rope = axial_2d_rope_cos_sin(patches.grid_thw, vc.spatial_merge_size, hd)?;

        let out_view = kit.alloc_state(Elem::F32, u64::from(n_merged) * u64::from(out_h))?;
        let mut batch = kit.backend().begin();

        // Upload patch inputs, bilinear pos_embed interpolation tables, and axial 2D RoPE cos/sin.
        let patch_view = kit.scratch(
            &mut batch,
            Elem::F32,
            u64::from(n_patches) * u64::from(patch_in),
        )?;
        kit.backend().write(
            &patch_view.buf,
            patch_view.offset,
            &host::encode_f32(Elem::F32, &patches.patches),
        )?;

        let idx_view = kit.scratch(&mut batch, Elem::U32, u64::from(n_patches) * 4)?;
        kit.backend().write(
            &idx_view.buf,
            idx_view.offset,
            &host::u32_bytes(&interp.indices),
        )?;

        let w_view = kit.scratch(&mut batch, Elem::F32, u64::from(n_patches) * 4)?;
        kit.backend().write(
            &w_view.buf,
            w_view.offset,
            &host::encode_f32(Elem::F32, &interp.weights),
        )?;

        let cos_view = kit.scratch(
            &mut batch,
            Elem::F32,
            u64::from(n_patches) * u64::from(half_d),
        )?;
        kit.backend().write(
            &cos_view.buf,
            cos_view.offset,
            &host::encode_f32(Elem::F32, &rope.cos),
        )?;

        let sin_view = kit.scratch(
            &mut batch,
            Elem::F32,
            u64::from(n_patches) * u64::from(half_d),
        )?;
        kit.backend().write(
            &sin_view.buf,
            sin_view.offset,
            &host::encode_f32(Elem::F32, &rope.sin),
        )?;

        // 1. Patch projection + bias + bilinear interpolated pos_embed.
        let hidden_elems = u64::from(n_patches) * u64::from(h);
        let x_raw = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;
        self.patch_proj
            .forward(kit, &mut batch, &patch_view, n_patches, &x_raw)?;

        let mut x = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;
        VIS_ADD_BIAS_POS.run(
            kit,
            &mut batch,
            &[],
            &[
                Arg::Buf(&x_raw),
                Arg::Buf(&self.patch_bias),
                Arg::Buf(&self.pos_embed),
                Arg::Buf(&idx_view),
                Arg::Buf(&w_view),
                Arg::scalar_u32(n_patches),
                Arg::scalar_u32(h),
            ],
            &[&x],
            [h, n_patches, 1],
            [h.min(256), 1, 1],
        )?;

        // Reusable scratch buffers across all ViT blocks.
        let normed = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;
        let qkv = kit.scratch(&mut batch, Elem::F32, hidden_elems * 3)?;
        let q = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;
        let k = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;
        let v = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;
        let attn_out = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;
        let proj_out = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;
        let x_next = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;
        let fc1_raw = kit.scratch(
            &mut batch,
            Elem::F32,
            u64::from(n_patches) * u64::from(inter),
        )?;
        let fc1_act = kit.scratch(
            &mut batch,
            Elem::F32,
            u64::from(n_patches) * u64::from(inter),
        )?;
        let fc2_out = kit.scratch(&mut batch, Elem::F32, hidden_elems)?;

        let d_slots = hd.div_ceil(32).max(1);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let gx_rope = count("vis_qkv_rope", u64::from(nh) * u64::from(half_d))?;
        let gx_attn = count("vis_attend", u64::from(nh) * 32)?;

        // 2. ViT transformer blocks.
        for blk in &self.blocks {
            // 2a. norm1
            VIS_LAYERNORM.run(
                kit,
                &mut batch,
                &[],
                &[
                    Arg::Buf(&x),
                    Arg::Buf(&blk.norm1_w),
                    Arg::Buf(&blk.norm1_b),
                    Arg::scalar_u32(n_patches),
                    Arg::scalar_u32(h),
                    Arg::scalar_f32(VISION_LN_EPS),
                ],
                &[&normed],
                [32, n_patches, 1],
                [32, 1, 1],
            )?;

            // 2b. QKV linear + split/bias/axial-2D-RoPE
            blk.qkv.forward(kit, &mut batch, &normed, n_patches, &qkv)?;
            VIS_QKV_BIAS_ROPE.run(
                kit,
                &mut batch,
                &[],
                &[
                    Arg::Buf(&qkv),
                    Arg::Buf(&blk.qkv_b),
                    Arg::Buf(&cos_view),
                    Arg::Buf(&sin_view),
                    Arg::scalar_u32(n_patches),
                    Arg::scalar_u32(nh),
                    Arg::scalar_u32(hd),
                ],
                &[&q, &k, &v],
                [gx_rope, n_patches, 1],
                [gx_rope.min(256), 1, 1],
            )?;

            // 2c. Full bidirectional attention over 0..n_patches
            VIS_ATTEND.run(
                kit,
                &mut batch,
                &[("D_SLOTS", int(d_slots))],
                &[
                    Arg::Buf(&q),
                    Arg::Buf(&k),
                    Arg::Buf(&v),
                    Arg::scalar_u32(n_patches),
                    Arg::scalar_u32(nh),
                    Arg::scalar_u32(hd),
                    Arg::scalar_u32(0),
                    Arg::scalar_u32(n_patches),
                    Arg::scalar_f32(scale),
                ],
                &[&attn_out],
                [gx_attn, n_patches, 1],
                [gx_attn.min(256), 1, 1],
            )?;

            // 2d. Output projection + bias + residual
            blk.proj
                .forward(kit, &mut batch, &attn_out, n_patches, &proj_out)?;
            VIS_ADD_BIAS_RESIDUAL.run(
                kit,
                &mut batch,
                &[],
                &[
                    Arg::Buf(&x),
                    Arg::Buf(&proj_out),
                    Arg::Buf(&blk.proj_b),
                    Arg::scalar_u32(n_patches),
                    Arg::scalar_u32(h),
                ],
                &[&x_next],
                [h, n_patches, 1],
                [h.min(256), 1, 1],
            )?;

            // 2e. norm2 + MLP (fc1 + gelu_pytorch_tanh + fc2) + residual
            VIS_LAYERNORM.run(
                kit,
                &mut batch,
                &[],
                &[
                    Arg::Buf(&x_next),
                    Arg::Buf(&blk.norm2_w),
                    Arg::Buf(&blk.norm2_b),
                    Arg::scalar_u32(n_patches),
                    Arg::scalar_u32(h),
                    Arg::scalar_f32(VISION_LN_EPS),
                ],
                &[&normed],
                [32, n_patches, 1],
                [32, 1, 1],
            )?;

            blk.fc1
                .forward(kit, &mut batch, &normed, n_patches, &fc1_raw)?;
            VIS_BIAS_GELU_TANH.run(
                kit,
                &mut batch,
                &[],
                &[
                    Arg::Buf(&fc1_raw),
                    Arg::Buf(&blk.fc1_b),
                    Arg::scalar_u32(n_patches),
                    Arg::scalar_u32(inter),
                ],
                &[&fc1_act],
                [inter, n_patches, 1],
                [inter.min(256), 1, 1],
            )?;

            blk.fc2
                .forward(kit, &mut batch, &fc1_act, n_patches, &fc2_out)?;
            VIS_ADD_BIAS_RESIDUAL.run(
                kit,
                &mut batch,
                &[],
                &[
                    Arg::Buf(&x_next),
                    Arg::Buf(&fc2_out),
                    Arg::Buf(&blk.fc2_b),
                    Arg::scalar_u32(n_patches),
                    Arg::scalar_u32(h),
                ],
                &[&x],
                [h, n_patches, 1],
                [h.min(256), 1, 1],
            )?;
            let _ = &mut x;
        }

        // 3. PatchMerger (use_postshuffle_norm = false: LayerNorm on [N, H], then treat contiguous
        //    buffer as [N_merged, H * merge^2] -> fc1 -> exact GELU -> fc2 + bias).
        VIS_LAYERNORM.run(
            kit,
            &mut batch,
            &[],
            &[
                Arg::Buf(&x),
                Arg::Buf(&self.merger_norm_w),
                Arg::Buf(&self.merger_norm_b),
                Arg::scalar_u32(n_patches),
                Arg::scalar_u32(h),
                Arg::scalar_f32(VISION_LN_EPS),
            ],
            &[&normed],
            [32, n_patches, 1],
            [32, 1, 1],
        )?;

        let m_fc1_raw = kit.scratch(
            &mut batch,
            Elem::F32,
            u64::from(n_merged) * u64::from(merged_h),
        )?;
        let m_fc1_act = kit.scratch(
            &mut batch,
            Elem::F32,
            u64::from(n_merged) * u64::from(merged_h),
        )?;
        let m_fc2_raw = kit.scratch(
            &mut batch,
            Elem::F32,
            u64::from(n_merged) * u64::from(out_h),
        )?;

        self.merger_fc1
            .forward(kit, &mut batch, &normed, n_merged, &m_fc1_raw)?;
        VIS_BIAS_GELU_EXACT.run(
            kit,
            &mut batch,
            &[],
            &[
                Arg::Buf(&m_fc1_raw),
                Arg::Buf(&self.merger_fc1_b),
                Arg::scalar_u32(n_merged),
                Arg::scalar_u32(merged_h),
            ],
            &[&m_fc1_act],
            [merged_h, n_merged, 1],
            [merged_h.min(256), 1, 1],
        )?;
        self.merger_fc2
            .forward(kit, &mut batch, &m_fc1_act, n_merged, &m_fc2_raw)?;
        VIS_ADD_BIAS.run(
            kit,
            &mut batch,
            &[],
            &[
                Arg::Buf(&m_fc2_raw),
                Arg::Buf(&self.merger_fc2_b),
                Arg::scalar_u32(n_merged),
                Arg::scalar_u32(out_h),
            ],
            &[&out_view],
            [out_h, n_merged, 1],
            [out_h.min(256), 1, 1],
        )?;

        let ticket = kit.backend().commit(batch);
        kit.backend().wait(ticket)?;
        Ok(out_view)
    }
}
