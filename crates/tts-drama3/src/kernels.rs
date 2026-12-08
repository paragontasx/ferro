//! Shared GPU runtime context, Metal kernel launchers, and safetensors weight upload helpers
//! for `tts-drama3`.

use std::collections::BTreeMap;
use std::sync::Arc;

use exl3_kernels::Exl3Kernels;
use gpu_rt::{
    Arg, Backend, BufKind, Elem, KernelDef, Lang, PipeCache, ScratchPool, TemplateValue, View,
};
use half::bf16;
use ops::q_affine::{QAffineBits, QAffineGroup, QAffineWeight};
use ops::{Ops, PlainWeight};
use safetensors_mmap::{Dtype, Shard, TensorEntry};

use crate::admit::TensorLoc;
use crate::error::{Drama3Error, Result};

const DRAMA3_MSL: &str = include_str!("../msl/drama3.metal");

struct Kdef {
    name: &'static str,
    header: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
}

impl Kdef {
    fn def(&self) -> KernelDef {
        KernelDef {
            name: self.name,
            lang: Lang::Msl,
            header: self.header.to_string(),
            body: DRAMA3_MSL.to_string(),
            inputs: self.inputs.to_vec(),
            outputs: self.outputs.to_vec(),
        }
    }
}

const K_RMS_NORM: Kdef = Kdef {
    name: "drama3_rms_norm",
    header: "#define DRAMA3_RMS_NORM 1\n",
    inputs: &["x", "w", "rows", "dim", "eps"],
    outputs: &["out"],
};
const K_DN_CONV_SILU: Kdef = Kdef {
    name: "drama3_dn_conv_silu",
    header: "#define DRAMA3_DN_CONV_SILU 1\n",
    inputs: &["qkv_raw", "conv_w", "rows", "conv_dim"],
    outputs: &["conv_state", "qkv_act"],
};
const K_DN_RECURRENCE: Kdef = Kdef {
    name: "drama3_dn_recurrence",
    header: "#define DRAMA3_DN_RECURRENCE 1\n",
    inputs: &[
        "qkv_act", "a_in", "b_in", "a_log", "dt_bias", "rows", "k_heads", "v_heads", "conv_dim",
    ],
    outputs: &["state_s", "y_out"],
};
const K_DN_NORM_GATE: Kdef = Kdef {
    name: "drama3_dn_norm_gate",
    header: "#define DRAMA3_DN_NORM_GATE 1\n",
    inputs: &["y_in", "z_in", "norm_w", "rows", "v_heads", "v_dim", "eps"],
    outputs: &["out"],
};
const K_BB_QK_ROPE_KV: Kdef = Kdef {
    name: "drama3_bb_qk_rope_kv",
    header: "#define DRAMA3_BB_QK_ROPE_KV 1\n",
    inputs: &[
        "q_gate",
        "k_in",
        "v_in",
        "q_norm_w",
        "k_norm_w",
        "pos_offset",
        "rows",
        "n_q_heads",
        "n_kv_heads",
        "head_dim",
        "rotary_dim",
        "eps",
        "rope_theta",
    ],
    outputs: &["q_out", "gate_out", "k_cache", "v_cache"],
};
const K_TW_QK_ROPE_KV: Kdef = Kdef {
    name: "drama3_tw_qk_rope_kv",
    header: "#define DRAMA3_TW_QK_ROPE_KV 1\n",
    inputs: &[
        "wqkv",
        "q_norm_w",
        "k_norm_w",
        "pos_offset",
        "rows",
        "n_q_heads",
        "n_kv_heads",
        "head_dim",
        "rotary_dim",
        "eps",
        "rope_theta",
    ],
    outputs: &["q_out", "gate_out", "k_cache", "v_cache"],
};
const K_GQA_ATTN_GATE: Kdef = Kdef {
    name: "drama3_gqa_attn_gate",
    header: "#define DRAMA3_GQA_ATTN_GATE 1\n",
    inputs: &[
        "q_in",
        "gate_in",
        "k_cache",
        "v_cache",
        "pos_offset",
        "rows",
        "n_q_heads",
        "n_kv_heads",
        "head_dim",
        "scale",
    ],
    outputs: &["out"],
};
const K_MOE_TOPK: Kdef = Kdef {
    name: "drama3_moe_topk",
    header: "#define DRAMA3_MOE_TOPK 1\n",
    inputs: &["logits", "rows", "num_experts", "top_k", "norm_topk"],
    outputs: &["out_ids", "out_weights"],
};
const K_SWIGLU_2IN: Kdef = Kdef {
    name: "drama3_swiglu_2in",
    header: "#define DRAMA3_SWIGLU_2IN 1\n",
    inputs: &["gate_in", "up_in", "n_elems"],
    outputs: &["out"],
};
const K_MOE_COMBINE: Kdef = Kdef {
    name: "drama3_moe_combine",
    header: "#define DRAMA3_MOE_COMBINE 1\n",
    inputs: &[
        "residual",
        "shared_out",
        "shared_gate",
        "routed_out",
        "expert_weights",
        "rows",
        "dim",
        "top_k",
    ],
    outputs: &["out"],
};
const K_TOWER_EH_CAT: Kdef = Kdef {
    name: "drama3_tower_eh_cat",
    header: "#define DRAMA3_TOWER_EH_CAT 1\n",
    inputs: &["e_in", "h_in", "enorm_w", "hnorm_w", "rows", "dim", "eps"],
    outputs: &["out"],
};
const K_ADD_RES: Kdef = Kdef {
    name: "drama3_add_res",
    header: "#define DRAMA3_ADD_RES 1\n",
    inputs: &["a", "b", "n_elems"],
    outputs: &["out"],
};
const K_DAC_SNAKE1D: Kdef = Kdef {
    name: "drama3_dac_snake1d",
    header: "#define DRAMA3_DAC_SNAKE1D 1\n",
    inputs: &["x", "alpha", "channels", "t_len"],
    outputs: &["out"],
};
const K_DAC_CONV1D: Kdef = Kdef {
    name: "drama3_dac_conv1d",
    header: "#define DRAMA3_DAC_CONV1D 1\n",
    inputs: &[
        "x", "hist", "weight", "bias", "c_in", "c_out", "in_len", "hist_len", "out_len", "k_size",
        "stride", "dilation", "groups", "pad_left",
    ],
    outputs: &["out"],
};
const K_DAC_CONV_TRANSPOSE1D: Kdef = Kdef {
    name: "drama3_dac_conv_transpose1d",
    header: "#define DRAMA3_DAC_CONV_TRANSPOSE1D 1\n",
    inputs: &[
        "x", "weight", "bias", "c_in", "c_out", "in_len", "out_len", "k_size", "stride",
    ],
    outputs: &["out"],
};
const K_DAC_WIN_ATTN: Kdef = Kdef {
    name: "drama3_dac_win_attn",
    header: "#define DRAMA3_DAC_WIN_ATTN 1\n",
    inputs: &[
        "qkv",
        "k_cache",
        "v_cache",
        "freqs_cis",
        "n_heads",
        "t_new",
        "t_cached",
        "window_size",
    ],
    outputs: &["out"],
};
const K_LAYER_SCALE_ADD: Kdef = Kdef {
    name: "drama3_layer_scale_add",
    header: "#define DRAMA3_LAYER_SCALE_ADD 1\n",
    inputs: &["x", "y", "gamma", "rows", "dim"],
    outputs: &["out"],
};
const K_BIAS_LAYER_SCALE_ADD: Kdef = Kdef {
    name: "drama3_bias_layer_scale_add",
    header: "#define DRAMA3_BIAS_LAYER_SCALE_ADD 1\n",
    inputs: &["x", "y", "bias", "gamma", "rows", "dim"],
    outputs: &["out"],
};
const K_LAYERNORM: Kdef = Kdef {
    name: "drama3_layernorm",
    header: "#define DRAMA3_LAYERNORM 1\n",
    inputs: &["x", "w", "b", "rows", "dim", "eps"],
    outputs: &["out"],
};
const K_BIAS_GELU: Kdef = Kdef {
    name: "drama3_bias_gelu",
    header: "#define DRAMA3_BIAS_GELU 1\n",
    inputs: &["x", "bias", "rows", "dim"],
    outputs: &["out"],
};
const K_TRANSPOSE_2D: Kdef = Kdef {
    name: "drama3_transpose_2d",
    header: "#define DRAMA3_TRANSPOSE_2D 1\n",
    inputs: &["x", "rows", "cols"],
    outputs: &["out"],
};
const K_TANH: Kdef = Kdef {
    name: "drama3_tanh",
    header: "#define DRAMA3_TANH 1\n",
    inputs: &["x", "n_elems"],
    outputs: &["out"],
};
const K_DAC_UPDATE_HIST: Kdef = Kdef {
    name: "drama3_dac_update_hist",
    header: "#define DRAMA3_DAC_UPDATE_HIST 1\n",
    inputs: &["hist", "x", "channels", "hist_len", "in_len"],
    outputs: &["hist_next"],
};
const K_DAC_OVERLAP_STEP: Kdef = Kdef {
    name: "drama3_dac_overlap_step",
    header: "#define DRAMA3_DAC_OVERLAP_STEP 1\n",
    inputs: &["full", "prev_ov", "bias", "channels", "out_len", "ov_len"],
    outputs: &["y_out", "next_ov"],
};
const K_DAC_APPEND_KV: Kdef = Kdef {
    name: "drama3_dac_append_kv",
    header: "#define DRAMA3_DAC_APPEND_KV 1\n",
    inputs: &["qkv", "dim", "t_new", "t_cached"],
    outputs: &["k_cache", "v_cache"],
};
const K_ZERO_F32: Kdef = Kdef {
    name: "drama3_zero_f32",
    header: "#define DRAMA3_ZERO_F32 1\n",
    inputs: &["n_elems"],
    outputs: &["out"],
};
const K_DAC_CONV1D_TILED: Kdef = Kdef {
    name: "drama3_dac_conv1d_tiled",
    header: "#define DRAMA3_DAC_CONV1D_TILED 1\n",
    inputs: &[
        "x", "hist", "weight", "bias", "c_in", "c_out", "in_len", "hist_len", "out_len", "k_size",
        "stride", "dilation", "pad_left",
    ],
    outputs: &["out"],
};
const K_DAC_CONV_TRANSPOSE1D_POLY: Kdef = Kdef {
    name: "drama3_dac_conv_transpose1d_poly",
    header: "#define DRAMA3_DAC_CONV_TRANSPOSE1D_POLY 1\n",
    inputs: &[
        "x", "weight", "bias", "c_in", "c_out", "in_len", "out_len", "stride", "max_taps",
    ],
    outputs: &["out"],
};
const K_Q8_G64_MATVEC: Kdef = Kdef {
    name: "drama3_q8_g64_matvec",
    header: "#define DRAMA3_Q8_G64_MATVEC 1\n",
    inputs: &[
        "weight",
        "scales",
        "biases",
        "x",
        "out_features",
        "in_features",
    ],
    outputs: &["y"],
};
const K_Q8_G64_MATMUL: Kdef = Kdef {
    name: "drama3_q8_g64_matmul",
    header: "#define DRAMA3_Q8_G64_MATMUL 1\n",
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
const K_TOWER_SAMPLE_AND_EMBED: Kdef = Kdef {
    name: "drama3_tower_sample_and_embed",
    header: "#define DRAMA3_TOWER_SAMPLE_AND_EMBED 1\n",
    inputs: &[
        "logits",
        "emb_table",
        "vocab_size",
        "dim",
        "step_idx",
        "greedy",
        "temperature",
        "top_k",
        "top_p",
        "rand_u",
        "is_sem",
        "write_embed",
    ],
    outputs: &["codes_out", "e_next"],
};
const K_ADD_RMS_NORM: Kdef = Kdef {
    name: "drama3_add_rms_norm",
    header: "#define DRAMA3_ADD_RMS_NORM 1\n",
    inputs: &["x", "y", "w", "rows", "dim", "eps"],
    outputs: &["res_out", "norm_out"],
};
const K_ADD_RMS_NORM_ONLY: Kdef = Kdef {
    name: "drama3_add_rms_norm_only",
    header: "#define DRAMA3_ADD_RMS_NORM_ONLY 1\n",
    inputs: &["x", "y", "w", "rows", "dim", "eps"],
    outputs: &["norm_out"],
};
const K_Q8_G64_MATVEC_SWIGLU: Kdef = Kdef {
    name: "drama3_q8_g64_matvec_swiglu",
    header: "#define DRAMA3_Q8_G64_MATVEC_SWIGLU 1\n",
    inputs: &[
        "w_gate",
        "s_gate",
        "b_gate",
        "w_up",
        "s_up",
        "b_up",
        "x",
        "out_features",
        "in_features",
    ],
    outputs: &["y"],
};
const K_DN_FUSED_STEP: Kdef = Kdef {
    name: "drama3_dn_fused_step",
    header: "#define DRAMA3_DN_FUSED_STEP 1\n",
    inputs: &[
        "qkv_raw", "z_in", "a_in", "b_in", "conv_w", "conv_in", "a_log", "dt_bias", "norm_w",
        "k_heads", "v_heads", "conv_dim", "eps",
    ],
    outputs: &["conv_out", "state_s", "y_gated"],
};
const K_TW_ROPE_GQA_DECODE: Kdef = Kdef {
    name: "drama3_tw_rope_gqa_decode",
    header: "#define DRAMA3_TW_ROPE_GQA_DECODE 1\n",
    inputs: &[
        "wqkv",
        "q_norm_w",
        "k_norm_w",
        "pos_offset",
        "n_q_heads",
        "n_kv_heads",
        "rotary_dim",
        "eps",
        "rope_theta",
        "scale",
    ],
    outputs: &["k_cache", "v_cache", "out"],
};
const K_BB_ROPE_GQA_DECODE: Kdef = Kdef {
    name: "drama3_bb_rope_gqa_decode",
    header: "#define DRAMA3_BB_ROPE_GQA_DECODE 1\n",
    inputs: &[
        "q_gate",
        "k_in",
        "v_in",
        "q_norm_w",
        "k_norm_w",
        "pos_offset",
        "n_q_heads",
        "n_kv_heads",
        "rotary_dim",
        "eps",
        "rope_theta",
        "scale",
    ],
    outputs: &["k_cache", "v_cache", "out"],
};
const K_MOE_COMBINE_RMS_NORM: Kdef = Kdef {
    name: "drama3_moe_combine_rms_norm",
    header: "#define DRAMA3_MOE_COMBINE_RMS_NORM 1\n",
    inputs: &[
        "x_mid",
        "sh_out",
        "sh_gate",
        "routed_out",
        "exp_ws",
        "norm_w",
        "rows",
        "dim",
        "top_k",
        "eps",
    ],
    outputs: &["res_out", "norm_out"],
};

/// Linear layer weight that supports BOTH MLX 8-bit g64 affine and dense BF16/F32 projections.
#[derive(Clone)]
pub enum Drama3Linear<B: Backend> {
    QAffine(QAffineWeight<B>),
    Dense(PlainWeight<B>),
}

impl<B: Backend> Drama3Linear<B> {
    pub fn out_features(&self) -> u32 {
        match self {
            Self::QAffine(q) => q.out_features,
            Self::Dense(pw) => pw.out_features,
        }
    }

    pub fn in_features(&self) -> u32 {
        match self {
            Self::QAffine(q) => q.in_features,
            Self::Dense(pw) => pw.in_features,
        }
    }
}

/// Shared GPU runtime holding `Ops`, `Exl3Kernels`, custom Drama 3 MSL pipelines, and scratch pool.
pub struct Drama3Gpu<B: Backend> {
    pub backend: Arc<B>,
    pub ops: Ops<B>,
    pub exl3: Exl3Kernels<B>,
    pub pipes: PipeCache<B>,
    pub scratch: ScratchPool<B>,
}

impl<B: Backend> Drama3Gpu<B> {
    pub fn new(backend: Arc<B>) -> Result<Self> {
        let scratch = ScratchPool::fine();
        let ops = Ops::new(Arc::clone(&backend), scratch.clone())?;
        let exl3 = Exl3Kernels::new_with_pool(Arc::clone(&backend), scratch.clone());
        let pipes = PipeCache::new(Arc::clone(&backend));
        Ok(Self {
            backend,
            ops,
            exl3,
            pipes,
            scratch,
        })
    }

    /// Allocates a persistent device buffer (`BufKind::Weights`) zero-initialized.
    pub fn alloc(&self, elem: Elem, len: usize) -> Result<View<B>> {
        self.alloc_kind(elem, len, BufKind::Weights)
    }

    /// Allocates a device buffer of `kind` (`BufKind::Weights` or `BufKind::Scratch`), zeroed.
    pub fn alloc_kind(&self, elem: Elem, len: usize, kind: BufKind) -> Result<View<B>> {
        let len_u64 = len.max(1) as u64;
        let bytes = len_u64 * (elem.size() as u64);
        let buf = self.backend.alloc(bytes, kind)?;
        Ok(View::new(buf, elem, len_u64))
    }

    /// Leases a temporary scratch view bound to `batch`.
    pub fn lease(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        Ok(self.scratch.view(&self.backend, batch, elem, len.max(1))?)
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<View<B>> {
        let view = self.alloc(Elem::F32, data.len())?;
        if !data.is_empty() {
            self.backend
                .write(&view.buf, 0, bytemuck::cast_slice(data))?;
        }
        Ok(view)
    }

    pub fn upload_bf16(&self, data: &[bf16]) -> Result<View<B>> {
        let view = self.alloc(Elem::BF16, data.len())?;
        if !data.is_empty() {
            let mut raw = Vec::with_capacity(data.len() * 2);
            for &v in data {
                raw.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            self.backend.write(&view.buf, 0, &raw)?;
        }
        Ok(view)
    }

    pub fn upload_u32(&self, data: &[u32]) -> Result<View<B>> {
        let view = self.alloc(Elem::U32, data.len())?;
        if !data.is_empty() {
            self.backend
                .write(&view.buf, 0, bytemuck::cast_slice(data))?;
        }
        Ok(view)
    }

    pub fn upload_raw(&self, elem: Elem, len: usize, bytes: &[u8]) -> Result<View<B>> {
        let view = self.alloc(elem, len)?;
        if !bytes.is_empty() {
            self.backend.write(&view.buf, 0, bytes)?;
        }
        Ok(view)
    }

    pub fn write_f32(&self, view: &View<B>, data: &[f32]) -> Result<()> {
        if !data.is_empty() {
            self.backend
                .write(&view.buf, view.offset, bytemuck::cast_slice(data))?;
        }
        Ok(())
    }

    pub fn write_bf16(&self, view: &View<B>, data: &[bf16]) -> Result<()> {
        if !data.is_empty() {
            let mut raw = Vec::with_capacity(data.len() * 2);
            for &v in data {
                raw.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            self.backend.write(&view.buf, view.offset, &raw)?;
        }
        Ok(())
    }

    pub fn read_f32(&self, view: &View<B>) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; view.len as usize];
        let mut raw = vec![0u8; (view.len as usize) * view.elem.size()];
        self.backend.read(&view.buf, view.offset, &mut raw)?;
        match view.elem {
            Elem::F32 => {
                for (dst, &ch) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(ch);
                }
            }
            Elem::BF16 => {
                for (dst, &ch) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *dst = bf16::from_bits(u16::from_le_bytes(ch)).to_f32();
                }
            }
            Elem::F16 => {
                for (dst, &ch) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *dst = half::f16::from_bits(u16::from_le_bytes(ch)).to_f32();
                }
            }
            other => {
                return Err(Drama3Error::Admit(format!(
                    "read_f32 unsupported elem {other:?}"
                )));
            }
        }
        Ok(out)
    }

    pub fn read_u32(&self, view: &View<B>) -> Result<Vec<u32>> {
        let mut raw = vec![0u8; (view.len as usize) * 4];
        self.backend.read(&view.buf, view.offset, &mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }

    pub fn copy_view(&self, batch: &mut B::Batch, src: &View<B>, dst: &View<B>) -> Result<()> {
        if src.len > 0 {
            self.ops.copy(batch, src, dst)?;
        }
        Ok(())
    }

    pub fn zero_f32(&self, batch: &mut B::Batch, out: &View<B>) -> Result<()> {
        if out.len == 0 {
            return Ok(());
        }
        let n = out.len as u32;
        self.run_k(
            batch,
            &K_ZERO_F32,
            &[],
            &[(Elem::U32, true)],
            &[Elem::F32],
            &[Arg::scalar_u32(n)],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )
    }

    pub fn linear(
        &self,
        batch: &mut B::Batch,
        w: &Drama3Linear<B>,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<()> {
        match w {
            Drama3Linear::QAffine(qw) => {
                if qw.bits == QAffineBits::B8
                    && qw.group_size == QAffineGroup::G64
                    && qw.in_features.is_multiple_of(64)
                    && qw.weight.offset.is_multiple_of(16)
                    && x.offset.is_multiple_of(8)
                {
                    if rows == 1 {
                        return self.q8_g64_matvec(batch, qw, x, y);
                    } else if rows >= 2 {
                        return self.q8_g64_matmul(batch, qw, x, rows, y);
                    }
                }
                self.ops.linear_q_affine(batch, qw, x, rows, y)?;
            }
            Drama3Linear::Dense(pw) => {
                self.ops.matmul(batch, pw, x, rows, y)?;
            }
        }
        Ok(())
    }

    pub fn q8_g64_matvec(
        &self,
        batch: &mut B::Batch,
        w: &QAffineWeight<B>,
        x: &View<B>,
        y: &View<B>,
    ) -> Result<()> {
        let to: i32 = if w.out_features < 128 { 1 } else { 4 };
        let gx = w.out_features.div_ceil(to as u32) * 32;
        self.run_k(
            batch,
            &K_Q8_G64_MATVEC,
            &[
                ("InT", TemplateValue::Type(x.elem)),
                ("OutT", TemplateValue::Type(y.elem)),
                ("TO", TemplateValue::Int(to)),
            ],
            &[
                (Elem::U32, false),
                (w.scales.elem, false),
                (w.biases.elem, false),
                (x.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[y.elem],
            &[
                Arg::Buf(&w.weight),
                Arg::Buf(&w.scales),
                Arg::Buf(&w.biases),
                Arg::Buf(x),
                Arg::scalar_u32(w.out_features),
                Arg::scalar_u32(w.in_features),
            ],
            &[y],
            [gx, 1, 1],
            [128, 1, 1],
        )
    }

    pub fn q8_g64_matmul(
        &self,
        batch: &mut B::Batch,
        w: &QAffineWeight<B>,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<()> {
        let (m_tile, grp): (u32, u32) = if rows > 32 { (64, 256) } else { (32, 128) };
        let gx = w.out_features.div_ceil(32) * grp;
        let gy = rows.div_ceil(m_tile);
        self.run_k(
            batch,
            &K_Q8_G64_MATMUL,
            &[
                ("InT", TemplateValue::Type(x.elem)),
                ("OutT", TemplateValue::Type(y.elem)),
                ("M_TILE", TemplateValue::Int(m_tile as i32)),
            ],
            &[
                (Elem::U32, false),
                (w.scales.elem, false),
                (w.biases.elem, false),
                (x.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[y.elem],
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
            [gx, gy, 1],
            [grp, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_k(
        &self,
        batch: &mut B::Batch,
        k: &Kdef,
        templates: &[(&'static str, TemplateValue)],
        ins: &[(Elem, bool)],
        outs: &[Elem],
        args: &[Arg<'_, B>],
        out_views: &[&View<B>],
        grid: [u32; 3],
        group: [u32; 3],
    ) -> Result<()> {
        let p = self
            .pipes
            .pipe(k.name, None, || k.def(), templates, ins, outs)?;
        self.pipes
            .launch(batch, k.name, &p, args, out_views, grid, group)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        w_f32: &View<B>,
        rows: u32,
        dim: u32,
        eps: f32,
        out: &View<B>,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_RMS_NORM,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (x.elem, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
            &[
                Arg::Buf(x),
                Arg::Buf(w_f32),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
                Arg::scalar_f32(eps),
            ],
            &[out],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dn_conv_silu(
        &self,
        batch: &mut B::Batch,
        qkv_raw: &View<B>,
        conv_w: &View<B>,
        conv_state: &View<B>,
        qkv_act: &View<B>,
        rows: u32,
        conv_dim: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DN_CONV_SILU,
            &[],
            &[
                (qkv_raw.elem, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32, Elem::F32],
            &[
                Arg::Buf(qkv_raw),
                Arg::Buf(conv_w),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(conv_dim),
            ],
            &[conv_state, qkv_act],
            [conv_dim, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dn_recurrence(
        &self,
        batch: &mut B::Batch,
        qkv_act: &View<B>,
        a_in: &View<B>,
        b_in: &View<B>,
        a_log: &View<B>,
        dt_bias: &View<B>,
        state_s: &View<B>,
        y_out: &View<B>,
        rows: u32,
        k_heads: u32,
        v_heads: u32,
        conv_dim: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DN_RECURRENCE,
            &[],
            &[
                (Elem::F32, false),
                (a_in.elem, false),
                (b_in.elem, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32, Elem::F32],
            &[
                Arg::Buf(qkv_act),
                Arg::Buf(a_in),
                Arg::Buf(b_in),
                Arg::Buf(a_log),
                Arg::Buf(dt_bias),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(k_heads),
                Arg::scalar_u32(v_heads),
                Arg::scalar_u32(conv_dim),
            ],
            &[state_s, y_out],
            [4 * 256, v_heads, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dn_norm_gate(
        &self,
        batch: &mut B::Batch,
        y_in: &View<B>,
        z_in: &View<B>,
        norm_w: &View<B>,
        out: &View<B>,
        rows: u32,
        v_heads: u32,
        v_dim: u32,
        eps: f32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DN_NORM_GATE,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (Elem::F32, false),
                (z_in.elem, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
            &[
                Arg::Buf(y_in),
                Arg::Buf(z_in),
                Arg::Buf(norm_w),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(v_heads),
                Arg::scalar_u32(v_dim),
                Arg::scalar_f32(eps),
            ],
            &[out],
            [v_heads * 128, rows, 1],
            [128, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bb_qk_rope_kv(
        &self,
        batch: &mut B::Batch,
        q_gate: &View<B>,
        k_in: &View<B>,
        v_in: &View<B>,
        q_norm_w: &View<B>,
        k_norm_w: &View<B>,
        q_out: &View<B>,
        gate_out: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        pos_offset: u32,
        rows: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        eps: f32,
        rope_theta: f32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_BB_QK_ROPE_KV,
            &[("KvT", TemplateValue::Type(k_cache.elem))],
            &[
                (q_gate.elem, false),
                (k_in.elem, false),
                (v_in.elem, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[Elem::F32, gate_out.elem, k_cache.elem, v_cache.elem],
            &[
                Arg::Buf(q_gate),
                Arg::Buf(k_in),
                Arg::Buf(v_in),
                Arg::Buf(q_norm_w),
                Arg::Buf(k_norm_w),
                Arg::scalar_u32(pos_offset),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(n_q_heads),
                Arg::scalar_u32(n_kv_heads),
                Arg::scalar_u32(head_dim),
                Arg::scalar_u32(rotary_dim),
                Arg::scalar_f32(eps),
                Arg::scalar_f32(rope_theta),
            ],
            &[q_out, gate_out, k_cache, v_cache],
            [(n_q_heads + n_kv_heads) * 256, rows, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tw_qk_rope_kv(
        &self,
        batch: &mut B::Batch,
        wqkv: &View<B>,
        q_norm_w: &View<B>,
        k_norm_w: &View<B>,
        q_out: &View<B>,
        gate_out: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        pos_offset: u32,
        rows: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        eps: f32,
        rope_theta: f32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_TW_QK_ROPE_KV,
            &[("KvT", TemplateValue::Type(k_cache.elem))],
            &[
                (wqkv.elem, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[Elem::F32, gate_out.elem, k_cache.elem, v_cache.elem],
            &[
                Arg::Buf(wqkv),
                Arg::Buf(q_norm_w),
                Arg::Buf(k_norm_w),
                Arg::scalar_u32(pos_offset),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(n_q_heads),
                Arg::scalar_u32(n_kv_heads),
                Arg::scalar_u32(head_dim),
                Arg::scalar_u32(rotary_dim),
                Arg::scalar_f32(eps),
                Arg::scalar_f32(rope_theta),
            ],
            &[q_out, gate_out, k_cache, v_cache],
            [(n_q_heads + n_kv_heads) * 256, rows, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_gate(
        &self,
        batch: &mut B::Batch,
        q_in: &View<B>,
        gate_in: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        out: &View<B>,
        pos_offset: u32,
        rows: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let scale = (head_dim as f32).sqrt().recip();
        self.run_k(
            batch,
            &K_GQA_ATTN_GATE,
            &[
                ("KvT", TemplateValue::Type(k_cache.elem)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F32, false),
                (gate_in.elem, false),
                (k_cache.elem, false),
                (v_cache.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
            &[
                Arg::Buf(q_in),
                Arg::Buf(gate_in),
                Arg::Buf(k_cache),
                Arg::Buf(v_cache),
                Arg::scalar_u32(pos_offset),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(n_q_heads),
                Arg::scalar_u32(n_kv_heads),
                Arg::scalar_u32(head_dim),
                Arg::scalar_f32(scale),
            ],
            &[out],
            [n_q_heads * 256, rows, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk(
        &self,
        batch: &mut B::Batch,
        logits: &View<B>,
        out_ids: &View<B>,
        out_weights: &View<B>,
        rows: u32,
        num_experts: u32,
        top_k: u32,
        norm_topk: bool,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_MOE_TOPK,
            &[],
            &[
                (logits.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::U32, Elem::F32],
            &[
                Arg::Buf(logits),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(num_experts),
                Arg::scalar_u32(top_k),
                Arg::scalar_u32(u32::from(norm_topk)),
            ],
            &[out_ids, out_weights],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }

    pub fn swiglu_2in(
        &self,
        batch: &mut B::Batch,
        gate_in: &View<B>,
        up_in: &View<B>,
        out: &View<B>,
        n_elems: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_SWIGLU_2IN,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (gate_in.elem, false),
                (up_in.elem, false),
                (Elem::U32, true),
            ],
            &[out.elem],
            &[Arg::Buf(gate_in), Arg::Buf(up_in), Arg::scalar_u32(n_elems)],
            &[out],
            [n_elems, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine(
        &self,
        batch: &mut B::Batch,
        residual: &View<B>,
        shared_out: &View<B>,
        shared_gate: &View<B>,
        routed_out: &View<B>,
        expert_weights: &View<B>,
        out: &View<B>,
        rows: u32,
        dim: u32,
        top_k: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_MOE_COMBINE,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (residual.elem, false),
                (shared_out.elem, false),
                (shared_gate.elem, false),
                (routed_out.elem, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
            &[
                Arg::Buf(residual),
                Arg::Buf(shared_out),
                Arg::Buf(shared_gate),
                Arg::Buf(routed_out),
                Arg::Buf(expert_weights),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
                Arg::scalar_u32(top_k),
            ],
            &[out],
            [dim, rows, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tower_eh_cat(
        &self,
        batch: &mut B::Batch,
        e_in: &View<B>,
        h_in: &View<B>,
        enorm_w: &View<B>,
        hnorm_w: &View<B>,
        out: &View<B>,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_TOWER_EH_CAT,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (e_in.elem, false),
                (h_in.elem, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
            &[
                Arg::Buf(e_in),
                Arg::Buf(h_in),
                Arg::Buf(enorm_w),
                Arg::Buf(hnorm_w),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
                Arg::scalar_f32(eps),
            ],
            &[out],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }

    pub fn add_res(
        &self,
        batch: &mut B::Batch,
        a: &View<B>,
        b: &View<B>,
        out: &View<B>,
        n_elems: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_ADD_RES,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[(a.elem, false), (b.elem, false), (Elem::U32, true)],
            &[out.elem],
            &[Arg::Buf(a), Arg::Buf(b), Arg::scalar_u32(n_elems)],
            &[out],
            [n_elems, 1, 1],
            [256, 1, 1],
        )
    }

    // --- Fish S1 DAC Metal launchers ---

    pub fn dac_snake1d(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        alpha: &View<B>,
        out: &View<B>,
        channels: u32,
        t_len: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DAC_SNAKE1D,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
            &[
                Arg::Buf(x),
                Arg::Buf(alpha),
                Arg::scalar_u32(channels),
                Arg::scalar_u32(t_len),
            ],
            &[out],
            [t_len, channels, 1],
            [64, 4, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dac_conv1d(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        hist: &View<B>,
        weight: &View<B>,
        bias: &View<B>,
        out: &View<B>,
        c_in: u32,
        c_out: u32,
        in_len: u32,
        hist_len: u32,
        out_len: u32,
        k_size: u32,
        stride: u32,
        dilation: u32,
        groups: u32,
        pad_left: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DAC_CONV1D,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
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
            &[Elem::F32],
            &[
                Arg::Buf(x),
                Arg::Buf(hist),
                Arg::Buf(weight),
                Arg::Buf(bias),
                Arg::scalar_u32(c_in),
                Arg::scalar_u32(c_out),
                Arg::scalar_u32(in_len),
                Arg::scalar_u32(hist_len),
                Arg::scalar_u32(out_len),
                Arg::scalar_u32(k_size),
                Arg::scalar_u32(stride),
                Arg::scalar_u32(dilation),
                Arg::scalar_u32(groups),
                Arg::scalar_u32(pad_left),
            ],
            &[out],
            [out_len, c_out, 1],
            [64, 4, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dac_conv_transpose1d(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        weight: &View<B>,
        bias: &View<B>,
        out: &View<B>,
        c_in: u32,
        c_out: u32,
        in_len: u32,
        out_len: u32,
        k_size: u32,
        stride: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DAC_CONV_TRANSPOSE1D,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
            &[
                Arg::Buf(x),
                Arg::Buf(weight),
                Arg::Buf(bias),
                Arg::scalar_u32(c_in),
                Arg::scalar_u32(c_out),
                Arg::scalar_u32(in_len),
                Arg::scalar_u32(out_len),
                Arg::scalar_u32(k_size),
                Arg::scalar_u32(stride),
            ],
            &[out],
            [out_len, c_out, 1],
            [64, 4, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dac_update_hist(
        &self,
        batch: &mut B::Batch,
        hist: &View<B>,
        x: &View<B>,
        hist_next: &View<B>,
        channels: u32,
        hist_len: u32,
        in_len: u32,
    ) -> Result<()> {
        if hist_len == 0 {
            return Ok(());
        }
        self.run_k(
            batch,
            &K_DAC_UPDATE_HIST,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
            &[
                Arg::Buf(hist),
                Arg::Buf(x),
                Arg::scalar_u32(channels),
                Arg::scalar_u32(hist_len),
                Arg::scalar_u32(in_len),
            ],
            &[hist_next],
            [hist_len, channels, 1],
            [32, 8, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dac_overlap_step(
        &self,
        batch: &mut B::Batch,
        full: &View<B>,
        prev_ov: &View<B>,
        bias: &View<B>,
        y_out: &View<B>,
        next_ov: &View<B>,
        channels: u32,
        out_len: u32,
        ov_len: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DAC_OVERLAP_STEP,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32, Elem::F32],
            &[
                Arg::Buf(full),
                Arg::Buf(prev_ov),
                Arg::Buf(bias),
                Arg::scalar_u32(channels),
                Arg::scalar_u32(out_len),
                Arg::scalar_u32(ov_len),
            ],
            &[y_out, next_ov],
            [out_len + ov_len, channels, 1],
            [64, 4, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dac_append_kv(
        &self,
        batch: &mut B::Batch,
        qkv: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        dim: u32,
        t_new: u32,
        t_cached: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DAC_APPEND_KV,
            &[],
            &[
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32, Elem::F32],
            &[
                Arg::Buf(qkv),
                Arg::scalar_u32(dim),
                Arg::scalar_u32(t_new),
                Arg::scalar_u32(t_cached),
            ],
            &[k_cache, v_cache],
            [dim, t_new, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dac_win_attn(
        &self,
        batch: &mut B::Batch,
        qkv: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        freqs_cis: &View<B>,
        out: &View<B>,
        n_heads: u32,
        t_new: u32,
        t_cached: u32,
        window_size: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DAC_WIN_ATTN,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
            &[
                Arg::Buf(qkv),
                Arg::Buf(k_cache),
                Arg::Buf(v_cache),
                Arg::Buf(freqs_cis),
                Arg::scalar_u32(n_heads),
                Arg::scalar_u32(t_new),
                Arg::scalar_u32(t_cached),
                Arg::scalar_u32(window_size),
            ],
            &[out],
            [n_heads * 32, t_new, 1],
            [32, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layer_scale_add(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        y: &View<B>,
        gamma: &View<B>,
        out: &View<B>,
        rows: u32,
        dim: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_LAYER_SCALE_ADD,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
            &[
                Arg::Buf(x),
                Arg::Buf(y),
                Arg::Buf(gamma),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
            ],
            &[out],
            [dim, rows, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bias_layer_scale_add(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        y: &View<B>,
        bias: &View<B>,
        gamma: &View<B>,
        out: &View<B>,
        rows: u32,
        dim: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_BIAS_LAYER_SCALE_ADD,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
            &[
                Arg::Buf(x),
                Arg::Buf(y),
                Arg::Buf(bias),
                Arg::Buf(gamma),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
            ],
            &[out],
            [dim, rows, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        w: &View<B>,
        b: &View<B>,
        out: &View<B>,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_LAYERNORM,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[Elem::F32],
            &[
                Arg::Buf(x),
                Arg::Buf(w),
                Arg::Buf(b),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
                Arg::scalar_f32(eps),
            ],
            &[out],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }

    pub fn bias_gelu(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        bias: &View<B>,
        out: &View<B>,
        rows: u32,
        dim: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_BIAS_GELU,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
            &[
                Arg::Buf(x),
                Arg::Buf(bias),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
            ],
            &[out],
            [dim, rows, 1],
            [256, 1, 1],
        )
    }

    pub fn transpose_2d(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        out: &View<B>,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_TRANSPOSE_2D,
            &[],
            &[(Elem::F32, false), (Elem::U32, true), (Elem::U32, true)],
            &[Elem::F32],
            &[Arg::Buf(x), Arg::scalar_u32(rows), Arg::scalar_u32(cols)],
            &[out],
            [cols, rows, 1],
            [32, 8, 1],
        )
    }

    pub fn tanh_f32(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        out: &View<B>,
        n_elems: u32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_TANH,
            &[],
            &[(Elem::F32, false), (Elem::U32, true)],
            &[Elem::F32],
            &[Arg::Buf(x), Arg::scalar_u32(n_elems)],
            &[out],
            [n_elems, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dac_conv1d_tiled(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        hist: &View<B>,
        weight: &View<B>,
        bias: &View<B>,
        out: &View<B>,
        c_in: u32,
        c_out: u32,
        in_len: u32,
        hist_len: u32,
        out_len: u32,
        k_size: u32,
        stride: u32,
        dilation: u32,
        pad_left: u32,
    ) -> Result<()> {
        let gx = out_len.div_ceil(64) * 128;
        let gy = c_out.div_ceil(32);
        self.run_k(
            batch,
            &K_DAC_CONV1D_TILED,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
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
            &[Elem::F32],
            &[
                Arg::Buf(x),
                Arg::Buf(hist),
                Arg::Buf(weight),
                Arg::Buf(bias),
                Arg::scalar_u32(c_in),
                Arg::scalar_u32(c_out),
                Arg::scalar_u32(in_len),
                Arg::scalar_u32(hist_len),
                Arg::scalar_u32(out_len),
                Arg::scalar_u32(k_size),
                Arg::scalar_u32(stride),
                Arg::scalar_u32(dilation),
                Arg::scalar_u32(pad_left),
            ],
            &[out],
            [gx, gy, 1],
            [128, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dac_conv_transpose1d_poly(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        weight: &View<B>,
        bias: &View<B>,
        out: &View<B>,
        c_in: u32,
        c_out: u32,
        in_len: u32,
        out_len: u32,
        stride: u32,
        max_taps: u32,
    ) -> Result<()> {
        let q_len = out_len.div_ceil(stride);
        let gx = q_len.div_ceil(64) * 128;
        let gy = c_out.div_ceil(32);
        self.run_k(
            batch,
            &K_DAC_CONV_TRANSPOSE1D_POLY,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
            &[
                Arg::Buf(x),
                Arg::Buf(weight),
                Arg::Buf(bias),
                Arg::scalar_u32(c_in),
                Arg::scalar_u32(c_out),
                Arg::scalar_u32(in_len),
                Arg::scalar_u32(out_len),
                Arg::scalar_u32(stride),
                Arg::scalar_u32(max_taps),
            ],
            &[out],
            [gx, gy, stride],
            [128, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tower_sample_and_embed(
        &self,
        batch: &mut B::Batch,
        logits: &View<B>,
        emb_table: &View<B>,
        codes_out: &View<B>,
        e_next: &View<B>,
        vocab_size: u32,
        dim: u32,
        step_idx: u32,
        greedy: bool,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        rand_u: f32,
        is_sem: bool,
        write_embed: bool,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_TOWER_SAMPLE_AND_EMBED,
            &[("EmbOutT", TemplateValue::Type(e_next.elem))],
            &[
                (logits.elem, false),
                (emb_table.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::U32, e_next.elem],
            &[
                Arg::Buf(logits),
                Arg::Buf(emb_table),
                Arg::scalar_u32(vocab_size),
                Arg::scalar_u32(dim),
                Arg::scalar_u32(step_idx),
                Arg::scalar_u32(u32::from(greedy)),
                Arg::scalar_f32(temperature),
                Arg::scalar_u32(top_k),
                Arg::scalar_f32(top_p),
                Arg::scalar_f32(rand_u),
                Arg::scalar_u32(u32::from(is_sem)),
                Arg::scalar_u32(u32::from(write_embed)),
            ],
            &[codes_out, e_next],
            [256, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rms_norm(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        y: &View<B>,
        w_f32: &View<B>,
        rows: u32,
        dim: u32,
        eps: f32,
        res_out: &View<B>,
        norm_out: &View<B>,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_ADD_RMS_NORM,
            &[("OutT", TemplateValue::Type(res_out.elem))],
            &[
                (x.elem, false),
                (y.elem, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[res_out.elem, norm_out.elem],
            &[
                Arg::Buf(x),
                Arg::Buf(y),
                Arg::Buf(w_f32),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
                Arg::scalar_f32(eps),
            ],
            &[res_out, norm_out],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rms_norm_only(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        y: &View<B>,
        w_f32: &View<B>,
        rows: u32,
        dim: u32,
        eps: f32,
        norm_out: &View<B>,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_ADD_RMS_NORM_ONLY,
            &[("OutT", TemplateValue::Type(norm_out.elem))],
            &[
                (x.elem, false),
                (y.elem, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[norm_out.elem],
            &[
                Arg::Buf(x),
                Arg::Buf(y),
                Arg::Buf(w_f32),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
                Arg::scalar_f32(eps),
            ],
            &[norm_out],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }

    /// Fused `silu(w_gate * x) * (w_up * x)` — dispatches single-kernel `q8_g64_matvec_swiglu`
    /// for `rows == 1` Q8 G64 weights, otherwise runs `linear` + `linear` + `swiglu_2in`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_swiglu(
        &self,
        batch: &mut B::Batch,
        w_gate: &Drama3Linear<B>,
        w_up: &Drama3Linear<B>,
        x: &View<B>,
        rows: u32,
        inter: u32,
        y: &View<B>,
    ) -> Result<()> {
        if rows == 1
            && let (Drama3Linear::QAffine(qg), Drama3Linear::QAffine(qu)) = (w_gate, w_up)
            && qg.bits == QAffineBits::B8
            && qu.bits == QAffineBits::B8
            && qg.group_size == QAffineGroup::G64
            && qu.group_size == QAffineGroup::G64
            && qg.in_features.is_multiple_of(64)
            && qg.in_features == qu.in_features
            && qg.out_features == qu.out_features
            && qg.weight.offset.is_multiple_of(8)
            && qu.weight.offset.is_multiple_of(8)
            && x.offset.is_multiple_of(8)
        {
            let to: i32 = if qg.out_features < 128 { 1 } else { 2 };
            let gx = qg.out_features.div_ceil(to as u32) * 32;
            return self.run_k(
                batch,
                &K_Q8_G64_MATVEC_SWIGLU,
                &[
                    ("InT", TemplateValue::Type(x.elem)),
                    ("OutT", TemplateValue::Type(y.elem)),
                    ("TO", TemplateValue::Int(to)),
                ],
                &[
                    (Elem::U32, false),
                    (qg.scales.elem, false),
                    (qg.biases.elem, false),
                    (Elem::U32, false),
                    (qu.scales.elem, false),
                    (qu.biases.elem, false),
                    (x.elem, false),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                &[y.elem],
                &[
                    Arg::Buf(&qg.weight),
                    Arg::Buf(&qg.scales),
                    Arg::Buf(&qg.biases),
                    Arg::Buf(&qu.weight),
                    Arg::Buf(&qu.scales),
                    Arg::Buf(&qu.biases),
                    Arg::Buf(x),
                    Arg::scalar_u32(qg.out_features),
                    Arg::scalar_u32(qg.in_features),
                ],
                &[y],
                [gx, 1, 1],
                [128, 1, 1],
            );
        }
        let g_out = self.lease(batch, Elem::BF16, u64::from(rows) * u64::from(inter))?;
        let u_out = self.lease(batch, Elem::BF16, u64::from(rows) * u64::from(inter))?;
        self.linear(batch, w_gate, x, rows, &g_out)?;
        self.linear(batch, w_up, x, rows, &u_out)?;
        self.swiglu_2in(batch, &g_out, &u_out, y, rows * inter)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dn_fused_step(
        &self,
        batch: &mut B::Batch,
        qkv_raw: &View<B>,
        z_in: &View<B>,
        a_in: &View<B>,
        b_in: &View<B>,
        conv_w: &View<B>,
        conv_in: &View<B>,
        a_log: &View<B>,
        dt_bias: &View<B>,
        norm_w: &View<B>,
        conv_out: &View<B>,
        state_s: &View<B>,
        y_gated: &View<B>,
        k_heads: u32,
        v_heads: u32,
        conv_dim: u32,
        eps: f32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_DN_FUSED_STEP,
            &[("OutT", TemplateValue::Type(y_gated.elem))],
            &[
                (qkv_raw.elem, false),
                (z_in.elem, false),
                (a_in.elem, false),
                (b_in.elem, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[Elem::F32, Elem::F32, y_gated.elem],
            &[
                Arg::Buf(qkv_raw),
                Arg::Buf(z_in),
                Arg::Buf(a_in),
                Arg::Buf(b_in),
                Arg::Buf(conv_w),
                Arg::Buf(conv_in),
                Arg::Buf(a_log),
                Arg::Buf(dt_bias),
                Arg::Buf(norm_w),
                Arg::scalar_u32(k_heads),
                Arg::scalar_u32(v_heads),
                Arg::scalar_u32(conv_dim),
                Arg::scalar_f32(eps),
            ],
            &[conv_out, state_s, y_gated],
            [v_heads * 256, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tw_rope_gqa_decode(
        &self,
        batch: &mut B::Batch,
        wqkv: &View<B>,
        q_norm_w: &View<B>,
        k_norm_w: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        out: &View<B>,
        pos_offset: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        rotary_dim: u32,
        eps: f32,
        rope_theta: f32,
    ) -> Result<()> {
        let scale = (256.0f32).sqrt().recip();
        self.run_k(
            batch,
            &K_TW_ROPE_GQA_DECODE,
            &[
                ("KvT", TemplateValue::Type(k_cache.elem)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (wqkv.elem, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[k_cache.elem, v_cache.elem, out.elem],
            &[
                Arg::Buf(wqkv),
                Arg::Buf(q_norm_w),
                Arg::Buf(k_norm_w),
                Arg::scalar_u32(pos_offset),
                Arg::scalar_u32(n_q_heads),
                Arg::scalar_u32(n_kv_heads),
                Arg::scalar_u32(rotary_dim),
                Arg::scalar_f32(eps),
                Arg::scalar_f32(rope_theta),
                Arg::scalar_f32(scale),
            ],
            &[k_cache, v_cache, out],
            [n_q_heads * 256, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bb_rope_gqa_decode(
        &self,
        batch: &mut B::Batch,
        q_gate: &View<B>,
        k_in: &View<B>,
        v_in: &View<B>,
        q_norm_w: &View<B>,
        k_norm_w: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        out: &View<B>,
        pos_offset: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        rotary_dim: u32,
        eps: f32,
        rope_theta: f32,
    ) -> Result<()> {
        let scale = (256.0f32).sqrt().recip();
        self.run_k(
            batch,
            &K_BB_ROPE_GQA_DECODE,
            &[
                ("KvT", TemplateValue::Type(k_cache.elem)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (q_gate.elem, false),
                (k_in.elem, false),
                (v_in.elem, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[k_cache.elem, v_cache.elem, out.elem],
            &[
                Arg::Buf(q_gate),
                Arg::Buf(k_in),
                Arg::Buf(v_in),
                Arg::Buf(q_norm_w),
                Arg::Buf(k_norm_w),
                Arg::scalar_u32(pos_offset),
                Arg::scalar_u32(n_q_heads),
                Arg::scalar_u32(n_kv_heads),
                Arg::scalar_u32(rotary_dim),
                Arg::scalar_f32(eps),
                Arg::scalar_f32(rope_theta),
                Arg::scalar_f32(scale),
            ],
            &[k_cache, v_cache, out],
            [n_q_heads * 256, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_rms_norm(
        &self,
        batch: &mut B::Batch,
        x_mid: &View<B>,
        sh_out: &View<B>,
        sh_gate: &View<B>,
        routed_out: &View<B>,
        exp_ws: &View<B>,
        norm_w: &View<B>,
        res_out: &View<B>,
        norm_out: &View<B>,
        rows: u32,
        dim: u32,
        top_k: u32,
        eps: f32,
    ) -> Result<()> {
        self.run_k(
            batch,
            &K_MOE_COMBINE_RMS_NORM,
            &[("OutT", TemplateValue::Type(res_out.elem))],
            &[
                (x_mid.elem, false),
                (sh_out.elem, false),
                (Elem::F32, false),
                (routed_out.elem, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[res_out.elem, norm_out.elem],
            &[
                Arg::Buf(x_mid),
                Arg::Buf(sh_out),
                Arg::Buf(sh_gate),
                Arg::Buf(routed_out),
                Arg::Buf(exp_ws),
                Arg::Buf(norm_w),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(dim),
                Arg::scalar_u32(top_k),
                Arg::scalar_f32(eps),
            ],
            &[res_out, norm_out],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }
}

/// Decodes a float tensor entry (`F32`, `BF16`, `F16`) from `shard` into host `Vec<f32>`.
pub fn read_entry_f32(shard: &Shard, entry: &TensorEntry) -> Result<(Vec<f32>, Vec<usize>)> {
    let bytes = shard.bytes(entry);
    let shape: Vec<usize> = entry.shape.iter().map(|&d| d as usize).collect();
    let elems: usize = shape.iter().product();
    let mut out = Vec::with_capacity(elems);
    match entry.dtype {
        Some(Dtype::F32) => {
            for &c in bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(c));
            }
        }
        Some(Dtype::BF16) => {
            for &c in bytes.as_chunks::<2>().0 {
                out.push(bf16::from_bits(u16::from_le_bytes(c)).to_f32());
            }
        }
        Some(Dtype::F16) => {
            for &c in bytes.as_chunks::<2>().0 {
                out.push(half::f16::from_bits(u16::from_le_bytes(c)).to_f32());
            }
        }
        other => {
            return Err(Drama3Error::Admit(format!(
                "tensor `{}` expected float dtype, got {other:?}",
                entry.name
            )));
        }
    }
    Ok((out, shape))
}

/// Looks up a tensor entry by `TensorLoc` in `O(1)`.
pub fn shard_entry<'a>(shards: &'a [Shard], loc: &TensorLoc) -> (&'a Shard, &'a TensorEntry) {
    let shard = &shards[loc.shard_idx];
    (shard, &shard.tensors()[loc.tensor_idx])
}

/// Loads a `Drama3Linear` (either MLX 8-bit g64 affine or BF16 dense `PlainWeight`) from open shards.
pub fn load_linear_from_shards<B: Backend>(
    gpu: &Drama3Gpu<B>,
    shards: &[Shard],
    tensor_map: &BTreeMap<String, TensorLoc>,
    prefix: &str,
    out_features: usize,
    in_features: usize,
) -> Result<Drama3Linear<B>> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scales");
    let b_name = format!("{prefix}.biases");
    if let (Some(wl), Some(sl), Some(bl)) = (
        tensor_map.get(&w_name),
        tensor_map.get(&s_name),
        tensor_map.get(&b_name),
    ) {
        let (ws, w_entry) = shard_entry(shards, wl);
        let (ss, s_entry) = shard_entry(shards, sl);
        let (bs, b_entry) = shard_entry(shards, bl);

        let n_groups = sl.shape[1];
        let gs = QAffineGroup::from_group_size((in_features / n_groups) as u32)
            .ok_or_else(|| Drama3Error::Admit(format!("bad group_size for `{prefix}`")))?;
        let pw = wl.shape[1] as u32;
        let bits = QAffineBits::ALL
            .into_iter()
            .find(|b| b.packed_words(in_features as u32) == pw)
            .ok_or_else(|| Drama3Error::Admit(format!("bad packed_words for `{prefix}`")))?;
        let param_elem = match sl.dtype {
            Dtype::BF16 => Elem::BF16,
            Dtype::F32 => Elem::F32,
            other => {
                return Err(Drama3Error::Admit(format!(
                    "`{s_name}` unsupported elem {other:?}"
                )));
            }
        };

        let weight = gpu.upload_raw(Elem::U32, wl.shape.iter().product(), ws.bytes(w_entry))?;
        let scales = gpu.upload_raw(param_elem, sl.shape.iter().product(), ss.bytes(s_entry))?;
        let biases = gpu.upload_raw(param_elem, bl.shape.iter().product(), bs.bytes(b_entry))?;
        let qw = QAffineWeight {
            weight,
            scales,
            biases,
            out_features: out_features as u32,
            in_features: in_features as u32,
            bits,
            group_size: gs,
        };
        qw.check()?;
        Ok(Drama3Linear::QAffine(qw))
    } else {
        let wl = tensor_map
            .get(&w_name)
            .ok_or_else(|| Drama3Error::Admit(format!("missing `{w_name}`")))?;
        let (ws, w_entry) = shard_entry(shards, wl);
        let weight = if wl.dtype == Dtype::BF16 {
            gpu.upload_raw(Elem::BF16, wl.shape.iter().product(), ws.bytes(w_entry))?
        } else {
            let (vals, _) = read_entry_f32(ws, w_entry)?;
            let bf: Vec<bf16> = vals.into_iter().map(bf16::from_f32).collect();
            gpu.upload_bf16(&bf)?
        };
        let pw = PlainWeight {
            w: weight,
            groups: 1,
            out_features: out_features as u32,
            in_features: in_features as u32,
        };
        pw.check()?;
        Ok(Drama3Linear::Dense(pw))
    }
}

/// Uploads a float tensor from the shard map as `Elem::F32`.
pub fn load_f32_from_shards<B: Backend>(
    gpu: &Drama3Gpu<B>,
    shards: &[Shard],
    tensor_map: &BTreeMap<String, TensorLoc>,
    name: &str,
) -> Result<View<B>> {
    let loc = tensor_map
        .get(name)
        .ok_or_else(|| Drama3Error::Admit(format!("missing `{name}`")))?;
    let (shard, entry) = shard_entry(shards, loc);
    let (vals, _) = read_entry_f32(shard, entry)?;
    gpu.upload_f32(&vals)
}

/// Uploads a float tensor from the shard map as `Elem::BF16`.
pub fn load_bf16_from_shards<B: Backend>(
    gpu: &Drama3Gpu<B>,
    shards: &[Shard],
    tensor_map: &BTreeMap<String, TensorLoc>,
    name: &str,
) -> Result<View<B>> {
    let loc = tensor_map
        .get(name)
        .ok_or_else(|| Drama3Error::Admit(format!("missing `{name}`")))?;
    let (shard, entry) = shard_entry(shards, loc);
    if loc.dtype == Dtype::BF16 {
        return gpu.upload_raw(Elem::BF16, loc.shape.iter().product(), shard.bytes(entry));
    }
    let (vals, _) = read_entry_f32(shard, entry)?;
    let mut raw = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        raw.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    gpu.upload_raw(Elem::BF16, loc.shape.iter().product(), &raw)
}
