//! GPU Qwen Sparse Attention — QSA (`msl/qwen4_qsa.metal`), supporting BOTH `KvDtype::Fp16` and
//! `KvDtype::Q8` KV caches, fast-path dense causal GQA for `L <= indexer_budget`, and sparse
//! compressed MQA indexer gather-attention for `L > indexer_budget` up to `1M` context.

use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, Elem, View};

use crate::bill::KvDtype;
use crate::config::TextConfig;
use crate::error::Result;
use crate::gpu::{K, Kit, count, int, ty};
use crate::gpu_weights::{GpuLinear, GpuPackLoader};
use crate::qsa_indexer::{QsaIndexerState, QsaIndexerWeights, SparseSelection};
use crate::vision::rope::mrope_axis_map;

const QSA_MSL: &str = include_str!("../msl/qwen4_qsa.metal");

const QSA_Q_SPLIT_NORM_ROPE: K = K {
    name: "qwen4_qsa_q_split_norm_rope",
    header: "#define QWEN4_QSA_Q_SPLIT_NORM_ROPE 1\n",
    body: QSA_MSL,
    inputs: &[
        "qg",
        "q_norm",
        "inv_freq",
        "rows",
        "num_q_heads",
        "head_dim",
        "rotary_dim",
        "pos0",
        "eps",
    ],
    outputs: &["q_out", "gate_out"],
};

const QSA_Q_SPLIT_NORM_MROPE: K = K {
    name: "qwen4_qsa_q_split_norm_mrope",
    header: "#define QWEN4_QSA_Q_SPLIT_NORM_MROPE 1\n",
    body: QSA_MSL,
    inputs: &[
        "qg",
        "q_norm",
        "inv_freq",
        "pos3d",
        "mrope_axis",
        "rows",
        "num_q_heads",
        "head_dim",
        "rotary_dim",
        "eps",
    ],
    outputs: &["q_out", "gate_out"],
};

const QSA_KV_PUT_F16: K = K {
    name: "qwen4_qsa_kv_put_f16",
    header: "#define QWEN4_QSA_KV_PUT_F16 1\n",
    body: QSA_MSL,
    inputs: &[
        "k_raw",
        "v_raw",
        "k_norm",
        "inv_freq",
        "rows",
        "num_kv_heads",
        "head_dim",
        "rotary_dim",
        "pos0",
        "rope_pos0",
        "eps",
    ],
    outputs: &["k_cache", "v_cache"],
};

const QSA_KV_PUT_F16_MROPE: K = K {
    name: "qwen4_qsa_kv_put_f16_mrope",
    header: "#define QWEN4_QSA_KV_PUT_F16_MROPE 1\n",
    body: QSA_MSL,
    inputs: &[
        "k_raw",
        "v_raw",
        "k_norm",
        "inv_freq",
        "pos3d",
        "mrope_axis",
        "rows",
        "num_kv_heads",
        "head_dim",
        "rotary_dim",
        "pos0",
        "eps",
    ],
    outputs: &["k_cache", "v_cache"],
};

const QSA_KV_PUT_Q8: K = K {
    name: "qwen4_qsa_kv_put_q8",
    header: "#define QWEN4_QSA_KV_PUT_Q8 1\n",
    body: QSA_MSL,
    inputs: &[
        "k_raw",
        "v_raw",
        "k_norm",
        "inv_freq",
        "rows",
        "num_kv_heads",
        "head_dim",
        "rotary_dim",
        "pos0",
        "rope_pos0",
        "eps",
    ],
    outputs: &["k_codes", "v_codes", "k_scales", "v_scales"],
};

const QSA_KV_PUT_Q8_MROPE: K = K {
    name: "qwen4_qsa_kv_put_q8_mrope",
    header: "#define QWEN4_QSA_KV_PUT_Q8_MROPE 1\n",
    body: QSA_MSL,
    inputs: &[
        "k_raw",
        "v_raw",
        "k_norm",
        "inv_freq",
        "pos3d",
        "mrope_axis",
        "rows",
        "num_kv_heads",
        "head_dim",
        "rotary_dim",
        "pos0",
        "eps",
    ],
    outputs: &["k_codes", "v_codes", "k_scales", "v_scales"],
};

const QSA_ATTEND_F16: K = K {
    name: "qwen4_qsa_attend_f16",
    header: "#define QWEN4_QSA_ATTEND_F16 1\n",
    body: QSA_MSL,
    inputs: &[
        "q",
        "gate",
        "k_cache",
        "v_cache",
        "rows",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "pos0",
        "scale",
    ],
    outputs: &["out"],
};

const QSA_ATTEND_Q8: K = K {
    name: "qwen4_qsa_attend_q8",
    header: "#define QWEN4_QSA_ATTEND_Q8 1\n",
    body: QSA_MSL,
    inputs: &[
        "q",
        "gate",
        "k_codes",
        "v_codes",
        "k_scales",
        "v_scales",
        "rows",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "pos0",
        "scale",
    ],
    outputs: &["out"],
};

const QSA_SPARSE_ATTEND_F16: K = K {
    name: "qwen4_qsa_sparse_attend_f16",
    header: "#define QWEN4_QSA_SPARSE_ATTEND_F16 1\n",
    body: QSA_MSL,
    inputs: &[
        "q",
        "gate",
        "k_cache",
        "v_cache",
        "selected_pos",
        "selected_counts",
        "rows",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "max_sel",
        "scale",
    ],
    outputs: &["out"],
};

const QSA_SPARSE_ATTEND_Q8: K = K {
    name: "qwen4_qsa_sparse_attend_q8",
    header: "#define QWEN4_QSA_SPARSE_ATTEND_Q8 1\n",
    body: QSA_MSL,
    inputs: &[
        "q",
        "gate",
        "k_codes",
        "v_codes",
        "k_scales",
        "v_scales",
        "selected_pos",
        "selected_counts",
        "rows",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "max_sel",
        "scale",
    ],
    outputs: &["out"],
};

/// GPU weights for one QSA full-attention layer, including its compressed MQA sparse indexer.
pub(crate) struct QsaGpuWeights<B: Backend> {
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub hidden_size: u32,
    pub eps: f32,
    pub q_proj: GpuLinear<B>,
    pub k_proj: GpuLinear<B>,
    pub v_proj: GpuLinear<B>,
    pub o_proj: GpuLinear<B>,
    pub q_norm: View<B>,
    pub k_norm: View<B>,
    /// Precomputed FP32 RoPE inverse frequencies `[rotary_dim / 2]` (computed in FP64 on host).
    pub inv_freq: View<B>,
    /// Precomputed interleaved mRoPE axis map (`0=T, 1=H, 2=W`) `[rotary_dim / 2]`.
    pub mrope_axis: View<B>,
    /// Compressed MQA sparse indexer weights (`L > indexer_budget`).
    pub indexer: QsaIndexerWeights<B>,
}

/// GPU KV cache storage for one QSA full-attention layer.
pub(crate) enum QsaKvCache<B: Backend> {
    Fp16 {
        k: View<B>,
        v: View<B>,
    },
    Q8 {
        k_codes: View<B>,
        v_codes: View<B>,
        k_scales: View<B>,
        v_scales: View<B>,
    },
}

/// Per-layer mutable QSA KV + compressed MQA indexer state.
pub(crate) struct QsaGpuState<B: Backend> {
    pub kv: QsaKvCache<B>,
    pub indexer: QsaIndexerState<B>,
}

impl<B: Backend> QsaGpuWeights<B> {
    pub fn load(loader: &GpuPackLoader<'_, B>, layer_idx: usize, tc: &TextConfig) -> Result<Self> {
        let h = tc.hidden_size;
        let q_total = tc.num_attention_heads * tc.head_dim;
        let kv_total = tc.num_key_value_heads * tc.head_dim;
        let rdim = tc.rotary_dim();
        let sa = format!("layers.{layer_idx}.self_attn");

        let half_r = (rdim / 2) as usize;
        let theta_f64 = f64::from(tc.rope_theta);
        let rdim_f64 = f64::from(rdim);
        let inv_freq_vals: Vec<f32> = (0..half_r)
            .map(|j| (1.0 / theta_f64.powf((2 * j) as f64 / rdim_f64)) as f32)
            .collect();
        let axis_vals = mrope_axis_map(tc.mrope_section, half_r);
        let mrope_axis = loader.kit.upload_weights(
            Elem::U32,
            axis_vals.len() as u64,
            &host::u32_bytes(&axis_vals),
        )?;

        Ok(Self {
            num_q_heads: tc.num_attention_heads,
            num_kv_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            rotary_dim: rdim,
            hidden_size: h,
            eps: tc.rms_norm_eps,
            q_proj: loader.load_linear_2d(&format!("{sa}.q_proj"), 2 * q_total, h)?,
            k_proj: loader.load_linear_2d(&format!("{sa}.k_proj"), kv_total, h)?,
            v_proj: loader.load_linear_2d(&format!("{sa}.v_proj"), kv_total, h)?,
            o_proj: loader.load_linear_2d(&format!("{sa}.o_proj"), h, q_total)?,
            q_norm: loader
                .load_delta_norm_f32(&format!("{sa}.q_norm.weight"), tc.head_dim as usize)?,
            k_norm: loader
                .load_delta_norm_f32(&format!("{sa}.k_norm.weight"), tc.head_dim as usize)?,
            inv_freq: loader.upload_f32_vec(&inv_freq_vals)?,
            mrope_axis,
            indexer: QsaIndexerWeights::load(loader, layer_idx, tc)?,
        })
    }

    pub fn new_state(
        &self,
        kit: &Kit<B>,
        max_ctx: u32,
        kv_dtype: KvDtype,
    ) -> Result<QsaGpuState<B>> {
        let kv_elems = u64::from(max_ctx) * u64::from(self.num_kv_heads) * u64::from(self.head_dim);
        let kv = match kv_dtype {
            KvDtype::Fp16 => QsaKvCache::Fp16 {
                k: kit.alloc_state(Elem::F16, kv_elems)?,
                v: kit.alloc_state(Elem::F16, kv_elems)?,
            },
            KvDtype::Q8 => {
                let scale_elems = u64::from(max_ctx) * u64::from(self.num_kv_heads);
                QsaKvCache::Q8 {
                    k_codes: kit.alloc_state(Elem::U8, kv_elems)?,
                    v_codes: kit.alloc_state(Elem::U8, kv_elems)?,
                    k_scales: kit.alloc_state(Elem::F32, scale_elems)?,
                    v_scales: kit.alloc_state(Elem::F32, scale_elems)?,
                }
            }
        };
        let indexer = self.indexer.new_state(kit, max_ctx)?;
        Ok(QsaGpuState { kv, indexer })
    }

    /// Runs QSA forward over `rows` tokens starting at KV position `pos0` and 1D RoPE position
    /// `rope_pos0` (or explicit interleaved 3D mRoPE `pos3d_gpu [3, rows]` when present).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &mut QsaGpuState<B>,
        x: &View<B>,
        rows: u32,
        pos0: u32,
        rope_pos0: u32,
        pos3d_gpu: Option<&View<B>>,
        pos3d_host: Option<&[[u32; 3]]>,
    ) -> Result<View<B>> {
        let q_total = self.num_q_heads * self.head_dim;
        let kv_total = self.num_kv_heads * self.head_dim;

        let qg = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(2 * q_total))?;
        let k_raw = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(kv_total))?;
        let v_raw = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(kv_total))?;

        self.q_proj.forward(kit, batch, x, rows, &qg)?;
        self.k_proj.forward(kit, batch, x, rows, &k_raw)?;
        self.v_proj.forward(kit, batch, x, rows, &v_raw)?;

        // 1. Split (Q, gate), apply q_norm (1+w) and partial NeoX RoPE (1D or 3D interleaved mRoPE).
        let q = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(q_total))?;
        let gate = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(q_total))?;
        let gx_q = count("qsa_q_split", u64::from(self.num_q_heads) * 32)?;
        if let Some(p3d) = pos3d_gpu {
            QSA_Q_SPLIT_NORM_MROPE.run(
                kit,
                batch,
                &[("OutT", ty(q.elem))],
                &[
                    Arg::Buf(&qg),
                    Arg::Buf(&self.q_norm),
                    Arg::Buf(&self.inv_freq),
                    Arg::Buf(p3d),
                    Arg::Buf(&self.mrope_axis),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.num_q_heads),
                    Arg::scalar_u32(self.head_dim),
                    Arg::scalar_u32(self.rotary_dim),
                    Arg::scalar_f32(self.eps),
                ],
                &[&q, &gate],
                [gx_q, rows, 1],
                [256, 1, 1],
            )?;
        } else {
            QSA_Q_SPLIT_NORM_ROPE.run(
                kit,
                batch,
                &[("OutT", ty(q.elem))],
                &[
                    Arg::Buf(&qg),
                    Arg::Buf(&self.q_norm),
                    Arg::Buf(&self.inv_freq),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.num_q_heads),
                    Arg::scalar_u32(self.head_dim),
                    Arg::scalar_u32(self.rotary_dim),
                    Arg::scalar_u32(rope_pos0),
                    Arg::scalar_f32(self.eps),
                ],
                &[&q, &gate],
                [gx_q, rows, 1],
                [256, 1, 1],
            )?;
        }

        // 2. Apply k_norm (1+w) + partial NeoX RoPE / mRoPE and store K/V into FP16 or Q8 KV cache.
        let gx_kv = count("qsa_kv_put", u64::from(self.num_kv_heads) * 32)?;
        match (&state.kv, pos3d_gpu) {
            (QsaKvCache::Fp16 { k, v }, Some(p3d)) => {
                QSA_KV_PUT_F16_MROPE.run(
                    kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(&k_raw),
                        Arg::Buf(&v_raw),
                        Arg::Buf(&self.k_norm),
                        Arg::Buf(&self.inv_freq),
                        Arg::Buf(p3d),
                        Arg::Buf(&self.mrope_axis),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(self.rotary_dim),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_f32(self.eps),
                    ],
                    &[k, v],
                    [gx_kv, rows, 1],
                    [64, 1, 1],
                )?;
            }
            (QsaKvCache::Fp16 { k, v }, None) => {
                QSA_KV_PUT_F16.run(
                    kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(&k_raw),
                        Arg::Buf(&v_raw),
                        Arg::Buf(&self.k_norm),
                        Arg::Buf(&self.inv_freq),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(self.rotary_dim),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_u32(rope_pos0),
                        Arg::scalar_f32(self.eps),
                    ],
                    &[k, v],
                    [gx_kv, rows, 1],
                    [64, 1, 1],
                )?;
            }
            (
                QsaKvCache::Q8 {
                    k_codes,
                    v_codes,
                    k_scales,
                    v_scales,
                },
                Some(p3d),
            ) => {
                QSA_KV_PUT_Q8_MROPE.run(
                    kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(&k_raw),
                        Arg::Buf(&v_raw),
                        Arg::Buf(&self.k_norm),
                        Arg::Buf(&self.inv_freq),
                        Arg::Buf(p3d),
                        Arg::Buf(&self.mrope_axis),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(self.rotary_dim),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_f32(self.eps),
                    ],
                    &[k_codes, v_codes, k_scales, v_scales],
                    [gx_kv, rows, 1],
                    [64, 1, 1],
                )?;
            }
            (
                QsaKvCache::Q8 {
                    k_codes,
                    v_codes,
                    k_scales,
                    v_scales,
                },
                None,
            ) => {
                QSA_KV_PUT_Q8.run(
                    kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(&k_raw),
                        Arg::Buf(&v_raw),
                        Arg::Buf(&self.k_norm),
                        Arg::Buf(&self.inv_freq),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(self.rotary_dim),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_u32(rope_pos0),
                        Arg::scalar_f32(self.eps),
                    ],
                    &[k_codes, v_codes, k_scales, v_scales],
                    [gx_kv, rows, 1],
                    [64, 1, 1],
                )?;
            }
        }

        // 3. Always update the compressed MQA indexer cache (k_groups + rolling k_raw_tail).
        let iqk = self.indexer.ingest(
            kit,
            batch,
            &mut state.indexer,
            x,
            rows,
            pos0,
            rope_pos0,
            pos3d_host,
        )?;

        // 4. Causal GQA attention + fused sigmoid(gate) multiply:
        //    dense fast-path when within indexer_budget, sparse gather-attend for L > budget.
        let attn_gated = if self.indexer.needs_sparse(pos0, rows) {
            let sel = self.indexer.select_sparse(
                kit,
                batch,
                &state.indexer,
                &iqk,
                rows,
                pos0,
                rope_pos0,
                pos3d_gpu,
            )?;
            self.attend_sparse(kit, batch, state, &q, &gate, &sel, rows)?
        } else {
            self.attend_dense(kit, batch, state, &q, &gate, rows, pos0)?
        };

        // 5. Output projection.
        let out = kit.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(self.hidden_size),
        )?;
        self.o_proj.forward(kit, batch, &attn_gated, rows, &out)?;
        Ok(out)
    }

    /// Sparse GQA gather-attention over selected KV positions + fused `sigmoid(gate)` multiply.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_sparse(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaGpuState<B>,
        q: &View<B>,
        gate: &View<B>,
        sel: &SparseSelection<B>,
        rows: u32,
    ) -> Result<View<B>> {
        let q_total = self.num_q_heads * self.head_dim;
        let out = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(q_total))?;
        let d_slots = self.head_dim.div_ceil(32).max(1);
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let gx_q = count("qsa_sparse_attend", u64::from(self.num_q_heads) * 32)?;

        match &state.kv {
            QsaKvCache::Fp16 { k, v } => {
                QSA_SPARSE_ATTEND_F16.run(
                    kit,
                    batch,
                    &[("OutT", ty(out.elem)), ("D_SLOTS", int(d_slots))],
                    &[
                        Arg::Buf(q),
                        Arg::Buf(gate),
                        Arg::Buf(k),
                        Arg::Buf(v),
                        Arg::Buf(&sel.selected_pos),
                        Arg::Buf(&sel.selected_counts),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_q_heads),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(sel.max_sel),
                        Arg::scalar_f32(scale),
                    ],
                    &[&out],
                    [gx_q, rows, 1],
                    [256, 1, 1],
                )?;
            }
            QsaKvCache::Q8 {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
            } => {
                QSA_SPARSE_ATTEND_Q8.run(
                    kit,
                    batch,
                    &[("OutT", ty(out.elem)), ("D_SLOTS", int(d_slots))],
                    &[
                        Arg::Buf(q),
                        Arg::Buf(gate),
                        Arg::Buf(k_codes),
                        Arg::Buf(v_codes),
                        Arg::Buf(k_scales),
                        Arg::Buf(v_scales),
                        Arg::Buf(&sel.selected_pos),
                        Arg::Buf(&sel.selected_counts),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_q_heads),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(sel.max_sel),
                        Arg::scalar_f32(scale),
                    ],
                    &[&out],
                    [gx_q, rows, 1],
                    [256, 1, 1],
                )?;
            }
        }
        Ok(out)
    }

    /// Dense causal GQA attention + fused `sigmoid(gate)` multiply.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_dense(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaGpuState<B>,
        q: &View<B>,
        gate: &View<B>,
        rows: u32,
        pos0: u32,
    ) -> Result<View<B>> {
        let q_total = self.num_q_heads * self.head_dim;
        let out = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(q_total))?;
        let d_slots = self.head_dim.div_ceil(32).max(1);
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let gx_q = count("qsa_attend", u64::from(self.num_q_heads) * 32)?;

        match &state.kv {
            QsaKvCache::Fp16 { k, v } => {
                QSA_ATTEND_F16.run(
                    kit,
                    batch,
                    &[("OutT", ty(out.elem)), ("D_SLOTS", int(d_slots))],
                    &[
                        Arg::Buf(q),
                        Arg::Buf(gate),
                        Arg::Buf(k),
                        Arg::Buf(v),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_q_heads),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_f32(scale),
                    ],
                    &[&out],
                    [gx_q, rows, 1],
                    [256, 1, 1],
                )?;
            }
            QsaKvCache::Q8 {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
            } => {
                QSA_ATTEND_Q8.run(
                    kit,
                    batch,
                    &[("OutT", ty(out.elem)), ("D_SLOTS", int(d_slots))],
                    &[
                        Arg::Buf(q),
                        Arg::Buf(gate),
                        Arg::Buf(k_codes),
                        Arg::Buf(v_codes),
                        Arg::Buf(k_scales),
                        Arg::Buf(v_scales),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_q_heads),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_f32(scale),
                    ],
                    &[&out],
                    [gx_q, rows, 1],
                    [256, 1, 1],
                )?;
            }
        }
        Ok(out)
    }
}
