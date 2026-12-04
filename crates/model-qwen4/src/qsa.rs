//! GPU Qwen Sparse Attention — QSA (`msl/qwen4_qsa.metal`), supporting BOTH `KvDtype::Fp16` and
//! `KvDtype::Q8` KV caches, dense causal GQA for `L <= indexer_budget`, and pre-loaded indexer
//! weights providing a clean seam for Wave Q3a's sparse 1M indexer.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::bill::KvDtype;
use crate::config::TextConfig;
use crate::error::Result;
use crate::gpu::{K, Kit, count, int, ty};
use crate::gpu_weights::{GpuLinear, GpuPackLoader};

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

/// GPU weights for one QSA full-attention layer (including compressed MQA indexer weights ready
/// for Wave Q3a).
pub(crate) struct QsaGpuWeights<B: Backend> {
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub hidden_size: u32,
    pub eps: f32,
    #[allow(dead_code)]
    pub indexer_budget: u32,
    pub q_proj: GpuLinear<B>,
    pub k_proj: GpuLinear<B>,
    pub v_proj: GpuLinear<B>,
    pub o_proj: GpuLinear<B>,
    pub q_norm: View<B>,
    pub k_norm: View<B>,
    /// Precomputed FP32 RoPE inverse frequencies `[rotary_dim / 2]` (computed in FP64 on host).
    pub inv_freq: View<B>,
    /// Compressed MQA indexer weights pre-loaded for Wave Q3a sparse attention.
    #[allow(dead_code)]
    pub index_qk_proj: GpuLinear<B>,
    #[allow(dead_code)]
    pub idx_q_layernorm: View<B>,
    #[allow(dead_code)]
    pub idx_k_layernorm: View<B>,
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

/// Per-layer mutable QSA KV state.
pub(crate) struct QsaGpuState<B: Backend> {
    pub kv: QsaKvCache<B>,
}

impl<B: Backend> QsaGpuWeights<B> {
    pub fn load(loader: &GpuPackLoader<'_, B>, layer_idx: usize, tc: &TextConfig) -> Result<Self> {
        let h = tc.hidden_size;
        let q_total = tc.num_attention_heads * tc.head_dim;
        let kv_total = tc.num_key_value_heads * tc.head_dim;
        let rdim = tc.rotary_dim();
        let idx_out = (tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim;
        let sa = format!("layers.{layer_idx}.self_attn");

        let half_r = (rdim / 2) as usize;
        let theta_f64 = f64::from(tc.rope_theta);
        let rdim_f64 = f64::from(rdim);
        let inv_freq_vals: Vec<f32> = (0..half_r)
            .map(|j| (1.0 / theta_f64.powf((2 * j) as f64 / rdim_f64)) as f32)
            .collect();

        Ok(Self {
            num_q_heads: tc.num_attention_heads,
            num_kv_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            rotary_dim: rdim,
            hidden_size: h,
            eps: tc.rms_norm_eps,
            indexer_budget: tc.indexer_budget,
            q_proj: loader.load_linear_2d(&format!("{sa}.q_proj"), 2 * q_total, h)?,
            k_proj: loader.load_linear_2d(&format!("{sa}.k_proj"), kv_total, h)?,
            v_proj: loader.load_linear_2d(&format!("{sa}.v_proj"), kv_total, h)?,
            o_proj: loader.load_linear_2d(&format!("{sa}.o_proj"), h, q_total)?,
            q_norm: loader.load_1d_f32(&format!("{sa}.q_norm.weight"), tc.head_dim as usize)?,
            k_norm: loader.load_1d_f32(&format!("{sa}.k_norm.weight"), tc.head_dim as usize)?,
            inv_freq: loader.upload_f32_vec(&inv_freq_vals)?,
            index_qk_proj: loader.load_linear_2d(
                &format!("{sa}.indexer.index_qk_proj"),
                idx_out,
                h,
            )?,
            idx_q_layernorm: loader.load_1d_f32(
                &format!("{sa}.indexer.q_layernorm.weight"),
                tc.indexer_head_dim as usize,
            )?,
            idx_k_layernorm: loader.load_1d_f32(
                &format!("{sa}.indexer.k_layernorm.weight"),
                tc.indexer_head_dim as usize,
            )?,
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
        Ok(QsaGpuState { kv })
    }

    /// Runs QSA forward over `rows` tokens starting at absolute KV position `pos0`.
    ///
    /// Executes the exact dense causal GQA path (`L <= indexer_budget`, bit-identical to full QSA).
    /// Wave Q3a plugs sparse block selection into [`Self::attend_dense`].
    pub fn forward(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaGpuState<B>,
        x: &View<B>,
        rows: u32,
        pos0: u32,
    ) -> Result<View<B>> {
        let q_total = self.num_q_heads * self.head_dim;
        let kv_total = self.num_kv_heads * self.head_dim;

        let qg = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(2 * q_total))?;
        let k_raw = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(kv_total))?;
        let v_raw = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(kv_total))?;

        self.q_proj.forward(kit, batch, x, rows, &qg)?;
        self.k_proj.forward(kit, batch, x, rows, &k_raw)?;
        self.v_proj.forward(kit, batch, x, rows, &v_raw)?;

        // 1. Split (Q, gate), apply q_norm (1+w) and partial NeoX RoPE.
        let q = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(q_total))?;
        let gate = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(q_total))?;
        let gx_q = count("qsa_q_split", u64::from(self.num_q_heads) * 32)?;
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
                Arg::scalar_u32(pos0),
                Arg::scalar_f32(self.eps),
            ],
            &[&q, &gate],
            [gx_q, rows, 1],
            [256, 1, 1],
        )?;

        // 2. Apply k_norm (1+w) + partial NeoX RoPE and store K/V into FP16 or Q8 KV cache.
        let gx_kv = count("qsa_kv_put", u64::from(self.num_kv_heads) * 32)?;
        match &state.kv {
            QsaKvCache::Fp16 { k, v } => {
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
                        Arg::scalar_f32(self.eps),
                    ],
                    &[k, v],
                    [gx_kv, rows, 1],
                    [64, 1, 1],
                )?;
            }
            QsaKvCache::Q8 {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
            } => {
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
                        Arg::scalar_f32(self.eps),
                    ],
                    &[k_codes, v_codes, k_scales, v_scales],
                    [gx_kv, rows, 1],
                    [64, 1, 1],
                )?;
            }
        }

        // 3. Causal GQA attention + fused sigmoid(gate) multiply.
        let attn_gated = self.attend_dense(kit, batch, state, &q, &gate, rows, pos0)?;

        // 4. Output projection.
        let out = kit.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(self.hidden_size),
        )?;
        self.o_proj.forward(kit, batch, &attn_gated, rows, &out)?;
        Ok(out)
    }

    /// Dense causal GQA attention + fused `sigmoid(gate)` multiply.
    ///
    /// Separated as its own method so Wave Q3a can dispatch sparse indexer selection when
    /// `pos0 + rows > self.indexer_budget`.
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
