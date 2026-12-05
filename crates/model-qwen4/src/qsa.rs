//! GPU Qwen Sparse Attention — QSA (`msl/qwen4_qsa.metal`), supporting BOTH `KvDtype::Fp16` and
//! `KvDtype::Q8` KV caches, fast-path dense causal GQA for `L <= indexer_budget`, and sparse
//! compressed MQA indexer gather-attention for `L > indexer_budget` up to `1M` context.

use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, Elem, View};
use hrnax_kernels::HwClass;

use crate::bill::KvDtype;
use crate::config::TextConfig;
use crate::error::Result;
use crate::gpu::{K, Kit, count, flag, int, ty};
use crate::gpu_weights::{GpuLinear, GpuPackLoader};
use crate::qsa_indexer::{QsaIndexerState, QsaIndexerWeights, SparseSelection};
use crate::state::QsaIndexerReplay;
use crate::vision::rope::mrope_axis_map;

const QSA_MSL: &str = include_str!("../msl/qwen4_qsa.metal");

const QSA_QKV_PREP_Q8: K = K {
    name: "qwen4_qsa_qkv_prep_q8",
    header: "#define QWEN4_QSA_QKV_PREP_Q8 1\n",
    body: QSA_MSL,
    inputs: &[
        "qg",
        "k_raw",
        "v_raw",
        "q_norm",
        "k_norm",
        "inv_freq",
        "rows",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "rotary_dim",
        "pos0",
        "rope_pos0",
        "eps",
    ],
    outputs: &[
        "q_out", "gate_out", "k_codes", "v_codes", "k_scales", "v_scales",
    ],
};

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

const QSA_FAST_F16: K = K {
    name: "qwen4_qsa_fast_f16",
    header: "#define QWEN4_QSA_FAST_F16 1\n",
    body: QSA_MSL,
    inputs: &[
        "q",
        "gate",
        "k_cache",
        "v_cache",
        "selected_pos",
        "selected_counts",
        "rows",
        "num_kv_heads",
        "pos0",
        "max_sel",
        "max_splits",
        "scale",
    ],
    outputs: &["out", "part_o", "part_m", "part_l"],
};

const QSA_FAST_Q8: K = K {
    name: "qwen4_qsa_fast_q8",
    header: "#define QWEN4_QSA_FAST_Q8 1\n",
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
        "num_kv_heads",
        "pos0",
        "max_sel",
        "max_splits",
        "scale",
    ],
    outputs: &["out", "part_o", "part_m", "part_l"],
};

const QSA_SPLIT_COMBINE: K = K {
    name: "qwen4_qsa_split_combine",
    header: "#define QWEN4_QSA_SPLIT_COMBINE 1\n",
    body: QSA_MSL,
    inputs: &[
        "part_o",
        "part_m",
        "part_l",
        "gate",
        "selected_counts",
        "rows",
        "num_q_heads",
        "pos0",
        "max_splits",
    ],
    outputs: &["out"],
};

const QSA_PACK_Q_GQA: K = K {
    name: "qwen4_qsa_pack_q_gqa",
    header: "#define QWEN4_QSA_PACK_Q_GQA 1\n",
    body: QSA_MSL,
    inputs: &["q", "rows", "num_q_heads", "num_kv_heads", "scale"],
    outputs: &["q_f16"],
};

const QSA_PREFILL_NAX_F16: K = K {
    name: "qwen4_qsa_prefill_nax_f16",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_QSA_PREFILL_NAX 1\n",
    body: QSA_MSL,
    inputs: &[
        "q_f16",
        "gate",
        "k_cache",
        "v_cache",
        "rows",
        "num_kv_heads",
        "pos0",
    ],
    outputs: &["out"],
};

const QSA_PREFILL_NAX_Q8: K = K {
    name: "qwen4_qsa_prefill_nax_q8",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_QSA_PREFILL_NAX 1\n#define QWEN4_QSA_NAX_Q8 1\n",
    body: QSA_MSL,
    inputs: &[
        "q_f16",
        "gate",
        "k_codes",
        "v_codes",
        "k_scales",
        "v_scales",
        "rows",
        "num_kv_heads",
        "pos0",
    ],
    outputs: &["out"],
};

/// Fixed FlashDecoding split-K block size (tokens per split). Keeping this constant ensures
/// strict 0-ULP row invariance between single-token decode (`M=1`) and speculative verify (`M=2..=8`).
const QSA_SPLIT_BLK: u32 = 128;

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
        replay: Option<&QsaIndexerReplay<B>>,
    ) -> Result<View<B>> {
        let act = x.elem;
        let q_total = self.num_q_heads * self.head_dim;
        let kv_total = self.num_kv_heads * self.head_dim;

        let qg = kit.scratch(batch, act, u64::from(rows) * u64::from(2 * q_total))?;
        let k_raw = kit.scratch(batch, act, u64::from(rows) * u64::from(kv_total))?;
        let v_raw = kit.scratch(batch, act, u64::from(rows) * u64::from(kv_total))?;
        let iqk = kit.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(self.indexer.idx_out_dim()),
        )?;

        GpuLinear::forward_multi(
            kit,
            batch,
            x,
            rows,
            &[
                (&self.q_proj, &qg),
                (&self.k_proj, &k_raw),
                (&self.v_proj, &v_raw),
                (&self.indexer.index_qk_proj, &iqk),
            ],
        )?;

        // 1+2. Split (Q, gate), apply q_norm/k_norm (1+w) + partial NeoX RoPE/mRoPE, and store KV.
        // Fast fused path for 1D RoPE + Q8 KV: 1 dispatch, 18 TGs (group=32) across GPU cores, single cos/sin.
        let q = kit.scratch(batch, act, u64::from(rows) * u64::from(q_total))?;
        let gate = kit.scratch(batch, act, u64::from(rows) * u64::from(q_total))?;
        if let (
            QsaKvCache::Q8 {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
            },
            None,
        ) = (&state.kv, pos3d_gpu)
        {
            let gx_qkv = count(
                "qsa_qkv_prep_q8",
                u64::from(self.num_q_heads + self.num_kv_heads) * 32,
            )?;
            QSA_QKV_PREP_Q8.run(
                kit,
                batch,
                &[("OutT", ty(q.elem))],
                &[
                    Arg::Buf(&qg),
                    Arg::Buf(&k_raw),
                    Arg::Buf(&v_raw),
                    Arg::Buf(&self.q_norm),
                    Arg::Buf(&self.k_norm),
                    Arg::Buf(&self.inv_freq),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.num_q_heads),
                    Arg::scalar_u32(self.num_kv_heads),
                    Arg::scalar_u32(self.head_dim),
                    Arg::scalar_u32(self.rotary_dim),
                    Arg::scalar_u32(pos0),
                    Arg::scalar_u32(rope_pos0),
                    Arg::scalar_f32(self.eps),
                ],
                &[&q, &gate, k_codes, v_codes, k_scales, v_scales],
                [gx_qkv, rows, 1],
                [32, 1, 1],
            )?;
        } else {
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
                    [32, 1, 1],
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
                    [32, 1, 1],
                )?;
            }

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
                        [32, 1, 1],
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
                        [32, 1, 1],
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
                        [32, 1, 1],
                    )?;
                }
                (QsaKvCache::Q8 { .. }, None) => unreachable!("handled by QSA_QKV_PREP_Q8"),
            }
        }

        // 3. Always update the compressed MQA indexer cache (k_groups + rolling k_raw_tail).
        if let Some(r) = replay {
            let iqk_elems = u64::from(rows) * u64::from(self.indexer.idx_out_dim());
            kit.ops.copy(batch, &iqk, &r.iqk.slice(0, iqk_elems))?;
        }
        self.indexer.ingest_iqk(
            kit,
            batch,
            &mut state.indexer,
            &iqk,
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
        let out = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
        self.o_proj.forward(kit, batch, &attn_gated, rows, &out)?;
        Ok(out)
    }

    /// Returns `Some((gqa, v4_slots))` when this layer is eligible for the FlashDecoding KV-grouped
    /// `char4`/`half4` fast path (`head_dim % 128 == 0`, `head_dim <= 256`, `1 <= gqa <= 8`).
    fn fast_attn_dims(&self) -> Option<(u32, u32)> {
        if self.head_dim > 0
            && self.head_dim <= 256
            && self.head_dim.is_multiple_of(128)
            && self.num_kv_heads > 0
            && self.num_q_heads.is_multiple_of(self.num_kv_heads)
        {
            let gqa = self.num_q_heads / self.num_kv_heads;
            if (1..=8).contains(&gqa) {
                return Some((gqa, self.head_dim / 128));
            }
        }
        None
    }

    /// Unified FlashDecoding KV-grouped fast path (Split-K for `rows <= 16` with fixed 128-token
    /// blocks for strict 0-ULP `M=1 == M=8` invariance; single-pass fused for `rows > 16` prefill).
    #[allow(clippy::too_many_arguments)]
    fn run_fast_attend(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaGpuState<B>,
        q: &View<B>,
        gate: &View<B>,
        sel: Option<&SparseSelection<B>>,
        rows: u32,
        pos0: u32,
        max_len: u32,
        gqa: u32,
        v4_slots: u32,
        out: &View<B>,
    ) -> Result<()> {
        let is_sparse = sel.is_some();
        let max_splits_raw = max_len.max(1).div_ceil(QSA_SPLIT_BLK);
        let use_split_k = rows <= 16 && max_splits_raw > 1 && max_splits_raw <= 64;
        let max_splits = if use_split_k { max_splits_raw } else { 1 };
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let tg_x = gqa * 32;
        let grid_x = count(
            "qsa_fast_attend",
            u64::from(self.num_kv_heads) * u64::from(tg_x),
        )?;

        let dummy_u32 = if sel.is_none() {
            Some(kit.scratch(batch, Elem::U32, 1)?)
        } else {
            None
        };
        let (sel_pos, sel_cnt, max_sel) = match sel {
            Some(s) => (&s.selected_pos, &s.selected_counts, s.max_sel),
            None => {
                let d = dummy_u32.as_ref().expect("allocated");
                (d, d, 1u32)
            }
        };

        let (part_o, part_m, part_l) = if use_split_k {
            let ml_len = u64::from(rows) * u64::from(self.num_q_heads) * u64::from(max_splits);
            let po = kit.scratch(batch, Elem::F32, ml_len * u64::from(self.head_dim))?;
            let pm = kit.scratch(batch, Elem::F32, ml_len)?;
            let pl = kit.scratch(batch, Elem::F32, ml_len)?;
            (po, pm, pl)
        } else {
            let d = kit.scratch(batch, Elem::F32, 4)?;
            (d.clone(), d.clone(), d)
        };

        let templates = [
            ("GQA", int(gqa)),
            ("V4_SLOTS", int(v4_slots)),
            ("IS_SPARSE", flag(is_sparse)),
            ("SPLIT_K", flag(use_split_k)),
            ("SPLIT_BLK", int(QSA_SPLIT_BLK)),
            ("QT", ty(q.elem)),
            ("GateT", ty(gate.elem)),
            ("OutT", ty(out.elem)),
        ];

        match &state.kv {
            QsaKvCache::Fp16 { k, v } => {
                QSA_FAST_F16.run(
                    kit,
                    batch,
                    &templates,
                    &[
                        Arg::Buf(q),
                        Arg::Buf(gate),
                        Arg::Buf(k),
                        Arg::Buf(v),
                        Arg::Buf(sel_pos),
                        Arg::Buf(sel_cnt),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_u32(max_sel),
                        Arg::scalar_u32(max_splits),
                        Arg::scalar_f32(scale),
                    ],
                    &[out, &part_o, &part_m, &part_l],
                    [grid_x, rows, max_splits],
                    [tg_x, 1, 1],
                )?;
            }
            QsaKvCache::Q8 {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
            } => {
                QSA_FAST_Q8.run(
                    kit,
                    batch,
                    &templates,
                    &[
                        Arg::Buf(q),
                        Arg::Buf(gate),
                        Arg::Buf(k_codes),
                        Arg::Buf(v_codes),
                        Arg::Buf(k_scales),
                        Arg::Buf(v_scales),
                        Arg::Buf(sel_pos),
                        Arg::Buf(sel_cnt),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_u32(max_sel),
                        Arg::scalar_u32(max_splits),
                        Arg::scalar_f32(scale),
                    ],
                    &[out, &part_o, &part_m, &part_l],
                    [grid_x, rows, max_splits],
                    [tg_x, 1, 1],
                )?;
            }
        }

        if use_split_k {
            let gx_c = count("qsa_split_combine", u64::from(self.num_q_heads) * 32)?;
            let grp_c = 32u32;
            QSA_SPLIT_COMBINE.run(
                kit,
                batch,
                &[
                    ("V4_SLOTS", int(v4_slots)),
                    ("IS_SPARSE", flag(is_sparse)),
                    ("SPLIT_BLK", int(QSA_SPLIT_BLK)),
                    ("GateT", ty(gate.elem)),
                    ("OutT", ty(out.elem)),
                ],
                &[
                    Arg::Buf(&part_o),
                    Arg::Buf(&part_m),
                    Arg::Buf(&part_l),
                    Arg::Buf(gate),
                    Arg::Buf(sel_cnt),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.num_q_heads),
                    Arg::scalar_u32(pos0),
                    Arg::scalar_u32(max_splits),
                ],
                &[out],
                [gx_c, rows, 1],
                [grp_c, 1, 1],
            )?;
        }

        Ok(())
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
        let out = kit.scratch(batch, q.elem, u64::from(rows) * u64::from(q_total))?;
        if let Some((gqa, v4_slots)) = self.fast_attn_dims() {
            self.run_fast_attend(
                kit,
                batch,
                state,
                q,
                gate,
                Some(sel),
                rows,
                0,
                sel.max_sel,
                gqa,
                v4_slots,
                &out,
            )?;
            return Ok(out);
        }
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
        let out = kit.scratch(batch, q.elem, u64::from(rows) * u64::from(q_total))?;
        let gqa = self.num_q_heads / self.num_kv_heads;
        if kit.hrnax.hw_class() == HwClass::Nax
            && rows > 16
            && self.head_dim == 256
            && self.num_q_heads.is_multiple_of(self.num_kv_heads)
            && (1..=8).contains(&gqa)
            && 32u32.is_multiple_of(gqa)
            && matches!(q.elem, Elem::BF16 | Elem::F32)
        {
            let scale = 1.0f32 / (self.head_dim as f32).sqrt();
            let q_f16 = kit.scratch(batch, Elem::F16, u64::from(rows) * u64::from(q_total))?;
            QSA_PACK_Q_GQA.run(
                kit,
                batch,
                &[("QT", ty(q.elem))],
                &[
                    Arg::Buf(q),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.num_q_heads),
                    Arg::scalar_u32(self.num_kv_heads),
                    Arg::scalar_f32(scale),
                ],
                &[&q_f16],
                [64, self.num_q_heads, rows],
                [64, 1, 1],
            )?;

            let tq = 32 / gqa;
            let gx = count("qsa_prefill_nax", u64::from(rows.div_ceil(tq)) * 128)?;
            match &state.kv {
                QsaKvCache::Fp16 { k, v } => {
                    QSA_PREFILL_NAX_F16.run(
                        kit,
                        batch,
                        &[
                            ("GQA", int(gqa)),
                            ("GateT", ty(gate.elem)),
                            ("OutT", ty(out.elem)),
                        ],
                        &[
                            Arg::Buf(&q_f16),
                            Arg::Buf(gate),
                            Arg::Buf(k),
                            Arg::Buf(v),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(self.num_kv_heads),
                            Arg::scalar_u32(pos0),
                        ],
                        &[&out],
                        [gx, self.num_kv_heads, 1],
                        [128, 1, 1],
                    )?;
                }
                QsaKvCache::Q8 {
                    k_codes,
                    v_codes,
                    k_scales,
                    v_scales,
                } => {
                    QSA_PREFILL_NAX_Q8.run(
                        kit,
                        batch,
                        &[
                            ("GQA", int(gqa)),
                            ("GateT", ty(gate.elem)),
                            ("OutT", ty(out.elem)),
                        ],
                        &[
                            Arg::Buf(&q_f16),
                            Arg::Buf(gate),
                            Arg::Buf(k_codes),
                            Arg::Buf(v_codes),
                            Arg::Buf(k_scales),
                            Arg::Buf(v_scales),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(self.num_kv_heads),
                            Arg::scalar_u32(pos0),
                        ],
                        &[&out],
                        [gx, self.num_kv_heads, 1],
                        [128, 1, 1],
                    )?;
                }
            }
            return Ok(out);
        }
        if let Some((gqa, v4_slots)) = self.fast_attn_dims() {
            self.run_fast_attend(
                kit,
                batch,
                state,
                q,
                gate,
                None,
                rows,
                pos0,
                pos0 + rows,
                gqa,
                v4_slots,
                &out,
            )?;
            return Ok(out);
        }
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
