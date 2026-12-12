//! GPU Qwen Sparse Attention — QSA (`msl/qwen4_qsa.metal`), supporting BOTH `KvDtype::Fp16` and
//! `KvDtype::Q8` KV caches, fast-path dense causal GQA for `L <= indexer_budget`, and sparse
//! compressed MQA indexer gather-attention for `L > indexer_budget` up to `1M` context.

use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, Elem, PipelineHints, View};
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

#[allow(dead_code)]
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

const QSA_PREFILL_NAX_Q8_FAST: K = K {
    name: "qwen4_qsa_prefill_nax_q8_fast",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_QSA_PREFILL_NAX_Q8_FAST 1\n",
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

const QSA_QKV_PREP_Q8_TREE: K = K {
    name: "qwen4_qsa_qkv_prep_q8_tree",
    header: "#define QWEN4_QSA_QKV_PREP_Q8_TREE 1\n",
    body: QSA_MSL,
    inputs: &[
        "qg",
        "k_raw",
        "v_raw",
        "q_norm",
        "k_norm",
        "inv_freq",
        "node_depths",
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

const QSA_Q_SPLIT_NORM_ROPE_TREE: K = K {
    name: "qwen4_qsa_q_split_norm_rope_tree",
    header: "#define QWEN4_QSA_Q_SPLIT_NORM_ROPE_TREE 1\n",
    body: QSA_MSL,
    inputs: &[
        "qg",
        "q_norm",
        "inv_freq",
        "node_depths",
        "rows",
        "num_q_heads",
        "head_dim",
        "rotary_dim",
        "rope_pos0",
        "eps",
    ],
    outputs: &["q_out", "gate_out"],
};

const QSA_KV_PUT_F16_TREE: K = K {
    name: "qwen4_qsa_kv_put_f16_tree",
    header: "#define QWEN4_QSA_KV_PUT_F16_TREE 1\n",
    body: QSA_MSL,
    inputs: &[
        "k_raw",
        "v_raw",
        "k_norm",
        "inv_freq",
        "node_depths",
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

const QSA_FAST_F16_TREE: K = K {
    name: "qwen4_qsa_fast_f16_tree",
    header: "#define QWEN4_QSA_FAST_F16_TREE 1\n",
    body: QSA_MSL,
    inputs: &[
        "q",
        "gate",
        "k_cache",
        "v_cache",
        "node_depths",
        "tree_anc",
        "rows",
        "num_kv_heads",
        "pos0",
        "max_splits",
        "scale",
    ],
    outputs: &["out", "part_o", "part_m", "part_l"],
};

const QSA_FAST_Q8_TREE: K = K {
    name: "qwen4_qsa_fast_q8_tree",
    header: "#define QWEN4_QSA_FAST_Q8_TREE 1\n",
    body: QSA_MSL,
    inputs: &[
        "q",
        "gate",
        "k_codes",
        "v_codes",
        "k_scales",
        "v_scales",
        "node_depths",
        "tree_anc",
        "rows",
        "num_kv_heads",
        "pos0",
        "max_splits",
        "scale",
    ],
    outputs: &["out", "part_o", "part_m", "part_l"],
};

const QSA_ATTEND_F16_TREE: K = K {
    name: "qwen4_qsa_attend_f16_tree",
    header: "#define QWEN4_QSA_ATTEND_F16_TREE 1\n",
    body: QSA_MSL,
    inputs: &[
        "q",
        "gate",
        "k_cache",
        "v_cache",
        "node_depths",
        "tree_anc",
        "rows",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "pos0",
        "scale",
    ],
    outputs: &["out"],
};

const QSA_ATTEND_Q8_TREE: K = K {
    name: "qwen4_qsa_attend_q8_tree",
    header: "#define QWEN4_QSA_ATTEND_Q8_TREE 1\n",
    body: QSA_MSL,
    inputs: &[
        "q",
        "gate",
        "k_codes",
        "v_codes",
        "k_scales",
        "v_scales",
        "node_depths",
        "tree_anc",
        "rows",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "pos0",
        "scale",
    ],
    outputs: &["out"],
};

const QSA_KV_COMPACT_F16: K = K {
    name: "qwen4_qsa_kv_compact_f16",
    header: "#define QWEN4_QSA_KV_COMPACT_F16 1\n",
    body: QSA_MSL,
    inputs: &["path", "pos0", "keep", "num_kv_heads", "head_dim"],
    outputs: &["k_cache", "v_cache", "tmp_k", "tmp_v"],
};

const QSA_KV_COMPACT_Q8: K = K {
    name: "qwen4_qsa_kv_compact_q8",
    header: "#define QWEN4_QSA_KV_COMPACT_Q8 1\n",
    body: QSA_MSL,
    inputs: &["path", "pos0", "keep", "num_kv_heads", "head_dim"],
    outputs: &[
        "k_codes", "v_codes", "k_scales", "v_scales", "tmp_k", "tmp_v", "tmp_ks", "tmp_vs",
    ],
};

const QSA_SPARSE_PREFILL_NAX_Q8: K = K {
    name: "qwen4_qsa_sparse_prefill_nax_q8",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_QSA_SPARSE_PREFILL_NAX_Q8 1\n",
    body: QSA_MSL,
    inputs: &[
        "q_f16",
        "gate",
        "k_codes",
        "v_codes",
        "k_scales",
        "v_scales",
        "selected_pos",
        "selected_counts",
        "rows",
        "num_kv_heads",
        "max_sel",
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

/// Per-slot slice descriptor for batched multi-slot QSA execution (1D RoPE decode/verify).
pub(crate) struct QsaBatchSlot<'a, B: Backend> {
    pub state: &'a mut QsaGpuState<B>,
    pub replay: Option<&'a QsaIndexerReplay<B>>,
    pub row_off: u32,
    pub rows: u32,
    pub pos0: u32,
    pub rope_pos0: u32,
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

        // 3+4. Update compressed MQA indexer cache & run dense or sparse causal GQA attention.
        if let Some(r) = replay {
            let iqk_elems = u64::from(rows) * u64::from(self.indexer.idx_out_dim());
            kit.ops.copy(batch, &iqk, &r.iqk.slice(0, iqk_elems))?;
        }
        let attn_gated = if pos3d_host.is_none()
            && pos3d_gpu.is_none()
            && !state.indexer.tail_is_3d
            && self.indexer.needs_sparse(pos0, rows)
        {
            let sel = self.indexer.ingest_and_select_sparse_1d(
                kit,
                batch,
                &mut state.indexer,
                &iqk,
                rows,
                pos0,
                rope_pos0,
            )?;
            self.attend_sparse(kit, batch, state, &q, &gate, &sel, rows)?
        } else {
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

            if self.indexer.needs_sparse(pos0, rows) {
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
            }
        };

        // 5. Output projection.
        let out = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
        self.o_proj.forward(kit, batch, &attn_gated, rows, &out)?;
        Ok(out)
    }

    /// Read-only tree verification forward: stores tree KV at physical slots `pos0 + t` using
    /// `node_depths` for RoPE, leaves `state.indexer` untouched, and records `iqk` into `replay`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tree(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaGpuState<B>,
        x: &View<B>,
        rows: u32,
        max_depth: u32,
        pos0: u32,
        rope_pos0: u32,
        node_depths: &View<B>,
        tree_anc: &View<B>,
        tree_lens: &View<B>,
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

        let q = kit.scratch(batch, act, u64::from(rows) * u64::from(q_total))?;
        let gate = kit.scratch(batch, act, u64::from(rows) * u64::from(q_total))?;
        match &state.kv {
            QsaKvCache::Q8 {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
            } => {
                let gx_qkv = count(
                    "qsa_qkv_prep_q8_tree",
                    u64::from(self.num_q_heads + self.num_kv_heads) * 32,
                )?;
                QSA_QKV_PREP_Q8_TREE.run(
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
                        Arg::Buf(node_depths),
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
            }
            QsaKvCache::Fp16 { k, v } => {
                let gx_q = count("qsa_q_split_tree", u64::from(self.num_q_heads) * 32)?;
                QSA_Q_SPLIT_NORM_ROPE_TREE.run(
                    kit,
                    batch,
                    &[("OutT", ty(q.elem))],
                    &[
                        Arg::Buf(&qg),
                        Arg::Buf(&self.q_norm),
                        Arg::Buf(&self.inv_freq),
                        Arg::Buf(node_depths),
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

                let gx_kv = count("qsa_kv_put_tree", u64::from(self.num_kv_heads) * 32)?;
                QSA_KV_PUT_F16_TREE.run(
                    kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(&k_raw),
                        Arg::Buf(&v_raw),
                        Arg::Buf(&self.k_norm),
                        Arg::Buf(&self.inv_freq),
                        Arg::Buf(node_depths),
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
        }

        if let Some(r) = replay {
            let iqk_elems = u64::from(rows) * u64::from(self.indexer.idx_out_dim());
            kit.ops.copy(batch, &iqk, &r.iqk.slice(0, iqk_elems))?;
        }

        let attn_gated = if self.indexer.needs_sparse(pos0, max_depth + 1) {
            let sel = self.indexer.select_sparse_tree(
                kit,
                batch,
                &state.indexer,
                &iqk,
                rows,
                max_depth,
                pos0,
                rope_pos0,
                node_depths,
                tree_anc,
            )?;
            self.attend_sparse(kit, batch, state, &q, &gate, &sel, rows)?
        } else {
            self.attend_dense_tree(
                kit,
                batch,
                state,
                &q,
                &gate,
                node_depths,
                tree_anc,
                tree_lens,
                rows,
                max_depth,
                pos0,
            )?
        };

        let out = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
        self.o_proj.forward(kit, batch, &attn_gated, rows, &out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_dense_tree(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaGpuState<B>,
        q: &View<B>,
        gate: &View<B>,
        node_depths: &View<B>,
        tree_anc: &View<B>,
        tree_lens: &View<B>,
        rows: u32,
        max_depth: u32,
        pos0: u32,
    ) -> Result<View<B>> {
        let q_total = self.num_q_heads * self.head_dim;
        let out = kit.scratch(batch, q.elem, u64::from(rows) * u64::from(q_total))?;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        if let Some((gqa, v4_slots)) = self.fast_attn_dims() {
            let max_len = pos0 + max_depth + 1;
            let max_splits_raw = max_len.max(1).div_ceil(QSA_SPLIT_BLK);
            let use_split_k = rows <= 16 && max_splits_raw > 1 && max_splits_raw <= 64;
            let max_splits = if use_split_k { max_splits_raw } else { 1 };
            let tg_x = gqa * 32;
            let grid_x = count(
                "qsa_fast_attend_tree",
                u64::from(self.num_kv_heads) * u64::from(tg_x),
            )?;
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
                ("SPLIT_K", flag(use_split_k)),
                ("SPLIT_BLK", int(QSA_SPLIT_BLK)),
                ("QT", ty(q.elem)),
                ("GateT", ty(gate.elem)),
                ("OutT", ty(out.elem)),
            ];

            match &state.kv {
                QsaKvCache::Fp16 { k, v } => {
                    QSA_FAST_F16_TREE.run(
                        kit,
                        batch,
                        &templates,
                        &[
                            Arg::Buf(q),
                            Arg::Buf(gate),
                            Arg::Buf(k),
                            Arg::Buf(v),
                            Arg::Buf(node_depths),
                            Arg::Buf(tree_anc),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(self.num_kv_heads),
                            Arg::scalar_u32(pos0),
                            Arg::scalar_u32(max_splits),
                            Arg::scalar_f32(scale),
                        ],
                        &[&out, &part_o, &part_m, &part_l],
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
                    QSA_FAST_Q8_TREE.run(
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
                            Arg::Buf(node_depths),
                            Arg::Buf(tree_anc),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(self.num_kv_heads),
                            Arg::scalar_u32(pos0),
                            Arg::scalar_u32(max_splits),
                            Arg::scalar_f32(scale),
                        ],
                        &[&out, &part_o, &part_m, &part_l],
                        [grid_x, rows, max_splits],
                        [tg_x, 1, 1],
                    )?;
                }
            }

            if use_split_k {
                let gx_c = count("qsa_split_combine_tree", u64::from(self.num_q_heads) * 32)?;
                QSA_SPLIT_COMBINE.run(
                    kit,
                    batch,
                    &[
                        ("V4_SLOTS", int(v4_slots)),
                        ("IS_SPARSE", flag(true)),
                        ("SPLIT_BLK", int(QSA_SPLIT_BLK)),
                        ("GateT", ty(gate.elem)),
                        ("OutT", ty(out.elem)),
                    ],
                    &[
                        Arg::Buf(&part_o),
                        Arg::Buf(&part_m),
                        Arg::Buf(&part_l),
                        Arg::Buf(gate),
                        Arg::Buf(tree_lens),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_q_heads),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_u32(max_splits),
                    ],
                    &[&out],
                    [gx_c, rows, 1],
                    [32, 1, 1],
                )?;
            }
            return Ok(out);
        }

        let d_slots = self.head_dim.div_ceil(32).max(1);
        let gx_q = count("qsa_attend_tree", u64::from(self.num_q_heads) * 32)?;
        match &state.kv {
            QsaKvCache::Fp16 { k, v } => {
                QSA_ATTEND_F16_TREE.run(
                    kit,
                    batch,
                    &[("OutT", ty(out.elem)), ("D_SLOTS", int(d_slots))],
                    &[
                        Arg::Buf(q),
                        Arg::Buf(gate),
                        Arg::Buf(k),
                        Arg::Buf(v),
                        Arg::Buf(node_depths),
                        Arg::Buf(tree_anc),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_q_heads),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_f32(scale),
                    ],
                    &[&out],
                    [gx_q, rows, 1],
                    [32, 1, 1],
                )?;
            }
            QsaKvCache::Q8 {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
            } => {
                QSA_ATTEND_Q8_TREE.run(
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
                        Arg::Buf(node_depths),
                        Arg::Buf(tree_anc),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.num_q_heads),
                        Arg::scalar_u32(self.num_kv_heads),
                        Arg::scalar_u32(self.head_dim),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_f32(scale),
                    ],
                    &[&out],
                    [gx_q, rows, 1],
                    [32, 1, 1],
                )?;
            }
        }
        Ok(out)
    }

    /// Race-free 2-step KV cache compaction: moves rows `[pos0 + path[0..keep]]` into
    /// contiguous `[pos0..pos0 + keep)` slots.
    pub fn compact_kv(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaGpuState<B>,
        pos0: u32,
        path_gpu: &View<B>,
        keep: u32,
    ) -> Result<()> {
        if keep == 0 {
            return Ok(());
        }
        let row_elems = self.num_kv_heads * self.head_dim;
        let tmp_elems = u64::from(keep) * u64::from(row_elems);
        let group_x = row_elems.min(256);
        match &state.kv {
            QsaKvCache::Fp16 { k, v } => {
                let tmp_k = kit.ops.scratch(batch, Elem::F16, tmp_elems)?;
                let tmp_v = kit.ops.scratch(batch, Elem::F16, tmp_elems)?;
                for dir in [0u32, 1u32] {
                    QSA_KV_COMPACT_F16.run(
                        kit,
                        batch,
                        &[("DIR", int(dir))],
                        &[
                            Arg::Buf(path_gpu),
                            Arg::scalar_u32(pos0),
                            Arg::scalar_u32(keep),
                            Arg::scalar_u32(self.num_kv_heads),
                            Arg::scalar_u32(self.head_dim),
                        ],
                        &[k, v, &tmp_k, &tmp_v],
                        [row_elems, keep, 1],
                        [group_x, 1, 1],
                    )?;
                }
            }
            QsaKvCache::Q8 {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
            } => {
                let tmp_k = kit.ops.scratch(batch, Elem::U8, tmp_elems)?;
                let tmp_v = kit.ops.scratch(batch, Elem::U8, tmp_elems)?;
                let sc_elems = u64::from(keep) * u64::from(self.num_kv_heads);
                let tmp_ks = kit.ops.scratch(batch, Elem::F32, sc_elems)?;
                let tmp_vs = kit.ops.scratch(batch, Elem::F32, sc_elems)?;
                for dir in [0u32, 1u32] {
                    QSA_KV_COMPACT_Q8.run(
                        kit,
                        batch,
                        &[("DIR", int(dir))],
                        &[
                            Arg::Buf(path_gpu),
                            Arg::scalar_u32(pos0),
                            Arg::scalar_u32(keep),
                            Arg::scalar_u32(self.num_kv_heads),
                            Arg::scalar_u32(self.head_dim),
                        ],
                        &[
                            k_codes, v_codes, k_scales, v_scales, &tmp_k, &tmp_v, &tmp_ks, &tmp_vs,
                        ],
                        [row_elems, keep, 1],
                        [group_x, 1, 1],
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Runs QSA across multiple independent slots (1D RoPE decode/verify), sharing ONE
    /// `{q,k,v,index_qk}_proj` weight read and ONE `o_proj` weight read across all `total_rows`,
    /// while performing per-slot RoPE, KV store, sparse indexer update, and causal GQA attention
    /// on each slot's contiguous row slice.
    pub fn forward_batch(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        slots: &mut [QsaBatchSlot<'_, B>],
        x: &View<B>,
        total_rows: u32,
    ) -> Result<View<B>> {
        let act = x.elem;
        let q_total = self.num_q_heads * self.head_dim;
        let kv_total = self.num_kv_heads * self.head_dim;
        let idx_dim = self.indexer.idx_out_dim();

        let qg = kit.scratch(batch, act, u64::from(total_rows) * u64::from(2 * q_total))?;
        let k_raw = kit.scratch(batch, act, u64::from(total_rows) * u64::from(kv_total))?;
        let v_raw = kit.scratch(batch, act, u64::from(total_rows) * u64::from(kv_total))?;
        let iqk = kit.scratch(batch, Elem::F32, u64::from(total_rows) * u64::from(idx_dim))?;

        GpuLinear::forward_multi(
            kit,
            batch,
            x,
            total_rows,
            &[
                (&self.q_proj, &qg),
                (&self.k_proj, &k_raw),
                (&self.v_proj, &v_raw),
                (&self.indexer.index_qk_proj, &iqk),
            ],
        )?;

        let q = kit.scratch(batch, act, u64::from(total_rows) * u64::from(q_total))?;
        let gate = kit.scratch(batch, act, u64::from(total_rows) * u64::from(q_total))?;
        let attn_gated = kit.scratch(batch, act, u64::from(total_rows) * u64::from(q_total))?;

        let qg_stride = u64::from(2 * q_total);
        let q_stride = u64::from(q_total);
        let kv_stride = u64::from(kv_total);
        let idx_stride = u64::from(idx_dim);

        for slot in slots.iter_mut() {
            let off = u64::from(slot.row_off);
            let r = u64::from(slot.rows);
            let qg_s = qg.slice(off * qg_stride, r * qg_stride);
            let k_raw_s = k_raw.slice(off * kv_stride, r * kv_stride);
            let v_raw_s = v_raw.slice(off * kv_stride, r * kv_stride);
            let iqk_s = iqk.slice(off * idx_stride, r * idx_stride);
            let q_s = q.slice(off * q_stride, r * q_stride);
            let gate_s = gate.slice(off * q_stride, r * q_stride);
            let out_s = attn_gated.slice(off * q_stride, r * q_stride);

            match &slot.state.kv {
                QsaKvCache::Q8 {
                    k_codes,
                    v_codes,
                    k_scales,
                    v_scales,
                } => {
                    let gx_qkv = count(
                        "qsa_qkv_prep_q8",
                        u64::from(self.num_q_heads + self.num_kv_heads) * 32,
                    )?;
                    QSA_QKV_PREP_Q8.run(
                        kit,
                        batch,
                        &[("OutT", ty(q_s.elem))],
                        &[
                            Arg::Buf(&qg_s),
                            Arg::Buf(&k_raw_s),
                            Arg::Buf(&v_raw_s),
                            Arg::Buf(&self.q_norm),
                            Arg::Buf(&self.k_norm),
                            Arg::Buf(&self.inv_freq),
                            Arg::scalar_u32(slot.rows),
                            Arg::scalar_u32(self.num_q_heads),
                            Arg::scalar_u32(self.num_kv_heads),
                            Arg::scalar_u32(self.head_dim),
                            Arg::scalar_u32(self.rotary_dim),
                            Arg::scalar_u32(slot.pos0),
                            Arg::scalar_u32(slot.rope_pos0),
                            Arg::scalar_f32(self.eps),
                        ],
                        &[&q_s, &gate_s, k_codes, v_codes, k_scales, v_scales],
                        [gx_qkv, slot.rows, 1],
                        [32, 1, 1],
                    )?;
                }
                QsaKvCache::Fp16 { k, v } => {
                    let gx_q = count("qsa_q_split", u64::from(self.num_q_heads) * 32)?;
                    QSA_Q_SPLIT_NORM_ROPE.run(
                        kit,
                        batch,
                        &[("OutT", ty(q_s.elem))],
                        &[
                            Arg::Buf(&qg_s),
                            Arg::Buf(&self.q_norm),
                            Arg::Buf(&self.inv_freq),
                            Arg::scalar_u32(slot.rows),
                            Arg::scalar_u32(self.num_q_heads),
                            Arg::scalar_u32(self.head_dim),
                            Arg::scalar_u32(self.rotary_dim),
                            Arg::scalar_u32(slot.rope_pos0),
                            Arg::scalar_f32(self.eps),
                        ],
                        &[&q_s, &gate_s],
                        [gx_q, slot.rows, 1],
                        [32, 1, 1],
                    )?;
                    let gx_kv = count("qsa_kv_put", u64::from(self.num_kv_heads) * 32)?;
                    QSA_KV_PUT_F16.run(
                        kit,
                        batch,
                        &[],
                        &[
                            Arg::Buf(&k_raw_s),
                            Arg::Buf(&v_raw_s),
                            Arg::Buf(&self.k_norm),
                            Arg::Buf(&self.inv_freq),
                            Arg::scalar_u32(slot.rows),
                            Arg::scalar_u32(self.num_kv_heads),
                            Arg::scalar_u32(self.head_dim),
                            Arg::scalar_u32(self.rotary_dim),
                            Arg::scalar_u32(slot.pos0),
                            Arg::scalar_u32(slot.rope_pos0),
                            Arg::scalar_f32(self.eps),
                        ],
                        &[k, v],
                        [gx_kv, slot.rows, 1],
                        [32, 1, 1],
                    )?;
                }
            }

            if let Some(rep) = slot.replay {
                let iqk_elems = r * idx_stride;
                kit.ops.copy(batch, &iqk_s, &rep.iqk.slice(0, iqk_elems))?;
            }
            self.indexer.ingest_iqk(
                kit,
                batch,
                &mut slot.state.indexer,
                &iqk_s,
                slot.rows,
                slot.pos0,
                slot.rope_pos0,
                None,
            )?;

            if self.indexer.needs_sparse(slot.pos0, slot.rows) {
                let sel = self.indexer.select_sparse(
                    kit,
                    batch,
                    &slot.state.indexer,
                    &iqk_s,
                    slot.rows,
                    slot.pos0,
                    slot.rope_pos0,
                    None,
                )?;
                self.attend_sparse_into(
                    kit, batch, slot.state, &q_s, &gate_s, &sel, slot.rows, &out_s,
                )?;
            } else {
                self.attend_dense_into(
                    kit, batch, slot.state, &q_s, &gate_s, slot.rows, slot.pos0, &out_s,
                )?;
            }
        }

        let out = kit.scratch(
            batch,
            act,
            u64::from(total_rows) * u64::from(self.hidden_size),
        )?;
        self.o_proj
            .forward(kit, batch, &attn_gated, total_rows, &out)?;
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
        self.attend_sparse_into(kit, batch, state, q, gate, sel, rows, &out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_sparse_into(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaGpuState<B>,
        q: &View<B>,
        gate: &View<B>,
        sel: &SparseSelection<B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        let force_scalar = std::env::var_os("QWEN4_QSA_SPARSE_SCALAR")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if !force_scalar
            && kit.hrnax.hw_class() == HwClass::Nax
            && rows > 16
            && self.head_dim == 256
            && self.num_q_heads.is_multiple_of(self.num_kv_heads)
            && self.num_q_heads / self.num_kv_heads == 8
            && matches!(q.elem, Elem::BF16 | Elem::F32)
            && let QsaKvCache::Q8 {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
            } = &state.kv
        {
            let q_total = self.num_q_heads * self.head_dim;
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
            let nax_hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([128, 1, 1]),
                max_threads_per_threadgroup: Some(128),
                persistent: false,
            };
            QSA_SPARSE_PREFILL_NAX_Q8.run_with_hints(
                kit,
                batch,
                &[
                    ("GQA", int(8)),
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
                    Arg::Buf(&sel.selected_pos),
                    Arg::Buf(&sel.selected_counts),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.num_kv_heads),
                    Arg::scalar_u32(sel.max_sel),
                ],
                &[out],
                [
                    count("qsa_sparse_nax", u64::from(rows) * 128)?,
                    self.num_kv_heads,
                    1,
                ],
                [128, 1, 1],
                nax_hints,
            )?;
            return Ok(());
        }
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
                out,
            )?;
            return Ok(());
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
                    &[out],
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
                    &[out],
                    [gx_q, rows, 1],
                    [256, 1, 1],
                )?;
            }
        }
        Ok(())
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
        self.attend_dense_into(kit, batch, state, q, gate, rows, pos0, &out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_dense_into(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaGpuState<B>,
        q: &View<B>,
        gate: &View<B>,
        rows: u32,
        pos0: u32,
        out: &View<B>,
    ) -> Result<()> {
        let q_total = self.num_q_heads * self.head_dim;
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
            let nax_hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([128, 1, 1]),
                max_threads_per_threadgroup: Some(128),
                persistent: false,
            };
            match &state.kv {
                QsaKvCache::Fp16 { k, v } => {
                    QSA_PREFILL_NAX_F16.run_with_hints(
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
                        &[out],
                        [gx, self.num_kv_heads, 1],
                        [128, 1, 1],
                        nax_hints,
                    )?;
                }
                QsaKvCache::Q8 {
                    k_codes,
                    v_codes,
                    k_scales,
                    v_scales,
                } => {
                    QSA_PREFILL_NAX_Q8_FAST.run_with_hints(
                        kit,
                        batch,
                        &[
                            ("GQA", int(gqa)),
                            ("TM", int(32)),
                            ("TN", int(64)),
                            ("NSG", int(4)),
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
                        &[out],
                        [gx, self.num_kv_heads, 1],
                        [128, 1, 1],
                        nax_hints,
                    )?;
                }
            }
            return Ok(());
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
                out,
            )?;
            return Ok(());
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
                    &[out],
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
                    &[out],
                    [gx_q, rows, 1],
                    [256, 1, 1],
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_rt::metal::metal;
    use std::sync::Arc;

    #[test]
    #[ignore]
    fn qsa_prefill_substage_profile_m2048() {
        let backend = Arc::new(metal().unwrap());
        let kit = Kit::new(backend.clone()).unwrap();
        let rows = 2048u32;
        let num_q_heads = 16u32;
        let num_kv_heads = 2u32;
        let head_dim = 256u32;
        let q_total = num_q_heads * head_dim;
        let kv_total = num_kv_heads * head_dim;

        let qg = kit
            .alloc_state(Elem::BF16, u64::from(rows * 2 * q_total))
            .unwrap();
        let k_raw = kit
            .alloc_state(Elem::BF16, u64::from(rows * kv_total))
            .unwrap();
        let v_raw = kit
            .alloc_state(Elem::BF16, u64::from(rows * kv_total))
            .unwrap();
        let q_norm = kit.alloc_state(Elem::F32, u64::from(head_dim)).unwrap();
        let k_norm = kit.alloc_state(Elem::F32, u64::from(head_dim)).unwrap();
        let inv_freq = kit.alloc_state(Elem::F32, 32).unwrap();
        let q = kit
            .alloc_state(Elem::BF16, u64::from(rows * q_total))
            .unwrap();
        let gate = kit
            .alloc_state(Elem::BF16, u64::from(rows * q_total))
            .unwrap();
        let k_codes = kit
            .alloc_state(Elem::U8, u64::from(rows * kv_total))
            .unwrap();
        let v_codes = kit
            .alloc_state(Elem::U8, u64::from(rows * kv_total))
            .unwrap();
        let k_scales = kit
            .alloc_state(Elem::F32, u64::from(rows * num_kv_heads))
            .unwrap();
        let v_scales = kit
            .alloc_state(Elem::F32, u64::from(rows * num_kv_heads))
            .unwrap();
        let q_f16 = kit
            .alloc_state(Elem::F16, u64::from(rows * q_total))
            .unwrap();
        let out = kit
            .alloc_state(Elem::BF16, u64::from(rows * q_total))
            .unwrap();

        let time10 = |name: &str, f: &mut dyn FnMut(&mut gpu_rt::metal::MetalBatch)| {
            for _ in 0..2 {
                let mut batch = backend.begin();
                f(&mut batch);
                let t = backend.commit(batch);
                backend.wait(t).unwrap();
            }
            let mut samples = Vec::new();
            for _ in 0..7 {
                let mut batch = backend.begin();
                for _ in 0..10 {
                    f(&mut batch);
                }
                let t = backend.commit(batch);
                backend.wait(t).unwrap();
                samples.push(backend.last_batch_timing().gpu_seconds * 1e3);
            }
            samples.sort_by(|x, y| x.total_cmp(y));
            println!("  {name:26}: {:7.3} ms (10L)", samples[samples.len() / 2]);
        };

        time10("1. QSA_QKV_PREP_Q8", &mut |batch| {
            QSA_QKV_PREP_Q8
                .run(
                    &kit,
                    batch,
                    &[("OutT", ty(Elem::BF16))],
                    &[
                        Arg::Buf(&qg),
                        Arg::Buf(&k_raw),
                        Arg::Buf(&v_raw),
                        Arg::Buf(&q_norm),
                        Arg::Buf(&k_norm),
                        Arg::Buf(&inv_freq),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_q_heads),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_u32(head_dim),
                        Arg::scalar_u32(64),
                        Arg::scalar_u32(0),
                        Arg::scalar_u32(0),
                        Arg::scalar_f32(1e-6),
                    ],
                    &[&q, &gate, &k_codes, &v_codes, &k_scales, &v_scales],
                    [(num_q_heads + num_kv_heads) * 32, rows, 1],
                    [32, 1, 1],
                )
                .unwrap();
        });
        time10("2. QSA_PACK_Q_GQA", &mut |batch| {
            QSA_PACK_Q_GQA
                .run(
                    &kit,
                    batch,
                    &[("QT", ty(Elem::BF16))],
                    &[
                        Arg::Buf(&q),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_q_heads),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_f32(1.0 / 16.0),
                    ],
                    &[&q_f16],
                    [64, num_q_heads, rows],
                    [64, 1, 1],
                )
                .unwrap();
        });
        time10("3a. QSA_PREFILL_OLD (F16)", &mut |batch| {
            let tq = 32 / 8;
            let gx = rows.div_ceil(tq) * 128;
            QSA_PREFILL_NAX_Q8
                .run(
                    &kit,
                    batch,
                    &[
                        ("GQA", int(8)),
                        ("GateT", ty(Elem::BF16)),
                        ("OutT", ty(Elem::BF16)),
                    ],
                    &[
                        Arg::Buf(&q_f16),
                        Arg::Buf(&gate),
                        Arg::Buf(&k_codes),
                        Arg::Buf(&v_codes),
                        Arg::Buf(&k_scales),
                        Arg::Buf(&v_scales),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_u32(0),
                    ],
                    &[&out],
                    [gx, num_kv_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
        });
        time10("3b. QSA_Q8 32x64 NSG=4", &mut |batch| {
            let tq = 32 / 8;
            let gx = rows.div_ceil(tq) * 128;
            QSA_PREFILL_NAX_Q8_FAST
                .run(
                    &kit,
                    batch,
                    &[
                        ("GQA", int(8)),
                        ("TM", int(32)),
                        ("TN", int(64)),
                        ("NSG", int(4)),
                        ("GateT", ty(Elem::BF16)),
                        ("OutT", ty(Elem::BF16)),
                    ],
                    &[
                        Arg::Buf(&q_f16),
                        Arg::Buf(&gate),
                        Arg::Buf(&k_codes),
                        Arg::Buf(&v_codes),
                        Arg::Buf(&k_scales),
                        Arg::Buf(&v_scales),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_u32(0),
                    ],
                    &[&out],
                    [gx, num_kv_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
        });
        time10("3c. QSA_Q8 32x64 NSG=8", &mut |batch| {
            let tq = 32 / 8;
            let gx = rows.div_ceil(tq) * 256;
            QSA_PREFILL_NAX_Q8_FAST
                .run(
                    &kit,
                    batch,
                    &[
                        ("GQA", int(8)),
                        ("TM", int(32)),
                        ("TN", int(64)),
                        ("NSG", int(8)),
                        ("GateT", ty(Elem::BF16)),
                        ("OutT", ty(Elem::BF16)),
                    ],
                    &[
                        Arg::Buf(&q_f16),
                        Arg::Buf(&gate),
                        Arg::Buf(&k_codes),
                        Arg::Buf(&v_codes),
                        Arg::Buf(&k_scales),
                        Arg::Buf(&v_scales),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_u32(0),
                    ],
                    &[&out],
                    [gx, num_kv_heads, 1],
                    [256, 1, 1],
                )
                .unwrap();
        });
        time10("3d. QSA_Q8 32x32 NSG=4", &mut |batch| {
            let tq = 32 / 8;
            let gx = rows.div_ceil(tq) * 128;
            QSA_PREFILL_NAX_Q8_FAST
                .run(
                    &kit,
                    batch,
                    &[
                        ("GQA", int(8)),
                        ("TM", int(32)),
                        ("TN", int(32)),
                        ("NSG", int(4)),
                        ("GateT", ty(Elem::BF16)),
                        ("OutT", ty(Elem::BF16)),
                    ],
                    &[
                        Arg::Buf(&q_f16),
                        Arg::Buf(&gate),
                        Arg::Buf(&k_codes),
                        Arg::Buf(&v_codes),
                        Arg::Buf(&k_scales),
                        Arg::Buf(&v_scales),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_u32(0),
                    ],
                    &[&out],
                    [gx, num_kv_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
        });
    }

    #[test]
    fn qsa_prefill_nax_q8_fast_matches_exact_fast_q8() {
        let Ok(backend) = metal() else {
            return;
        };
        let backend = Arc::new(backend);
        let kit = Kit::new(backend.clone()).unwrap();

        let rows = 200u32;
        let pos0 = 37u32;
        let total_kv = pos0 + rows;
        let num_q_heads = 16u32;
        let num_kv_heads = 2u32;
        let gqa = num_q_heads / num_kv_heads;
        let head_dim = 256u32;
        let q_total = num_q_heads * head_dim;
        let kv_total = num_kv_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut rng = 0x5A00_9876_1234_ABCDu64;
        let mut next_f32 = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        let q_vals: Vec<f32> = (0..(rows * q_total)).map(|_| next_f32() * 0.8).collect();
        let g_vals: Vec<f32> = (0..(rows * q_total)).map(|_| next_f32() * 1.5).collect();
        let kc_vals: Vec<u8> = (0..(total_kv * kv_total))
            .map(|_| (next_f32() * 126.0).round().clamp(-127.0, 127.0) as i8 as u8)
            .collect();
        let vc_vals: Vec<u8> = (0..(total_kv * kv_total))
            .map(|_| (next_f32() * 126.0).round().clamp(-127.0, 127.0) as i8 as u8)
            .collect();
        let ks_vals: Vec<f32> = (0..(total_kv * num_kv_heads))
            .map(|_| 0.005 + 0.03 * (next_f32() * 0.5 + 0.5))
            .collect();
        let vs_vals: Vec<f32> = (0..(total_kv * num_kv_heads))
            .map(|_| 0.0005 + 0.04 * (next_f32() * 0.5 + 0.5))
            .collect();

        let q = kit
            .upload_weights(
                Elem::BF16,
                q_vals.len() as u64,
                &host::encode_f32(Elem::BF16, &q_vals),
            )
            .unwrap();
        let gate = kit
            .upload_weights(
                Elem::BF16,
                g_vals.len() as u64,
                &host::encode_f32(Elem::BF16, &g_vals),
            )
            .unwrap();
        let k_codes = kit
            .upload_weights(Elem::U8, kc_vals.len() as u64, &kc_vals)
            .unwrap();
        let v_codes = kit
            .upload_weights(Elem::U8, vc_vals.len() as u64, &vc_vals)
            .unwrap();
        let k_scales = kit.upload_weights_f32(&ks_vals).unwrap();
        let v_scales = kit.upload_weights_f32(&vs_vals).unwrap();

        let out_nax = kit
            .alloc_state(Elem::F32, u64::from(rows * q_total))
            .unwrap();
        let out_ref = kit
            .alloc_state(Elem::F32, u64::from(rows * q_total))
            .unwrap();
        let q_f16 = kit
            .alloc_state(Elem::F16, u64::from(rows * q_total))
            .unwrap();

        {
            let mut batch = backend.begin();
            QSA_PACK_Q_GQA
                .run(
                    &kit,
                    &mut batch,
                    &[("QT", ty(Elem::BF16))],
                    &[
                        Arg::Buf(&q),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_q_heads),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_f32(scale),
                    ],
                    &[&q_f16],
                    [64, num_q_heads, rows],
                    [64, 1, 1],
                )
                .unwrap();
            let tq = 32 / gqa;
            let gx = rows.div_ceil(tq) * 128;
            QSA_PREFILL_NAX_Q8_FAST
                .run(
                    &kit,
                    &mut batch,
                    &[
                        ("GQA", int(gqa)),
                        ("TM", int(32)),
                        ("TN", int(64)),
                        ("NSG", int(4)),
                        ("GateT", ty(Elem::BF16)),
                        ("OutT", ty(Elem::F32)),
                    ],
                    &[
                        Arg::Buf(&q_f16),
                        Arg::Buf(&gate),
                        Arg::Buf(&k_codes),
                        Arg::Buf(&v_codes),
                        Arg::Buf(&k_scales),
                        Arg::Buf(&v_scales),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_u32(pos0),
                    ],
                    &[&out_nax],
                    [gx, num_kv_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
            let dummy_u32 = kit.scratch(&mut batch, Elem::U32, 1).unwrap();
            let dummy_f32 = kit.scratch(&mut batch, Elem::F32, 4).unwrap();
            QSA_FAST_Q8
                .run(
                    &kit,
                    &mut batch,
                    &[
                        ("GQA", int(gqa)),
                        ("V4_SLOTS", int(2)),
                        ("IS_SPARSE", flag(false)),
                        ("SPLIT_K", flag(false)),
                        ("SPLIT_BLK", int(QSA_SPLIT_BLK)),
                        ("QT", ty(Elem::BF16)),
                        ("GateT", ty(Elem::BF16)),
                        ("OutT", ty(Elem::F32)),
                    ],
                    &[
                        Arg::Buf(&q),
                        Arg::Buf(&gate),
                        Arg::Buf(&k_codes),
                        Arg::Buf(&v_codes),
                        Arg::Buf(&k_scales),
                        Arg::Buf(&v_scales),
                        Arg::Buf(&dummy_u32),
                        Arg::Buf(&dummy_u32),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_u32(1),
                        Arg::scalar_u32(1),
                        Arg::scalar_f32(scale),
                    ],
                    &[&out_ref, &dummy_f32, &dummy_f32, &dummy_f32],
                    [num_kv_heads * gqa * 32, rows, 1],
                    [gqa * 32, 1, 1],
                )
                .unwrap();
            let t = backend.commit(batch);
            backend.wait(t).unwrap();
        }

        let mut raw_n = vec![0u8; out_nax.bytes() as usize];
        let mut raw_r = vec![0u8; out_ref.bytes() as usize];
        backend.read(&out_nax.buf, 0, &mut raw_n).unwrap();
        backend.read(&out_ref.buf, 0, &mut raw_r).unwrap();
        let vn = host::decode_f32(Elem::F32, &raw_n);
        let vr = host::decode_f32(Elem::F32, &raw_r);
        let mut max_abs = 0.0f32;
        let mut err2 = 0.0f64;
        let mut ref2 = 0.0f64;
        for (&a, &b) in vn.iter().zip(vr.iter()) {
            assert!(a.is_finite(), "non-finite QSA NAX Q8 output");
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            err2 += f64::from(d) * f64::from(d);
            ref2 += f64::from(b) * f64::from(b);
        }
        let rel_rms = (err2 / ref2.max(1e-12)).sqrt();
        eprintln!(
            "QSA_PREFILL_NAX_Q8_FAST (32x64 NSG=4, rows={rows}, pos0={pos0}) vs QSA_FAST_Q8: max_abs={max_abs:.4e} rel_rms={rel_rms:.4e}"
        );
        assert!(
            rel_rms < 1e-3,
            "QSA NAX Q8 rel_rms too large: {rel_rms:.4e}"
        );
    }

    #[test]
    fn qsa_sparse_prefill_nax_q8_vs_scalar() {
        let backend = Arc::new(metal().unwrap());
        let kit = Kit::new(backend.clone()).unwrap();
        let num_q_heads = 16u32;
        let num_kv_heads = 2u32;
        let head_dim = 256u32;
        let gqa = num_q_heads / num_kv_heads;
        let q_total = num_q_heads * head_dim;
        let kv_len = 2560u32;
        let kv_total = num_kv_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut st = 0x5A51_0002u64;
        let mut next_f = || -> f32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };

        let mut kc_vals = vec![0u8; (kv_len * kv_total) as usize];
        let mut vc_vals = vec![0u8; (kv_len * kv_total) as usize];
        for b in &mut kc_vals {
            *b = ((next_f() * 120.0).round() as i32).clamp(-127, 127) as i8 as u8;
        }
        for b in &mut vc_vals {
            *b = ((next_f() * 120.0).round() as i32).clamp(-127, 127) as i8 as u8;
        }
        let ks_vals: Vec<f32> = (0..(kv_len * num_kv_heads))
            .map(|_| 0.01 + next_f().abs() * 0.05)
            .collect();
        let vs_vals: Vec<f32> = (0..(kv_len * num_kv_heads))
            .map(|_| 0.01 + next_f().abs() * 0.05)
            .collect();
        let k_codes = kit
            .upload_weights(Elem::U8, kc_vals.len() as u64, &kc_vals)
            .unwrap();
        let v_codes = kit
            .upload_weights(Elem::U8, vc_vals.len() as u64, &vc_vals)
            .unwrap();
        let k_scales = kit.upload_weights_f32(&ks_vals).unwrap();
        let v_scales = kit.upload_weights_f32(&vs_vals).unwrap();

        for &(rows, my_len) in &[(17u32, 2048u32), (64u32, 2051u32), (128u32, 2051u32)] {
            let max_sel = 2052u32;
            let q_vals: Vec<f32> = (0..(rows * q_total)).map(|_| next_f() * 0.5).collect();
            let g_vals: Vec<f32> = (0..(rows * q_total)).map(|_| next_f() * 0.5).collect();
            let mut sel_pos = vec![0u32; (rows * max_sel) as usize];
            for t in 0..rows as usize {
                for j in 0..my_len as usize {
                    sel_pos[t * max_sel as usize + j] = ((t * 13 + j * 7) % kv_len as usize) as u32;
                }
            }
            let sel_cnt = vec![my_len; rows as usize];

            let q = kit
                .upload_weights(
                    Elem::BF16,
                    q_vals.len() as u64,
                    &host::encode_f32(Elem::BF16, &q_vals),
                )
                .unwrap();
            let gate = kit
                .upload_weights(
                    Elem::BF16,
                    g_vals.len() as u64,
                    &host::encode_f32(Elem::BF16, &g_vals),
                )
                .unwrap();
            let sel_pos_v = kit
                .upload_weights(Elem::U32, sel_pos.len() as u64, &host::u32_bytes(&sel_pos))
                .unwrap();
            let sel_cnt_v = kit
                .upload_weights(Elem::U32, sel_cnt.len() as u64, &host::u32_bytes(&sel_cnt))
                .unwrap();

            let out_nax = kit
                .alloc_state(Elem::F32, u64::from(rows * q_total))
                .unwrap();
            let out_ref = kit
                .alloc_state(Elem::F32, u64::from(rows * q_total))
                .unwrap();
            let q_f16 = kit
                .alloc_state(Elem::F16, u64::from(rows * q_total))
                .unwrap();

            let mut batch = backend.begin();
            QSA_PACK_Q_GQA
                .run(
                    &kit,
                    &mut batch,
                    &[("QT", ty(Elem::BF16))],
                    &[
                        Arg::Buf(&q),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_q_heads),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_f32(scale),
                    ],
                    &[&q_f16],
                    [64, num_q_heads, rows],
                    [64, 1, 1],
                )
                .unwrap();
            let nax_hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([128, 1, 1]),
                max_threads_per_threadgroup: Some(128),
                persistent: false,
            };
            QSA_SPARSE_PREFILL_NAX_Q8
                .run_with_hints(
                    &kit,
                    &mut batch,
                    &[
                        ("GQA", int(gqa)),
                        ("GateT", ty(Elem::BF16)),
                        ("OutT", ty(Elem::F32)),
                    ],
                    &[
                        Arg::Buf(&q_f16),
                        Arg::Buf(&gate),
                        Arg::Buf(&k_codes),
                        Arg::Buf(&v_codes),
                        Arg::Buf(&k_scales),
                        Arg::Buf(&v_scales),
                        Arg::Buf(&sel_pos_v),
                        Arg::Buf(&sel_cnt_v),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_u32(max_sel),
                    ],
                    &[&out_nax],
                    [rows * 128, num_kv_heads, 1],
                    [128, 1, 1],
                    nax_hints,
                )
                .unwrap();
            QSA_FAST_Q8
                .run(
                    &kit,
                    &mut batch,
                    &[
                        ("GQA", int(gqa)),
                        ("V4_SLOTS", int(head_dim / 128)),
                        ("IS_SPARSE", flag(true)),
                        ("SPLIT_K", flag(false)),
                        ("SPLIT_BLK", int(QSA_SPLIT_BLK)),
                        ("QT", ty(Elem::BF16)),
                        ("GateT", ty(Elem::BF16)),
                        ("OutT", ty(Elem::F32)),
                    ],
                    &[
                        Arg::Buf(&q),
                        Arg::Buf(&gate),
                        Arg::Buf(&k_codes),
                        Arg::Buf(&v_codes),
                        Arg::Buf(&k_scales),
                        Arg::Buf(&v_scales),
                        Arg::Buf(&sel_pos_v),
                        Arg::Buf(&sel_cnt_v),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(num_kv_heads),
                        Arg::scalar_u32(0),
                        Arg::scalar_u32(max_sel),
                        Arg::scalar_u32(1),
                        Arg::scalar_f32(scale),
                    ],
                    &[&out_ref, &out_ref, &out_ref, &out_ref],
                    [num_kv_heads * gqa * 32, rows, 1],
                    [gqa * 32, 1, 1],
                )
                .unwrap();
            let t = backend.commit(batch);
            backend.wait(t).unwrap();

            let mut raw_n = vec![0u8; out_nax.bytes() as usize];
            let mut raw_r = vec![0u8; out_ref.bytes() as usize];
            backend.read(&out_nax.buf, 0, &mut raw_n).unwrap();
            backend.read(&out_ref.buf, 0, &mut raw_r).unwrap();
            let vn = host::decode_f32(Elem::F32, &raw_n);
            let vr = host::decode_f32(Elem::F32, &raw_r);
            let mut max_abs = 0.0f32;
            let mut err2 = 0.0f64;
            let mut ref2 = 0.0f64;
            for (&a, &b) in vn.iter().zip(vr.iter()) {
                assert!(a.is_finite(), "non-finite sparse NAX Q8 output");
                let d = (a - b).abs();
                max_abs = max_abs.max(d);
                err2 += f64::from(d) * f64::from(d);
                ref2 += f64::from(b) * f64::from(b);
            }
            let rel_rms = (err2 / ref2.max(1e-12)).sqrt();
            eprintln!(
                "QSA_SPARSE_PREFILL_NAX_Q8 (rows={rows}, my_len={my_len}) vs QSA_FAST_Q8: max_abs={max_abs:.4e} rel_rms={rel_rms:.4e}"
            );
            assert!(rel_rms < 2e-3, "sparse NAX Q8 rel_rms={rel_rms:.4e}");
            assert!(max_abs < 2e-2, "sparse NAX Q8 max_abs={max_abs:.4e}");
        }
    }

    #[test]
    #[ignore = "M5 Max T1 long-context QSA sparse prefill A/B (10L, M=2048 at ctx=8K/16K/32K/128K)"]
    fn qsa_longctx_sparse_ab_bench() {
        let backend = Arc::new(metal().unwrap());
        let kit = Kit::new(backend.clone()).unwrap();
        let num_q_heads = 16u32;
        let num_kv_heads = 2u32;
        let head_dim = 256u32;
        let gqa = num_q_heads / num_kv_heads;
        let q_total = num_q_heads * head_dim;
        let kv_total = num_kv_heads * head_dim;
        let max_ctx = 131_072u32;
        let rows = 2048u32;
        let max_groups = max_ctx / 4;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q = kit
            .alloc_state(Elem::BF16, u64::from(rows * q_total))
            .unwrap();
        let gate = kit
            .alloc_state(Elem::BF16, u64::from(rows * q_total))
            .unwrap();
        let q_f16 = kit
            .alloc_state(Elem::F16, u64::from(rows * q_total))
            .unwrap();
        let out = kit
            .alloc_state(Elem::BF16, u64::from(rows * q_total))
            .unwrap();
        let dummy_f32 = kit.alloc_state(Elem::F32, 4).unwrap();
        let k_codes = kit
            .alloc_state(Elem::U8, u64::from(max_ctx) * u64::from(kv_total))
            .unwrap();
        let v_codes = kit
            .alloc_state(Elem::U8, u64::from(max_ctx) * u64::from(kv_total))
            .unwrap();
        let k_scales = kit
            .alloc_state(Elem::F32, u64::from(max_ctx) * u64::from(num_kv_heads))
            .unwrap();
        let v_scales = kit
            .alloc_state(Elem::F32, u64::from(max_ctx) * u64::from(num_kv_heads))
            .unwrap();
        let q_idx = kit
            .alloc_state(Elem::F32, u64::from(rows) * 4 * 128)
            .unwrap();
        let k_groups = kit
            .alloc_state(Elem::F16, u64::from(max_groups) * 128)
            .unwrap();

        let time10 = |f: &mut dyn FnMut(&mut gpu_rt::metal::MetalBatch)| -> f64 {
            for _ in 0..1 {
                let mut b = backend.begin();
                f(&mut b);
                let t = backend.commit(b);
                backend.wait(t).unwrap();
            }
            let mut xs = Vec::with_capacity(5);
            for _ in 0..5 {
                let mut b = backend.begin();
                f(&mut b);
                let t = backend.commit(b);
                backend.wait(t).unwrap();
                xs.push(backend.last_batch_timing().gpu_seconds * 1e3 * 10.0);
            }
            xs.sort_by(f64::total_cmp);
            xs[xs.len() / 2]
        };

        println!("\n=== T1 QSA Long-Context Sparse Prefill A/B (10L, M=2048, M5 Max gpu_ms) ===");
        println!(
            "    ctx | idx_scalar | idx_nax+h12 | att_scalar | att_nax_sp | total_base | total_T1 | speedup"
        );
        for &ctx in &[8_192u32, 16_384, 32_768, 131_072] {
            let pos0 = ctx - rows;

            // Indexer scalar (baseline)
            let idx_base = time10(&mut |batch| {
                let _ = crate::qsa_indexer::encode_score_and_select_topk_mode(
                    &kit, batch, &q_idx, &k_groups, rows, pos0, 4, 1, 128, 4, 2048, true,
                )
                .unwrap();
            });

            // Indexer T1 NAX + HIST12
            let idx_nax = time10(&mut |batch| {
                let _ = crate::qsa_indexer::encode_score_and_select_topk_mode(
                    &kit, batch, &q_idx, &k_groups, rows, pos0, 4, 1, 128, 4, 2048, false,
                )
                .unwrap();
            });

            // Prepare valid selected_pos/counts for sparse attend bench
            let mut b0 = backend.begin();
            let sel = crate::qsa_indexer::encode_score_and_select_topk(
                &kit, &mut b0, &q_idx, &k_groups, rows, pos0, 4, 1, 128, 4, 2048,
            )
            .unwrap();
            let sel_pos = kit.alloc_state(Elem::U32, sel.selected_pos.len).unwrap();
            let sel_cnt = kit.alloc_state(Elem::U32, sel.selected_counts.len).unwrap();
            kit.ops.copy(&mut b0, &sel.selected_pos, &sel_pos).unwrap();
            kit.ops
                .copy(&mut b0, &sel.selected_counts, &sel_cnt)
                .unwrap();
            backend.wait(backend.commit(b0)).unwrap();

            let att_base = time10(&mut |batch| {
                QSA_FAST_Q8
                    .run(
                        &kit,
                        batch,
                        &[
                            ("GQA", int(gqa)),
                            ("V4_SLOTS", int(2)),
                            ("IS_SPARSE", flag(true)),
                            ("SPLIT_K", flag(false)),
                            ("SPLIT_BLK", int(QSA_SPLIT_BLK)),
                            ("QT", ty(Elem::BF16)),
                            ("GateT", ty(Elem::BF16)),
                            ("OutT", ty(Elem::BF16)),
                        ],
                        &[
                            Arg::Buf(&q),
                            Arg::Buf(&gate),
                            Arg::Buf(&k_codes),
                            Arg::Buf(&v_codes),
                            Arg::Buf(&k_scales),
                            Arg::Buf(&v_scales),
                            Arg::Buf(&sel_pos),
                            Arg::Buf(&sel_cnt),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(num_kv_heads),
                            Arg::scalar_u32(0),
                            Arg::scalar_u32(sel.max_sel),
                            Arg::scalar_u32(1),
                            Arg::scalar_f32(scale),
                        ],
                        &[&out, &dummy_f32, &dummy_f32, &dummy_f32],
                        [num_kv_heads * gqa * 32, rows, 1],
                        [gqa * 32, 1, 1],
                    )
                    .unwrap();
            });

            let nax_hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([128, 1, 1]),
                max_threads_per_threadgroup: Some(128),
                persistent: false,
            };
            let att_nax = time10(&mut |batch| {
                QSA_PACK_Q_GQA
                    .run(
                        &kit,
                        batch,
                        &[("QT", ty(Elem::BF16))],
                        &[
                            Arg::Buf(&q),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(num_q_heads),
                            Arg::scalar_u32(num_kv_heads),
                            Arg::scalar_f32(scale),
                        ],
                        &[&q_f16],
                        [64, num_q_heads, rows],
                        [64, 1, 1],
                    )
                    .unwrap();
                QSA_SPARSE_PREFILL_NAX_Q8
                    .run_with_hints(
                        &kit,
                        batch,
                        &[
                            ("GQA", int(gqa)),
                            ("GateT", ty(Elem::BF16)),
                            ("OutT", ty(Elem::BF16)),
                        ],
                        &[
                            Arg::Buf(&q_f16),
                            Arg::Buf(&gate),
                            Arg::Buf(&k_codes),
                            Arg::Buf(&v_codes),
                            Arg::Buf(&k_scales),
                            Arg::Buf(&v_scales),
                            Arg::Buf(&sel_pos),
                            Arg::Buf(&sel_cnt),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(num_kv_heads),
                            Arg::scalar_u32(sel.max_sel),
                        ],
                        &[&out],
                        [rows * 128, num_kv_heads, 1],
                        [128, 1, 1],
                        nax_hints,
                    )
                    .unwrap();
            });

            let tot_base = idx_base + att_base;
            let tot_t1 = idx_nax + att_nax;
            println!(
                "  {ctx:6} | {idx_base:10.2} | {idx_nax:11.2} | {att_base:10.2} | {att_nax:10.2} | {tot_base:10.2} | {tot_t1:8.2} | {:6.2}x",
                tot_base / tot_t1
            );
        }
    }
}
