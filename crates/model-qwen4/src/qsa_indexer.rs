//! Compressed MQA Indexer for Qwen Sparse Attention — QSA (`msl/qwen4_qsa_indexer.metal`).
//!
//! Scales QSA cleanly from `L > indexer_budget` (`2048`) up to `1,048,576` tokens with
//! constant `O(indexer_budget)` KV attention compute and `64 B/tok/layer` compressed indexer
//! memory (`64 MiB/layer` F16 at `1M` ctx, matching `bill.rs` and `PLAN-qwen4-35b-a3b.md §2.2 & §3.4`).

use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, Elem, PipelineHints, View};
use hrnax_kernels::HwClass;

use crate::config::TextConfig;
use crate::error::{Qwen4Error, Result};
use crate::gpu::{K, Kit, count, flag, int};
use crate::gpu_weights::{GpuLinear, GpuPackLoader};
use crate::vision::rope::mrope_axis_map;

const QSA_IDX_MSL: &str = include_str!("../msl/qwen4_qsa_indexer.metal");

const QSA_IDX_Q_NORM_ROPE: K = K {
    name: "qwen4_qsa_idx_q_norm_rope",
    header: "#define QWEN4_QSA_IDX_Q_NORM_ROPE 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "iqk",
        "q_layernorm",
        "inv_freq",
        "rows",
        "idx_n_heads",
        "idx_kv_heads",
        "idx_head_dim",
        "idx_rotary_dim",
        "pos0",
        "eps",
    ],
    outputs: &["q_idx"],
};

const QSA_IDX_Q_NORM_MROPE: K = K {
    name: "qwen4_qsa_idx_q_norm_mrope",
    header: "#define QWEN4_QSA_IDX_Q_NORM_MROPE 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "iqk",
        "q_layernorm",
        "inv_freq",
        "pos3d",
        "mrope_axis",
        "rows",
        "idx_n_heads",
        "idx_kv_heads",
        "idx_head_dim",
        "idx_rotary_dim",
        "eps",
    ],
    outputs: &["q_idx"],
};

const QSA_IDX_COMPRESS_GROUPS: K = K {
    name: "qwen4_qsa_idx_compress_groups",
    header: "#define QWEN4_QSA_IDX_COMPRESS_GROUPS 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "iqk",
        "k_raw_tail",
        "k_layernorm",
        "inv_freq",
        "start_group",
        "num_new_groups",
        "pos0",
        "rope_delta",
        "compress_ratio",
        "idx_n_heads",
        "idx_kv_heads",
        "idx_head_dim",
        "idx_rotary_dim",
        "eps",
    ],
    outputs: &["k_groups"],
};

const QSA_IDX_COMPRESS_GROUPS_MROPE: K = K {
    name: "qwen4_qsa_idx_compress_groups_mrope",
    header: "#define QWEN4_QSA_IDX_COMPRESS_GROUPS_MROPE 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "iqk",
        "k_raw_tail",
        "k_layernorm",
        "inv_freq",
        "group_pos3d",
        "mrope_axis",
        "start_group",
        "num_new_groups",
        "pos0",
        "compress_ratio",
        "idx_n_heads",
        "idx_kv_heads",
        "idx_head_dim",
        "idx_rotary_dim",
        "eps",
    ],
    outputs: &["k_groups"],
};

const QSA_IDX_UPDATE_TAIL: K = K {
    name: "qwen4_qsa_idx_update_tail",
    header: "#define QWEN4_QSA_IDX_UPDATE_TAIL 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "iqk",
        "copy_start_pos",
        "copy_count",
        "tail_start_pos",
        "pos0",
        "idx_n_heads",
        "idx_kv_heads",
        "idx_head_dim",
    ],
    outputs: &["k_raw_tail"],
};

const QSA_IDX_SCORE_GROUPS: K = K {
    name: "qwen4_qsa_idx_score_groups",
    header: "#define QWEN4_QSA_IDX_SCORE_GROUPS 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "q_idx",
        "k_groups",
        "rows",
        "score_stride",
        "pos0",
        "compress_ratio",
        "budget",
        "idx_n_heads",
        "idx_kv_heads",
        "idx_head_dim",
        "inv_sqrt_idx",
    ],
    outputs: &["scores"],
};

const QSA_IDX_SELECT_TOPK: K = K {
    name: "qwen4_qsa_idx_select_topk",
    header: "#define QWEN4_QSA_IDX_SELECT_TOPK 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "scores",
        "rows",
        "score_stride",
        "pos0",
        "compress_ratio",
        "budget",
        "group_budget",
        "max_sel",
    ],
    outputs: &["selected_pos", "selected_counts"],
};

const QSA_IDX_Q_NORM_ROPE_TREE: K = K {
    name: "qwen4_qsa_idx_q_norm_rope_tree",
    header: "#define QWEN4_QSA_IDX_Q_NORM_ROPE_TREE 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "iqk",
        "q_layernorm",
        "inv_freq",
        "node_depths",
        "rows",
        "idx_n_heads",
        "idx_kv_heads",
        "idx_head_dim",
        "idx_rotary_dim",
        "pos0",
        "eps",
    ],
    outputs: &["q_idx"],
};

const QSA_IDX_SCORE_GROUPS_TREE: K = K {
    name: "qwen4_qsa_idx_score_groups_tree",
    header: "#define QWEN4_QSA_IDX_SCORE_GROUPS_TREE 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "q_idx",
        "k_groups",
        "k_raw_tail",
        "iqk",
        "k_layernorm",
        "inv_freq",
        "node_depths",
        "tree_anc",
        "rows",
        "score_stride",
        "pos0",
        "rope_delta",
        "compress_ratio",
        "budget",
        "idx_n_heads",
        "idx_kv_heads",
        "idx_head_dim",
        "idx_rotary_dim",
        "inv_sqrt_idx",
        "eps",
    ],
    outputs: &["scores"],
};

const QSA_IDX_SELECT_TOPK_TREE: K = K {
    name: "qwen4_qsa_idx_select_topk_tree",
    header: "#define QWEN4_QSA_IDX_SELECT_TOPK_TREE 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "scores",
        "node_depths",
        "tree_anc",
        "rows",
        "score_stride",
        "pos0",
        "compress_ratio",
        "budget",
        "group_budget",
        "max_sel",
    ],
    outputs: &["selected_pos", "selected_counts"],
};

const QSA_IDX_PREP_POOL: K = K {
    name: "qwen4_qsa_idx_prep_pool",
    header: "#define QWEN4_QSA_IDX_PREP_POOL 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "iqk",
        "k_raw_tail",
        "q_layernorm",
        "k_layernorm",
        "inv_freq",
        "rows",
        "start_group",
        "num_new_groups",
        "pos0",
        "rope_pos0",
        "rope_delta",
        "compress_ratio",
        "idx_n_heads",
        "idx_kv_heads",
        "idx_head_dim",
        "idx_rotary_dim",
        "eps",
    ],
    outputs: &["q_idx", "k_groups"],
};

const QSA_IDX_SCORE_GROUPS_NAX: K = K {
    name: "qwen4_qsa_idx_score_groups_nax",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_QSA_IDX_SCORE_GROUPS_NAX 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "q_idx",
        "k_groups",
        "tile_t0",
        "tile_rows",
        "score_stride",
        "pos0",
        "compress_ratio",
        "budget",
        "idx_n_heads",
        "inv_sqrt_idx",
    ],
    outputs: &["scores_f16"],
};

const QSA_IDX_SELECT_TOPK_HIST12: K = K {
    name: "qwen4_qsa_idx_select_topk_hist12",
    header: "#define QWEN4_QSA_IDX_SELECT_TOPK_HIST12 1\n",
    body: QSA_IDX_MSL,
    inputs: &[
        "scores_f16",
        "tile_t0",
        "tile_rows",
        "score_stride",
        "pos0",
        "compress_ratio",
        "budget",
        "group_budget",
        "max_sel",
    ],
    outputs: &["selected_pos", "selected_counts"],
};

/// GPU weights for one QSA layer's compressed MQA indexer.
pub(crate) struct QsaIndexerWeights<B: Backend> {
    pub idx_n_heads: u32,
    pub idx_kv_heads: u32,
    pub idx_head_dim: u32,
    pub idx_rotary_dim: u32,
    pub compress_ratio: u32,
    pub budget: u32,
    pub eps: f32,
    pub index_qk_proj: GpuLinear<B>,
    pub q_layernorm: View<B>,
    pub k_layernorm: View<B>,
    /// Precomputed FP32 RoPE inverse frequencies `[idx_rotary_dim / 2]` (computed in FP64 on host).
    pub inv_freq: View<B>,
    /// Precomputed interleaved mRoPE axis map (`0=T, 1=H, 2=W`) `[idx_rotary_dim / 2]`.
    pub mrope_axis: View<B>,
}

/// Per-layer mutable GPU state for the compressed MQA indexer.
pub(crate) struct QsaIndexerState<B: Backend> {
    /// Completed compressed indexer keys: F16 `[max_groups, idx_kv_heads, idx_head_dim]`.
    pub k_groups: View<B>,
    /// Rolling unfinished tail of raw FP32 `K_idx` vectors (`0..compress_ratio-1` tokens):
    /// F32 `[compress_ratio, idx_kv_heads, idx_head_dim]`.
    pub k_raw_tail: View<B>,
    pub max_groups: u32,
    pub compress_ratio: u32,
    pub idx_kv_heads: u32,
    pub idx_head_dim: u32,
    /// Number of complete compressed groups committed (`seq_len / compress_ratio`).
    pub num_complete_groups: u32,
    /// Number of raw tokens buffered in `k_raw_tail` (`seq_len % compress_ratio`).
    pub tail_len: u32,
    /// Exact 3D mRoPE position `[t, h, w]` of the first token buffered in `k_raw_tail`.
    pub tail_start_pos3d: [u32; 3],
    /// True when `tail_start_pos3d` carries distinct `(t, h, w)` coordinates from a multimodal span.
    pub tail_is_3d: bool,
}

/// Scratch outputs of sparse top-K selection for one batch of `rows` queries.
pub(crate) struct SparseSelection<B: Backend> {
    /// Selected KV token positions per query: U32 `[rows, max_sel]`.
    pub selected_pos: View<B>,
    /// Number of valid selected KV token positions per query: U32 `[rows]`.
    pub selected_counts: View<B>,
    /// Stride (`max_sel`) per query row in `selected_pos`.
    pub max_sel: u32,
}

impl<B: Backend> QsaIndexerWeights<B> {
    pub fn load(loader: &GpuPackLoader<'_, B>, layer_idx: usize, tc: &TextConfig) -> Result<Self> {
        let h = tc.hidden_size;
        let idx_out = (tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim;
        let idx_rdim = tc.rotary_dim().min(tc.indexer_head_dim);
        let sa = format!("layers.{layer_idx}.self_attn");

        let half_r = (idx_rdim / 2) as usize;
        let theta_f64 = f64::from(tc.rope_theta);
        let rdim_f64 = f64::from(idx_rdim);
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
            idx_n_heads: tc.indexer_n_heads,
            idx_kv_heads: tc.indexer_kv_heads,
            idx_head_dim: tc.indexer_head_dim,
            idx_rotary_dim: idx_rdim,
            compress_ratio: tc.indexer_compress_ratio,
            budget: tc.indexer_budget,
            eps: tc.rms_norm_eps,
            index_qk_proj: loader.load_linear_2d(
                &format!("{sa}.indexer.index_qk_proj"),
                idx_out,
                h,
            )?,
            q_layernorm: loader.load_delta_norm_f32(
                &format!("{sa}.indexer.q_layernorm.weight"),
                tc.indexer_head_dim as usize,
            )?,
            k_layernorm: loader.load_delta_norm_f32(
                &format!("{sa}.indexer.k_layernorm.weight"),
                tc.indexer_head_dim as usize,
            )?,
            inv_freq: loader.upload_f32_vec(&inv_freq_vals)?,
            mrope_axis,
        })
    }

    pub fn new_state(&self, kit: &Kit<B>, max_ctx: u32) -> Result<QsaIndexerState<B>> {
        let comp = self.compress_ratio.max(1);
        let max_groups = max_ctx.div_ceil(comp).max(1);
        let idx_k_len = u64::from(self.idx_kv_heads) * u64::from(self.idx_head_dim);
        let k_groups = kit.alloc_state(Elem::F16, u64::from(max_groups) * idx_k_len)?;
        let k_raw_tail = kit.alloc_state(Elem::F32, u64::from(comp) * idx_k_len)?;
        Ok(QsaIndexerState {
            k_groups,
            k_raw_tail,
            max_groups,
            compress_ratio: comp,
            idx_kv_heads: self.idx_kv_heads,
            idx_head_dim: self.idx_head_dim,
            num_complete_groups: 0,
            tail_len: 0,
            tail_start_pos3d: [0, 0, 0],
            tail_is_3d: false,
        })
    }

    /// Returns `true` when at least one token in `[pos0, pos0 + rows)` exceeds `indexer_budget`
    /// and has more complete groups than `group_budget` (truly sparse regime).
    pub fn needs_sparse(&self, pos0: u32, rows: u32) -> bool {
        let end_pos = pos0 + rows;
        if end_pos <= self.budget {
            return false;
        }
        let group_budget = self.budget / self.compress_ratio;
        let max_complete = end_pos / self.compress_ratio;
        max_complete > group_budget
    }

    /// Output width of `index_qk_proj`: `(idx_n_heads + idx_kv_heads) * idx_head_dim`.
    pub fn idx_out_dim(&self) -> u32 {
        (self.idx_n_heads + self.idx_kv_heads) * self.idx_head_dim
    }

    /// Compresses all newly completed groups into `state.k_groups` and updates `state.k_raw_tail`
    /// from an already-projected `iqk` buffer (`[rows, (idx_n_heads + idx_kv_heads) * idx_head_dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_iqk(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &mut QsaIndexerState<B>,
        iqk: &View<B>,
        rows: u32,
        pos0: u32,
        rope_pos0: u32,
        pos3d_host: Option<&[[u32; 3]]>,
    ) -> Result<()> {
        let comp = self.compress_ratio;
        let end_pos = pos0 + rows;
        let start_group = pos0 / comp;
        let end_group = end_pos / comp;

        if end_group > state.max_groups {
            return Err(Qwen4Error::InvalidInput(format!(
                "qsa indexer group overflow: end_group {end_group} > max_groups {}",
                state.max_groups
            )));
        }

        let rope_delta = pos0.wrapping_sub(rope_pos0);

        // 1. Compress all newly completed groups [start_group, end_group) in parallel.
        if end_group > start_group {
            let num_new_groups = end_group - start_group;
            let gx = count("qsa_idx_compress", u64::from(self.idx_kv_heads) * 32)?;
            let group_x = gx.min(256);
            let use_mrope = pos3d_host.is_some() || (state.tail_len > 0 && state.tail_is_3d);
            if use_mrope {
                let mut gp = Vec::with_capacity(num_new_groups as usize * 3);
                for g in start_group..end_group {
                    let g_start = g * comp;
                    let p3 = if g_start < pos0 {
                        state.tail_start_pos3d
                    } else if let Some(p3s) = pos3d_host {
                        p3s[(g_start - pos0) as usize]
                    } else {
                        let rp = g_start.wrapping_sub(rope_delta);
                        [rp, rp, rp]
                    };
                    gp.extend_from_slice(&p3);
                }
                let gp_view = kit.ops.scratch(batch, Elem::U32, gp.len() as u64)?;
                kit.backend()
                    .write(&gp_view.buf, gp_view.offset, &host::u32_bytes(&gp))?;
                QSA_IDX_COMPRESS_GROUPS_MROPE.run(
                    kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(iqk),
                        Arg::Buf(&state.k_raw_tail),
                        Arg::Buf(&self.k_layernorm),
                        Arg::Buf(&self.inv_freq),
                        Arg::Buf(&gp_view),
                        Arg::Buf(&self.mrope_axis),
                        Arg::scalar_u32(start_group),
                        Arg::scalar_u32(num_new_groups),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_u32(comp),
                        Arg::scalar_u32(self.idx_n_heads),
                        Arg::scalar_u32(self.idx_kv_heads),
                        Arg::scalar_u32(self.idx_head_dim),
                        Arg::scalar_u32(self.idx_rotary_dim),
                        Arg::scalar_f32(self.eps),
                    ],
                    &[&state.k_groups],
                    [gx, num_new_groups, 1],
                    [group_x, 1, 1],
                )?;
            } else {
                QSA_IDX_COMPRESS_GROUPS.run(
                    kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(iqk),
                        Arg::Buf(&state.k_raw_tail),
                        Arg::Buf(&self.k_layernorm),
                        Arg::Buf(&self.inv_freq),
                        Arg::scalar_u32(start_group),
                        Arg::scalar_u32(num_new_groups),
                        Arg::scalar_u32(pos0),
                        Arg::scalar_u32(rope_delta),
                        Arg::scalar_u32(comp),
                        Arg::scalar_u32(self.idx_n_heads),
                        Arg::scalar_u32(self.idx_kv_heads),
                        Arg::scalar_u32(self.idx_head_dim),
                        Arg::scalar_u32(self.idx_rotary_dim),
                        Arg::scalar_f32(self.eps),
                    ],
                    &[&state.k_groups],
                    [gx, num_new_groups, 1],
                    [group_x, 1, 1],
                )?;
            }
        }

        // 2. Update rolling unfinished tail with any incoming tokens in [max(tail_start, pos0), end_pos).
        let tail_start = end_group * comp;
        let copy_start = tail_start.max(pos0);
        if end_pos > copy_start {
            let copy_count = end_pos - copy_start;
            let idx_k_len = self.idx_kv_heads * self.idx_head_dim;
            let group_x = idx_k_len.min(256);
            QSA_IDX_UPDATE_TAIL.run(
                kit,
                batch,
                &[],
                &[
                    Arg::Buf(iqk),
                    Arg::scalar_u32(copy_start),
                    Arg::scalar_u32(copy_count),
                    Arg::scalar_u32(tail_start),
                    Arg::scalar_u32(pos0),
                    Arg::scalar_u32(self.idx_n_heads),
                    Arg::scalar_u32(self.idx_kv_heads),
                    Arg::scalar_u32(self.idx_head_dim),
                ],
                &[&state.k_raw_tail],
                [idx_k_len, copy_count, 1],
                [group_x, 1, 1],
            )?;
            if tail_start >= pos0 {
                if let Some(p3s) = pos3d_host {
                    let p = p3s[(tail_start - pos0) as usize];
                    state.tail_start_pos3d = p;
                    state.tail_is_3d = p[0] != p[1] || p[0] != p[2];
                } else {
                    let rp = rope_pos0 + (tail_start - pos0);
                    state.tail_start_pos3d = [rp, rp, rp];
                    state.tail_is_3d = false;
                }
            }
        } else if end_pos == tail_start {
            state.tail_start_pos3d = [0, 0, 0];
            state.tail_is_3d = false;
        }

        state.num_complete_groups = end_group;
        state.tail_len = end_pos - tail_start;
        Ok(())
    }

    /// Runs `QSA_IDX_PREP_POOL` (1D RoPE) + `encode_score_and_select_topk` in one fused front-end.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_and_select_sparse_1d(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &mut QsaIndexerState<B>,
        iqk: &View<B>,
        rows: u32,
        pos0: u32,
        rope_pos0: u32,
    ) -> Result<SparseSelection<B>> {
        let comp = self.compress_ratio;
        let end_pos = pos0 + rows;
        let start_group = pos0 / comp;
        let end_group = end_pos / comp;
        if end_group > state.max_groups {
            return Err(Qwen4Error::InvalidInput(format!(
                "qsa indexer group overflow: end_group {end_group} > max_groups {}",
                state.max_groups
            )));
        }

        let num_new_groups = end_group.saturating_sub(start_group);
        let tail_start = end_group * comp;
        let copy_start = tail_start.max(pos0);
        let copy_count = end_pos.saturating_sub(copy_start);
        let rope_delta = pos0.wrapping_sub(rope_pos0);

        let idx_q_len = self.idx_n_heads * self.idx_head_dim;
        let q_idx = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(idx_q_len))?;

        let gx_max = count(
            "qsa_idx_prep_pool",
            u64::from(self.idx_n_heads.max(self.idx_kv_heads)) * 32,
        )?;
        let group_x = gx_max.min(256);
        let total_y = rows + num_new_groups;

        QSA_IDX_PREP_POOL.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(iqk),
                Arg::Buf(&state.k_raw_tail),
                Arg::Buf(&self.q_layernorm),
                Arg::Buf(&self.k_layernorm),
                Arg::Buf(&self.inv_freq),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(start_group),
                Arg::scalar_u32(num_new_groups),
                Arg::scalar_u32(pos0),
                Arg::scalar_u32(rope_pos0),
                Arg::scalar_u32(rope_delta),
                Arg::scalar_u32(comp),
                Arg::scalar_u32(self.idx_n_heads),
                Arg::scalar_u32(self.idx_kv_heads),
                Arg::scalar_u32(self.idx_head_dim),
                Arg::scalar_u32(self.idx_rotary_dim),
                Arg::scalar_f32(self.eps),
            ],
            &[&q_idx, &state.k_groups],
            [gx_max, total_y, 1],
            [group_x, 1, 1],
        )?;

        if end_pos > copy_start {
            let idx_k_len = self.idx_kv_heads * self.idx_head_dim;
            let gx_tail = idx_k_len.min(256);
            QSA_IDX_UPDATE_TAIL.run(
                kit,
                batch,
                &[],
                &[
                    Arg::Buf(iqk),
                    Arg::scalar_u32(copy_start),
                    Arg::scalar_u32(copy_count),
                    Arg::scalar_u32(tail_start),
                    Arg::scalar_u32(pos0),
                    Arg::scalar_u32(self.idx_n_heads),
                    Arg::scalar_u32(self.idx_kv_heads),
                    Arg::scalar_u32(self.idx_head_dim),
                ],
                &[&state.k_raw_tail],
                [idx_k_len, copy_count, 1],
                [gx_tail, 1, 1],
            )?;
        }

        if copy_count > 0 && tail_start >= pos0 {
            let rp = rope_pos0 + (tail_start - pos0);
            state.tail_start_pos3d = [rp, rp, rp];
            state.tail_is_3d = false;
        } else if end_pos == tail_start {
            state.tail_start_pos3d = [0, 0, 0];
            state.tail_is_3d = false;
        }
        state.num_complete_groups = end_group;
        state.tail_len = end_pos - tail_start;

        encode_score_and_select_topk(
            kit,
            batch,
            &q_idx,
            &state.k_groups,
            rows,
            pos0,
            self.idx_n_heads,
            self.idx_kv_heads,
            self.idx_head_dim,
            self.compress_ratio,
            self.budget,
        )
    }

    /// Computes normalized + RoPE'd `Q_idx` from `iqk`, scores all complete groups, and runs exact
    /// deterministic Radix-Select top-`group_budget` selection + unfinished tail append on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn select_sparse(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaIndexerState<B>,
        iqk: &View<B>,
        rows: u32,
        pos0: u32,
        rope_pos0: u32,
        pos3d_gpu: Option<&View<B>>,
    ) -> Result<SparseSelection<B>> {
        let idx_q_len = self.idx_n_heads * self.idx_head_dim;
        let q_idx = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(idx_q_len))?;
        let gx_q = count("qsa_idx_q_norm", u64::from(self.idx_n_heads) * 32)?;
        let group_q = gx_q.min(256);

        if let Some(p3d) = pos3d_gpu {
            QSA_IDX_Q_NORM_MROPE.run(
                kit,
                batch,
                &[],
                &[
                    Arg::Buf(iqk),
                    Arg::Buf(&self.q_layernorm),
                    Arg::Buf(&self.inv_freq),
                    Arg::Buf(p3d),
                    Arg::Buf(&self.mrope_axis),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.idx_n_heads),
                    Arg::scalar_u32(self.idx_kv_heads),
                    Arg::scalar_u32(self.idx_head_dim),
                    Arg::scalar_u32(self.idx_rotary_dim),
                    Arg::scalar_f32(self.eps),
                ],
                &[&q_idx],
                [gx_q, rows, 1],
                [group_q, 1, 1],
            )?;
        } else {
            QSA_IDX_Q_NORM_ROPE.run(
                kit,
                batch,
                &[],
                &[
                    Arg::Buf(iqk),
                    Arg::Buf(&self.q_layernorm),
                    Arg::Buf(&self.inv_freq),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.idx_n_heads),
                    Arg::scalar_u32(self.idx_kv_heads),
                    Arg::scalar_u32(self.idx_head_dim),
                    Arg::scalar_u32(self.idx_rotary_dim),
                    Arg::scalar_u32(rope_pos0),
                    Arg::scalar_f32(self.eps),
                ],
                &[&q_idx],
                [gx_q, rows, 1],
                [group_q, 1, 1],
            )?;
        }

        encode_score_and_select_topk(
            kit,
            batch,
            &q_idx,
            &state.k_groups,
            rows,
            pos0,
            self.idx_n_heads,
            self.idx_kv_heads,
            self.idx_head_dim,
            self.compress_ratio,
            self.budget,
        )
    }

    /// Tree-aware sparse top-K selection over `[0, pos0 + node_depths[t]]` without mutating
    /// `state.k_groups` or `state.k_raw_tail`, mapping logical KV positions `>= pos0` to physical
    /// slots `pos0 + tree_anc[t, log - pos0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn select_sparse_tree(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &QsaIndexerState<B>,
        iqk: &View<B>,
        rows: u32,
        max_depth: u32,
        pos0: u32,
        rope_pos0: u32,
        node_depths: &View<B>,
        tree_anc: &View<B>,
    ) -> Result<SparseSelection<B>> {
        let q_idx = kit.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(self.idx_n_heads) * u64::from(self.idx_head_dim),
        )?;
        let gx_q = count("qsa_idx_q_norm_tree", u64::from(self.idx_n_heads) * 32)?;
        let group_q = gx_q.min(256);
        QSA_IDX_Q_NORM_ROPE_TREE.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(iqk),
                Arg::Buf(&self.q_layernorm),
                Arg::Buf(&self.inv_freq),
                Arg::Buf(node_depths),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.idx_n_heads),
                Arg::scalar_u32(self.idx_kv_heads),
                Arg::scalar_u32(self.idx_head_dim),
                Arg::scalar_u32(self.idx_rotary_dim),
                Arg::scalar_u32(rope_pos0),
                Arg::scalar_f32(self.eps),
            ],
            &[&q_idx],
            [gx_q, rows, 1],
            [group_q, 1, 1],
        )?;

        let comp = self.compress_ratio.max(1);
        let group_budget = self.budget / comp;
        let max_sel = self.budget.max(group_budget * comp) + comp.saturating_sub(1);
        let end_pos = pos0 + max_depth + 1;
        let score_stride = end_pos / comp;

        let scores = if score_stride > group_budget {
            let s = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(score_stride))?;
            let d_slots = self.idx_head_dim.div_ceil(32).max(1);
            let vec4 = self.idx_head_dim > 0 && self.idx_head_dim.is_multiple_of(128);
            let v4_slots = (self.idx_head_dim / 128).max(1);
            let inv_sqrt_idx = 1.0f32 / (self.idx_head_dim as f32).sqrt();
            let gx_s = count("qsa_idx_score_groups_tree", u64::from(score_stride) * 32)?;
            let group_s = gx_s.min(256);
            let rope_delta = pos0.wrapping_sub(rope_pos0) as i32;

            QSA_IDX_SCORE_GROUPS_TREE.run(
                kit,
                batch,
                &[
                    ("D_SLOTS", int(d_slots)),
                    ("VEC4", flag(vec4)),
                    ("V4_SLOTS", int(v4_slots)),
                ],
                &[
                    Arg::Buf(&q_idx),
                    Arg::Buf(&state.k_groups),
                    Arg::Buf(&state.k_raw_tail),
                    Arg::Buf(iqk),
                    Arg::Buf(&self.k_layernorm),
                    Arg::Buf(&self.inv_freq),
                    Arg::Buf(node_depths),
                    Arg::Buf(tree_anc),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(score_stride),
                    Arg::scalar_u32(pos0),
                    Arg::scalar_i32(rope_delta),
                    Arg::scalar_u32(comp),
                    Arg::scalar_u32(self.budget),
                    Arg::scalar_u32(self.idx_n_heads),
                    Arg::scalar_u32(self.idx_kv_heads),
                    Arg::scalar_u32(self.idx_head_dim),
                    Arg::scalar_u32(self.idx_rotary_dim),
                    Arg::scalar_f32(inv_sqrt_idx),
                    Arg::scalar_f32(self.eps),
                ],
                &[&s],
                [gx_s, rows, 1],
                [group_s, 1, 1],
            )?;
            s
        } else {
            kit.scratch(batch, Elem::F32, 1)?
        };

        let selected_pos = kit.scratch(batch, Elem::U32, u64::from(rows) * u64::from(max_sel))?;
        let selected_counts = kit.scratch(batch, Elem::U32, u64::from(rows))?;

        QSA_IDX_SELECT_TOPK_TREE.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(&scores),
                Arg::Buf(node_depths),
                Arg::Buf(tree_anc),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(score_stride),
                Arg::scalar_u32(pos0),
                Arg::scalar_u32(comp),
                Arg::scalar_u32(self.budget),
                Arg::scalar_u32(group_budget),
                Arg::scalar_u32(max_sel),
            ],
            &[&selected_pos, &selected_counts],
            [256, rows, 1],
            [256, 1, 1],
        )?;

        Ok(SparseSelection {
            selected_pos,
            selected_counts,
            max_sel,
        })
    }

    /// Diagnostic helper: computes exact selected KV positions for a single probe hidden vector
    /// `x_hidden` at absolute position `pos` against the layer's current `k_groups` cache.
    pub fn probe_selected_positions(
        &self,
        kit: &Kit<B>,
        state: &QsaIndexerState<B>,
        x_hidden: &[f32],
        pos: u32,
    ) -> Result<Vec<u32>> {
        let mut batch = kit.backend().begin();
        let x_view = kit.scratch(&mut batch, Elem::F32, x_hidden.len() as u64)?;
        kit.backend().write(
            &x_view.buf,
            x_view.offset,
            &host::encode_f32(Elem::F32, x_hidden),
        )?;

        let idx_out = (self.idx_n_heads + self.idx_kv_heads) * self.idx_head_dim;
        let iqk = kit.scratch(&mut batch, Elem::F32, u64::from(idx_out))?;
        self.index_qk_proj
            .forward(kit, &mut batch, &x_view, 1, &iqk)?;

        let sel = self.select_sparse(kit, &mut batch, state, &iqk, 1, pos, pos, None)?;

        let out_pos = kit.alloc_state(Elem::U32, u64::from(sel.max_sel))?;
        let out_cnt = kit.alloc_state(Elem::U32, 1)?;
        kit.ops.copy(&mut batch, &sel.selected_pos, &out_pos)?;
        kit.ops.copy(&mut batch, &sel.selected_counts, &out_cnt)?;

        let ticket = kit.backend().commit(batch);
        kit.backend().wait(ticket)?;

        let mut cnt_bytes = [0u8; 4];
        kit.backend()
            .read(&out_cnt.buf, out_cnt.offset, &mut cnt_bytes)?;
        let count_val = u32::from_le_bytes(cnt_bytes) as usize;

        let mut pos_bytes = vec![0u8; count_val * 4];
        if count_val > 0 {
            kit.backend()
                .read(&out_pos.buf, out_pos.offset, &mut pos_bytes)?;
        }
        let mut result = Vec::with_capacity(count_val);
        for &chunk in pos_bytes.as_chunks::<4>().0 {
            result.push(u32::from_le_bytes(chunk));
        }
        Ok(result)
    }
}

/// Encodes parallel MQA group scoring + exact deterministic top-K selection +
/// group expansion + unfinished tail append into `batch`.
///
/// Uses Metal 4 NAX `matmul2d` (`F16` scores) + 12-bit (`4096`-bin) TG histogram selection when
/// `HwClass::Nax && idx_head_dim == 128 && idx_kv_heads == 1 && idx_n_heads == 4 && rows >= 16`
/// (unless `QWEN4_QSA_IDX_SCALAR=1`), tiling queries in `256`-row sub-batches when `rows * score_stride`
/// is large so scratch stays bounded (`<= 128 MiB` even at `1M` context).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_score_and_select_topk<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    q_idx: &View<B>,
    k_groups: &View<B>,
    rows: u32,
    pos0: u32,
    idx_n_heads: u32,
    idx_kv_heads: u32,
    idx_head_dim: u32,
    compress_ratio: u32,
    budget: u32,
) -> Result<SparseSelection<B>> {
    let force_scalar = std::env::var_os("QWEN4_QSA_IDX_SCALAR")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    encode_score_and_select_topk_mode(
        kit,
        batch,
        q_idx,
        k_groups,
        rows,
        pos0,
        idx_n_heads,
        idx_kv_heads,
        idx_head_dim,
        compress_ratio,
        budget,
        force_scalar,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_score_and_select_topk_mode<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    q_idx: &View<B>,
    k_groups: &View<B>,
    rows: u32,
    pos0: u32,
    idx_n_heads: u32,
    idx_kv_heads: u32,
    idx_head_dim: u32,
    compress_ratio: u32,
    budget: u32,
    force_scalar: bool,
) -> Result<SparseSelection<B>> {
    const ROW_TILE: u32 = 256;
    let comp = compress_ratio.max(1);
    let group_budget = budget / comp;
    let max_sel = budget.max(group_budget * comp) + comp.saturating_sub(1);
    let end_pos = pos0 + rows;
    let score_stride = end_pos / comp;

    let selected_pos = kit.scratch(batch, Elem::U32, u64::from(rows) * u64::from(max_sel))?;
    let selected_counts = kit.scratch(batch, Elem::U32, u64::from(rows))?;

    let use_nax_hist = !force_scalar
        && kit.hrnax.hw_class() == HwClass::Nax
        && idx_head_dim == 128
        && idx_kv_heads == 1
        && idx_n_heads == 4
        && rows >= 16
        && score_stride > group_budget;

    if use_nax_hist {
        let tile_cap = if rows > ROW_TILE
            && (u64::from(rows) * u64::from(score_stride) > 8_388_608 || score_stride > 4096)
        {
            ROW_TILE
        } else {
            rows
        };
        let scores_f16 = kit.scratch(
            batch,
            Elem::F16,
            u64::from(tile_cap) * u64::from(score_stride),
        )?;
        let inv_sqrt_idx = 1.0f32 / (idx_head_dim as f32).sqrt();
        let gx_nax = count(
            "qsa_idx_score_nax",
            u64::from(score_stride.div_ceil(64)) * 128,
        )?;
        let nax_hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([128, 1, 1]),
            max_threads_per_threadgroup: Some(128),
            persistent: false,
        };

        let mut tile_t0 = 0u32;
        while tile_t0 < rows {
            let tile_rows = (rows - tile_t0).min(tile_cap);
            let gy_nax = count("qsa_idx_score_nax_y", u64::from(tile_rows.div_ceil(32)))?;
            QSA_IDX_SCORE_GROUPS_NAX.run_with_hints(
                kit,
                batch,
                &[],
                &[
                    Arg::Buf(q_idx),
                    Arg::Buf(k_groups),
                    Arg::scalar_u32(tile_t0),
                    Arg::scalar_u32(tile_rows),
                    Arg::scalar_u32(score_stride),
                    Arg::scalar_u32(pos0),
                    Arg::scalar_u32(comp),
                    Arg::scalar_u32(budget),
                    Arg::scalar_u32(idx_n_heads),
                    Arg::scalar_f32(inv_sqrt_idx),
                ],
                &[&scores_f16],
                [gx_nax, gy_nax, 1],
                [128, 1, 1],
                nax_hints,
            )?;

            QSA_IDX_SELECT_TOPK_HIST12.run(
                kit,
                batch,
                &[],
                &[
                    Arg::Buf(&scores_f16),
                    Arg::scalar_u32(tile_t0),
                    Arg::scalar_u32(tile_rows),
                    Arg::scalar_u32(score_stride),
                    Arg::scalar_u32(pos0),
                    Arg::scalar_u32(comp),
                    Arg::scalar_u32(budget),
                    Arg::scalar_u32(group_budget),
                    Arg::scalar_u32(max_sel),
                ],
                &[&selected_pos, &selected_counts],
                [256, tile_rows, 1],
                [256, 1, 1],
            )?;
            tile_t0 += tile_rows;
        }

        return Ok(SparseSelection {
            selected_pos,
            selected_counts,
            max_sel,
        });
    }

    let scores = if score_stride > group_budget {
        let s = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(score_stride))?;
        let d_slots = idx_head_dim.div_ceil(32).max(1);
        let vec4 = idx_head_dim > 0 && idx_head_dim.is_multiple_of(128);
        let v4_slots = (idx_head_dim / 128).max(1);
        let inv_sqrt_idx = 1.0f32 / (idx_head_dim as f32).sqrt();
        let gx_s = count("qsa_idx_score_groups", u64::from(score_stride) * 32)?;
        let group_s = gx_s.min(256);

        QSA_IDX_SCORE_GROUPS.run(
            kit,
            batch,
            &[
                ("D_SLOTS", int(d_slots)),
                ("VEC4", flag(vec4)),
                ("V4_SLOTS", int(v4_slots)),
            ],
            &[
                Arg::Buf(q_idx),
                Arg::Buf(k_groups),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(score_stride),
                Arg::scalar_u32(pos0),
                Arg::scalar_u32(comp),
                Arg::scalar_u32(budget),
                Arg::scalar_u32(idx_n_heads),
                Arg::scalar_u32(idx_kv_heads),
                Arg::scalar_u32(idx_head_dim),
                Arg::scalar_f32(inv_sqrt_idx),
            ],
            &[&s],
            [gx_s, rows, 1],
            [group_s, 1, 1],
        )?;
        s
    } else {
        // Uniform fast-path inside SELECT_TOPK will not read `scores`.
        kit.scratch(batch, Elem::F32, 1)?
    };

    QSA_IDX_SELECT_TOPK.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(&scores),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(score_stride),
            Arg::scalar_u32(pos0),
            Arg::scalar_u32(comp),
            Arg::scalar_u32(budget),
            Arg::scalar_u32(group_budget),
            Arg::scalar_u32(max_sel),
        ],
        &[&selected_pos, &selected_counts],
        [256, rows, 1],
        [256, 1, 1],
    )?;

    Ok(SparseSelection {
        selected_pos,
        selected_counts,
        max_sel,
    })
}

/// Standalone GPU test & long-context scaling helper: runs `qsa_indexer_score_groups` and
/// `qsa_indexer_select_topk` directly on `q_idx` (F32 `[rows, idx_n_heads, idx_head_dim]`) and
/// `k_groups` (F16 `[num_groups, idx_kv_heads, idx_head_dim]`) and returns the exact selected
/// KV token positions for each of the `rows` queries starting at `pos0`.
#[allow(clippy::too_many_arguments)]
pub fn score_and_select_topk_gpu<B: Backend>(
    kit: &Kit<B>,
    q_idx: &View<B>,
    k_groups: &View<B>,
    rows: u32,
    pos0: u32,
    idx_n_heads: u32,
    idx_kv_heads: u32,
    idx_head_dim: u32,
    compress_ratio: u32,
    budget: u32,
) -> Result<Vec<Vec<u32>>> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    let mut batch = kit.backend().begin();
    let sel = encode_score_and_select_topk(
        kit,
        &mut batch,
        q_idx,
        k_groups,
        rows,
        pos0,
        idx_n_heads,
        idx_kv_heads,
        idx_head_dim,
        compress_ratio,
        budget,
    )?;

    let out_pos = kit.alloc_state(Elem::U32, u64::from(rows) * u64::from(sel.max_sel))?;
    let out_cnt = kit.alloc_state(Elem::U32, u64::from(rows))?;
    kit.ops.copy(&mut batch, &sel.selected_pos, &out_pos)?;
    kit.ops.copy(&mut batch, &sel.selected_counts, &out_cnt)?;

    let ticket = kit.backend().commit(batch);
    kit.backend().wait(ticket)?;

    let mut cnt_bytes = vec![0u8; rows as usize * 4];
    kit.backend()
        .read(&out_cnt.buf, out_cnt.offset, &mut cnt_bytes)?;
    let counts: Vec<u32> = cnt_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();

    let mut pos_bytes = vec![0u8; rows as usize * sel.max_sel as usize * 4];
    kit.backend()
        .read(&out_pos.buf, out_pos.offset, &mut pos_bytes)?;

    let mut all = Vec::with_capacity(rows as usize);
    for (t, &c) in counts.iter().enumerate() {
        let row_off = t * sel.max_sel as usize * 4;
        let row_slice = &pos_bytes[row_off..row_off + c as usize * 4];
        let row_pos: Vec<u32> = row_slice
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&ch| u32::from_le_bytes(ch))
            .collect();
        all.push(row_pos);
    }
    Ok(all)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use gpu_rt::metal;
    use std::sync::Arc;

    #[test]
    fn qsa_idx_prep_pool_0ulp_vs_3kernel() {
        let backend = Arc::new(metal().expect("metal"));
        let kit = Kit::new(backend.clone()).expect("kit");
        let nqh = 4u32;
        let nkh = 1u32;
        let d = 128u32;
        let rdim = 64u32;
        let comp = 4u32;
        let budget = 2048u32;
        let max_groups = 1200u32;
        let idx_out = (nqh + nkh) * d;
        let idx_k_len = nkh * d;

        let mut st = 0x9930_0001u64;
        let mut next_f = || -> f32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };

        let qln = kit
            .upload_weights_f32(&(0..d).map(|_| next_f() * 0.1).collect::<Vec<_>>())
            .unwrap();
        let kln = kit
            .upload_weights_f32(&(0..d).map(|_| next_f() * 0.1).collect::<Vec<_>>())
            .unwrap();
        let inv_freq = kit
            .upload_weights_f32(
                &(0..rdim / 2)
                    .map(|j| {
                        1.0f32 / (10_000_000.0f64.powf((2 * j) as f64 / f64::from(rdim)) as f32)
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let dummy_lin = kit.upload_weights(Elem::BF16, 1, &[0u8; 2]).unwrap();
        let w = QsaIndexerWeights {
            idx_n_heads: nqh,
            idx_kv_heads: nkh,
            idx_head_dim: d,
            idx_rotary_dim: rdim,
            compress_ratio: comp,
            budget,
            eps: 1e-6,
            index_qk_proj: crate::gpu_weights::GpuLinear::Bf16(ops::PlainWeight {
                w: dummy_lin,
                out_features: idx_out,
                in_features: d,
                groups: 1,
            }),
            q_layernorm: qln,
            k_layernorm: kln,
            inv_freq,
            mrope_axis: kit.upload_weights(Elem::U32, 1, &[0u8; 4]).unwrap(),
        };

        for &(pos0, rows) in &[(0u32, 1u32), (3, 5), (2045, 64), (4096, 256)] {
            let mut st_fused = w.new_state(&kit, 4800).unwrap();
            let mut st_ref = w.new_state(&kit, 4800).unwrap();
            let tail_seed: Vec<f32> = (0..(comp * idx_k_len)).map(|_| next_f()).collect();
            backend
                .write(
                    &st_fused.k_raw_tail.buf,
                    st_fused.k_raw_tail.offset,
                    &host::encode_f32(Elem::F32, &tail_seed),
                )
                .unwrap();
            backend
                .write(
                    &st_ref.k_raw_tail.buf,
                    st_ref.k_raw_tail.offset,
                    &host::encode_f32(Elem::F32, &tail_seed),
                )
                .unwrap();

            let iqk_vals: Vec<f32> = (0..(rows * idx_out)).map(|_| next_f()).collect();
            let iqk = kit.upload_weights_f32(&iqk_vals).unwrap();

            let mut b1 = backend.begin();
            let sel1 = w
                .ingest_and_select_sparse_1d(&kit, &mut b1, &mut st_fused, &iqk, rows, pos0, pos0)
                .unwrap();
            let out_pos1 = kit.alloc_state(Elem::U32, sel1.selected_pos.len).unwrap();
            let out_cnt1 = kit
                .alloc_state(Elem::U32, sel1.selected_counts.len)
                .unwrap();
            kit.ops
                .copy(&mut b1, &sel1.selected_pos, &out_pos1)
                .unwrap();
            kit.ops
                .copy(&mut b1, &sel1.selected_counts, &out_cnt1)
                .unwrap();
            backend.wait(backend.commit(b1)).unwrap();

            let mut b2 = backend.begin();
            w.ingest_iqk(&kit, &mut b2, &mut st_ref, &iqk, rows, pos0, pos0, None)
                .unwrap();
            let sel2 = w
                .select_sparse(&kit, &mut b2, &st_ref, &iqk, rows, pos0, pos0, None)
                .unwrap();
            let out_pos2 = kit.alloc_state(Elem::U32, sel2.selected_pos.len).unwrap();
            let out_cnt2 = kit
                .alloc_state(Elem::U32, sel2.selected_counts.len)
                .unwrap();
            kit.ops
                .copy(&mut b2, &sel2.selected_pos, &out_pos2)
                .unwrap();
            kit.ops
                .copy(&mut b2, &sel2.selected_counts, &out_cnt2)
                .unwrap();
            backend.wait(backend.commit(b2)).unwrap();

            assert_eq!(st_fused.num_complete_groups, st_ref.num_complete_groups);
            assert_eq!(st_fused.tail_len, st_ref.tail_len);
            let read_bytes = |v: &View<gpu_rt::MetalBackend>| -> Vec<u8> {
                let mut buf = vec![0u8; v.bytes() as usize];
                backend.read(&v.buf, v.offset, &mut buf).unwrap();
                buf
            };
            assert_eq!(
                read_bytes(&out_cnt1),
                read_bytes(&out_cnt2),
                "cnt mismatch pos0={pos0} rows={rows}"
            );
            assert_eq!(
                read_bytes(&out_pos1),
                read_bytes(&out_pos2),
                "pos mismatch pos0={pos0} rows={rows}"
            );
            assert_eq!(
                read_bytes(&st_fused.k_raw_tail),
                read_bytes(&st_ref.k_raw_tail),
                "tail mismatch"
            );
            let kg_bytes = u64::from(max_groups) * u64::from(idx_k_len) * 2;
            let mut kg1 = vec![0u8; kg_bytes as usize];
            let mut kg2 = vec![0u8; kg_bytes as usize];
            backend
                .read(&st_fused.k_groups.buf, st_fused.k_groups.offset, &mut kg1)
                .unwrap();
            backend
                .read(&st_ref.k_groups.buf, st_ref.k_groups.offset, &mut kg2)
                .unwrap();
            assert_eq!(
                kg1, kg2,
                "k_groups 0-ULP mismatch at pos0={pos0} rows={rows}"
            );
        }
    }
}
