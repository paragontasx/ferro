//! Qwen Sparse Attention (QSA) with exact dense causal GQA (`L <= budget`) and compressed
//! MQA indexer sparse selection (`L > budget`) (`PLAN-qwen4-35b-a3b.md §3.4`).

use crate::config::TextConfig;
use crate::error::Result;
use crate::twin::ops::{apply_partial_mrope_inplace, rmsnorm_plus1, sigmoid, softmax_inplace};
use crate::weights::{Linear2d, PackReader};

/// Weights for one QSA full-attention layer.
#[derive(Clone, Debug)]
pub struct QsaWeights {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub mrope_section: [u32; 3],
    pub rope_theta: f32,
    pub eps: f32,
    pub idx_n_heads: usize,
    pub idx_kv_heads: usize,
    pub idx_head_dim: usize,
    pub idx_compress_ratio: usize,
    pub idx_budget: usize,
    pub q_proj: Linear2d,
    pub k_proj: Linear2d,
    pub v_proj: Linear2d,
    pub o_proj: Linear2d,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub index_qk_proj: Linear2d,
    pub idx_q_layernorm: Vec<f32>,
    pub idx_k_layernorm: Vec<f32>,
}

/// KV + compressed indexer cache for one QSA full-attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct QsaState {
    /// Post-norm, post-RoPE keys: `[seq_len * num_kv_heads * head_dim]`.
    pub k_cache: Vec<f32>,
    /// Values: `[seq_len * num_kv_heads * head_dim]`.
    pub v_cache: Vec<f32>,
    /// Completed compressed indexer groups (post-mean-pool, post-`k_layernorm`, post-group-start RoPE):
    /// `[num_complete_groups * idx_kv_heads * idx_head_dim]`.
    pub idx_k_groups: Vec<f32>,
    /// Unfinished tail of raw `K_idx` vectors (`0..idx_compress_ratio` tokens):
    /// `[tail_len * idx_kv_heads * idx_head_dim]`.
    pub idx_k_raw_tail: Vec<f32>,
    /// Exact 3D mRoPE position of the first token buffered in `idx_k_raw_tail`.
    pub idx_tail_start_pos3: [usize; 3],
    pub seq_len: usize,
}

impl QsaState {
    pub fn new() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            idx_k_groups: Vec::new(),
            idx_k_raw_tail: Vec::new(),
            idx_tail_start_pos3: [0, 0, 0],
            seq_len: 0,
        }
    }
}

impl Default for QsaState {
    fn default() -> Self {
        Self::new()
    }
}

impl QsaWeights {
    pub(crate) fn load(reader: &PackReader<'_>, layer_idx: usize, tc: &TextConfig) -> Result<Self> {
        let h = tc.hidden_size as usize;
        let num_q_heads = tc.num_attention_heads as usize;
        let num_kv_heads = tc.num_key_value_heads as usize;
        let head_dim = tc.head_dim as usize;
        let q_total = num_q_heads * head_dim;
        let kv_total = num_kv_heads * head_dim;
        let idx_n_heads = tc.indexer_n_heads as usize;
        let idx_kv_heads = tc.indexer_kv_heads as usize;
        let idx_head_dim = tc.indexer_head_dim as usize;
        let idx_qk_out = (idx_n_heads + idx_kv_heads) * idx_head_dim;
        let sa = format!("layers.{layer_idx}.self_attn");

        Ok(Self {
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim: tc.rotary_dim() as usize,
            mrope_section: tc.mrope_section,
            rope_theta: tc.rope_theta,
            eps: tc.rms_norm_eps,
            idx_n_heads,
            idx_kv_heads,
            idx_head_dim,
            idx_compress_ratio: tc.indexer_compress_ratio as usize,
            idx_budget: tc.indexer_budget as usize,
            q_proj: reader.load_linear_2d(&format!("{sa}.q_proj"), 2 * q_total, h)?,
            k_proj: reader.load_linear_2d(&format!("{sa}.k_proj"), kv_total, h)?,
            v_proj: reader.load_linear_2d(&format!("{sa}.v_proj"), kv_total, h)?,
            o_proj: reader.load_linear_2d(&format!("{sa}.o_proj"), h, q_total)?,
            q_norm: reader.load_delta_norm_f32(&format!("{sa}.q_norm.weight"), head_dim)?,
            k_norm: reader.load_delta_norm_f32(&format!("{sa}.k_norm.weight"), head_dim)?,
            index_qk_proj: reader.load_linear_2d(
                &format!("{sa}.indexer.index_qk_proj"),
                idx_qk_out,
                h,
            )?,
            idx_q_layernorm: reader
                .load_delta_norm_f32(&format!("{sa}.indexer.q_layernorm.weight"), idx_head_dim)?,
            idx_k_layernorm: reader
                .load_delta_norm_f32(&format!("{sa}.indexer.k_layernorm.weight"), idx_head_dim)?,
        })
    }

    fn idx_rotary_dim(&self) -> usize {
        self.rotary_dim.min(self.idx_head_dim)
    }

    /// Projects one token's `(Q, gate, K, V, Q_idx, K_idx_raw)` at 3D mRoPE position `pos3`
    /// and appends `(K, V, K_idx)` to `state`.
    fn append_token_pos3(
        &self,
        state: &mut QsaState,
        x: &[f32],
        pos3: [usize; 3],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize) {
        let pos = state.seq_len;
        let q_total = self.num_q_heads * self.head_dim;
        let kv_total = self.num_kv_heads * self.head_dim;

        // 1. `q_proj` chunked `(Q, gate)` per head.
        let mut qg = vec![0.0f32; 2 * q_total];
        self.q_proj.matvec(x, &mut qg);
        let mut q = vec![0.0f32; q_total];
        let mut gate = vec![0.0f32; q_total];
        for h in 0..self.num_q_heads {
            let src_q = &qg[h * 2 * self.head_dim..h * 2 * self.head_dim + self.head_dim];
            let src_g = &qg[h * 2 * self.head_dim + self.head_dim..(h + 1) * 2 * self.head_dim];
            let dst_q = &mut q[h * self.head_dim..(h + 1) * self.head_dim];
            rmsnorm_plus1(src_q, &self.q_norm, self.eps, dst_q);
            apply_partial_mrope_inplace(
                dst_q,
                self.rotary_dim,
                pos3,
                self.mrope_section,
                self.rope_theta,
            );
            gate[h * self.head_dim..(h + 1) * self.head_dim].copy_from_slice(src_g);
        }

        // 2. `k_proj`, `v_proj`, `k_norm`, partial mRoPE.
        let mut k_raw = vec![0.0f32; kv_total];
        let mut k = vec![0.0f32; kv_total];
        let mut v = vec![0.0f32; kv_total];
        self.k_proj.matvec(x, &mut k_raw);
        self.v_proj.matvec(x, &mut v);
        for h in 0..self.num_kv_heads {
            let src = &k_raw[h * self.head_dim..(h + 1) * self.head_dim];
            let dst = &mut k[h * self.head_dim..(h + 1) * self.head_dim];
            rmsnorm_plus1(src, &self.k_norm, self.eps, dst);
            apply_partial_mrope_inplace(
                dst,
                self.rotary_dim,
                pos3,
                self.mrope_section,
                self.rope_theta,
            );
        }
        state.k_cache.extend_from_slice(&k);
        state.v_cache.extend_from_slice(&v);

        // 3. Compressed MQA indexer projection & group mean-pooling.
        let idx_q_len = self.idx_n_heads * self.idx_head_dim;
        let idx_k_len = self.idx_kv_heads * self.idx_head_dim;
        let mut iqk = vec![0.0f32; idx_q_len + idx_k_len];
        self.index_qk_proj.matvec(x, &mut iqk);

        let mut q_idx = vec![0.0f32; idx_q_len];
        let idx_rdim = self.idx_rotary_dim();
        for h in 0..self.idx_n_heads {
            let src = &iqk[h * self.idx_head_dim..(h + 1) * self.idx_head_dim];
            let dst = &mut q_idx[h * self.idx_head_dim..(h + 1) * self.idx_head_dim];
            rmsnorm_plus1(src, &self.idx_q_layernorm, self.eps, dst);
            apply_partial_mrope_inplace(dst, idx_rdim, pos3, self.mrope_section, self.rope_theta);
        }

        let k_idx_raw = &iqk[idx_q_len..];
        if state.idx_k_raw_tail.is_empty() {
            state.idx_tail_start_pos3 = pos3;
        }
        state.idx_k_raw_tail.extend_from_slice(k_idx_raw);
        let tail_tokens = state.idx_k_raw_tail.len() / idx_k_len;
        if tail_tokens == self.idx_compress_ratio {
            let group_start_pos3 = state.idx_tail_start_pos3;
            let inv_c = 1.0 / (self.idx_compress_ratio as f32);
            let mut pooled = vec![0.0f32; idx_k_len];
            for t in 0..self.idx_compress_ratio {
                let row = &state.idx_k_raw_tail[t * idx_k_len..(t + 1) * idx_k_len];
                for i in 0..idx_k_len {
                    pooled[i] += row[i];
                }
            }
            for val in &mut pooled {
                *val *= inv_c;
            }
            let mut k_group = vec![0.0f32; idx_k_len];
            for h in 0..self.idx_kv_heads {
                let src = &pooled[h * self.idx_head_dim..(h + 1) * self.idx_head_dim];
                let dst = &mut k_group[h * self.idx_head_dim..(h + 1) * self.idx_head_dim];
                rmsnorm_plus1(src, &self.idx_k_layernorm, self.eps, dst);
                apply_partial_mrope_inplace(
                    dst,
                    idx_rdim,
                    group_start_pos3,
                    self.mrope_section,
                    self.rope_theta,
                );
            }
            state.idx_k_groups.extend_from_slice(&k_group);
            state.idx_k_raw_tail.clear();
        }

        state.seq_len += 1;
        (q, gate, q_idx, pos)
    }

    /// Selects the exact KV token positions attended by query at absolute position `pos`
    /// (`total_len = pos + 1`). Exposed for unit tests inspecting sparse indexer selection.
    pub fn select_positions(&self, state: &QsaState, q_idx: &[f32], pos: usize) -> Vec<usize> {
        let total_len = pos + 1;
        if total_len <= self.idx_budget {
            return (0..total_len).collect();
        }

        let num_complete = total_len / self.idx_compress_ratio;
        let max_groups = self.idx_budget / self.idx_compress_ratio;
        let idx_k_len = self.idx_kv_heads * self.idx_head_dim;
        let idx_gqa = self.idx_n_heads / self.idx_kv_heads;
        let inv_sqrt_idx = 1.0 / (self.idx_head_dim as f32).sqrt();

        let mut scores: Vec<(usize, f32)> = Vec::with_capacity(num_complete);
        for g in 0..num_complete {
            let kg_base = g * idx_k_len;
            let mut score = 0.0f32;
            for h in 0..self.idx_n_heads {
                let kh = h / idx_gqa;
                let qv = &q_idx[h * self.idx_head_dim..(h + 1) * self.idx_head_dim];
                let kv = &state.idx_k_groups
                    [kg_base + kh * self.idx_head_dim..kg_base + (kh + 1) * self.idx_head_dim];
                let mut dot = 0.0f32;
                for d in 0..self.idx_head_dim {
                    dot += qv[d] * kv[d];
                }
                if dot > 0.0 {
                    score += dot;
                }
            }
            scores.push((g, score * inv_sqrt_idx));
        }

        // Top-k by descending score, deterministic tie-break by ascending group index.
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scores.truncate(max_groups.min(num_complete));
        // Restore ascending group order so token summation order is deterministic.
        scores.sort_by_key(|&(g, _)| g);

        let tail_start = num_complete * self.idx_compress_ratio;
        let mut positions =
            Vec::with_capacity(scores.len() * self.idx_compress_ratio + (total_len - tail_start));
        for &(g, _) in &scores {
            let start = g * self.idx_compress_ratio;
            for p in start..(start + self.idx_compress_ratio) {
                positions.push(p);
            }
        }
        // Always append unfinished tail group (0..compress_ratio-1 tokens) outside budget.
        for p in tail_start..total_len {
            positions.push(p);
        }
        positions
    }

    fn attend_at(
        &self,
        state: &QsaState,
        q: &[f32],
        gate: &[f32],
        q_idx: &[f32],
        pos: usize,
    ) -> Vec<f32> {
        let positions = self.select_positions(state, q_idx, pos);
        let kv_total = self.num_kv_heads * self.head_dim;
        let gqa = self.num_q_heads / self.num_kv_heads;
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        let mut gated_out = vec![0.0f32; self.num_q_heads * self.head_dim];
        let mut weights = vec![0.0f32; positions.len()];

        for h in 0..self.num_q_heads {
            let kh = h / gqa;
            let qv = &q[h * self.head_dim..(h + 1) * self.head_dim];
            for (idx, &p) in positions.iter().enumerate() {
                let kv = &state.k_cache
                    [p * kv_total + kh * self.head_dim..p * kv_total + (kh + 1) * self.head_dim];
                let mut dot = 0.0f32;
                for d in 0..self.head_dim {
                    dot += qv[d] * kv[d];
                }
                weights[idx] = dot * scale;
            }
            softmax_inplace(&mut weights);

            let dst = &mut gated_out[h * self.head_dim..(h + 1) * self.head_dim];
            for (idx, &p) in positions.iter().enumerate() {
                let w = weights[idx];
                let vv = &state.v_cache
                    [p * kv_total + kh * self.head_dim..p * kv_total + (kh + 1) * self.head_dim];
                for d in 0..self.head_dim {
                    dst[d] += w * vv[d];
                }
            }
            let gv = &gate[h * self.head_dim..(h + 1) * self.head_dim];
            for d in 0..self.head_dim {
                dst[d] *= sigmoid(gv[d]);
            }
        }

        let mut out = vec![0.0f32; self.o_proj.out_features];
        self.o_proj.matvec(&gated_out, &mut out);
        out
    }

    /// Runs one incremental decode step (`1` token) of QSA at 1D position `state.seq_len`.
    pub fn step(&self, state: &mut QsaState, x: &[f32]) -> Vec<f32> {
        let p = state.seq_len;
        self.step_at_pos3(state, x, [p, p, p])
    }

    /// Runs one incremental decode step (`1` token) of QSA at explicit 3D mRoPE position `pos3`.
    pub fn step_at_pos3(&self, state: &mut QsaState, x: &[f32], pos3: [usize; 3]) -> Vec<f32> {
        let (q, gate, q_idx, pos) = self.append_token_pos3(state, x, pos3);
        self.attend_at(state, &q, &gate, &q_idx, pos)
    }

    /// Runs batch prefill over `T` tokens (`xs`: `[T][hidden_size]`) at 1D positions starting at
    /// `state.seq_len`.
    pub fn prefill(&self, state: &mut QsaState, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let pos0 = state.seq_len;
        let pos3s: Vec<[usize; 3]> = (0..xs.len()).map(|i| [pos0 + i; 3]).collect();
        self.prefill_with_pos3(state, xs, &pos3s)
    }

    /// Runs batch prefill over `T` tokens (`xs`: `[T][hidden_size]`) at explicit 3D mRoPE
    /// positions `pos3s: &[[usize; 3]]`.
    pub fn prefill_with_pos3(
        &self,
        state: &mut QsaState,
        xs: &[Vec<f32>],
        pos3s: &[[usize; 3]],
    ) -> Vec<Vec<f32>> {
        assert_eq!(xs.len(), pos3s.len());
        let mut queries = Vec::with_capacity(xs.len());
        for (x, &p3) in xs.iter().zip(pos3s.iter()) {
            queries.push(self.append_token_pos3(state, x, p3));
        }
        queries
            .iter()
            .map(|(q, gate, q_idx, pos)| self.attend_at(state, q, gate, q_idx, *pos))
            .collect()
    }
}
