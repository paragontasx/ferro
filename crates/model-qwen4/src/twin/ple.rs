//! PLE Hashed N-gram Embedding Layer (`PLAN-qwen4-35b-a3b.md §3.5`).

use crate::config::TextConfig;
use crate::error::Result;
use crate::ple_hash::{PleHashParams, PleHashState};
use crate::twin::ops::{grouped_rmsnorm_plus1, sigmoid, silu};
use crate::weights::{Linear2d, PackReader, PleTable};

/// Weights for one PLE layer (active at 0-indexed layer 1 on 35B-A3B).
#[derive(Clone, Debug)]
pub struct PleLayerWeights {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub ple_embed_dim: usize,
    pub conv_k: usize,
    pub conv_dilation: usize,
    pub eps: f32,
    pub hash_params: PleHashParams,
    pub table: PleTable,
    pub key_proj: Linear2d,
    pub value_proj: Linear2d,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// Depthwise dilated conv1d weights `[hc_width, conv_k]`.
    pub conv1d: Vec<f32>,
}

/// Recurrent state for one PLE layer: rolling n-gram token history + `(k - 1) * dilation`
/// causal dilated conv1d frames (`9` frames for `k=4, dilation=3`).
#[derive(Clone, Debug, PartialEq)]
pub struct PleLayerState {
    pub hash: PleHashState,
    /// Rolling history of `hist_len = (conv_k - 1) * conv_dilation` frames of width `hc_width`.
    /// Frame `0` is oldest (`t - hist_len`); frame `hist_len - 1` is most recent (`t - 1`).
    pub conv_state: Vec<f32>,
    pub hist_len: usize,
    pub channels: usize,
}

impl PleLayerState {
    pub fn new(w: &PleLayerWeights) -> Self {
        let hist_len = w.conv_k.saturating_sub(1) * w.conv_dilation;
        let channels = w.hc_count * w.hidden_size;
        Self {
            hash: w.hash_params.init_state(),
            conv_state: vec![0.0f32; hist_len * channels],
            hist_len,
            channels,
        }
    }
}

impl PleLayerWeights {
    pub(crate) fn load(
        reader: &PackReader<'_>,
        layer_idx: usize,
        ple_ordinal: usize,
        tc: &TextConfig,
    ) -> Result<Self> {
        let hc_count = tc.hc_count as usize;
        let hidden_size = tc.hidden_size as usize;
        let hc_w = tc.hc_width() as usize;
        let ple_embed_dim = tc.ple_embed_dim as usize;
        let conv_k = tc.ple_conv_kernel_size as usize;
        let conv_dilation = tc.ple_conv_dilation as usize;
        let p = format!("layers.{layer_idx}.ple");

        let hash_params = reader.load_ple_hash_params(layer_idx, ple_ordinal)?;
        let table = reader.load_ple_table(layer_idx, tc)?;
        let key_proj = reader.load_linear_2d(&format!("{p}.key_proj"), hc_w, ple_embed_dim)?;
        let value_proj =
            reader.load_linear_2d(&format!("{p}.value_proj"), hidden_size, ple_embed_dim)?;
        let norm_key = reader.load_delta_norm_f32(&format!("{p}.norm_key.weight"), hc_w)?;
        let norm_query = reader.load_delta_norm_f32(&format!("{p}.norm_query.weight"), hc_w)?;
        let norm_conv = reader.load_delta_norm_f32(&format!("{p}.norm_conv.weight"), hc_w)?;
        let conv1d = reader.load_conv1d(&format!("{p}.conv1d.weight"), hc_w, conv_k)?;

        Ok(Self {
            hc_count,
            hidden_size,
            ple_embed_dim,
            conv_k,
            conv_dilation,
            eps: tc.rms_norm_eps,
            hash_params,
            table,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
        })
    }

    /// Runs one PLE token step in place: `H <- H + ple(H, token_id)`.
    pub fn step(&self, state: &mut PleLayerState, token_id: u32, h: &mut [f32]) {
        let hc_w = self.hc_count * self.hidden_size;
        debug_assert_eq!(h.len(), hc_w);

        // 1. Hash token into per-head n-gram IDs and gather `e [ple_embed_dim]`.
        let ngram_ids = self.hash_params.hash_step(&mut state.hash, token_id);
        let mut e = Vec::with_capacity(self.ple_embed_dim);
        for id in ngram_ids {
            e.extend_from_slice(self.table.row(id));
        }
        debug_assert_eq!(e.len(), self.ple_embed_dim);

        // 2. Project key, value, and normalize K and Q (grouped per HC stream).
        let mut key_raw = vec![0.0f32; hc_w];
        self.key_proj.matvec(&e, &mut key_raw);
        let mut k = vec![0.0f32; hc_w];
        grouped_rmsnorm_plus1(&key_raw, &self.norm_key, self.hidden_size, self.eps, &mut k);

        let mut v = vec![0.0f32; self.hidden_size];
        self.value_proj.matvec(&e, &mut v);

        let mut q = vec![0.0f32; hc_w];
        grouped_rmsnorm_plus1(h, &self.norm_query, self.hidden_size, self.eps, &mut q);

        // 3. Signed-sqrt scaled dot gate per HC stream -> `gv [hc_count * d]`.
        let inv_sqrt_d = 1.0 / (self.hidden_size as f32).sqrt();
        let mut gv = vec![0.0f32; hc_w];
        for s in 0..self.hc_count {
            let base = s * self.hidden_size;
            let mut dot = 0.0f32;
            for j in 0..self.hidden_size {
                dot += k[base + j] * q[base + j];
            }
            let raw_g = dot * inv_sqrt_d;
            let signed_sqrt = if raw_g == 0.0 {
                0.0
            } else {
                raw_g.abs().max(1e-6).sqrt().copysign(raw_g)
            };
            let sg = sigmoid(signed_sqrt);
            for j in 0..self.hidden_size {
                gv[base + j] = sg * v[j];
            }
        }

        // 4. `norm_conv` + causal dilated depthwise conv1d (`k=4, dilation=3`) + SiLU + residual.
        let mut normed = vec![0.0f32; hc_w];
        grouped_rmsnorm_plus1(
            &gv,
            &self.norm_conv,
            self.hidden_size,
            self.eps,
            &mut normed,
        );

        let mut conv_out = vec![0.0f32; hc_w];
        for c in 0..hc_w {
            let w_base = c * self.conv_k;
            let mut acc = 0.0f32;
            for tap in 0..self.conv_k {
                let x_val = if tap + 1 == self.conv_k {
                    normed[c]
                } else {
                    let frame_idx = tap * self.conv_dilation;
                    state.conv_state[frame_idx * hc_w + c]
                };
                acc += self.conv1d[w_base + tap] * x_val;
            }
            conv_out[c] = acc;
        }

        // Update rolling dilated conv state (shift left by 1 frame, append current `normed`).
        if state.hist_len > 0 {
            if state.hist_len > 1 {
                state.conv_state.copy_within(hc_w.., 0);
            }
            let last_start = (state.hist_len - 1) * hc_w;
            state.conv_state[last_start..last_start + hc_w].copy_from_slice(&normed);
        }

        // 5. Output `gv + silu(conv_out)` added to residual multi-stream `H`.
        for c in 0..hc_w {
            h[c] += gv[c] + silu(conv_out[c]);
        }
    }

    /// Runs batch PLE prefill over `T` tokens in place: `hs[t] <- hs[t] + ple(hs[t], token_ids[t])`,
    /// using full-sequence causal dilated conv1d and advancing `state` identically to `step`.
    pub fn prefill(&self, state: &mut PleLayerState, token_ids: &[u32], hs: &mut [Vec<f32>]) {
        let t_len = token_ids.len();
        debug_assert_eq!(hs.len(), t_len);
        if t_len == 0 {
            return;
        }
        let hc_w = self.hc_count * self.hidden_size;
        let inv_sqrt_d = 1.0 / (self.hidden_size as f32).sqrt();

        // 1. Batch n-gram hashing (advances `state.hash`).
        let all_ids = self.hash_params.hash_batch(&mut state.hash, token_ids);

        // 2. Per-token lookup, key/value/query projection, gate, and `norm_conv`.
        let mut gvs = Vec::with_capacity(t_len);
        let mut conv_seq = vec![0.0f32; (state.hist_len + t_len) * hc_w];
        if state.hist_len > 0 {
            conv_seq[..state.hist_len * hc_w].copy_from_slice(&state.conv_state);
        }

        let mut e = Vec::with_capacity(self.ple_embed_dim);
        let mut key_raw = vec![0.0f32; hc_w];
        let mut k = vec![0.0f32; hc_w];
        let mut v = vec![0.0f32; self.hidden_size];
        let mut q = vec![0.0f32; hc_w];

        for t in 0..t_len {
            e.clear();
            for &id in &all_ids[t] {
                e.extend_from_slice(self.table.row(id));
            }
            self.key_proj.matvec(&e, &mut key_raw);
            grouped_rmsnorm_plus1(&key_raw, &self.norm_key, self.hidden_size, self.eps, &mut k);
            self.value_proj.matvec(&e, &mut v);
            grouped_rmsnorm_plus1(&hs[t], &self.norm_query, self.hidden_size, self.eps, &mut q);

            let mut gv = vec![0.0f32; hc_w];
            for s in 0..self.hc_count {
                let base = s * self.hidden_size;
                let mut dot = 0.0f32;
                for j in 0..self.hidden_size {
                    dot += k[base + j] * q[base + j];
                }
                let raw_g = dot * inv_sqrt_d;
                let signed_sqrt = if raw_g == 0.0 {
                    0.0
                } else {
                    raw_g.abs().max(1e-6).sqrt().copysign(raw_g)
                };
                let sg = sigmoid(signed_sqrt);
                for j in 0..self.hidden_size {
                    gv[base + j] = sg * v[j];
                }
            }
            let dst = &mut conv_seq[(state.hist_len + t) * hc_w..(state.hist_len + t + 1) * hc_w];
            grouped_rmsnorm_plus1(&gv, &self.norm_conv, self.hidden_size, self.eps, dst);
            gvs.push(gv);
        }

        // 3. Update rolling dilated conv state to the final `hist_len` frames.
        if state.hist_len > 0 {
            let tail_start = t_len * hc_w;
            state
                .conv_state
                .copy_from_slice(&conv_seq[tail_start..tail_start + state.hist_len * hc_w]);
        }

        // 4. Causal dilated depthwise conv1d + SiLU + residual add.
        for t in 0..t_len {
            let gv = &gvs[t];
            let h = &mut hs[t];
            for c in 0..hc_w {
                let w_base = c * self.conv_k;
                let mut acc = 0.0f32;
                for tap in 0..self.conv_k {
                    let frame = t + tap * self.conv_dilation;
                    acc += self.conv1d[w_base + tap] * conv_seq[frame * hc_w + c];
                }
                h[c] += gv[c] + silu(acc);
            }
        }
    }
}
