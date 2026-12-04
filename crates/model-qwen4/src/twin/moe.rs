//! Sparse MoE + sigmoid-gated Shared Expert (`PLAN-qwen4-35b-a3b.md §1.1`).

use crate::config::TextConfig;
use crate::error::Result;
use crate::twin::ops::{sigmoid, silu, softmax_inplace};
use crate::weights::{ExpertBank, Linear2d, PackReader};

/// Weights for one Qwen4 Sparse MoE + shared expert block.
#[derive(Clone, Debug)]
pub struct SparseMoeWeights {
    pub hidden_size: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub norm_topk_prob: bool,
    pub router: Linear2d,
    pub experts: ExpertBank,
    pub shared_gate: Linear2d,
    pub shared_up: Linear2d,
    pub shared_down: Linear2d,
    pub shared_expert_gate: Linear2d,
}

impl SparseMoeWeights {
    pub(crate) fn load(reader: &PackReader<'_>, layer_idx: usize, tc: &TextConfig) -> Result<Self> {
        let h = tc.hidden_size as usize;
        let num_e = tc.num_experts as usize;
        let shared_inter = tc.shared_expert_intermediate_size as usize;
        let mlp = format!("layers.{layer_idx}.mlp");

        Ok(Self {
            hidden_size: h,
            num_experts: num_e,
            top_k: tc.num_experts_per_tok as usize,
            moe_inter: tc.moe_intermediate_size as usize,
            shared_inter,
            norm_topk_prob: tc.norm_topk_prob,
            router: reader.load_linear_2d(&format!("{mlp}.gate"), num_e, h)?,
            experts: reader.load_experts(layer_idx, tc)?,
            shared_gate: reader.load_linear_2d(
                &format!("{mlp}.shared_expert.gate_proj"),
                shared_inter,
                h,
            )?,
            shared_up: reader.load_linear_2d(
                &format!("{mlp}.shared_expert.up_proj"),
                shared_inter,
                h,
            )?,
            shared_down: reader.load_linear_2d(
                &format!("{mlp}.shared_expert.down_proj"),
                h,
                shared_inter,
            )?,
            shared_expert_gate: reader.load_linear_2d(
                &format!("{mlp}.shared_expert_gate"),
                1,
                h,
            )?,
        })
    }

    /// Runs Sparse MoE + shared expert for one token `x [hidden_size]`.
    pub fn forward_token(&self, x: &[f32]) -> Vec<f32> {
        // 1. FP32 softmax router -> top-k -> optional renormalization.
        let mut probs = vec![0.0f32; self.num_experts];
        self.router.matvec(x, &mut probs);
        softmax_inplace(&mut probs);

        let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(self.top_k);

        if self.norm_topk_prob {
            let sum: f32 = ranked.iter().map(|&(_, w)| w).sum();
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for (_, w) in &mut ranked {
                    *w *= inv;
                }
            }
        }

        // 2. Weighted sum of top-k SwiGLU routed experts.
        let mut out = vec![0.0f32; self.hidden_size];
        let mut g_buf = vec![0.0f32; self.moe_inter];
        let mut u_buf = vec![0.0f32; self.moe_inter];
        let mut e_out = vec![0.0f32; self.hidden_size];

        for &(e_idx, weight) in &ranked {
            self.experts.gate[e_idx].matvec(x, &mut g_buf);
            self.experts.up[e_idx].matvec(x, &mut u_buf);
            for i in 0..self.moe_inter {
                g_buf[i] = silu(g_buf[i]) * u_buf[i];
            }
            self.experts.down[e_idx].matvec(&g_buf, &mut e_out);
            for d in 0..self.hidden_size {
                out[d] += weight * e_out[d];
            }
        }

        // 3. Shared expert scaled by `sigmoid(shared_expert_gate(x))`.
        let mut sg = vec![0.0f32; self.shared_inter];
        let mut su = vec![0.0f32; self.shared_inter];
        let mut s_out = vec![0.0f32; self.hidden_size];
        let mut gate_scalar = [0.0f32; 1];
        self.shared_gate.matvec(x, &mut sg);
        self.shared_up.matvec(x, &mut su);
        for i in 0..self.shared_inter {
            sg[i] = silu(sg[i]) * su[i];
        }
        self.shared_down.matvec(&sg, &mut s_out);
        self.shared_expert_gate.matvec(x, &mut gate_scalar);
        let s_scale = sigmoid(gate_scalar[0]);
        for d in 0..self.hidden_size {
            out[d] += s_scale * s_out[d];
        }

        out
    }
}
