//! Gated DeltaNet Linear Attention (`PLAN-qwen4-35b-a3b.md §3.3`).

use crate::config::{OutputGateType, TextConfig};
use crate::error::Result;
use crate::twin::ops::{l2norm_inplace, rmsnorm_gated, sigmoid, silu, softplus};
use crate::weights::{Linear2d, PackReader};

/// Weights for one Gated DeltaNet linear-attention layer.
#[derive(Clone, Debug)]
pub struct DeltaNetWeights {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_dim: usize,
    pub conv_k: usize,
    pub eps: f32,
    pub output_gate_type: OutputGateType,
    pub in_proj_qkv: Linear2d,
    pub in_proj_z: Linear2d,
    pub in_proj_a: Linear2d,
    pub in_proj_b: Linear2d,
    /// Depthwise conv1d weights `[conv_dim, conv_k]`.
    pub conv1d: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm_weight: Vec<f32>,
    pub out_proj: Linear2d,
}

/// Recurrent FP32 state for one Gated DeltaNet layer.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaNetState {
    /// Delta-rule state matrix `S` of shape `[v_heads, k_dim, v_dim]` in FP32.
    pub s: Vec<f32>,
    /// Rolling causal conv1d history `[conv_k - 1, conv_dim]` (`0` = oldest, `conv_k - 2` = most recent).
    pub conv_state: Vec<f32>,
    pub conv_hist: usize,
    pub conv_dim: usize,
}

impl DeltaNetState {
    pub fn new(w: &DeltaNetWeights) -> Self {
        let conv_hist = w.conv_k.saturating_sub(1);
        Self {
            s: vec![0.0f32; w.v_heads * w.k_dim * w.v_dim],
            conv_state: vec![0.0f32; conv_hist * w.conv_dim],
            conv_hist,
            conv_dim: w.conv_dim,
        }
    }
}

impl DeltaNetWeights {
    pub(crate) fn load(reader: &PackReader<'_>, layer_idx: usize, tc: &TextConfig) -> Result<Self> {
        let h = tc.hidden_size as usize;
        let k_heads = tc.linear_num_key_heads as usize;
        let v_heads = tc.linear_num_value_heads as usize;
        let k_dim = tc.linear_key_head_dim as usize;
        let v_dim = tc.linear_value_head_dim as usize;
        let conv_dim = tc.linear_conv_dim() as usize;
        let conv_k = tc.linear_conv_kernel_dim as usize;
        let v_total = v_heads * v_dim;
        let la = format!("layers.{layer_idx}.linear_attn");

        Ok(Self {
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            conv_dim,
            conv_k,
            eps: tc.rms_norm_eps,
            output_gate_type: tc.output_gate_type,
            in_proj_qkv: reader.load_linear_2d(&format!("{la}.in_proj_qkv"), conv_dim, h)?,
            in_proj_z: reader.load_linear_2d(&format!("{la}.in_proj_z"), v_total, h)?,
            in_proj_a: reader.load_linear_2d(&format!("{la}.in_proj_a"), v_heads, h)?,
            in_proj_b: reader.load_linear_2d(&format!("{la}.in_proj_b"), v_heads, h)?,
            conv1d: reader.load_conv1d(&format!("{la}.conv1d.weight"), conv_dim, conv_k)?,
            a_log: reader.load_1d_f32(&format!("{la}.A_log"), v_heads)?,
            dt_bias: reader.load_1d_f32(&format!("{la}.dt_bias"), v_heads)?,
            norm_weight: reader.load_1d_f32(&format!("{la}.norm.weight"), v_dim)?,
            out_proj: reader.load_linear_2d(&format!("{la}.out_proj"), h, v_total)?,
        })
    }

    /// Runs one incremental decode step (`1` token) of Gated DeltaNet.
    pub fn step(&self, state: &mut DeltaNetState, x: &[f32]) -> Vec<f32> {
        let mut qkv_raw = vec![0.0f32; self.conv_dim];
        let mut z = vec![0.0f32; self.v_heads * self.v_dim];
        let mut a = vec![0.0f32; self.v_heads];
        let mut b = vec![0.0f32; self.v_heads];

        self.in_proj_qkv.matvec(x, &mut qkv_raw);
        self.in_proj_z.matvec(x, &mut z);
        self.in_proj_a.matvec(x, &mut a);
        self.in_proj_b.matvec(x, &mut b);

        // Depthwise causal conv1d + SiLU, updating rolling conv state.
        let mut qkv = vec![0.0f32; self.conv_dim];
        for c in 0..self.conv_dim {
            let w_base = c * self.conv_k;
            let mut acc = 0.0f32;
            for tap in 0..self.conv_k {
                let xv = if tap + 1 == self.conv_k {
                    qkv_raw[c]
                } else {
                    state.conv_state[tap * self.conv_dim + c]
                };
                acc += self.conv1d[w_base + tap] * xv;
            }
            qkv[c] = silu(acc);
        }
        if state.conv_hist > 0 {
            if state.conv_hist > 1 {
                state.conv_state.copy_within(self.conv_dim.., 0);
            }
            let last = (state.conv_hist - 1) * self.conv_dim;
            state.conv_state[last..last + self.conv_dim].copy_from_slice(&qkv_raw);
        }

        self.delta_rule_step(state, &qkv, &z, &a, &b)
    }

    /// Batch prefill over `T` tokens (`xs`: `[T][hidden_size]`), using full-sequence causal conv1d
    /// followed by sequential FP32 delta-rule recurrence.
    pub fn prefill(&self, state: &mut DeltaNetState, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let t_len = xs.len();
        if t_len == 0 {
            return Vec::new();
        }
        let v_total = self.v_heads * self.v_dim;
        let mut qkv_seq = vec![0.0f32; (state.conv_hist + t_len) * self.conv_dim];
        if state.conv_hist > 0 {
            qkv_seq[..state.conv_hist * self.conv_dim].copy_from_slice(&state.conv_state);
        }
        let mut zs = Vec::with_capacity(t_len);
        let mut a_s = Vec::with_capacity(t_len);
        let mut b_s = Vec::with_capacity(t_len);

        for (t, x) in xs.iter().enumerate() {
            let dst = &mut qkv_seq
                [(state.conv_hist + t) * self.conv_dim..(state.conv_hist + t + 1) * self.conv_dim];
            self.in_proj_qkv.matvec(x, dst);
            let mut z = vec![0.0f32; v_total];
            let mut a = vec![0.0f32; self.v_heads];
            let mut b = vec![0.0f32; self.v_heads];
            self.in_proj_z.matvec(x, &mut z);
            self.in_proj_a.matvec(x, &mut a);
            self.in_proj_b.matvec(x, &mut b);
            zs.push(z);
            a_s.push(a);
            b_s.push(b);
        }

        // Update conv_state to the final `conv_hist` raw frames.
        if state.conv_hist > 0 {
            let tail_start = t_len * self.conv_dim;
            state.conv_state.copy_from_slice(
                &qkv_seq[tail_start..tail_start + state.conv_hist * self.conv_dim],
            );
        }

        // Batch causal conv1d + SiLU, then delta-rule recurrence per step.
        let mut outs = Vec::with_capacity(t_len);
        let mut qkv_t = vec![0.0f32; self.conv_dim];
        for t in 0..t_len {
            for c in 0..self.conv_dim {
                let w_base = c * self.conv_k;
                let mut acc = 0.0f32;
                for tap in 0..self.conv_k {
                    acc += self.conv1d[w_base + tap] * qkv_seq[(t + tap) * self.conv_dim + c];
                }
                qkv_t[c] = silu(acc);
            }
            outs.push(self.delta_rule_step(state, &qkv_t, &zs[t], &a_s[t], &b_s[t]));
        }
        outs
    }

    fn delta_rule_step(
        &self,
        state: &mut DeltaNetState,
        qkv: &[f32],
        z: &[f32],
        a: &[f32],
        b: &[f32],
    ) -> Vec<f32> {
        let q_len = self.k_heads * self.k_dim;
        let k_len = self.k_heads * self.k_dim;
        let q_raw = &qkv[0..q_len];
        let k_raw = &qkv[q_len..q_len + k_len];
        let v_all = &qkv[q_len + k_len..];
        let repeat = self.v_heads / self.k_heads;
        let q_scale = 1.0 / (self.k_dim as f32).sqrt();

        let mut y_gated = vec![0.0f32; self.v_heads * self.v_dim];
        let mut q_h = vec![0.0f32; self.k_dim];
        let mut k_h = vec![0.0f32; self.k_dim];
        let mut kv_mem = vec![0.0f32; self.v_dim];
        let mut delta = vec![0.0f32; self.v_dim];
        let mut y_h = vec![0.0f32; self.v_dim];

        for vh in 0..self.v_heads {
            let kh = vh / repeat;
            q_h.copy_from_slice(&q_raw[kh * self.k_dim..(kh + 1) * self.k_dim]);
            k_h.copy_from_slice(&k_raw[kh * self.k_dim..(kh + 1) * self.k_dim]);
            // FP32 L2 norm (eps=1e-6) + q /= sqrt(head_k_dim).
            l2norm_inplace(&mut q_h, 1e-6);
            l2norm_inplace(&mut k_h, 1e-6);
            for v in &mut q_h {
                *v *= q_scale;
            }

            let v_h = &v_all[vh * self.v_dim..(vh + 1) * self.v_dim];
            let g = -(self.a_log[vh].exp()) * softplus(a[vh] + self.dt_bias[vh]);
            let decay = g.exp();
            let beta = sigmoid(b[vh]);

            let s_stride = self.k_dim * self.v_dim;
            let s_mat = &mut state.s[vh * s_stride..(vh + 1) * s_stride];

            // 1. S <- exp(g) * S
            for val in s_mat.iter_mut() {
                *val *= decay;
            }

            // 2. kv_mem = sum_k(S[k, v] * k[k])
            kv_mem.fill(0.0);
            for dk in 0..self.k_dim {
                let kk = k_h[dk];
                let row = &s_mat[dk * self.v_dim..(dk + 1) * self.v_dim];
                for dv in 0..self.v_dim {
                    kv_mem[dv] += row[dv] * kk;
                }
            }

            // 3. delta = (v - kv_mem) * beta
            for dv in 0..self.v_dim {
                delta[dv] = (v_h[dv] - kv_mem[dv]) * beta;
            }

            // 4. S <- S + outer(k, delta)
            for dk in 0..self.k_dim {
                let kk = k_h[dk];
                let row = &mut s_mat[dk * self.v_dim..(dk + 1) * self.v_dim];
                for dv in 0..self.v_dim {
                    row[dv] += kk * delta[dv];
                }
            }

            // 5. y = sum_k(S[k, v] * q[k])
            y_h.fill(0.0);
            for dk in 0..self.k_dim {
                let qq = q_h[dk];
                let row = &s_mat[dk * self.v_dim..(dk + 1) * self.v_dim];
                for dv in 0..self.v_dim {
                    y_h[dv] += row[dv] * qq;
                }
            }

            // 6. Gated RMSNorm (NO `+1.0` on weight!).
            let z_h = &z[vh * self.v_dim..(vh + 1) * self.v_dim];
            let dst = &mut y_gated[vh * self.v_dim..(vh + 1) * self.v_dim];
            rmsnorm_gated(
                &y_h,
                z_h,
                &self.norm_weight,
                self.eps,
                self.output_gate_type,
                dst,
            );
        }

        let mut out = vec![0.0f32; self.out_proj.out_features];
        self.out_proj.matvec(&y_gated, &mut out);
        out
    }
}
