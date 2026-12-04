//! 4-Stream Hyper-Connections (`PLAN-qwen4-35b-a3b.md §3.2`).

use crate::config::TextConfig;
use crate::error::Result;
use crate::twin::ops::{grouped_rmsnorm_plus1, sigmoid, silu};
use crate::weights::{Linear2d, PackReader};

/// Weights for one Hyper-Connection block (`attn_hyper_connection`, `mlp_hyper_connection`,
/// or the final `hyper_connection_mixer` where `block_inject_weight` is `None`).
#[derive(Clone, Debug)]
pub struct HyperConnectionWeights {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub eps: f32,
    pub hc_norm: Vec<f32>,
    pub input_mix_weight_down: Linear2d,
    pub input_mix_weight_up: Linear2d,
    pub block_inject_weight: Option<Linear2d>,
}

impl HyperConnectionWeights {
    pub(crate) fn load(
        reader: &PackReader<'_>,
        prefix: &str,
        tc: &TextConfig,
        with_inject: bool,
    ) -> Result<Self> {
        let hc_count = tc.hc_count as usize;
        let hidden_size = tc.hidden_size as usize;
        let hc_w = tc.hc_width() as usize;
        let lowrank = tc.hc_lowrank as usize;

        let hc_norm = reader.load_1d_f32(&format!("{prefix}.hc_norm.weight"), hc_w)?;
        let input_mix_weight_down =
            reader.load_linear_2d(&format!("{prefix}.input_mix_weight_down"), lowrank, hc_w)?;
        let input_mix_weight_up =
            reader.load_linear_2d(&format!("{prefix}.input_mix_weight_up"), hc_w, lowrank)?;
        let block_inject_weight = if with_inject {
            Some(reader.load_linear_2d(&format!("{prefix}.block_inject_weight"), hc_count, hc_w)?)
        } else {
            None
        };

        Ok(Self {
            hc_count,
            hidden_size,
            eps: tc.rms_norm_eps,
            hc_norm,
            input_mix_weight_down,
            input_mix_weight_up,
            block_inject_weight,
        })
    }

    /// Runs the pre-block Hyper-Connection collapse on one token's multi-stream state `h [hc_count * d]`.
    ///
    /// Returns `(x_in [d], inject_weights [hc_count])` (`inject_weights` is empty on final mixer):
    /// 1. `H_n = grouped_rmsnorm_plus1(H, hc_norm, d, eps)`
    /// 2. `w_mix = sigmoid(up(silu(down(H_n) / hc_count)))`
    /// 3. `x_in[j] = mean_{s=0..hc_count}(w_mix[s, j] * H_n[s, j])`
    /// 4. `inj[s] = 2.0 * sigmoid(block_inject_weight(H_n)[s] / hc_count)`
    pub fn pre_block(&self, h: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let hc_w = self.hc_count * self.hidden_size;
        debug_assert_eq!(h.len(), hc_w);
        let inv_hc = 1.0 / (self.hc_count as f32);

        let mut h_n = vec![0.0f32; hc_w];
        grouped_rmsnorm_plus1(h, &self.hc_norm, self.hidden_size, self.eps, &mut h_n);

        let mut down = vec![0.0f32; self.input_mix_weight_down.out_features];
        self.input_mix_weight_down.matvec(&h_n, &mut down);
        for v in &mut down {
            *v = silu(*v * inv_hc);
        }

        let mut up = vec![0.0f32; hc_w];
        self.input_mix_weight_up.matvec(&down, &mut up);

        let mut x_in = vec![0.0f32; self.hidden_size];
        for s in 0..self.hc_count {
            let base = s * self.hidden_size;
            for j in 0..self.hidden_size {
                let w_mix = sigmoid(up[base + j]);
                x_in[j] += w_mix * h_n[base + j];
            }
        }
        for v in &mut x_in {
            *v *= inv_hc;
        }

        let inj = match &self.block_inject_weight {
            Some(inj_w) => {
                let mut raw = vec![0.0f32; self.hc_count];
                inj_w.matvec(&h_n, &mut raw);
                for v in &mut raw {
                    *v = 2.0 * sigmoid(*v * inv_hc);
                }
                raw
            }
            None => Vec::new(),
        };

        (x_in, inj)
    }

    /// Residual writeback: `H[s, j] += block_out[j] * inj[s]`.
    pub fn writeback(&self, h: &mut [f32], block_out: &[f32], inj: &[f32]) {
        debug_assert_eq!(h.len(), self.hc_count * self.hidden_size);
        debug_assert_eq!(block_out.len(), self.hidden_size);
        debug_assert_eq!(inj.len(), self.hc_count);
        for (s, &scale) in inj.iter().enumerate() {
            let base = s * self.hidden_size;
            for j in 0..self.hidden_size {
                h[base + j] += block_out[j] * scale;
            }
        }
    }
}
