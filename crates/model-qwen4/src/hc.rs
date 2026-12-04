//! GPU 4-stream Hyper-Connections and grouped `(1.0 + weight)` RMSNorm (`msl/qwen4_hc.metal`).

use gpu_rt::{Arg, Backend, Elem, View};

use crate::config::TextConfig;
use crate::error::Result;
use crate::gpu::{K, Kit, count, flag, ty};
use crate::gpu_weights::{GpuLinear, GpuPackLoader};

const HC_MSL: &str = include_str!("../msl/qwen4_hc.metal");

const HC_RMSNORM: K = K {
    name: "qwen4_grouped_rmsnorm_plus1",
    header: "#define QWEN4_HC_RMSNORM 1\n",
    body: HC_MSL,
    inputs: &["x", "weight", "rows", "num_groups", "group_size", "eps"],
    outputs: &["out"],
};

const HC_SILU_DIV: K = K {
    name: "qwen4_hc_silu_div",
    header: "#define QWEN4_HC_SILU_DIV 1\n",
    body: HC_MSL,
    inputs: &["x", "inv_hc", "n"],
    outputs: &["out"],
};

const HC_MIX_MEAN: K = K {
    name: "qwen4_hc_mix_mean",
    header: "#define QWEN4_HC_MIX_MEAN 1\n",
    body: HC_MSL,
    inputs: &["up_out", "h_n", "rows", "hc_count", "d", "inv_hc"],
    outputs: &["x_in"],
};

const HC_INJECT_ADD: K = K {
    name: "qwen4_hc_inject_add",
    header: "#define QWEN4_HC_INJECT_ADD 1\n",
    body: HC_MSL,
    inputs: &["block_out", "inj_raw", "rows", "hc_count", "d", "inv_hc"],
    outputs: &["h"],
};

const EMBED_REPEAT_HC: K = K {
    name: "qwen4_embed_repeat_hc",
    header: "#define QWEN4_EMBED_REPEAT_HC 1\n",
    body: HC_MSL,
    inputs: &["emb", "rows", "hc_count", "d"],
    outputs: &["h"],
};

/// Grouped RMSNorm with `(1.0 + weight)` convention.
#[allow(clippy::too_many_arguments)]
pub(crate) fn grouped_rmsnorm_plus1<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    weight: &View<B>,
    rows: u32,
    num_groups: u32,
    group_size: u32,
    eps: f32,
    weight_shared: bool,
    out: &View<B>,
) -> Result<()> {
    let gx = count("grouped_rmsnorm_plus1", u64::from(num_groups) * 32)?;
    HC_RMSNORM.run(
        kit,
        batch,
        &[
            ("OutT", ty(out.elem)),
            ("WEIGHT_SHARED", flag(weight_shared)),
        ],
        &[
            Arg::Buf(x),
            Arg::Buf(weight),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(num_groups),
            Arg::scalar_u32(group_size),
            Arg::scalar_f32(eps),
        ],
        &[out],
        [gx, rows, 1],
        [256, 1, 1],
    )
}

/// Replicates `[rows, d]` embeddings across `hc_count` streams into `[rows, hc_count * d]`.
pub(crate) fn embed_repeat_hc<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    emb: &View<B>,
    rows: u32,
    hc_count: u32,
    d: u32,
    h_out: &View<B>,
) -> Result<()> {
    EMBED_REPEAT_HC.run(
        kit,
        batch,
        &[("OutT", ty(h_out.elem))],
        &[
            Arg::Buf(emb),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(hc_count),
            Arg::scalar_u32(d),
        ],
        &[h_out],
        [d, hc_count, rows],
        [256, 1, 1],
    )
}

/// GPU weights for one 4-stream Hyper-Connection block (or the final `hyper_connection_mixer`).
pub(crate) struct HcGpuWeights<B: Backend> {
    pub hc_count: u32,
    pub hidden_size: u32,
    pub lowrank: u32,
    pub eps: f32,
    pub hc_norm: View<B>,
    pub input_mix_weight_down: GpuLinear<B>,
    pub input_mix_weight_up: GpuLinear<B>,
    pub block_inject_weight: Option<GpuLinear<B>>,
}

impl<B: Backend> HcGpuWeights<B> {
    pub fn load(
        loader: &GpuPackLoader<'_, B>,
        prefix: &str,
        tc: &TextConfig,
        with_inject: bool,
    ) -> Result<Self> {
        let hc_w = tc.hc_width();
        let hc_norm =
            loader.load_delta_norm_f32(&format!("{prefix}.hc_norm.weight"), hc_w as usize)?;
        let (input_mix_weight_down, block_inject_weight) = loader.load_hc_down_and_inject(
            prefix,
            tc.hc_lowrank,
            tc.hc_count,
            hc_w,
            with_inject,
        )?;
        let input_mix_weight_up = loader.load_linear_2d(
            &format!("{prefix}.input_mix_weight_up"),
            hc_w,
            tc.hc_lowrank,
        )?;

        Ok(Self {
            hc_count: tc.hc_count,
            hidden_size: tc.hidden_size,
            lowrank: tc.hc_lowrank,
            eps: tc.rms_norm_eps,
            hc_norm,
            input_mix_weight_down,
            input_mix_weight_up,
            block_inject_weight,
        })
    }

    /// Runs the pre-block collapse `H [rows, hc_width] -> (x_in [rows, d], Option<inj_raw [rows, hc_count] F32>)`.
    pub fn pre_block(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        h: &View<B>,
        rows: u32,
    ) -> Result<(View<B>, Option<View<B>>)> {
        let hc_w = self.hc_count * self.hidden_size;
        let inv_hc = 1.0f32 / (self.hc_count as f32);

        let h_n = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(hc_w))?;
        grouped_rmsnorm_plus1(
            kit,
            batch,
            h,
            &self.hc_norm,
            rows,
            self.hc_count,
            self.hidden_size,
            self.eps,
            false,
            &h_n,
        )?;

        let down_len = u64::from(rows) * u64::from(self.lowrank);
        let down_raw = kit.scratch(batch, Elem::F32, down_len)?;
        let down_act = kit.scratch(batch, Elem::F32, down_len)?;
        let inj_raw = match &self.block_inject_weight {
            Some(inj_w) => {
                let raw =
                    kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(self.hc_count))?;
                GpuLinear::forward_multi(
                    kit,
                    batch,
                    &h_n,
                    rows,
                    &[(&self.input_mix_weight_down, &down_raw), (inj_w, &raw)],
                )?;
                Some(raw)
            }
            None => {
                self.input_mix_weight_down
                    .forward(kit, batch, &h_n, rows, &down_raw)?;
                None
            }
        };

        let n_down = count("hc_silu_div", down_len)?;
        HC_SILU_DIV.run(
            kit,
            batch,
            &[("OutT", ty(down_act.elem))],
            &[
                Arg::Buf(&down_raw),
                Arg::scalar_f32(inv_hc),
                Arg::scalar_u32(n_down),
            ],
            &[&down_act],
            [n_down, 1, 1],
            [256, 1, 1],
        )?;

        let up_out = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(hc_w))?;
        self.input_mix_weight_up
            .forward(kit, batch, &down_act, rows, &up_out)?;

        let x_in = kit.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(self.hidden_size),
        )?;
        HC_MIX_MEAN.run(
            kit,
            batch,
            &[("OutT", ty(x_in.elem))],
            &[
                Arg::Buf(&up_out),
                Arg::Buf(&h_n),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.hc_count),
                Arg::scalar_u32(self.hidden_size),
                Arg::scalar_f32(inv_hc),
            ],
            &[&x_in],
            [self.hidden_size, rows, 1],
            [256, 1, 1],
        )?;

        Ok((x_in, inj_raw))
    }

    /// Residual writeback: `H[t, s, j] += block_out[t, j] * (2.0 * sigmoid(inj_raw[t, s] / hc_count))`.
    pub fn writeback(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        h: &View<B>,
        block_out: &View<B>,
        inj_raw: &View<B>,
        rows: u32,
    ) -> Result<()> {
        let inv_hc = 1.0f32 / (self.hc_count as f32);
        HC_INJECT_ADD.run(
            kit,
            batch,
            &[("OutT", ty(h.elem))],
            &[
                Arg::Buf(block_out),
                Arg::Buf(inj_raw),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.hc_count),
                Arg::scalar_u32(self.hidden_size),
                Arg::scalar_f32(inv_hc),
            ],
            &[h],
            [self.hidden_size, self.hc_count, rows],
            [256, 1, 1],
        )
    }
}
