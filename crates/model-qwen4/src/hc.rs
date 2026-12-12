//! GPU 4-stream Hyper-Connections and grouped `(1.0 + weight)` RMSNorm (`msl/qwen4_hc.metal`).

use gpu_rt::{Arg, Backend, Elem, PipelineHints, View};
use hrnax_kernels::HwClass;

use crate::config::TextConfig;
use crate::error::Result;
use crate::gpu::{K, Kit, count, flag, int, ty};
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

const HC_INJECT_ADD_V4: K = K {
    name: "qwen4_hc_inject_add_v4",
    header: "#define QWEN4_HC_INJECT_ADD_V4 1\n",
    body: HC_MSL,
    inputs: &["block_out", "inj_raw", "rows", "hc_count", "d", "inv_hc"],
    outputs: &["h"],
};

const HC_PREFILL_RESID_NORM: K = K {
    name: "qwen4_hc_prefill_resid_norm",
    header: "#define QWEN4_HC_PREFILL_RESID_NORM 1\n",
    body: HC_MSL,
    inputs: &["prev_out", "prev_inj", "hc_norm", "rows", "eps", "inv_hc"],
    outputs: &["h", "h_n"],
};

const HC_DOWN_SILU_NAX: K = K {
    name: "qwen4_hc_down_silu_nax",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_HC_DOWN_SILU_NAX 1\n",
    body: HC_MSL,
    inputs: &["h_n", "w_down", "w_inj", "rows", "inv_hc"],
    outputs: &["down_act", "inj_raw"],
};

const HC_UP_MIX_MEAN_NAX: K = K {
    name: "qwen4_hc_up_mix_mean_nax",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_HC_UP_MIX_MEAN_NAX 1\n",
    body: HC_MSL,
    inputs: &["down_act", "w_up", "h_n", "rows", "inv_hc"],
    outputs: &["x_in"],
};

const EMBED_REPEAT_HC: K = K {
    name: "qwen4_embed_repeat_hc",
    header: "#define QWEN4_EMBED_REPEAT_HC 1\n",
    body: HC_MSL,
    inputs: &["emb", "rows", "hc_count", "d"],
    outputs: &["h"],
};

const HC_DECODE2_ND: K = K {
    name: "qwen4_hc_decode2_nd",
    header: r#"#define QWEN4_HC_DECODE2_ND 1
inline float qwen4_hc_dot4(uint2 w, float4 x) {
  float a = x.x * as_type<float>(w.x << 16);
  a = fma(x.y, as_type<float>(w.x & 0xFFFF0000u), a);
  a = fma(x.z, as_type<float>(w.y << 16), a);
  a = fma(x.w, as_type<float>(w.y & 0xFFFF0000u), a);
  return a;
}
inline float qwen4_hc_dot8(uint4 w, float4 xa, float4 xb) {
  float a = xa.x * as_type<float>(w.x << 16);
  a = fma(xa.y, as_type<float>(w.x & 0xFFFF0000u), a);
  a = fma(xa.z, as_type<float>(w.y << 16), a);
  a = fma(xa.w, as_type<float>(w.y & 0xFFFF0000u), a);
  a = fma(xb.x, as_type<float>(w.z << 16), a);
  a = fma(xb.y, as_type<float>(w.z & 0xFFFF0000u), a);
  a = fma(xb.z, as_type<float>(w.w << 16), a);
  a = fma(xb.w, as_type<float>(w.w & 0xFFFF0000u), a);
  return a;
}
"#,
    body: HC_MSL,
    inputs: &[
        "h_in", "prev_out", "prev_inj", "hc_norm", "w_down", "w_inj", "m_dim", "eps", "inv_hc",
    ],
    outputs: &["h_out", "inv_rms_out", "down_act", "inj_raw"],
};

const HC_DECODE2_U2: K = K {
    name: "qwen4_hc_decode2_u2",
    header: r#"#define QWEN4_HC_DECODE2_U2 1
inline float qwen4_hc_dot8(uint4 w, float4 xa, float4 xb) {
  float a = xa.x * as_type<float>(w.x << 16);
  a = fma(xa.y, as_type<float>(w.x & 0xFFFF0000u), a);
  a = fma(xa.z, as_type<float>(w.y << 16), a);
  a = fma(xa.w, as_type<float>(w.y & 0xFFFF0000u), a);
  a = fma(xb.x, as_type<float>(w.z << 16), a);
  a = fma(xb.y, as_type<float>(w.z & 0xFFFF0000u), a);
  a = fma(xb.z, as_type<float>(w.w << 16), a);
  a = fma(xb.w, as_type<float>(w.w & 0xFFFF0000u), a);
  return a;
}
"#,
    body: HC_MSL,
    inputs: &[
        "h_cur", "inv_rms", "hc_norm", "down_act", "w_up", "m_dim", "inv_hc",
    ],
    outputs: &["x_in"],
};

const HC_RESID_NORM: K = K {
    name: "qwen4_hc_resid_norm",
    header: "#define QWEN4_HC_RESID_NORM 1\n",
    body: HC_MSL,
    inputs: &[
        "h_in", "prev_out", "prev_inj", "hc_norm", "rows", "eps", "inv_hc",
    ],
    outputs: &["h_out", "h_n"],
};

const HC_DOWN_SILU: K = K {
    name: "qwen4_hc_down_silu",
    header: r#"#define QWEN4_HC_DOWN_SILU 1
inline float qwen4_hc_dot4(uint2 w, float4 x) {
  float a = x.x * as_type<float>(w.x << 16);
  a = fma(x.y, as_type<float>(w.x & 0xFFFF0000u), a);
  a = fma(x.z, as_type<float>(w.y << 16), a);
  a = fma(x.w, as_type<float>(w.y & 0xFFFF0000u), a);
  return a;
}
inline float qwen4_hc_dot8(uint4 w, float4 xa, float4 xb) {
  float a = xa.x * as_type<float>(w.x << 16);
  a = fma(xa.y, as_type<float>(w.x & 0xFFFF0000u), a);
  a = fma(xa.z, as_type<float>(w.y << 16), a);
  a = fma(xa.w, as_type<float>(w.y & 0xFFFF0000u), a);
  a = fma(xb.x, as_type<float>(w.z << 16), a);
  a = fma(xb.y, as_type<float>(w.z & 0xFFFF0000u), a);
  a = fma(xb.z, as_type<float>(w.w << 16), a);
  a = fma(xb.w, as_type<float>(w.w & 0xFFFF0000u), a);
  return a;
}
"#,
    body: HC_MSL,
    inputs: &["h_n", "w_down", "w_inj", "m_dim", "inv_hc"],
    outputs: &["down_act", "inj_raw"],
};

const HC_U2_HN: K = K {
    name: "qwen4_hc_u2_hn",
    header: r#"#define QWEN4_HC_U2_HN 1
inline float qwen4_hc_dot8(uint4 w, float4 xa, float4 xb) {
  float a = xa.x * as_type<float>(w.x << 16);
  a = fma(xa.y, as_type<float>(w.x & 0xFFFF0000u), a);
  a = fma(xa.z, as_type<float>(w.y << 16), a);
  a = fma(xa.w, as_type<float>(w.y & 0xFFFF0000u), a);
  a = fma(xb.x, as_type<float>(w.z << 16), a);
  a = fma(xb.y, as_type<float>(w.z & 0xFFFF0000u), a);
  a = fma(xb.z, as_type<float>(w.w << 16), a);
  a = fma(xb.w, as_type<float>(w.w & 0xFFFF0000u), a);
  return a;
}
"#,
    body: HC_MSL,
    inputs: &["h_n", "down_act", "w_up", "m_dim", "inv_hc"],
    outputs: &["x_in"],
};

fn hc_rows_cap(rows: u32) -> u32 {
    match rows {
        1 => 1,
        2 => 2,
        3..=4 => 4,
        _ => 8,
    }
}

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

    /// True when this HC block qualifies for the 2-kernel fused decode/verify path
    /// (`QWEN4_HC_DECODE2_ND` + `QWEN4_HC_DECODE2_U2`), cutting 6 dispatches -> 2 dispatches
    /// and eliminating `[hc_width]` DRAM intermediates with strict 0-ULP row invariance.
    pub fn can_fuse_decode2(&self, rows: u32) -> bool {
        rows > 0
            && rows <= 16
            && self.hc_count > 0
            && self.hc_count <= 8
            && self.hidden_size.is_multiple_of(128)
            && self.lowrank.is_multiple_of(128)
            && self.input_mix_weight_down.as_bf16_dense().is_some()
            && self.input_mix_weight_up.as_bf16_dense().is_some()
            && self
                .block_inject_weight
                .as_ref()
                .is_none_or(|w| w.as_bf16_dense().is_some())
    }

    /// True when this HC block qualifies for the 3-kernel fused Metal 4 NAX BF16 prefill path
    /// (`HC_PREFILL_RESID_NORM` + `HC_DOWN_SILU_NAX` + `HC_UP_MIX_MEAN_NAX`), cutting 7 dispatches -> 3
    /// and eliminating `up_out`, `down_raw`, duplicate `H`/`h_n` reads (-16 GB DRAM across 81 blocks!).
    pub fn can_fuse_prefill_nax(&self, kit: &Kit<B>, rows: u32, act: Elem) -> bool {
        rows > 16
            && kit.hrnax.hw_class() == HwClass::Nax
            && act == Elem::BF16
            && self.hc_count > 0
            && self.hc_count <= 8
            && self.hidden_size.is_multiple_of(128)
            && self.hidden_size <= 4096
            && self.lowrank.is_multiple_of(64)
            && self.input_mix_weight_down.as_bf16_dense().is_some()
            && self.input_mix_weight_up.as_bf16_dense().is_some()
            && self
                .block_inject_weight
                .as_ref()
                .is_none_or(|w| w.as_bf16_dense().is_some())
    }

    /// Runs the fused pre-block collapse with optional deferred residual writeback of the
    /// previous block's `(prev_out, prev_inj_raw)`:
    /// - `rows <= 16`: 2-kernel (M=1) or 3-kernel (M=2..=16) strict 0-ULP decode/verify path.
    /// - `rows > 16` (`HwClass::Nax`, `BF16`): 3-kernel fused Metal 4 NAX prefill path (in-place H!).
    /// - Otherwise: transparent fallback to `writeback` + `pre_block`.
    ///
    /// Returns `(x_in, inj_raw, swapped_h)`: when `swapped_h == true`, `h_out` now holds the
    /// updated residual stream `H` and caller swaps its active ping-pong index.
    #[allow(clippy::too_many_arguments)]
    pub fn pre_block_fused(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        h_in: &View<B>,
        h_out: &View<B>,
        prev_resid: Option<(&View<B>, &View<B>)>,
        rows: u32,
    ) -> Result<(View<B>, Option<View<B>>, bool)> {
        self.pre_block_fused_into(kit, batch, h_in, h_out, prev_resid, rows, None)
    }

    /// Same as [`Self::pre_block_fused`], optionally writing `x_in` directly into a caller-supplied
    /// persistent buffer `x_out_buf` on the `can_fuse_prefill_nax` path so the caller can reset
    /// its per-layer `LayerArena` immediately after `mlp_hc` and before MoE runs.
    #[allow(clippy::too_many_arguments)]
    pub fn pre_block_fused_into(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        h_in: &View<B>,
        h_out: &View<B>,
        prev_resid: Option<(&View<B>, &View<B>)>,
        rows: u32,
        x_out_buf: Option<&View<B>>,
    ) -> Result<(View<B>, Option<View<B>>, bool)> {
        if self.can_fuse_prefill_nax(kit, rows, h_in.elem) {
            let hc_w = self.hc_count * self.hidden_size;
            let inv_hc = 1.0f32 / (self.hc_count as f32);
            let w_down = self
                .input_mix_weight_down
                .as_bf16_dense()
                .expect("checked in can_fuse_prefill_nax");
            let w_up = self
                .input_mix_weight_up
                .as_bf16_dense()
                .expect("checked in can_fuse_prefill_nax");
            let w_inj_opt = self
                .block_inject_weight
                .as_ref()
                .map(|w| w.as_bf16_dense().expect("checked in can_fuse_prefill_nax"));
            let has_inj = w_inj_opt.is_some();
            let has_prev = prev_resid.is_some();

            let (prev_out_v, prev_inj_v) = match prev_resid {
                Some((po, pi)) => (po, pi),
                None => (h_in, &self.hc_norm),
            };
            let h_n = kit.scratch(batch, Elem::BF16, u64::from(rows) * u64::from(hc_w))?;
            let tg_rn = count("hc_prefill_rn", u64::from(self.hc_count) * 32)?;
            HC_PREFILL_RESID_NORM.run(
                kit,
                batch,
                &[
                    ("D_DIM", int(self.hidden_size)),
                    ("HC_CNT", int(self.hc_count)),
                    ("HAS_PREV", flag(has_prev)),
                    ("HT", ty(Elem::BF16)),
                ],
                &[
                    Arg::Buf(prev_out_v),
                    Arg::Buf(prev_inj_v),
                    Arg::Buf(&self.hc_norm),
                    Arg::scalar_u32(rows),
                    Arg::scalar_f32(self.eps),
                    Arg::scalar_f32(inv_hc),
                ],
                &[h_in, &h_n],
                [tg_rn, rows, 1],
                [tg_rn, 1, 1],
            )?;

            let down_act =
                kit.scratch(batch, Elem::BF16, u64::from(rows) * u64::from(self.lowrank))?;
            let inj_buf = if has_inj {
                kit.ops
                    .scratch(batch, Elem::F32, u64::from(rows) * u64::from(self.hc_count))?
            } else {
                kit.scratch(batch, Elem::F32, 1)?
            };
            let w_inj_buf = match &w_inj_opt {
                Some(wi) => &wi.w,
                None => &w_down.w,
            };
            let (dn_tm, dn_tn, dn_nsg): (u32, u32, u32) = if rows <= 2048 {
                (64, 64, 4)
            } else {
                (128, 64, 4)
            };
            let dn_tg = dn_nsg * 32;
            let n_tiles = self.lowrank / dn_tn + u32::from(has_inj);
            let dn_hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([dn_tg, 1, 1]),
                max_threads_per_threadgroup: Some(dn_tg),
                persistent: false,
            };
            HC_DOWN_SILU_NAX.run_with_hints(
                kit,
                batch,
                &[
                    ("TM", int(dn_tm)),
                    ("TN", int(dn_tn)),
                    ("NSG", int(dn_nsg)),
                    ("K_DIM", int(hc_w)),
                    ("LOWRANK", int(self.lowrank)),
                    ("HC_CNT", int(self.hc_count)),
                    ("HAS_INJ", flag(has_inj)),
                ],
                &[
                    Arg::Buf(&h_n),
                    Arg::Buf(&w_down.w),
                    Arg::Buf(w_inj_buf),
                    Arg::scalar_u32(rows),
                    Arg::scalar_f32(inv_hc),
                ],
                &[&down_act, &inj_buf],
                [n_tiles * dn_tg, rows.div_ceil(dn_tm), 1],
                [dn_tg, 1, 1],
                dn_hints,
            )?;

            let nax_hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([128, 1, 1]),
                max_threads_per_threadgroup: Some(128),
                persistent: false,
            };

            let x_in = if let Some(buf) = x_out_buf {
                buf.clone()
            } else {
                kit.scratch(
                    batch,
                    Elem::BF16,
                    u64::from(rows) * u64::from(self.hidden_size),
                )?
            };
            HC_UP_MIX_MEAN_NAX.run_with_hints(
                kit,
                batch,
                &[
                    ("D_DIM", int(self.hidden_size)),
                    ("HC_CNT", int(self.hc_count)),
                    ("LOWRANK", int(self.lowrank)),
                ],
                &[
                    Arg::Buf(&down_act),
                    Arg::Buf(&w_up.w),
                    Arg::Buf(&h_n),
                    Arg::scalar_u32(rows),
                    Arg::scalar_f32(inv_hc),
                ],
                &[&x_in],
                [(self.hidden_size / 64) * 128, rows.div_ceil(64), 1],
                [128, 1, 1],
                nax_hints,
            )?;

            return Ok((x_in, if has_inj { Some(inj_buf) } else { None }, false));
        }

        if !self.can_fuse_decode2(rows) || !matches!(h_in.elem, Elem::BF16 | Elem::F32) {
            if let Some((prev_out, prev_inj)) = prev_resid {
                self.writeback(kit, batch, h_in, prev_out, prev_inj, rows)?;
            }
            let (x_in, inj) = self.pre_block(kit, batch, h_in, rows)?;
            return Ok((x_in, inj, false));
        }

        let act = h_in.elem;
        let hc_w = self.hc_count * self.hidden_size;
        let inv_hc = 1.0f32 / (self.hc_count as f32);
        let rc = hc_rows_cap(rows);
        let w_down = self
            .input_mix_weight_down
            .as_bf16_dense()
            .expect("checked in can_fuse_decode2");
        let w_up = self
            .input_mix_weight_up
            .as_bf16_dense()
            .expect("checked in can_fuse_decode2");
        let w_inj_opt = self
            .block_inject_weight
            .as_ref()
            .map(|w| w.as_bf16_dense().expect("checked in can_fuse_decode2"));
        let has_inj = w_inj_opt.is_some();
        let has_prev = prev_resid.is_some();

        let (prev_out_v, prev_inj_v) = match prev_resid {
            Some((po, pi)) => (po, pi),
            None => (h_in, &self.hc_norm),
        };
        let dummy_h_out = if has_prev {
            None
        } else {
            Some(kit.scratch(batch, act, 1)?)
        };
        let h_dst = if has_prev {
            h_out
        } else {
            dummy_h_out.as_ref().expect("allocated")
        };

        let down_act = kit.scratch(batch, act, u64::from(rows) * u64::from(self.lowrank))?;
        // Allocate `inj_raw` from `ops.scratch` (batch-lifetime, outside LayerArena) so deferred
        // `mlp_hc` residual writeback safely survives `reset_layer_arena()` across layer boundaries.
        let inj_buf = if has_inj {
            kit.ops
                .scratch(batch, Elem::F32, u64::from(rows) * u64::from(self.hc_count))?
        } else {
            kit.scratch(batch, Elem::F32, 1)?
        };
        let w_inj_buf = match &w_inj_opt {
            Some(wi) => &wi.w,
            None => &w_down.w,
        };

        let n_tiles_down = self.lowrank.div_ceil(4);
        let n_tiles_inj = if has_inj {
            self.hc_count.div_ceil(4)
        } else {
            0
        };
        let total_tiles = n_tiles_down + n_tiles_inj;
        let x_in = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;

        if rows == 1 {
            // M=1 fast 2-kernel path (saves 81 barriers/tok vs 3-kernel; 0-ULP identical to M>1 path).
            let inv_rms = kit.scratch(batch, Elem::F32, u64::from(self.hc_count))?;
            HC_DECODE2_ND.run(
                kit,
                batch,
                &[
                    ("K_DIM", int(hc_w)),
                    ("D_DIM", int(self.hidden_size)),
                    ("HC_CNT", int(self.hc_count)),
                    ("LOWRANK", int(self.lowrank)),
                    ("ROWS", int(1)),
                    ("HAS_PREV", flag(has_prev)),
                    ("HAS_INJ", flag(has_inj)),
                    ("HT", ty(act)),
                    ("OutT", ty(act)),
                ],
                &[
                    Arg::Buf(h_in),
                    Arg::Buf(prev_out_v),
                    Arg::Buf(prev_inj_v),
                    Arg::Buf(&self.hc_norm),
                    Arg::Buf(&w_down.w),
                    Arg::Buf(w_inj_buf),
                    Arg::scalar_i32(1),
                    Arg::scalar_f32(self.eps),
                    Arg::scalar_f32(inv_hc),
                ],
                &[h_dst, &inv_rms, &down_act, &inj_buf],
                [total_tiles * 128, 1, 1],
                [128, 1, 1],
            )?;

            let h_cur = if has_prev { h_out } else { h_in };
            HC_DECODE2_U2.run(
                kit,
                batch,
                &[
                    ("D_DIM", int(self.hidden_size)),
                    ("HC_CNT", int(self.hc_count)),
                    ("LOWRANK", int(self.lowrank)),
                    ("ROWS", int(1)),
                    ("HT", ty(act)),
                    ("OutT", ty(act)),
                ],
                &[
                    Arg::Buf(h_cur),
                    Arg::Buf(&inv_rms),
                    Arg::Buf(&self.hc_norm),
                    Arg::Buf(&down_act),
                    Arg::Buf(&w_up.w),
                    Arg::scalar_i32(1),
                    Arg::scalar_f32(inv_hc),
                ],
                &[&x_in],
                [self.hidden_size.div_ceil(16) * 128, 1, 1],
                [128, 1, 1],
            )?;

            return Ok((x_in, if has_inj { Some(inj_buf) } else { None }, has_prev));
        }

        // M=2..=16 fast 3-kernel path: materialize L2/SLC-hot `h_n` ONCE (vectorized `vec<HT, 4>`),
        // then stream `w_down` and `w_up` at peak DRAM bandwidth with zero duplicate RMSNorm work.
        let h_n = kit.scratch(batch, act, u64::from(rows) * u64::from(hc_w))?;
        let gx_rn = count("hc_resid_norm", u64::from(self.hc_count) * 32)?;
        HC_RESID_NORM.run(
            kit,
            batch,
            &[
                ("D_DIM", int(self.hidden_size)),
                ("HC_CNT", int(self.hc_count)),
                ("HAS_PREV", flag(has_prev)),
                ("HT", ty(act)),
            ],
            &[
                Arg::Buf(h_in),
                Arg::Buf(prev_out_v),
                Arg::Buf(prev_inj_v),
                Arg::Buf(&self.hc_norm),
                Arg::scalar_u32(rows),
                Arg::scalar_f32(self.eps),
                Arg::scalar_f32(inv_hc),
            ],
            &[h_dst, &h_n],
            [gx_rn, rows, 1],
            [32, 1, 1],
        )?;

        HC_DOWN_SILU.run(
            kit,
            batch,
            &[
                ("K_DIM", int(hc_w)),
                ("HC_CNT", int(self.hc_count)),
                ("LOWRANK", int(self.lowrank)),
                ("ROWS", int(rc)),
                ("HAS_INJ", flag(has_inj)),
                ("HT", ty(act)),
                ("OutT", ty(act)),
            ],
            &[
                Arg::Buf(&h_n),
                Arg::Buf(&w_down.w),
                Arg::Buf(w_inj_buf),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_f32(inv_hc),
            ],
            &[&down_act, &inj_buf],
            [total_tiles * 128, rows.div_ceil(rc), 1],
            [128, 1, 1],
        )?;

        HC_U2_HN.run(
            kit,
            batch,
            &[
                ("D_DIM", int(self.hidden_size)),
                ("HC_CNT", int(self.hc_count)),
                ("LOWRANK", int(self.lowrank)),
                ("ROWS", int(rc)),
                ("HT", ty(act)),
                ("OutT", ty(act)),
            ],
            &[
                Arg::Buf(&h_n),
                Arg::Buf(&down_act),
                Arg::Buf(&w_up.w),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_f32(inv_hc),
            ],
            &[&x_in],
            [self.hidden_size.div_ceil(16) * 128, rows.div_ceil(rc), 1],
            [128, 1, 1],
        )?;

        Ok((x_in, if has_inj { Some(inj_buf) } else { None }, has_prev))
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

        let act = h.elem;
        let h_n = kit.scratch(batch, act, u64::from(rows) * u64::from(hc_w))?;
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
        let down_raw = kit.scratch(batch, act, down_len)?;
        let down_act = kit.scratch(batch, act, down_len)?;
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

        let up_out = kit.scratch(batch, act, u64::from(rows) * u64::from(hc_w))?;
        self.input_mix_weight_up
            .forward(kit, batch, &down_act, rows, &up_out)?;

        let x_in = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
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
        if self.hidden_size.is_multiple_of(4) && h.elem == block_out.elem {
            let d4 = self.hidden_size / 4;
            return HC_INJECT_ADD_V4.run(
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
                [d4, self.hc_count, rows],
                [d4.min(256), 1, 1],
            );
        }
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

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use gpu_rt::metal;
    use std::sync::Arc;

    #[test]
    #[ignore = "M5 Max HC prefill 81-block substage profile (M=2048 & M=4096)"]
    fn hc_prefill_substage_profile() {
        let backend = Arc::new(metal().unwrap());
        let kit = Kit::new(backend.clone()).unwrap();
        let d = 2048u32;
        let hc_cnt = 4u32;
        let hc_w = d * hc_cnt;
        let lowrank = 256u32;
        let inv_hc = 0.25f32;
        let max_rows = 4096u32;

        // Fill all buffers with non-zero pseudo-random BF16 data so Apple GPU zero-page
        // compression cannot distort memory-bandwidth timings.
        let fill_bf16 = |seed: u64, n: usize| -> Vec<u8> {
            let mut x = seed;
            let mut out = vec![0u8; n * 2];
            for c in out.as_chunks_mut::<2>().0 {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let f = ((x >> 40) as f32 / ((1u64 << 24) as f32) - 0.5f32) * 0.5f32;
                let bits = (f.to_bits() >> 16) as u16;
                *c = bits.to_le_bytes();
            }
            out
        };
        let fill_f32 = |seed: u64, n: usize| -> Vec<u8> {
            let mut x = seed;
            let mut out = vec![0u8; n * 4];
            for c in out.as_chunks_mut::<4>().0 {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let f = ((x >> 40) as f32 / ((1u64 << 24) as f32) - 0.5f32) * 0.25f32;
                *c = f.to_le_bytes();
            }
            out
        };

        // 4 distinct H buffers (each 64 MiB at M=4096 -> 256 MiB total > 128 MiB SLC!)
        let n_h = 4usize;
        let mut h_b = Vec::new();
        for i in 0..n_h {
            let v = kit
                .alloc_state(Elem::BF16, u64::from(max_rows) * u64::from(hc_w))
                .unwrap();
            let bytes = fill_bf16(
                0x100 + i as u64,
                (u64::from(max_rows) * u64::from(hc_w)) as usize,
            );
            backend.write(&v.buf, v.offset, &bytes).unwrap();
            h_b.push(v);
        }
        let h_n = kit
            .alloc_state(Elem::BF16, u64::from(max_rows) * u64::from(hc_w))
            .unwrap();
        let prev_out = kit
            .alloc_state(Elem::BF16, u64::from(max_rows) * u64::from(d))
            .unwrap();
        backend
            .write(
                &prev_out.buf,
                prev_out.offset,
                &fill_bf16(0x200, (u64::from(max_rows) * u64::from(d)) as usize),
            )
            .unwrap();
        let prev_inj = kit
            .alloc_state(Elem::F32, u64::from(max_rows) * u64::from(hc_cnt))
            .unwrap();
        backend
            .write(
                &prev_inj.buf,
                prev_inj.offset,
                &fill_f32(0x300, (u64::from(max_rows) * u64::from(hc_cnt)) as usize),
            )
            .unwrap();
        let hc_norm = kit.alloc_state(Elem::F32, u64::from(hc_w)).unwrap();
        backend
            .write(
                &hc_norm.buf,
                hc_norm.offset,
                &fill_f32(0x400, hc_w as usize),
            )
            .unwrap();
        let down_act = kit
            .alloc_state(Elem::BF16, u64::from(max_rows) * u64::from(lowrank))
            .unwrap();
        let inj_buf = kit
            .alloc_state(Elem::F32, u64::from(max_rows) * u64::from(hc_cnt))
            .unwrap();
        let x_in = kit
            .alloc_state(Elem::BF16, u64::from(max_rows) * u64::from(d))
            .unwrap();
        // 8 distinct rotating weight banks (~64 MiB total -> SLC cold)
        let n_banks = 8usize;
        let mut w_down_b = Vec::new();
        let mut w_inj_b = Vec::new();
        let mut w_up_b = Vec::new();
        for i in 0..n_banks {
            let wd = kit
                .alloc_state(Elem::U8, u64::from(lowrank) * u64::from(hc_w) * 2)
                .unwrap();
            backend
                .write(
                    &wd.buf,
                    wd.offset,
                    &fill_bf16(0x500 + i as u64, (lowrank * hc_w) as usize),
                )
                .unwrap();
            w_down_b.push(wd);
            let wi = kit
                .alloc_state(Elem::U8, u64::from(hc_cnt) * u64::from(hc_w) * 2)
                .unwrap();
            backend
                .write(
                    &wi.buf,
                    wi.offset,
                    &fill_bf16(0x600 + i as u64, (hc_cnt * hc_w) as usize),
                )
                .unwrap();
            w_inj_b.push(wi);
            let wu = kit
                .alloc_state(Elem::U8, u64::from(hc_w) * u64::from(lowrank) * 2)
                .unwrap();
            backend
                .write(
                    &wu.buf,
                    wu.offset,
                    &fill_bf16(0x700 + i as u64, (hc_w * lowrank) as usize),
                )
                .unwrap();
            w_up_b.push(wu);
        }

        for &rows in &[2048u32, 4096u32] {
            println!(
                "\n=== HC Prefill Substage Profile (81 blocks, non-zero cold H, M={rows}, M5 Max gpu_ms) ==="
            );
            let reps = 8usize;
            let scale81 = 81.0 / (reps as f64);
            let time81 = |name: &str, f: &mut dyn FnMut(&mut gpu_rt::metal::MetalBatch, usize)| {
                for _ in 0..2 {
                    let mut b = backend.begin();
                    f(&mut b, 0);
                    backend.wait(backend.commit(b)).unwrap();
                }
                let mut xs = Vec::with_capacity(7);
                for _ in 0..7 {
                    let mut b = backend.begin();
                    for r in 0..reps {
                        f(&mut b, r);
                    }
                    backend.wait(backend.commit(b)).unwrap();
                    xs.push(backend.last_batch_timing().gpu_seconds * 1e3 * scale81);
                }
                xs.sort_by(f64::total_cmp);
                let ms = xs[xs.len() / 2];
                println!("  {name:34}: {ms:7.3} ms (81 blocks)");
                ms
            };

            let tg_rn = hc_cnt * 32;
            let _ = time81("1. HC_PREFILL_RESID_NORM (bf4)", &mut |batch, r| {
                HC_PREFILL_RESID_NORM
                    .run(
                        &kit,
                        batch,
                        &[
                            ("D_DIM", int(d)),
                            ("HC_CNT", int(hc_cnt)),
                            ("HAS_PREV", flag(true)),
                            ("HT", ty(Elem::BF16)),
                        ],
                        &[
                            Arg::Buf(&prev_out),
                            Arg::Buf(&prev_inj),
                            Arg::Buf(&hc_norm),
                            Arg::scalar_u32(rows),
                            Arg::scalar_f32(1e-6),
                            Arg::scalar_f32(inv_hc),
                        ],
                        &[&h_b[r % n_h], &h_n],
                        [tg_rn, rows, 1],
                        [tg_rn, 1, 1],
                    )
                    .unwrap();
            });
            // Full sequential 3-kernel HC block (RESID_NORM -> DOWN -> UP) on cold non-zero H.
            for &(label, dn_tm, dn_tn, dn_nsg) in &[
                ("CHAIN: bf4 + DOWN 64x64/s4", 64u32, 64u32, 4u32),
                ("CHAIN: bf4 + DOWN 32x64/s2", 32, 64, 2),
                ("CHAIN: bf4 + DOWN 128x64/s4", 128, 64, 4),
            ] {
                let dn_tg = dn_nsg * 32;
                let dn_hints = PipelineHints {
                    threadgroup_multiple_of_simd: true,
                    required_threads_per_threadgroup: Some([dn_tg, 1, 1]),
                    max_threads_per_threadgroup: Some(dn_tg),
                    persistent: false,
                };
                let nax_hints = PipelineHints {
                    threadgroup_multiple_of_simd: true,
                    required_threads_per_threadgroup: Some([128, 1, 1]),
                    max_threads_per_threadgroup: Some(128),
                    persistent: false,
                };
                let _ = time81(label, &mut |batch, r| {
                    let bi = r % n_banks;
                    HC_PREFILL_RESID_NORM
                        .run(
                            &kit,
                            batch,
                            &[
                                ("D_DIM", int(d)),
                                ("HC_CNT", int(hc_cnt)),
                                ("HAS_PREV", flag(true)),
                                ("HT", ty(Elem::BF16)),
                            ],
                            &[
                                Arg::Buf(&prev_out),
                                Arg::Buf(&prev_inj),
                                Arg::Buf(&hc_norm),
                                Arg::scalar_u32(rows),
                                Arg::scalar_f32(1e-6),
                                Arg::scalar_f32(inv_hc),
                            ],
                            &[&h_b[r % n_h], &h_n],
                            [tg_rn, rows, 1],
                            [tg_rn, 1, 1],
                        )
                        .unwrap();
                    let n_tiles = lowrank / dn_tn + 1;
                    HC_DOWN_SILU_NAX
                        .run_with_hints(
                            &kit,
                            batch,
                            &[
                                ("TM", int(dn_tm)),
                                ("TN", int(dn_tn)),
                                ("NSG", int(dn_nsg)),
                                ("K_DIM", int(hc_w)),
                                ("LOWRANK", int(lowrank)),
                                ("HC_CNT", int(hc_cnt)),
                                ("HAS_INJ", flag(true)),
                            ],
                            &[
                                Arg::Buf(&h_n),
                                Arg::Buf(&w_down_b[bi]),
                                Arg::Buf(&w_inj_b[bi]),
                                Arg::scalar_u32(rows),
                                Arg::scalar_f32(inv_hc),
                            ],
                            &[&down_act, &inj_buf],
                            [n_tiles * dn_tg, rows.div_ceil(dn_tm), 1],
                            [dn_tg, 1, 1],
                            dn_hints,
                        )
                        .unwrap();
                    HC_UP_MIX_MEAN_NAX
                        .run_with_hints(
                            &kit,
                            batch,
                            &[
                                ("D_DIM", int(d)),
                                ("HC_CNT", int(hc_cnt)),
                                ("LOWRANK", int(lowrank)),
                            ],
                            &[
                                Arg::Buf(&down_act),
                                Arg::Buf(&w_up_b[bi]),
                                Arg::Buf(&h_n),
                                Arg::scalar_u32(rows),
                                Arg::scalar_f32(inv_hc),
                            ],
                            &[&x_in],
                            [(d / 64) * 128, rows.div_ceil(64), 1],
                            [128, 1, 1],
                            nax_hints,
                        )
                        .unwrap();
                });
            }
            for &(dn_tm, dn_tn, dn_nsg) in &[(64u32, 64u32, 4u32), (128, 64, 4)] {
                let dn_tg = dn_nsg * 32;
                let dn_hints = PipelineHints {
                    threadgroup_multiple_of_simd: true,
                    required_threads_per_threadgroup: Some([dn_tg, 1, 1]),
                    max_threads_per_threadgroup: Some(dn_tg),
                    persistent: false,
                };
                let label = format!("2. HC_DOWN_SILU_NAX ({dn_tm}x{dn_tn}/s{dn_nsg})");
                let _ = time81(&label, &mut |batch, r| {
                    let bi = r % n_banks;
                    let n_tiles = lowrank / dn_tn + 1;
                    HC_DOWN_SILU_NAX
                        .run_with_hints(
                            &kit,
                            batch,
                            &[
                                ("TM", int(dn_tm)),
                                ("TN", int(dn_tn)),
                                ("NSG", int(dn_nsg)),
                                ("K_DIM", int(hc_w)),
                                ("LOWRANK", int(lowrank)),
                                ("HC_CNT", int(hc_cnt)),
                                ("HAS_INJ", flag(true)),
                            ],
                            &[
                                Arg::Buf(&h_n),
                                Arg::Buf(&w_down_b[bi]),
                                Arg::Buf(&w_inj_b[bi]),
                                Arg::scalar_u32(rows),
                                Arg::scalar_f32(inv_hc),
                            ],
                            &[&down_act, &inj_buf],
                            [n_tiles * dn_tg, rows.div_ceil(dn_tm), 1],
                            [dn_tg, 1, 1],
                            dn_hints,
                        )
                        .unwrap();
                });
            }
            let nax_hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([128, 1, 1]),
                max_threads_per_threadgroup: Some(128),
                persistent: false,
            };
            let _ = time81("3. HC_UP_MIX_MEAN_NAX(64x64s4)", &mut |batch, r| {
                let bi = r % n_banks;
                HC_UP_MIX_MEAN_NAX
                    .run_with_hints(
                        &kit,
                        batch,
                        &[
                            ("D_DIM", int(d)),
                            ("HC_CNT", int(hc_cnt)),
                            ("LOWRANK", int(lowrank)),
                        ],
                        &[
                            Arg::Buf(&down_act),
                            Arg::Buf(&w_up_b[bi]),
                            Arg::Buf(&h_n),
                            Arg::scalar_u32(rows),
                            Arg::scalar_f32(inv_hc),
                        ],
                        &[&x_in],
                        [(d / 64) * 128, rows.div_ceil(64), 1],
                        [128, 1, 1],
                        nax_hints,
                    )
                    .unwrap();
            });
        }
    }
}
