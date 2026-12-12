//! GPU Gated DeltaNet Linear Attention (`msl/qwen4_deltanet.metal`).

use gpu_rt::{Arg, Backend, Elem, View};
use hrnax_kernels::HwClass;

use crate::config::{OutputGateType, TextConfig};
use crate::error::Result;
use crate::gpu::{K, Kit, count, flag, int, ty};
use crate::gpu_weights::{GpuLinear, GpuPackLoader};
use crate::ple::update_conv_state;
use crate::state::DeltaNetReplay;

const DN_MSL: &str = include_str!("../msl/qwen4_deltanet.metal");

const DN_CONV_SILU: K = K {
    name: "qwen4_dn_conv_silu",
    header: "#define QWEN4_DN_CONV_SILU 1\n",
    body: DN_MSL,
    inputs: &[
        "qkv_raw",
        "conv_w",
        "conv_state",
        "rows",
        "conv_dim",
        "conv_k",
    ],
    outputs: &["qkv_act"],
};

const DN_CONV_SILU_V4: K = K {
    name: "qwen4_dn_conv_silu_v4",
    header: "#define QWEN4_DN_CONV_SILU_V4 1\n",
    body: DN_MSL,
    inputs: &["qkv_raw", "conv_w", "conv_state", "rows", "conv_dim"],
    outputs: &["qkv_act"],
};

const DN_CONV_SILU_TREE: K = K {
    name: "qwen4_dn_conv_silu_tree",
    header: "#define QWEN4_DN_CONV_SILU_TREE 1\n",
    body: DN_MSL,
    inputs: &[
        "qkv_raw",
        "conv_w",
        "conv_state",
        "node_depths",
        "tree_anc",
        "rows",
        "conv_dim",
        "conv_k",
    ],
    outputs: &["qkv_act"],
};

const DN_PREP_QK: K = K {
    name: "qwen4_dn_prep_qk",
    header: "#define QWEN4_DN_PREP_QK 1\n",
    body: DN_MSL,
    inputs: &["qkv_act", "rows", "k_heads", "k_dim", "conv_dim", "q_scale"],
    outputs: &["q_norm", "k_norm"],
};

const DN_PREP_DECAY: K = K {
    name: "qwen4_dn_prep_decay",
    header: "#define QWEN4_DN_PREP_DECAY 1\n",
    body: DN_MSL,
    inputs: &["a", "b", "a_log", "dt_bias", "rows", "v_heads"],
    outputs: &["decay", "beta"],
};

const DN_RECURRENCE_VEC4: K = K {
    name: "qwen4_dn_recurrence_vec4",
    header: "#define QWEN4_DN_RECURRENCE_VEC4 1\n",
    body: DN_MSL,
    inputs: &[
        "q_norm", "k_norm", "qkv_act", "decay", "beta", "rows", "k_heads", "v_heads", "v_dim",
        "conv_dim",
    ],
    outputs: &["state_s", "y_out"],
};

const DN_RECURRENCE: K = K {
    name: "qwen4_dn_recurrence",
    header: "#define QWEN4_DN_RECURRENCE 1\n",
    body: DN_MSL,
    inputs: &[
        "q_norm", "k_norm", "qkv_act", "decay", "beta", "rows", "k_heads", "v_heads", "k_dim",
        "v_dim", "conv_dim",
    ],
    outputs: &["state_s", "y_out"],
};

const DN_RECURRENCE_TREE_VEC4: K = K {
    name: "qwen4_dn_recurrence_tree_vec4",
    header: "#define QWEN4_DN_RECURRENCE_TREE_VEC4 1\n",
    body: DN_MSL,
    inputs: &[
        "state_s",
        "q_norm",
        "k_norm",
        "qkv_act",
        "decay",
        "beta",
        "parents",
        "fork_slot",
        "rows",
        "k_heads",
        "v_heads",
        "v_dim",
        "conv_dim",
    ],
    outputs: &["fork_buf", "y_out"],
};

const DN_RECURRENCE_TREE: K = K {
    name: "qwen4_dn_recurrence_tree",
    header: "#define QWEN4_DN_RECURRENCE_TREE 1\n",
    body: DN_MSL,
    inputs: &[
        "state_s",
        "q_norm",
        "k_norm",
        "qkv_act",
        "decay",
        "beta",
        "parents",
        "fork_slot",
        "rows",
        "k_heads",
        "v_heads",
        "k_dim",
        "v_dim",
        "conv_dim",
    ],
    outputs: &["fork_buf", "y_out"],
};

const DN_RMSNORM_GATED: K = K {
    name: "qwen4_dn_rmsnorm_gated",
    header: "#define QWEN4_DN_RMSNORM_GATED 1\n",
    body: DN_MSL,
    inputs: &["y", "z", "weight", "rows", "v_heads", "v_dim", "eps"],
    outputs: &["out"],
};

const DN_DECODE_PREP: K = K {
    name: "qwen4_dn_decode_prep",
    header: "#define QWEN4_DN_DECODE_PREP 1\n",
    body: DN_MSL,
    inputs: &[
        "qkv_raw", "a", "b", "conv_w", "a_log", "dt_bias", "rows", "k_heads", "v_heads",
        "conv_dim", "conv_k", "q_scale",
    ],
    outputs: &[
        "conv_state",
        "qkv_act",
        "q_norm",
        "k_norm",
        "decay",
        "beta",
        "rep_qkv_raw",
        "rep_qkv_act",
        "rep_q_norm",
        "rep_k_norm",
        "rep_decay",
        "rep_beta",
    ],
};

const DN_WY_PREP: K = K {
    name: "qwen4_dn_wy_prep",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_DN_WY_PREP 1\n",
    body: DN_MSL,
    inputs: &[
        "q_norm", "k_norm", "qkv_act", "decay", "beta", "rows", "k_heads", "v_heads", "conv_dim",
    ],
    outputs: &[
        "u_out",
        "w_out",
        "qg_out",
        "kend_out",
        "g_cum_out",
        "g_end_out",
    ],
};

const DN_WY_SCAN: K = K {
    name: "qwen4_dn_wy_scan",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_DN_WY_SCAN 1\n",
    body: DN_MSL,
    inputs: &[
        "u_in", "w_in", "qg_in", "kend_in", "g_end_in", "rows", "n_chunks", "v_heads",
    ],
    outputs: &["state_s", "vnew_out", "y_out"],
};

const DN_WY_OUT: K = K {
    name: "qwen4_dn_wy_out",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_DN_WY_OUT 1\n",
    body: DN_MSL,
    inputs: &[
        "q_norm",
        "k_norm",
        "vnew_in",
        "g_cum_in",
        "z_in",
        "norm_weight",
        "rows",
        "k_heads",
        "v_heads",
        "eps",
    ],
    outputs: &["y_out", "y_gated_out"],
};

const DN_WY_SINGLE: K = K {
    name: "qwen4_dn_wy_single",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_DN_WY_SINGLE 1\n",
    body: DN_MSL,
    inputs: &[
        "q_norm", "k_norm", "qkv_act", "decay", "beta", "rows", "k_heads", "v_heads", "conv_dim",
    ],
    outputs: &["state_s", "y_out"],
};

#[allow(dead_code)]
const DN_DECODE_FUSED: K = K {
    name: "qwen4_dn_decode_fused",
    header: "#define QWEN4_DN_DECODE_FUSED 1\n",
    body: DN_MSL,
    inputs: &[
        "qkv_raw",
        "z",
        "a",
        "b",
        "conv_w",
        "a_log",
        "dt_bias",
        "norm_weight",
        "rows",
        "k_heads",
        "v_heads",
        "conv_dim",
        "conv_k",
        "q_scale",
        "eps",
    ],
    outputs: &[
        "conv_state",
        "state_s",
        "y_gated",
        "rep_qkv_raw",
        "rep_qkv_act",
        "rep_q_norm",
        "rep_k_norm",
        "rep_decay",
        "rep_beta",
    ],
};

/// GPU weights for one Gated DeltaNet linear-attention layer.
pub(crate) struct DeltaNetGpuWeights<B: Backend> {
    pub k_heads: u32,
    pub v_heads: u32,
    pub k_dim: u32,
    pub v_dim: u32,
    pub conv_dim: u32,
    pub conv_k: u32,
    pub hidden_size: u32,
    pub eps: f32,
    pub output_gate_type: OutputGateType,
    pub in_proj_qkv: GpuLinear<B>,
    pub in_proj_z: GpuLinear<B>,
    pub in_proj_a: GpuLinear<B>,
    pub in_proj_b: GpuLinear<B>,
    pub conv1d: View<B>,
    pub a_log: View<B>,
    pub dt_bias: View<B>,
    pub norm_weight: View<B>,
    pub out_proj: GpuLinear<B>,
}

/// Per-slot slice descriptor for batched multi-slot DeltaNet execution.
pub(crate) struct DeltaNetBatchSlot<'a, B: Backend> {
    pub state: &'a DeltaNetGpuState<B>,
    pub replay: Option<&'a DeltaNetReplay<B>>,
    pub row_off: u32,
    pub rows: u32,
}

/// GPU recurrent state for one Gated DeltaNet layer: FP32 `S [v_heads, k_dim, v_dim]` and
/// BF16 rolling causal conv1d history `[conv_k - 1, conv_dim]`.
pub(crate) struct DeltaNetGpuState<B: Backend> {
    pub state_s: View<B>,
    pub conv_state: View<B>,
    pub conv_hist: u32,
}

fn prefer_wy_single(_rows: u32) -> bool {
    if let Some(v) = std::env::var_os("QWEN4_DN_WY_MODE") {
        if v.eq_ignore_ascii_case("single") {
            return true;
        }
        if v.eq_ignore_ascii_case("split") {
            return false;
        }
    }
    // Empirically verified on M5 Max (30L):
    // Split 3-kernel WY (C=64 + fused RMSNorm) beats single-kernel WY (C=32) by 1.13-1.73x for
    // M >= 128 (33.9 vs 53.9 ms at M=2048; 63.3 vs 108.8 ms at M=4096) AND keeping a single WY
    // kernel across all prefill chunk lengths guarantees exact 0.0000e0 chunk invariance when
    // trailing chunks land in 17..=96 (e.g. 600 = 512 + 88). Opt-in via `QWEN4_DN_WY_MODE=single`.
    false
}

impl<B: Backend> DeltaNetGpuWeights<B> {
    pub fn load(loader: &GpuPackLoader<'_, B>, layer_idx: usize, tc: &TextConfig) -> Result<Self> {
        let h = tc.hidden_size;
        let conv_dim = tc.linear_conv_dim();
        let v_total = tc.linear_num_value_heads * tc.linear_value_head_dim;
        let la = format!("layers.{layer_idx}.linear_attn");

        Ok(Self {
            k_heads: tc.linear_num_key_heads,
            v_heads: tc.linear_num_value_heads,
            k_dim: tc.linear_key_head_dim,
            v_dim: tc.linear_value_head_dim,
            conv_dim,
            conv_k: tc.linear_conv_kernel_dim,
            hidden_size: h,
            eps: tc.rms_norm_eps,
            output_gate_type: tc.output_gate_type,
            in_proj_qkv: loader.load_linear_2d(&format!("{la}.in_proj_qkv"), conv_dim, h)?,
            in_proj_z: loader.load_linear_2d(&format!("{la}.in_proj_z"), v_total, h)?,
            in_proj_a: loader.load_linear_2d(
                &format!("{la}.in_proj_a"),
                tc.linear_num_value_heads,
                h,
            )?,
            in_proj_b: loader.load_linear_2d(
                &format!("{la}.in_proj_b"),
                tc.linear_num_value_heads,
                h,
            )?,
            conv1d: loader.load_conv1d_f32(
                &format!("{la}.conv1d.weight"),
                conv_dim as usize,
                tc.linear_conv_kernel_dim as usize,
            )?,
            a_log: loader
                .load_1d_f32(&format!("{la}.A_log"), tc.linear_num_value_heads as usize)?,
            dt_bias: loader
                .load_1d_f32(&format!("{la}.dt_bias"), tc.linear_num_value_heads as usize)?,
            norm_weight: loader.load_1d_f32(
                &format!("{la}.norm.weight"),
                tc.linear_value_head_dim as usize,
            )?,
            out_proj: loader.load_linear_2d(&format!("{la}.out_proj"), h, v_total)?,
        })
    }

    pub fn new_state(&self, kit: &Kit<B>) -> Result<DeltaNetGpuState<B>> {
        let s_elems = u64::from(self.v_heads) * u64::from(self.k_dim) * u64::from(self.v_dim);
        let conv_hist = self.conv_k.saturating_sub(1);
        let c_elems = u64::from(conv_hist) * u64::from(self.conv_dim);
        Ok(DeltaNetGpuState {
            state_s: kit.alloc_state(Elem::F32, s_elems)?,
            conv_state: kit.alloc_state(Elem::F32, c_elems)?,
            conv_hist,
        })
    }

    /// Runs read-only tree verification of Gated DeltaNet over `rows` tree nodes without mutating
    /// `state` (`state_s` and `conv_state` stay untouched at `kv_pos_before`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tree(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &DeltaNetGpuState<B>,
        x: &View<B>,
        rows: u32,
        parents: &View<B>,
        node_depths: &View<B>,
        tree_anc: &View<B>,
        fork_slot: &View<B>,
        num_forks: u32,
        replay: Option<&DeltaNetReplay<B>>,
    ) -> Result<View<B>> {
        let act = x.elem;
        let v_total = self.v_heads * self.v_dim;
        let conv_elems = u64::from(rows) * u64::from(self.conv_dim);
        let qk_elems = u64::from(rows) * u64::from(self.k_heads) * u64::from(self.k_dim);
        let ab_elems = u64::from(rows) * u64::from(self.v_heads);

        let qkv_raw = kit.scratch(batch, act, conv_elems)?;
        let z = kit.scratch(batch, act, u64::from(rows) * u64::from(v_total))?;
        let a = kit.scratch(batch, Elem::F32, ab_elems)?;
        let b = kit.scratch(batch, Elem::F32, ab_elems)?;

        GpuLinear::forward_multi(
            kit,
            batch,
            x,
            rows,
            &[
                (&self.in_proj_qkv, &qkv_raw),
                (&self.in_proj_z, &z),
                (&self.in_proj_a, &a),
                (&self.in_proj_b, &b),
            ],
        )?;

        let qkv_act = kit.scratch(batch, act, conv_elems)?;
        DN_CONV_SILU_TREE.run(
            kit,
            batch,
            &[("OutT", ty(qkv_act.elem))],
            &[
                Arg::Buf(&qkv_raw),
                Arg::Buf(&self.conv1d),
                Arg::Buf(&state.conv_state),
                Arg::Buf(node_depths),
                Arg::Buf(tree_anc),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.conv_dim),
                Arg::scalar_u32(self.conv_k),
            ],
            &[&qkv_act],
            [self.conv_dim, rows, 1],
            [256, 1, 1],
        )?;

        let q_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
        let k_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
        let q_scale = 1.0f32 / (self.k_dim as f32).sqrt();
        let gx_qk = count("dn_prep_qk_tree", u64::from(self.k_heads) * 32)?;
        DN_PREP_QK.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(&qkv_act),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.k_heads),
                Arg::scalar_u32(self.k_dim),
                Arg::scalar_u32(self.conv_dim),
                Arg::scalar_f32(q_scale),
            ],
            &[&q_norm, &k_norm],
            [gx_qk, rows, 1],
            [32, 1, 1],
        )?;

        let decay = kit.scratch(batch, Elem::F32, ab_elems)?;
        let beta = kit.scratch(batch, Elem::F32, ab_elems)?;
        DN_PREP_DECAY.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(&a),
                Arg::Buf(&b),
                Arg::Buf(&self.a_log),
                Arg::Buf(&self.dt_bias),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.v_heads),
            ],
            &[&decay, &beta],
            [self.v_heads, rows, 1],
            [32, 1, 1],
        )?;

        if let Some(r) = replay {
            kit.ops
                .copy(batch, &qkv_raw, &r.qkv_raw.slice(0, conv_elems))?;
            kit.ops
                .copy(batch, &qkv_act, &r.qkv_act.slice(0, conv_elems))?;
            kit.ops.copy(batch, &q_norm, &r.q_norm.slice(0, qk_elems))?;
            kit.ops.copy(batch, &k_norm, &r.k_norm.slice(0, qk_elems))?;
            kit.ops.copy(batch, &decay, &r.decay.slice(0, ab_elems))?;
            kit.ops.copy(batch, &beta, &r.beta.slice(0, ab_elems))?;
        }

        let s_elems = u64::from(self.v_heads) * u64::from(self.v_dim) * u64::from(self.k_dim);
        let fork_buf = kit.scratch(batch, Elem::F32, u64::from(num_forks.max(1)) * s_elems)?;
        let y_f32 = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(v_total))?;

        if self.k_dim.is_multiple_of(128) && self.v_dim.is_multiple_of(4) {
            let k4_slots = self.k_dim / 128;
            let v_tiles = self.v_dim / 4;
            let gx = count("dn_rec_tree_v4", u64::from(v_tiles) * 32)?;
            let tg_x = gx.min(256);
            DN_RECURRENCE_TREE_VEC4.run(
                kit,
                batch,
                &[("K4_SLOTS", int(k4_slots)), ("QkvT", ty(qkv_act.elem))],
                &[
                    Arg::Buf(&state.state_s),
                    Arg::Buf(&q_norm),
                    Arg::Buf(&k_norm),
                    Arg::Buf(&qkv_act),
                    Arg::Buf(&decay),
                    Arg::Buf(&beta),
                    Arg::Buf(parents),
                    Arg::Buf(fork_slot),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.k_heads),
                    Arg::scalar_u32(self.v_heads),
                    Arg::scalar_u32(self.v_dim),
                    Arg::scalar_u32(self.conv_dim),
                ],
                &[&fork_buf, &y_f32],
                [gx, self.v_heads, 1],
                [tg_x, 1, 1],
            )?;
        } else {
            let k_slots = self.k_dim.div_ceil(32).max(1);
            let v_tile = 4u32;
            let v_tiles = self.v_dim.div_ceil(v_tile);
            let gx = count("dn_rec_tree", u64::from(v_tiles) * 32)?;
            let tg_x = gx.min(256);
            DN_RECURRENCE_TREE.run(
                kit,
                batch,
                &[
                    ("K_SLOTS", int(k_slots)),
                    ("V_TILE", int(v_tile)),
                    ("QkvT", ty(qkv_act.elem)),
                ],
                &[
                    Arg::Buf(&state.state_s),
                    Arg::Buf(&q_norm),
                    Arg::Buf(&k_norm),
                    Arg::Buf(&qkv_act),
                    Arg::Buf(&decay),
                    Arg::Buf(&beta),
                    Arg::Buf(parents),
                    Arg::Buf(fork_slot),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.k_heads),
                    Arg::scalar_u32(self.v_heads),
                    Arg::scalar_u32(self.k_dim),
                    Arg::scalar_u32(self.v_dim),
                    Arg::scalar_u32(self.conv_dim),
                ],
                &[&fork_buf, &y_f32],
                [gx, self.v_heads, 1],
                [tg_x, 1, 1],
            )?;
        }

        let use_silu = matches!(self.output_gate_type, OutputGateType::Silu);
        let y_gated = kit.scratch(batch, act, u64::from(rows) * u64::from(v_total))?;
        let gx_gn = count("dn_rmsnorm_gated_tree", u64::from(self.v_heads) * 32)?;
        DN_RMSNORM_GATED.run(
            kit,
            batch,
            &[("OutT", ty(y_gated.elem)), ("USE_SILU", flag(use_silu))],
            &[
                Arg::Buf(&y_f32),
                Arg::Buf(&z),
                Arg::Buf(&self.norm_weight),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.v_heads),
                Arg::scalar_u32(self.v_dim),
                Arg::scalar_f32(self.eps),
            ],
            &[&y_gated],
            [gx_gn, rows, 1],
            [32, 1, 1],
        )?;

        let out = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
        self.out_proj.forward(kit, batch, &y_gated, rows, &out)?;
        Ok(out)
    }

    /// Runs Gated DeltaNet over `rows` tokens (`x: [rows, hidden_size]` -> `[rows, hidden_size]`),
    /// updating `state` in place and optionally capturing recurrent inputs into `replay` for
    /// zero-matmul speculative rollback.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &DeltaNetGpuState<B>,
        x: &View<B>,
        rows: u32,
        replay: Option<&DeltaNetReplay<B>>,
    ) -> Result<View<B>> {
        let act = x.elem;
        let v_total = self.v_heads * self.v_dim;
        let qkv_raw = kit.scratch(batch, act, u64::from(rows) * u64::from(self.conv_dim))?;
        let z = kit.scratch(batch, act, u64::from(rows) * u64::from(v_total))?;
        let a = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(self.v_heads))?;
        let b = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(self.v_heads))?;

        GpuLinear::forward_multi(
            kit,
            batch,
            x,
            rows,
            &[
                (&self.in_proj_qkv, &qkv_raw),
                (&self.in_proj_z, &z),
                (&self.in_proj_a, &a),
                (&self.in_proj_b, &b),
            ],
        )?;

        // Fast high-occupancy 3-dispatch path for decode/verify (`rows <= 16`, `k_dim == 128`,
        // `v_dim == 128`): 48-TG fused prep -> 128-TG 16-reg `DN_RECURRENCE_VEC4` (saturating all
        // 40 GPU cores with zero register spills!) -> 32-TG gated RMSNorm. Strict 0-ULP invariance!
        let use_silu = matches!(self.output_gate_type, OutputGateType::Silu);
        if rows > 0
            && rows <= 16
            && self.k_dim == 128
            && self.v_dim == 128
            && self.v_heads.is_multiple_of(self.k_heads)
            && self.conv_k >= 1
            && self.conv_k <= 8
            && matches!(act, Elem::BF16 | Elem::F32)
        {
            let q_scale = 1.0f32 / (self.k_dim as f32).sqrt();
            let write_replay = replay.is_some();
            let conv_elems = u64::from(rows) * u64::from(self.conv_dim);
            let qk_elems = u64::from(rows) * u64::from(self.k_heads) * u64::from(self.k_dim);
            let ab_elems = u64::from(rows) * u64::from(self.v_heads);

            let qkv_act = kit.scratch(batch, act, conv_elems)?;
            let q_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
            let k_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
            let decay = kit.scratch(batch, Elem::F32, ab_elems)?;
            let beta = kit.scratch(batch, Elem::F32, ab_elems)?;

            let (rep_raw_v, rep_act_v, rep_qn_v, rep_kn_v, rep_dec_v, rep_bet_v) =
                if let Some(r) = replay {
                    (
                        r.qkv_raw.slice(0, conv_elems),
                        r.qkv_act.slice(0, conv_elems),
                        r.q_norm.slice(0, qk_elems),
                        r.k_norm.slice(0, qk_elems),
                        r.decay.slice(0, ab_elems),
                        r.beta.slice(0, ab_elems),
                    )
                } else {
                    (
                        kit.scratch(batch, act, 1)?,
                        kit.scratch(batch, act, 1)?,
                        kit.scratch(batch, Elem::F32, 1)?,
                        kit.scratch(batch, Elem::F32, 1)?,
                        kit.scratch(batch, Elem::F32, 1)?,
                        kit.scratch(batch, Elem::F32, 1)?,
                    )
                };

            let gx_prep = count(
                "dn_decode_prep",
                u64::from(self.k_heads + self.v_heads) * 256,
            )?;
            DN_DECODE_PREP.run(
                kit,
                batch,
                &[
                    ("WRITE_REPLAY", flag(write_replay)),
                    ("QkvT", ty(qkv_raw.elem)),
                ],
                &[
                    Arg::Buf(&qkv_raw),
                    Arg::Buf(&a),
                    Arg::Buf(&b),
                    Arg::Buf(&self.conv1d),
                    Arg::Buf(&self.a_log),
                    Arg::Buf(&self.dt_bias),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.k_heads),
                    Arg::scalar_u32(self.v_heads),
                    Arg::scalar_u32(self.conv_dim),
                    Arg::scalar_u32(self.conv_k),
                    Arg::scalar_f32(q_scale),
                ],
                &[
                    &state.conv_state,
                    &qkv_act,
                    &q_norm,
                    &k_norm,
                    &decay,
                    &beta,
                    &rep_raw_v,
                    &rep_act_v,
                    &rep_qn_v,
                    &rep_kn_v,
                    &rep_dec_v,
                    &rep_bet_v,
                ],
                [gx_prep, 1, 1],
                [256, 1, 1],
            )?;

            let y_f32 = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(v_total))?;
            self.run_recurrence(
                kit,
                batch,
                state,
                &q_norm,
                &k_norm,
                &qkv_act,
                &decay,
                &beta,
                rows,
                Some(&y_f32),
            )?;

            let y_gated = kit.scratch(batch, act, u64::from(rows) * u64::from(v_total))?;
            let gx_gn = count("dn_rmsnorm_gated", u64::from(self.v_heads) * 32)?;
            DN_RMSNORM_GATED.run(
                kit,
                batch,
                &[("OutT", ty(y_gated.elem)), ("USE_SILU", flag(use_silu))],
                &[
                    Arg::Buf(&y_f32),
                    Arg::Buf(&z),
                    Arg::Buf(&self.norm_weight),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.v_heads),
                    Arg::scalar_u32(self.v_dim),
                    Arg::scalar_f32(self.eps),
                ],
                &[&y_gated],
                [gx_gn, rows, 1],
                [32, 1, 1],
            )?;

            let out = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
            self.out_proj.forward(kit, batch, &y_gated, rows, &out)?;
            return Ok(out);
        }

        if false
            && rows > 0
            && rows <= 16
            && self.k_dim == 128
            && self.v_dim == 128
            && self.v_heads.is_multiple_of(self.k_heads)
            && self.conv_k >= 1
            && self.conv_k <= 8
            && matches!(act, Elem::BF16 | Elem::F32)
        {
            let y_gated = kit.scratch(batch, act, u64::from(rows) * u64::from(v_total))?;
            let q_scale = 1.0f32 / (self.k_dim as f32).sqrt();
            let max_rows_tpl = if rows == 1 { 1u32 } else { 16u32 };
            let write_replay = replay.is_some();

            // Dummy 1-elem views when `!write_replay` (never written by shader).
            let (rep_raw_v, rep_act_v, rep_qn_v, rep_kn_v, rep_dec_v, rep_bet_v) = if let Some(r) =
                replay
            {
                let conv_elems = u64::from(rows) * u64::from(self.conv_dim);
                let qk_elems = u64::from(rows) * u64::from(self.k_heads) * u64::from(self.k_dim);
                let ab_elems = u64::from(rows) * u64::from(self.v_heads);
                (
                    r.qkv_raw.slice(0, conv_elems),
                    r.qkv_act.slice(0, conv_elems),
                    r.q_norm.slice(0, qk_elems),
                    r.k_norm.slice(0, qk_elems),
                    r.decay.slice(0, ab_elems),
                    r.beta.slice(0, ab_elems),
                )
            } else {
                (
                    kit.scratch(batch, act, 1)?,
                    kit.scratch(batch, act, 1)?,
                    kit.scratch(batch, Elem::F32, 1)?,
                    kit.scratch(batch, Elem::F32, 1)?,
                    kit.scratch(batch, Elem::F32, 1)?,
                    kit.scratch(batch, Elem::F32, 1)?,
                )
            };

            let gx = count("dn_decode_fused", u64::from(self.k_heads) * 256)?;
            DN_DECODE_FUSED.run(
                kit,
                batch,
                &[
                    ("MAX_ROWS", int(max_rows_tpl)),
                    ("USE_SILU", flag(use_silu)),
                    ("WRITE_REPLAY", flag(write_replay)),
                    ("QkvT", ty(qkv_raw.elem)),
                    ("ZT", ty(z.elem)),
                    ("OutT", ty(y_gated.elem)),
                ],
                &[
                    Arg::Buf(&qkv_raw),
                    Arg::Buf(&z),
                    Arg::Buf(&a),
                    Arg::Buf(&b),
                    Arg::Buf(&self.conv1d),
                    Arg::Buf(&self.a_log),
                    Arg::Buf(&self.dt_bias),
                    Arg::Buf(&self.norm_weight),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.k_heads),
                    Arg::scalar_u32(self.v_heads),
                    Arg::scalar_u32(self.conv_dim),
                    Arg::scalar_u32(self.conv_k),
                    Arg::scalar_f32(q_scale),
                    Arg::scalar_f32(self.eps),
                ],
                &[
                    &state.conv_state,
                    &state.state_s,
                    &y_gated,
                    &rep_raw_v,
                    &rep_act_v,
                    &rep_qn_v,
                    &rep_kn_v,
                    &rep_dec_v,
                    &rep_bet_v,
                ],
                [gx, 1, 1],
                [256, 1, 1],
            )?;

            let out = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
            self.out_proj.forward(kit, batch, &y_gated, rows, &out)?;
            return Ok(out);
        }

        // 1. Causal depthwise conv1d + SiLU, then update rolling conv_state.
        let qkv_act = kit.scratch(batch, act, u64::from(rows) * u64::from(self.conv_dim))?;
        if self.conv_k == 4 && self.conv_dim.is_multiple_of(4) && qkv_raw.elem == act {
            DN_CONV_SILU_V4.run(
                kit,
                batch,
                &[("OutT", ty(qkv_act.elem))],
                &[
                    Arg::Buf(&qkv_raw),
                    Arg::Buf(&self.conv1d),
                    Arg::Buf(&state.conv_state),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.conv_dim),
                ],
                &[&qkv_act],
                [self.conv_dim / 4, rows.div_ceil(8), 1],
                [64, 4, 1],
            )?;
        } else {
            DN_CONV_SILU.run(
                kit,
                batch,
                &[("OutT", ty(qkv_act.elem))],
                &[
                    Arg::Buf(&qkv_raw),
                    Arg::Buf(&self.conv1d),
                    Arg::Buf(&state.conv_state),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.conv_dim),
                    Arg::scalar_u32(self.conv_k),
                ],
                &[&qkv_act],
                [self.conv_dim, rows, 1],
                [256, 1, 1],
            )?;
        }
        update_conv_state(
            kit,
            batch,
            &qkv_raw,
            &state.conv_state,
            rows,
            self.conv_dim,
            state.conv_hist,
        )?;

        // 2. FP32 L2 norm on q, k + q scaling, and FP32 decay & beta.
        let qk_elems = u64::from(rows) * u64::from(self.k_heads) * u64::from(self.k_dim);
        let q_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
        let k_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
        let q_scale = 1.0f32 / (self.k_dim as f32).sqrt();
        let gx_qk = count("dn_prep_qk", u64::from(self.k_heads) * 32)?;
        DN_PREP_QK.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(&qkv_act),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.k_heads),
                Arg::scalar_u32(self.k_dim),
                Arg::scalar_u32(self.conv_dim),
                Arg::scalar_f32(q_scale),
            ],
            &[&q_norm, &k_norm],
            [gx_qk, rows, 1],
            [256, 1, 1],
        )?;

        let ab_elems = u64::from(rows) * u64::from(self.v_heads);
        let decay = kit.scratch(batch, Elem::F32, ab_elems)?;
        let beta = kit.scratch(batch, Elem::F32, ab_elems)?;
        DN_PREP_DECAY.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(&a),
                Arg::Buf(&b),
                Arg::Buf(&self.a_log),
                Arg::Buf(&self.dt_bias),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.v_heads),
            ],
            &[&decay, &beta],
            [self.v_heads, rows, 1],
            [64, 1, 1],
        )?;

        if let Some(r) = replay {
            let conv_elems = u64::from(rows) * u64::from(self.conv_dim);
            kit.ops
                .copy(batch, &qkv_raw, &r.qkv_raw.slice(0, conv_elems))?;
            kit.ops
                .copy(batch, &qkv_act, &r.qkv_act.slice(0, conv_elems))?;
            kit.ops.copy(batch, &q_norm, &r.q_norm.slice(0, qk_elems))?;
            kit.ops.copy(batch, &k_norm, &r.k_norm.slice(0, qk_elems))?;
            kit.ops.copy(batch, &decay, &r.decay.slice(0, ab_elems))?;
            kit.ops.copy(batch, &beta, &r.beta.slice(0, ab_elems))?;
        }

        // 3+4. Delta-rule recurrence + Gated RMSNorm (NO +1.0 on weight!) -> out_proj.
        // Fast path for prefill (`rows >= 64`, Metal 4 NAX): Chunked WY NAX fuses Gated RMSNorm
        // directly into Stage 3 (`DN_WY_OUT`), eliminating 30 dispatches + 1.92 GB DRAM traffic!
        let y_gated = kit.scratch(batch, act, u64::from(rows) * u64::from(v_total))?;
        let use_silu = matches!(self.output_gate_type, OutputGateType::Silu);
        let use_wy_single = prefer_wy_single(rows);
        if rows >= 64
            && kit.hrnax.hw_class() == HwClass::Nax
            && self.k_dim == 128
            && self.v_dim == 128
            && self.v_heads.is_multiple_of(self.k_heads)
            && matches!(act, Elem::BF16 | Elem::F32)
        {
            let y_f32 = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(v_total))?;
            if use_wy_single {
                self.run_wy_single_nax(
                    kit,
                    batch,
                    state,
                    &q_norm,
                    &k_norm,
                    &qkv_act,
                    &decay,
                    &beta,
                    rows,
                    Some(&y_f32),
                )?;
                let gx_gn = count("dn_rmsnorm_gated", u64::from(self.v_heads) * 32)?;
                DN_RMSNORM_GATED.run(
                    kit,
                    batch,
                    &[("OutT", ty(y_gated.elem)), ("USE_SILU", flag(use_silu))],
                    &[
                        Arg::Buf(&y_f32),
                        Arg::Buf(&z),
                        Arg::Buf(&self.norm_weight),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.v_heads),
                        Arg::scalar_u32(self.v_dim),
                        Arg::scalar_f32(self.eps),
                    ],
                    &[&y_gated],
                    [gx_gn, rows, 1],
                    [256, 1, 1],
                )?;
            } else {
                self.run_wy_nax(
                    kit,
                    batch,
                    state,
                    &q_norm,
                    &k_norm,
                    &qkv_act,
                    &decay,
                    &beta,
                    rows,
                    Some(&y_f32),
                    Some((&z, &y_gated, use_silu)),
                )?;
            }
        } else {
            let y_f32 = kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(v_total))?;
            self.run_recurrence(
                kit,
                batch,
                state,
                &q_norm,
                &k_norm,
                &qkv_act,
                &decay,
                &beta,
                rows,
                Some(&y_f32),
            )?;

            let gx_gn = count("dn_rmsnorm_gated", u64::from(self.v_heads) * 32)?;
            DN_RMSNORM_GATED.run(
                kit,
                batch,
                &[("OutT", ty(y_gated.elem)), ("USE_SILU", flag(use_silu))],
                &[
                    Arg::Buf(&y_f32),
                    Arg::Buf(&z),
                    Arg::Buf(&self.norm_weight),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.v_heads),
                    Arg::scalar_u32(self.v_dim),
                    Arg::scalar_f32(self.eps),
                ],
                &[&y_gated],
                [gx_gn, rows, 1],
                [256, 1, 1],
            )?;
        }

        let out = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
        self.out_proj.forward(kit, batch, &y_gated, rows, &out)?;
        Ok(out)
    }

    /// Runs Gated DeltaNet across multiple independent slots, sharing ONE `in_proj_{qkv,z,a,b}`
    /// weight read and ONE `out_proj` weight read across all `total_rows`, while updating each
    /// slot's conv1d and FP32 `S` state independently on its contiguous row slice.
    pub fn forward_batch(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        slots: &[DeltaNetBatchSlot<'_, B>],
        x: &View<B>,
        total_rows: u32,
    ) -> Result<View<B>> {
        let act = x.elem;
        let v_total = self.v_heads * self.v_dim;
        let qkv_raw = kit.scratch(batch, act, u64::from(total_rows) * u64::from(self.conv_dim))?;
        let z = kit.scratch(batch, act, u64::from(total_rows) * u64::from(v_total))?;
        let a = kit.scratch(
            batch,
            Elem::F32,
            u64::from(total_rows) * u64::from(self.v_heads),
        )?;
        let b = kit.scratch(
            batch,
            Elem::F32,
            u64::from(total_rows) * u64::from(self.v_heads),
        )?;

        GpuLinear::forward_multi(
            kit,
            batch,
            x,
            total_rows,
            &[
                (&self.in_proj_qkv, &qkv_raw),
                (&self.in_proj_z, &z),
                (&self.in_proj_a, &a),
                (&self.in_proj_b, &b),
            ],
        )?;

        let y_f32 = kit.scratch(batch, Elem::F32, u64::from(total_rows) * u64::from(v_total))?;
        let conv_stride = u64::from(self.conv_dim);
        let v_stride = u64::from(v_total);
        let ab_stride = u64::from(self.v_heads);
        for slot in slots {
            let off = u64::from(slot.row_off);
            let r = u64::from(slot.rows);
            let qkv_s = qkv_raw.slice(off * conv_stride, r * conv_stride);
            let a_s = a.slice(off * ab_stride, r * ab_stride);
            let b_s = b.slice(off * ab_stride, r * ab_stride);
            let y_f32_s = y_f32.slice(off * v_stride, r * v_stride);
            self.forward_recurrent_f32_into(
                kit,
                batch,
                slot.state,
                &qkv_s,
                &a_s,
                &b_s,
                slot.rows,
                slot.replay,
                &y_f32_s,
            )?;
        }

        let y_gated = kit.scratch(batch, act, u64::from(total_rows) * u64::from(v_total))?;
        let use_silu = matches!(self.output_gate_type, OutputGateType::Silu);
        let gx_gn = count("dn_rmsnorm_gated", u64::from(self.v_heads) * 32)?;
        DN_RMSNORM_GATED.run(
            kit,
            batch,
            &[("OutT", ty(y_gated.elem)), ("USE_SILU", flag(use_silu))],
            &[
                Arg::Buf(&y_f32),
                Arg::Buf(&z),
                Arg::Buf(&self.norm_weight),
                Arg::scalar_u32(total_rows),
                Arg::scalar_u32(self.v_heads),
                Arg::scalar_u32(self.v_dim),
                Arg::scalar_f32(self.eps),
            ],
            &[&y_gated],
            [gx_gn, total_rows, 1],
            [32, 1, 1],
        )?;

        let out = kit.scratch(
            batch,
            act,
            u64::from(total_rows) * u64::from(self.hidden_size),
        )?;
        self.out_proj
            .forward(kit, batch, &y_gated, total_rows, &out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_recurrent_f32_into(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &DeltaNetGpuState<B>,
        qkv_raw: &View<B>,
        a: &View<B>,
        b: &View<B>,
        rows: u32,
        replay: Option<&DeltaNetReplay<B>>,
        y_f32: &View<B>,
    ) -> Result<()> {
        let act = qkv_raw.elem;
        if rows > 0
            && rows <= 16
            && self.k_dim == 128
            && self.v_dim == 128
            && self.v_heads.is_multiple_of(self.k_heads)
            && self.conv_k >= 1
            && self.conv_k <= 8
            && matches!(act, Elem::BF16 | Elem::F32)
        {
            let q_scale = 1.0f32 / (self.k_dim as f32).sqrt();
            let write_replay = replay.is_some();
            let conv_elems = u64::from(rows) * u64::from(self.conv_dim);
            let qk_elems = u64::from(rows) * u64::from(self.k_heads) * u64::from(self.k_dim);
            let ab_elems = u64::from(rows) * u64::from(self.v_heads);

            let qkv_act = kit.scratch(batch, act, conv_elems)?;
            let q_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
            let k_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
            let decay = kit.scratch(batch, Elem::F32, ab_elems)?;
            let beta = kit.scratch(batch, Elem::F32, ab_elems)?;

            let (rep_raw_v, rep_act_v, rep_qn_v, rep_kn_v, rep_dec_v, rep_bet_v) =
                if let Some(r) = replay {
                    (
                        r.qkv_raw.slice(0, conv_elems),
                        r.qkv_act.slice(0, conv_elems),
                        r.q_norm.slice(0, qk_elems),
                        r.k_norm.slice(0, qk_elems),
                        r.decay.slice(0, ab_elems),
                        r.beta.slice(0, ab_elems),
                    )
                } else {
                    (
                        kit.scratch(batch, act, 1)?,
                        kit.scratch(batch, act, 1)?,
                        kit.scratch(batch, Elem::F32, 1)?,
                        kit.scratch(batch, Elem::F32, 1)?,
                        kit.scratch(batch, Elem::F32, 1)?,
                        kit.scratch(batch, Elem::F32, 1)?,
                    )
                };

            let gx_prep = count(
                "dn_decode_prep",
                u64::from(self.k_heads + self.v_heads) * 256,
            )?;
            DN_DECODE_PREP.run(
                kit,
                batch,
                &[
                    ("WRITE_REPLAY", flag(write_replay)),
                    ("QkvT", ty(qkv_raw.elem)),
                ],
                &[
                    Arg::Buf(qkv_raw),
                    Arg::Buf(a),
                    Arg::Buf(b),
                    Arg::Buf(&self.conv1d),
                    Arg::Buf(&self.a_log),
                    Arg::Buf(&self.dt_bias),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.k_heads),
                    Arg::scalar_u32(self.v_heads),
                    Arg::scalar_u32(self.conv_dim),
                    Arg::scalar_u32(self.conv_k),
                    Arg::scalar_f32(q_scale),
                ],
                &[
                    &state.conv_state,
                    &qkv_act,
                    &q_norm,
                    &k_norm,
                    &decay,
                    &beta,
                    &rep_raw_v,
                    &rep_act_v,
                    &rep_qn_v,
                    &rep_kn_v,
                    &rep_dec_v,
                    &rep_bet_v,
                ],
                [gx_prep, 1, 1],
                [256, 1, 1],
            )?;

            self.run_recurrence(
                kit,
                batch,
                state,
                &q_norm,
                &k_norm,
                &qkv_act,
                &decay,
                &beta,
                rows,
                Some(y_f32),
            )?;
            return Ok(());
        }

        // Generic fallback (e.g. compact toy-pack tests with `k_dim != 128`).
        let qkv_act = kit.scratch(batch, act, u64::from(rows) * u64::from(self.conv_dim))?;
        if self.conv_k == 4 && self.conv_dim.is_multiple_of(4) && qkv_raw.elem == act {
            DN_CONV_SILU_V4.run(
                kit,
                batch,
                &[("OutT", ty(qkv_act.elem))],
                &[
                    Arg::Buf(qkv_raw),
                    Arg::Buf(&self.conv1d),
                    Arg::Buf(&state.conv_state),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.conv_dim),
                ],
                &[&qkv_act],
                [self.conv_dim / 4, rows.div_ceil(8), 1],
                [64, 4, 1],
            )?;
        } else {
            DN_CONV_SILU.run(
                kit,
                batch,
                &[("OutT", ty(qkv_act.elem))],
                &[
                    Arg::Buf(qkv_raw),
                    Arg::Buf(&self.conv1d),
                    Arg::Buf(&state.conv_state),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.conv_dim),
                    Arg::scalar_u32(self.conv_k),
                ],
                &[&qkv_act],
                [self.conv_dim, rows, 1],
                [256, 1, 1],
            )?;
        }
        update_conv_state(
            kit,
            batch,
            qkv_raw,
            &state.conv_state,
            rows,
            self.conv_dim,
            state.conv_hist,
        )?;

        let qk_elems = u64::from(rows) * u64::from(self.k_heads) * u64::from(self.k_dim);
        let q_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
        let k_norm = kit.scratch(batch, Elem::F32, qk_elems)?;
        let q_scale = 1.0f32 / (self.k_dim as f32).sqrt();
        let gx_qk = count("dn_prep_qk", u64::from(self.k_heads) * 32)?;
        DN_PREP_QK.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(&qkv_act),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.k_heads),
                Arg::scalar_u32(self.k_dim),
                Arg::scalar_u32(self.conv_dim),
                Arg::scalar_f32(q_scale),
            ],
            &[&q_norm, &k_norm],
            [gx_qk, rows, 1],
            [256, 1, 1],
        )?;

        let ab_elems = u64::from(rows) * u64::from(self.v_heads);
        let decay = kit.scratch(batch, Elem::F32, ab_elems)?;
        let beta = kit.scratch(batch, Elem::F32, ab_elems)?;
        DN_PREP_DECAY.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(a),
                Arg::Buf(b),
                Arg::Buf(&self.a_log),
                Arg::Buf(&self.dt_bias),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.v_heads),
            ],
            &[&decay, &beta],
            [self.v_heads, rows, 1],
            [64, 1, 1],
        )?;

        if let Some(r) = replay {
            let conv_elems = u64::from(rows) * u64::from(self.conv_dim);
            kit.ops
                .copy(batch, qkv_raw, &r.qkv_raw.slice(0, conv_elems))?;
            kit.ops
                .copy(batch, &qkv_act, &r.qkv_act.slice(0, conv_elems))?;
            kit.ops.copy(batch, &q_norm, &r.q_norm.slice(0, qk_elems))?;
            kit.ops.copy(batch, &k_norm, &r.k_norm.slice(0, qk_elems))?;
            kit.ops.copy(batch, &decay, &r.decay.slice(0, ab_elems))?;
            kit.ops.copy(batch, &beta, &r.beta.slice(0, ab_elems))?;
        }

        self.run_recurrence(
            kit,
            batch,
            state,
            &q_norm,
            &k_norm,
            &qkv_act,
            &decay,
            &beta,
            rows,
            Some(y_f32),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_wy_single_nax(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &DeltaNetGpuState<B>,
        q_norm: &View<B>,
        k_norm: &View<B>,
        qkv_act: &View<B>,
        decay: &View<B>,
        beta: &View<B>,
        rows: u32,
        y_out: Option<&View<B>>,
    ) -> Result<()> {
        let write_y = y_out.is_some();
        let dummy_f32 = kit.scratch(batch, Elem::F32, 4)?;
        let y_view = y_out.unwrap_or(&dummy_f32);
        DN_WY_SINGLE.run(
            kit,
            batch,
            &[("WRITE_Y", flag(write_y)), ("QkvT", ty(qkv_act.elem))],
            &[
                Arg::Buf(q_norm),
                Arg::Buf(k_norm),
                Arg::Buf(qkv_act),
                Arg::Buf(decay),
                Arg::Buf(beta),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.k_heads),
                Arg::scalar_u32(self.v_heads),
                Arg::scalar_u32(self.conv_dim),
            ],
            &[&state.state_s, y_view],
            [4 * 128, self.v_heads, 1],
            [128, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_wy_nax(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &DeltaNetGpuState<B>,
        q_norm: &View<B>,
        k_norm: &View<B>,
        qkv_act: &View<B>,
        decay: &View<B>,
        beta: &View<B>,
        rows: u32,
        y_out: Option<&View<B>>,
        fused_rmsnorm: Option<(&View<B>, &View<B>, bool)>,
    ) -> Result<()> {
        let write_y = y_out.is_some();
        let dummy_f32 = kit.scratch(batch, Elem::F32, 4)?;
        let y_view = y_out.unwrap_or(&dummy_f32);
        let n_chunks = rows.div_ceil(64);
        let ch_heads = u64::from(n_chunks) * u64::from(self.v_heads);
        let mat_elems = ch_heads * 64 * 128;

        let u_buf = kit.scratch(batch, Elem::F16, mat_elems)?;
        let w_buf = kit.scratch(batch, Elem::F16, mat_elems)?;
        let qg_buf = kit.scratch(batch, Elem::F16, mat_elems)?;
        let kend_buf = kit.scratch(batch, Elem::F16, mat_elems)?;
        let vnew_buf = kit.scratch(batch, Elem::F16, mat_elems)?;
        let g_cum_buf = kit.scratch(batch, Elem::F32, ch_heads * 64)?;
        let g_end_buf = kit.scratch(batch, Elem::F32, ch_heads)?;

        let gx_chunks = count("dn_wy_chunks", u64::from(n_chunks) * 128)?;
        DN_WY_PREP.run(
            kit,
            batch,
            &[("QkvT", ty(qkv_act.elem))],
            &[
                Arg::Buf(q_norm),
                Arg::Buf(k_norm),
                Arg::Buf(qkv_act),
                Arg::Buf(decay),
                Arg::Buf(beta),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.k_heads),
                Arg::scalar_u32(self.v_heads),
                Arg::scalar_u32(self.conv_dim),
            ],
            &[&u_buf, &w_buf, &qg_buf, &kend_buf, &g_cum_buf, &g_end_buf],
            [gx_chunks, self.v_heads, 1],
            [128, 1, 1],
        )?;

        DN_WY_SCAN.run(
            kit,
            batch,
            &[("WRITE_Y", flag(write_y))],
            &[
                Arg::Buf(&u_buf),
                Arg::Buf(&w_buf),
                Arg::Buf(&qg_buf),
                Arg::Buf(&kend_buf),
                Arg::Buf(&g_end_buf),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(n_chunks),
                Arg::scalar_u32(self.v_heads),
            ],
            &[&state.state_s, &vnew_buf, y_view],
            [4 * 128, self.v_heads, 1],
            [128, 1, 1],
        )?;

        if write_y {
            let (fuse, z_v, yg_v, use_silu) = match fused_rmsnorm {
                Some((z, yg, silu)) => (true, z, yg, silu),
                None => (false, &dummy_f32, &dummy_f32, true),
            };
            DN_WY_OUT.run(
                kit,
                batch,
                &[
                    ("FUSE_RMSNORM", flag(fuse)),
                    ("USE_SILU", flag(use_silu)),
                    ("ZT", ty(z_v.elem)),
                    ("OutT", ty(yg_v.elem)),
                ],
                &[
                    Arg::Buf(q_norm),
                    Arg::Buf(k_norm),
                    Arg::Buf(&vnew_buf),
                    Arg::Buf(&g_cum_buf),
                    Arg::Buf(z_v),
                    Arg::Buf(&self.norm_weight),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.k_heads),
                    Arg::scalar_u32(self.v_heads),
                    Arg::scalar_f32(self.eps),
                ],
                &[y_view, yg_v],
                [gx_chunks, self.v_heads, 1],
                [128, 1, 1],
            )?;
        }
        Ok(())
    }

    /// Runs ONLY the register-resident FP32 delta-rule recurrence on already-prepared tensors
    /// (`y_out = None` skips writing `y` for fast zero-matmul speculative state replay).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_recurrence(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &DeltaNetGpuState<B>,
        q_norm: &View<B>,
        k_norm: &View<B>,
        qkv_act: &View<B>,
        decay: &View<B>,
        beta: &View<B>,
        rows: u32,
        y_out: Option<&View<B>>,
    ) -> Result<()> {
        let write_y = y_out.is_some();
        let dummy_y = if write_y {
            None
        } else {
            Some(kit.scratch(batch, Elem::F32, 1)?)
        };
        let y_view = y_out.unwrap_or_else(|| dummy_y.as_ref().expect("allocated"));

        if rows >= 64
            && kit.hrnax.hw_class() == HwClass::Nax
            && self.k_dim == 128
            && self.v_dim == 128
            && self.v_heads.is_multiple_of(self.k_heads)
        {
            let use_wy_single = prefer_wy_single(rows);
            if use_wy_single {
                return self.run_wy_single_nax(
                    kit, batch, state, q_norm, k_norm, qkv_act, decay, beta, rows, y_out,
                );
            }
            return self.run_wy_nax(
                kit, batch, state, q_norm, k_norm, qkv_act, decay, beta, rows, y_out, None,
            );
        }

        if self.k_dim > 0
            && self.k_dim <= 256
            && self.k_dim.is_multiple_of(128)
            && self.v_dim >= 4
            && self.v_dim.is_multiple_of(4)
        {
            let k4_slots = self.k_dim / 128;
            let gx_rec = count("dn_recurrence_vec4", u64::from(self.v_dim / 4) * 32)?;
            let grp_x = gx_rec.min(256);
            let stage_tg = rows > 1;
            return DN_RECURRENCE_VEC4.run(
                kit,
                batch,
                &[
                    ("K4_SLOTS", int(k4_slots)),
                    ("STAGE_TG", flag(stage_tg)),
                    ("WRITE_Y", flag(write_y)),
                    ("QkvT", ty(qkv_act.elem)),
                ],
                &[
                    Arg::Buf(q_norm),
                    Arg::Buf(k_norm),
                    Arg::Buf(qkv_act),
                    Arg::Buf(decay),
                    Arg::Buf(beta),
                    Arg::scalar_u32(rows),
                    Arg::scalar_u32(self.k_heads),
                    Arg::scalar_u32(self.v_heads),
                    Arg::scalar_u32(self.v_dim),
                    Arg::scalar_u32(self.conv_dim),
                ],
                &[&state.state_s, y_view],
                [gx_rec, self.v_heads, 1],
                [grp_x, 1, 1],
            );
        }

        let k_slots = self.k_dim.div_ceil(32).max(1);
        let v_tile = if self.v_dim >= 4 { 4u32 } else { 1u32 };
        let gx_rec = count("dn_recurrence", u64::from(self.v_dim.div_ceil(v_tile)) * 32)?;
        DN_RECURRENCE.run(
            kit,
            batch,
            &[
                ("K_SLOTS", int(k_slots)),
                ("V_TILE", int(v_tile)),
                ("WRITE_Y", flag(write_y)),
            ],
            &[
                Arg::Buf(q_norm),
                Arg::Buf(k_norm),
                Arg::Buf(qkv_act),
                Arg::Buf(decay),
                Arg::Buf(beta),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.k_heads),
                Arg::scalar_u32(self.v_heads),
                Arg::scalar_u32(self.k_dim),
                Arg::scalar_u32(self.v_dim),
                Arg::scalar_u32(self.conv_dim),
            ],
            &[&state.state_s, y_view],
            [gx_rec, self.v_heads, 1],
            [256, 1, 1],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_rt::elem::host;
    use gpu_rt::metal::{MetalBackend, metal};
    use std::sync::Arc;

    #[test]
    fn deltanet_wy_nax_matches_exact_sequential_y_and_state() {
        let Ok(backend) = metal() else {
            return;
        };
        let backend = Arc::new(backend);
        let kit = Kit::new(backend.clone()).unwrap();

        let k_heads = 4u32;
        let v_heads = 8u32;
        let k_dim = 128u32;
        let v_dim = 128u32;
        let conv_dim = 2 * k_heads * k_dim + v_heads * v_dim;
        let v_total = v_heads * v_dim;
        let rows = 200u32; // 3 full chunks (192) + tail chunk (L=8)!

        let mut rng = 0xD17A_9E70_1234_5678u64;
        let mut next_f32 = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        };

        // L2-normalized q (scaled by 1/sqrt(128)) and k, BF16-rounded v, realistic + extreme decays & betas.
        let mut q_vals = vec![0.0f32; (rows * k_heads * k_dim) as usize];
        let mut k_vals = vec![0.0f32; (rows * k_heads * k_dim) as usize];
        for t in 0..rows as usize {
            for kh in 0..k_heads as usize {
                let base = (t * k_heads as usize + kh) * k_dim as usize;
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                for i in 0..k_dim as usize {
                    let qv = next_f32();
                    let kv = next_f32();
                    q_vals[base + i] = qv;
                    k_vals[base + i] = kv;
                    sq += qv * qv;
                    sk += kv * kv;
                }
                let iq = 1.0 / (sq + 1e-6).sqrt() / (k_dim as f32).sqrt();
                let ik = 1.0 / (sk + 1e-6).sqrt();
                for i in 0..k_dim as usize {
                    q_vals[base + i] *= iq;
                    k_vals[base + i] *= ik;
                }
            }
        }
        let mut qkv_vals = vec![0.0f32; (rows * conv_dim) as usize];
        for x in &mut qkv_vals {
            *x = next_f32() * 1.5;
        }
        let mut decay_vals = vec![0.0f32; (rows * v_heads) as usize];
        let mut beta_vals = vec![0.0f32; (rows * v_heads) as usize];
        for i in 0..decay_vals.len() {
            // Mix slow decay (0.99), medium (0.85), fast (0.1), and near-zero (1e-8)
            decay_vals[i] = match i % 17 {
                0 => 1e-8,
                1 => 0.15,
                _ => 0.80 + 0.19 * (next_f32() * 0.5 + 0.5),
            };
            beta_vals[i] = 0.05 + 0.90 * (next_f32() * 0.5 + 0.5);
        }
        let mut s_init = vec![0.0f32; (v_heads * v_dim * k_dim) as usize];
        for x in &mut s_init {
            *x = next_f32() * 0.3;
        }

        let q_buf = kit.upload_weights_f32(&q_vals).unwrap();
        let k_buf = kit.upload_weights_f32(&k_vals).unwrap();
        let qkv_b = host::encode_f32(Elem::BF16, &qkv_vals);
        let qkv_buf = kit
            .upload_weights(Elem::BF16, qkv_vals.len() as u64, &qkv_b)
            .unwrap();
        let dec_buf = kit.upload_weights_f32(&decay_vals).unwrap();
        let bet_buf = kit.upload_weights_f32(&beta_vals).unwrap();

        let s_wy = kit.alloc_state(Elem::F32, s_init.len() as u64).unwrap();
        let s_ref = kit.alloc_state(Elem::F32, s_init.len() as u64).unwrap();
        let s_init_bytes = host::encode_f32(Elem::F32, &s_init);
        backend.write(&s_wy.buf, 0, &s_init_bytes).unwrap();
        backend.write(&s_ref.buf, 0, &s_init_bytes).unwrap();

        let y_wy = kit
            .alloc_state(Elem::F32, u64::from(rows * v_total))
            .unwrap();
        let y_ref = kit
            .alloc_state(Elem::F32, u64::from(rows * v_total))
            .unwrap();

        // Run Chunked WY NAX (`rows = 200` in one shot).
        {
            let mut batch = backend.begin();
            let n_chunks = rows.div_ceil(64);
            let ch_heads = u64::from(n_chunks) * u64::from(v_heads);
            let mat_elems = ch_heads * 64 * 128;
            let u_buf = kit.scratch(&mut batch, Elem::F16, mat_elems).unwrap();
            let w_buf = kit.scratch(&mut batch, Elem::F16, mat_elems).unwrap();
            let qg_buf = kit.scratch(&mut batch, Elem::F16, mat_elems).unwrap();
            let kend_buf = kit.scratch(&mut batch, Elem::F16, mat_elems).unwrap();
            let vnew_buf = kit.scratch(&mut batch, Elem::F16, mat_elems).unwrap();
            let g_cum_buf = kit.scratch(&mut batch, Elem::F32, ch_heads * 64).unwrap();
            let g_end_buf = kit.scratch(&mut batch, Elem::F32, ch_heads).unwrap();
            DN_WY_PREP
                .run(
                    &kit,
                    &mut batch,
                    &[("QkvT", ty(Elem::BF16))],
                    &[
                        Arg::Buf(&q_buf),
                        Arg::Buf(&k_buf),
                        Arg::Buf(&qkv_buf),
                        Arg::Buf(&dec_buf),
                        Arg::Buf(&bet_buf),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(k_heads),
                        Arg::scalar_u32(v_heads),
                        Arg::scalar_u32(conv_dim),
                    ],
                    &[&u_buf, &w_buf, &qg_buf, &kend_buf, &g_cum_buf, &g_end_buf],
                    [n_chunks * 128, v_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
            DN_WY_SCAN
                .run(
                    &kit,
                    &mut batch,
                    &[("WRITE_Y", flag(true))],
                    &[
                        Arg::Buf(&u_buf),
                        Arg::Buf(&w_buf),
                        Arg::Buf(&qg_buf),
                        Arg::Buf(&kend_buf),
                        Arg::Buf(&g_end_buf),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(n_chunks),
                        Arg::scalar_u32(v_heads),
                    ],
                    &[&s_wy, &vnew_buf, &y_wy],
                    [4 * 128, v_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
            let dummy_f32 = kit.scratch(&mut batch, Elem::F32, 4).unwrap();
            DN_WY_OUT
                .run(
                    &kit,
                    &mut batch,
                    &[
                        ("FUSE_RMSNORM", flag(false)),
                        ("USE_SILU", flag(true)),
                        ("ZT", ty(Elem::F32)),
                        ("OutT", ty(Elem::F32)),
                    ],
                    &[
                        Arg::Buf(&q_buf),
                        Arg::Buf(&k_buf),
                        Arg::Buf(&vnew_buf),
                        Arg::Buf(&g_cum_buf),
                        Arg::Buf(&dummy_f32),
                        Arg::Buf(&dummy_f32),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(k_heads),
                        Arg::scalar_u32(v_heads),
                        Arg::scalar_f32(1e-6),
                    ],
                    &[&y_wy, &dummy_f32],
                    [n_chunks * 128, v_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
            let t = backend.commit(batch);
            backend.wait(t).unwrap();
        }

        // Run exact sequential `DN_RECURRENCE_VEC4` (`rows = 200`).
        {
            let mut batch = backend.begin();
            let gx_rec = (v_dim / 4) * 32;
            DN_RECURRENCE_VEC4
                .run(
                    &kit,
                    &mut batch,
                    &[
                        ("K4_SLOTS", int(1)),
                        ("STAGE_TG", flag(true)),
                        ("WRITE_Y", flag(true)),
                        ("QkvT", ty(Elem::BF16)),
                    ],
                    &[
                        Arg::Buf(&q_buf),
                        Arg::Buf(&k_buf),
                        Arg::Buf(&qkv_buf),
                        Arg::Buf(&dec_buf),
                        Arg::Buf(&bet_buf),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(k_heads),
                        Arg::scalar_u32(v_heads),
                        Arg::scalar_u32(v_dim),
                        Arg::scalar_u32(conv_dim),
                    ],
                    &[&s_ref, &y_ref],
                    [gx_rec, v_heads, 1],
                    [gx_rec.min(256), 1, 1],
                )
                .unwrap();
            let t = backend.commit(batch);
            backend.wait(t).unwrap();
        }

        let read_f32 = |v: &View<MetalBackend>| -> Vec<f32> {
            let mut raw = vec![0u8; v.bytes() as usize];
            backend.read(&v.buf, v.offset, &mut raw).unwrap();
            host::decode_f32(Elem::F32, &raw)
        };
        let y_w = read_f32(&y_wy);
        let y_r = read_f32(&y_ref);
        let s_w = read_f32(&s_wy);
        let s_r = read_f32(&s_ref);

        let stats = |a: &[f32], b: &[f32]| -> (f32, f32) {
            let mut max_abs = 0.0f32;
            let mut err2 = 0.0f64;
            let mut ref2 = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                assert!(x.is_finite(), "non-finite WY output");
                let d = (x - y).abs();
                if d > max_abs {
                    max_abs = d;
                }
                err2 += f64::from(d) * f64::from(d);
                ref2 += f64::from(y) * f64::from(y);
            }
            (max_abs, (err2 / ref2.max(1e-12)).sqrt() as f32)
        };
        let (y_max, y_rel) = stats(&y_w, &y_r);
        let (s_max, s_rel) = stats(&s_w, &s_r);
        eprintln!(
            "DN_WY_NAX (rows={rows}) vs VEC4: y max_abs={y_max:.4e} rel_rms={y_rel:.4e} | state max_abs={s_max:.4e} rel_rms={s_rel:.4e}"
        );
        assert!(y_rel < 2e-3, "WY y_out rel_rms too large: {y_rel:.4e}");
        assert!(s_rel < 2e-3, "WY state_s rel_rms too large: {s_rel:.4e}");
    }

    #[test]
    #[ignore]
    fn deltanet_wy_substage_profile_m2048() {
        let backend = Arc::new(metal().unwrap());
        let kit = Kit::new(backend.clone()).unwrap();
        let rows = 2048u32;
        let k_heads = 16u32;
        let v_heads = 32u32;
        let k_dim = 128u32;
        let v_dim = 128u32;
        let conv_dim = 2 * k_heads * k_dim + v_heads * v_dim;
        let v_total = v_heads * v_dim;
        let n_chunks = rows.div_ceil(64);
        let ch_heads = u64::from(n_chunks) * u64::from(v_heads);
        let mat_elems = ch_heads * 64 * 128;

        let qkv_raw = kit
            .alloc_state(Elem::BF16, u64::from(rows * conv_dim))
            .unwrap();
        let qkv_act = kit
            .alloc_state(Elem::BF16, u64::from(rows * conv_dim))
            .unwrap();
        let conv_w = kit.alloc_state(Elem::F32, u64::from(conv_dim * 4)).unwrap();
        let conv_st = kit.alloc_state(Elem::F32, u64::from(conv_dim * 3)).unwrap();
        let a = kit
            .alloc_state(Elem::F32, u64::from(rows * v_heads))
            .unwrap();
        let b = kit
            .alloc_state(Elem::F32, u64::from(rows * v_heads))
            .unwrap();
        let a_log = kit.alloc_state(Elem::F32, u64::from(v_heads)).unwrap();
        let dt_bias = kit.alloc_state(Elem::F32, u64::from(v_heads)).unwrap();
        let q_norm = kit
            .alloc_state(Elem::F32, u64::from(rows * k_heads * k_dim))
            .unwrap();
        let k_norm = kit
            .alloc_state(Elem::F32, u64::from(rows * k_heads * k_dim))
            .unwrap();
        let decay = kit
            .alloc_state(Elem::F32, u64::from(rows * v_heads))
            .unwrap();
        let beta = kit
            .alloc_state(Elem::F32, u64::from(rows * v_heads))
            .unwrap();
        let state_s = kit
            .alloc_state(Elem::F32, u64::from(v_heads * v_dim * k_dim))
            .unwrap();
        let y_f32 = kit
            .alloc_state(Elem::F32, u64::from(rows * v_total))
            .unwrap();
        let z = kit
            .alloc_state(Elem::BF16, u64::from(rows * v_total))
            .unwrap();
        let norm_w = kit.alloc_state(Elem::F32, u64::from(v_dim)).unwrap();
        let y_gated = kit
            .alloc_state(Elem::BF16, u64::from(rows * v_total))
            .unwrap();
        let u_buf = kit.alloc_state(Elem::F16, mat_elems).unwrap();
        let w_buf = kit.alloc_state(Elem::F16, mat_elems).unwrap();
        let qg_buf = kit.alloc_state(Elem::F16, mat_elems).unwrap();
        let kend_buf = kit.alloc_state(Elem::F16, mat_elems).unwrap();
        let vnew_buf = kit.alloc_state(Elem::F16, mat_elems).unwrap();
        let g_cum_buf = kit.alloc_state(Elem::F32, ch_heads * 64).unwrap();
        let g_end_buf = kit.alloc_state(Elem::F32, ch_heads).unwrap();

        let time30 = |name: &str, f: &mut dyn FnMut(&mut gpu_rt::metal::MetalBatch)| {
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
                samples.push(backend.last_batch_timing().gpu_seconds * 1e3 * 3.0);
            }
            samples.sort_by(|x, y| x.total_cmp(y));
            println!("  {name:26}: {:7.3} ms (30L)", samples[samples.len() / 2]);
        };

        time30("1. DN_CONV_SILU_V4", &mut |batch| {
            DN_CONV_SILU_V4
                .run(
                    &kit,
                    batch,
                    &[("OutT", ty(Elem::BF16))],
                    &[
                        Arg::Buf(&qkv_raw),
                        Arg::Buf(&conv_w),
                        Arg::Buf(&conv_st),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(conv_dim),
                    ],
                    &[&qkv_act],
                    [conv_dim / 4, rows.div_ceil(8), 1],
                    [64, 4, 1],
                )
                .unwrap();
        });
        time30("2. DN_PREP_QK + DECAY", &mut |batch| {
            DN_PREP_QK
                .run(
                    &kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(&qkv_act),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(k_heads),
                        Arg::scalar_u32(k_dim),
                        Arg::scalar_u32(conv_dim),
                        Arg::scalar_f32(1.0 / 128.0f32.sqrt()),
                    ],
                    &[&q_norm, &k_norm],
                    [k_heads * 32, rows, 1],
                    [256, 1, 1],
                )
                .unwrap();
            DN_PREP_DECAY
                .run(
                    &kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(&a),
                        Arg::Buf(&b),
                        Arg::Buf(&a_log),
                        Arg::Buf(&dt_bias),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(v_heads),
                    ],
                    &[&decay, &beta],
                    [v_heads, rows, 1],
                    [64, 1, 1],
                )
                .unwrap();
        });
        time30("3. DN_WY_PREP", &mut |batch| {
            DN_WY_PREP
                .run(
                    &kit,
                    batch,
                    &[("QkvT", ty(Elem::BF16))],
                    &[
                        Arg::Buf(&q_norm),
                        Arg::Buf(&k_norm),
                        Arg::Buf(&qkv_act),
                        Arg::Buf(&decay),
                        Arg::Buf(&beta),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(k_heads),
                        Arg::scalar_u32(v_heads),
                        Arg::scalar_u32(conv_dim),
                    ],
                    &[&u_buf, &w_buf, &qg_buf, &kend_buf, &g_cum_buf, &g_end_buf],
                    [n_chunks * 128, v_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
        });
        time30("4. DN_WY_SCAN", &mut |batch| {
            DN_WY_SCAN
                .run(
                    &kit,
                    batch,
                    &[("WRITE_Y", flag(true))],
                    &[
                        Arg::Buf(&u_buf),
                        Arg::Buf(&w_buf),
                        Arg::Buf(&qg_buf),
                        Arg::Buf(&kend_buf),
                        Arg::Buf(&g_end_buf),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(n_chunks),
                        Arg::scalar_u32(v_heads),
                    ],
                    &[&state_s, &vnew_buf, &y_f32],
                    [4 * 128, v_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
        });
        time30("5. DN_WY_OUT (fused RMS)", &mut |batch| {
            DN_WY_OUT
                .run(
                    &kit,
                    batch,
                    &[
                        ("FUSE_RMSNORM", flag(true)),
                        ("USE_SILU", flag(true)),
                        ("ZT", ty(Elem::BF16)),
                        ("OutT", ty(Elem::BF16)),
                    ],
                    &[
                        Arg::Buf(&q_norm),
                        Arg::Buf(&k_norm),
                        Arg::Buf(&vnew_buf),
                        Arg::Buf(&g_cum_buf),
                        Arg::Buf(&z),
                        Arg::Buf(&norm_w),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(k_heads),
                        Arg::scalar_u32(v_heads),
                        Arg::scalar_f32(1e-6),
                    ],
                    &[&y_f32, &y_gated],
                    [n_chunks * 128, v_heads, 1],
                    [128, 1, 1],
                )
                .unwrap();
        });
        time30("6. DN_RMSNORM_GATED", &mut |batch| {
            DN_RMSNORM_GATED
                .run(
                    &kit,
                    batch,
                    &[("OutT", ty(Elem::BF16)), ("USE_SILU", flag(true))],
                    &[
                        Arg::Buf(&y_f32),
                        Arg::Buf(&z),
                        Arg::Buf(&norm_w),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(v_heads),
                        Arg::scalar_u32(v_dim),
                        Arg::scalar_f32(1e-6),
                    ],
                    &[&y_gated],
                    [v_heads * 32, rows, 1],
                    [256, 1, 1],
                )
                .unwrap();
        });
    }

    #[test]
    fn deltanet_wy_single_vs_vec4() {
        let backend = Arc::new(metal().unwrap());
        let kit = Kit::new(backend.clone()).unwrap();
        let k_heads = 2u32;
        let v_heads = 4u32;
        let k_dim = 128u32;
        let v_dim = 128u32;
        let conv_dim = 2 * k_heads * k_dim + v_heads * v_dim;
        let v_total = v_heads * v_dim;

        let mut st = 0xD47A_3301u64;
        let mut next_f32 = || -> f32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };

        for &rows in &[64u32, 65, 96, 128, 193, 512, 2048] {
            let mut q_vals = vec![0.0f32; (rows * k_heads * k_dim) as usize];
            let mut k_vals = vec![0.0f32; (rows * k_heads * k_dim) as usize];
            let mut qkv_vals = vec![0.0f32; (rows * conv_dim) as usize];
            let mut decay_vals = vec![0.0f32; (rows * v_heads) as usize];
            let mut beta_vals = vec![0.0f32; (rows * v_heads) as usize];
            let mut s_init = vec![0.0f32; (v_heads * v_dim * k_dim) as usize];

            for x in &mut q_vals {
                *x = next_f32() * 0.2;
            }
            for x in &mut k_vals {
                *x = next_f32() * 0.2;
            }
            for x in &mut qkv_vals {
                *x = next_f32() * 0.5;
            }
            for x in &mut decay_vals {
                *x = 0.01 + next_f32().abs() * 0.98;
            }
            for x in &mut beta_vals {
                *x = 0.05 + next_f32().abs() * 0.9;
            }
            for x in &mut s_init {
                *x = next_f32() * 0.3;
            }

            let q_buf = kit.upload_weights_f32(&q_vals).unwrap();
            let k_buf = kit.upload_weights_f32(&k_vals).unwrap();
            let qkv_b = host::encode_f32(Elem::BF16, &qkv_vals);
            let qkv_buf = kit
                .upload_weights(Elem::BF16, qkv_vals.len() as u64, &qkv_b)
                .unwrap();
            let dec_buf = kit.upload_weights_f32(&decay_vals).unwrap();
            let bet_buf = kit.upload_weights_f32(&beta_vals).unwrap();

            let s_wy = kit.alloc_state(Elem::F32, s_init.len() as u64).unwrap();
            let s_nw = kit.alloc_state(Elem::F32, s_init.len() as u64).unwrap();
            let s_ref = kit.alloc_state(Elem::F32, s_init.len() as u64).unwrap();
            let s_init_bytes = host::encode_f32(Elem::F32, &s_init);
            backend.write(&s_wy.buf, 0, &s_init_bytes).unwrap();
            backend.write(&s_nw.buf, 0, &s_init_bytes).unwrap();
            backend.write(&s_ref.buf, 0, &s_init_bytes).unwrap();

            let y_wy = kit
                .alloc_state(Elem::F32, u64::from(rows * v_total))
                .unwrap();
            let y_ref = kit
                .alloc_state(Elem::F32, u64::from(rows * v_total))
                .unwrap();
            let y_dummy = kit.alloc_state(Elem::F32, 4).unwrap();

            {
                let mut batch = backend.begin();
                DN_WY_SINGLE
                    .run(
                        &kit,
                        &mut batch,
                        &[("WRITE_Y", flag(true)), ("QkvT", ty(Elem::BF16))],
                        &[
                            Arg::Buf(&q_buf),
                            Arg::Buf(&k_buf),
                            Arg::Buf(&qkv_buf),
                            Arg::Buf(&dec_buf),
                            Arg::Buf(&bet_buf),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(k_heads),
                            Arg::scalar_u32(v_heads),
                            Arg::scalar_u32(conv_dim),
                        ],
                        &[&s_wy, &y_wy],
                        [4 * 128, v_heads, 1],
                        [128, 1, 1],
                    )
                    .unwrap();
                DN_WY_SINGLE
                    .run(
                        &kit,
                        &mut batch,
                        &[("WRITE_Y", flag(false)), ("QkvT", ty(Elem::BF16))],
                        &[
                            Arg::Buf(&q_buf),
                            Arg::Buf(&k_buf),
                            Arg::Buf(&qkv_buf),
                            Arg::Buf(&dec_buf),
                            Arg::Buf(&bet_buf),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(k_heads),
                            Arg::scalar_u32(v_heads),
                            Arg::scalar_u32(conv_dim),
                        ],
                        &[&s_nw, &y_dummy],
                        [4 * 128, v_heads, 1],
                        [128, 1, 1],
                    )
                    .unwrap();
                let gx_rec = count("dn_recurrence_vec4", u64::from(v_dim / 4) * 32).unwrap();
                DN_RECURRENCE_VEC4
                    .run(
                        &kit,
                        &mut batch,
                        &[
                            ("K4_SLOTS", int(1)),
                            ("STAGE_TG", flag(true)),
                            ("WRITE_Y", flag(true)),
                            ("QkvT", ty(Elem::BF16)),
                        ],
                        &[
                            Arg::Buf(&q_buf),
                            Arg::Buf(&k_buf),
                            Arg::Buf(&qkv_buf),
                            Arg::Buf(&dec_buf),
                            Arg::Buf(&bet_buf),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(k_heads),
                            Arg::scalar_u32(v_heads),
                            Arg::scalar_u32(v_dim),
                            Arg::scalar_u32(conv_dim),
                        ],
                        &[&s_ref, &y_ref],
                        [gx_rec, v_heads, 1],
                        [gx_rec.min(256), 1, 1],
                    )
                    .unwrap();
                backend.wait(backend.commit(batch)).unwrap();
            }

            let read_f32 = |v: &View<MetalBackend>| -> Vec<f32> {
                let mut raw = vec![0u8; v.bytes() as usize];
                backend.read(&v.buf, v.offset, &mut raw).unwrap();
                host::decode_f32(Elem::F32, &raw)
            };
            let y_w = read_f32(&y_wy);
            let y_r = read_f32(&y_ref);
            let s_w = read_f32(&s_wy);
            let s_n = read_f32(&s_nw);
            let s_r = read_f32(&s_ref);
            assert_eq!(s_w, s_n, "WRITE_Y=false state_s mismatch at rows={rows}");

            let rel_rms = |a: &[f32], b: &[f32]| -> f32 {
                let mut err2 = 0.0f64;
                let mut ref2 = 0.0f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    assert!(x.is_finite(), "non-finite WY_SINGLE output");
                    let d = f64::from(x - y);
                    err2 += d * d;
                    ref2 += f64::from(y) * f64::from(y);
                }
                (err2 / ref2.max(1e-12)).sqrt() as f32
            };
            let yr = rel_rms(&y_w, &y_r);
            let sr = rel_rms(&s_w, &s_r);
            eprintln!(
                "DN_WY_SINGLE (rows={rows}) vs VEC4: y rel_rms={yr:.4e} | s rel_rms={sr:.4e}"
            );
            assert!(yr < 2e-3, "WY_SINGLE y rel_rms={yr:.4e} at rows={rows}");
            assert!(sr < 2e-3, "WY_SINGLE s rel_rms={sr:.4e} at rows={rows}");
        }
    }

    #[test]
    #[ignore = "M5 Max A/B sweep: WY_SPLIT (C=64 fused RMS) vs WY_SINGLE (C=32 + RMS) across M=64..4096"]
    fn deltanet_wy_split_vs_single_sweep() {
        let backend = Arc::new(metal().unwrap());
        let kit = Kit::new(backend.clone()).unwrap();
        let k_heads = 16u32;
        let v_heads = 32u32;
        let k_dim = 128u32;
        let v_dim = 128u32;
        let conv_dim = 2 * k_heads * k_dim + v_heads * v_dim;
        let v_total = v_heads * v_dim;
        let max_rows = 4096u32;
        let max_chunks = max_rows.div_ceil(64);
        let max_ch_heads = u64::from(max_chunks) * u64::from(v_heads);
        let max_mat = max_ch_heads * 64 * 128;

        let q_norm = kit
            .alloc_state(Elem::F32, u64::from(max_rows * k_heads * k_dim))
            .unwrap();
        let k_norm = kit
            .alloc_state(Elem::F32, u64::from(max_rows * k_heads * k_dim))
            .unwrap();
        let qkv_act = kit
            .alloc_state(Elem::BF16, u64::from(max_rows * conv_dim))
            .unwrap();
        let decay = kit
            .alloc_state(Elem::F32, u64::from(max_rows * v_heads))
            .unwrap();
        let beta = kit
            .alloc_state(Elem::F32, u64::from(max_rows * v_heads))
            .unwrap();
        let state_s = kit
            .alloc_state(Elem::F32, u64::from(v_heads * v_dim * k_dim))
            .unwrap();
        let y_f32 = kit
            .alloc_state(Elem::F32, u64::from(max_rows * v_total))
            .unwrap();
        let z = kit
            .alloc_state(Elem::BF16, u64::from(max_rows * v_total))
            .unwrap();
        let norm_w = kit.alloc_state(Elem::F32, u64::from(v_dim)).unwrap();
        let y_gated = kit
            .alloc_state(Elem::BF16, u64::from(max_rows * v_total))
            .unwrap();
        let u_buf = kit.alloc_state(Elem::F16, max_mat).unwrap();
        let w_buf = kit.alloc_state(Elem::F16, max_mat).unwrap();
        let qg_buf = kit.alloc_state(Elem::F16, max_mat).unwrap();
        let kend_buf = kit.alloc_state(Elem::F16, max_mat).unwrap();
        let vnew_buf = kit.alloc_state(Elem::F16, max_mat).unwrap();
        let g_cum_buf = kit.alloc_state(Elem::F32, max_ch_heads * 64).unwrap();
        let g_end_buf = kit.alloc_state(Elem::F32, max_ch_heads).unwrap();

        println!("\n=== DeltaNet 30L WY A/B Sweep (M5 Max Metal gpu_ms) ===");
        println!("   rows | split_3k (ms) | single+rms (ms) | single_only (ms) | winner");
        for &rows in &[64u32, 96, 128, 256, 512, 1024, 2048, 4096] {
            let n_chunks = rows.div_ceil(64);
            let reps: usize = if rows >= 2048 { 6 } else { 15 };
            let scale30 = 30.0 / (reps as f64);

            let run_med = |f: &mut dyn FnMut(&mut gpu_rt::metal::MetalBatch)| -> f64 {
                for _ in 0..2 {
                    let mut b = backend.begin();
                    f(&mut b);
                    let t = backend.commit(b);
                    backend.wait(t).unwrap();
                }
                let mut xs = Vec::with_capacity(7);
                for _ in 0..7 {
                    let mut b = backend.begin();
                    for _ in 0..reps {
                        f(&mut b);
                    }
                    let t = backend.commit(b);
                    backend.wait(t).unwrap();
                    xs.push(backend.last_batch_timing().gpu_seconds * 1e3 * scale30);
                }
                xs.sort_by(f64::total_cmp);
                xs[xs.len() / 2]
            };

            let ms_split = run_med(&mut |batch| {
                DN_WY_PREP
                    .run(
                        &kit,
                        batch,
                        &[("QkvT", ty(Elem::BF16))],
                        &[
                            Arg::Buf(&q_norm),
                            Arg::Buf(&k_norm),
                            Arg::Buf(&qkv_act),
                            Arg::Buf(&decay),
                            Arg::Buf(&beta),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(k_heads),
                            Arg::scalar_u32(v_heads),
                            Arg::scalar_u32(conv_dim),
                        ],
                        &[&u_buf, &w_buf, &qg_buf, &kend_buf, &g_cum_buf, &g_end_buf],
                        [n_chunks * 128, v_heads, 1],
                        [128, 1, 1],
                    )
                    .unwrap();
                DN_WY_SCAN
                    .run(
                        &kit,
                        batch,
                        &[("WRITE_Y", flag(true))],
                        &[
                            Arg::Buf(&u_buf),
                            Arg::Buf(&w_buf),
                            Arg::Buf(&qg_buf),
                            Arg::Buf(&kend_buf),
                            Arg::Buf(&g_end_buf),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(n_chunks),
                            Arg::scalar_u32(v_heads),
                        ],
                        &[&state_s, &vnew_buf, &y_f32],
                        [4 * 128, v_heads, 1],
                        [128, 1, 1],
                    )
                    .unwrap();
                DN_WY_OUT
                    .run(
                        &kit,
                        batch,
                        &[
                            ("FUSE_RMSNORM", flag(true)),
                            ("USE_SILU", flag(true)),
                            ("ZT", ty(Elem::BF16)),
                            ("OutT", ty(Elem::BF16)),
                        ],
                        &[
                            Arg::Buf(&q_norm),
                            Arg::Buf(&k_norm),
                            Arg::Buf(&vnew_buf),
                            Arg::Buf(&g_cum_buf),
                            Arg::Buf(&z),
                            Arg::Buf(&norm_w),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(k_heads),
                            Arg::scalar_u32(v_heads),
                            Arg::scalar_f32(1e-6),
                        ],
                        &[&y_f32, &y_gated],
                        [n_chunks * 128, v_heads, 1],
                        [128, 1, 1],
                    )
                    .unwrap();
            });

            let ms_single_rms = run_med(&mut |batch| {
                DN_WY_SINGLE
                    .run(
                        &kit,
                        batch,
                        &[("WRITE_Y", flag(true)), ("QkvT", ty(Elem::BF16))],
                        &[
                            Arg::Buf(&q_norm),
                            Arg::Buf(&k_norm),
                            Arg::Buf(&qkv_act),
                            Arg::Buf(&decay),
                            Arg::Buf(&beta),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(k_heads),
                            Arg::scalar_u32(v_heads),
                            Arg::scalar_u32(conv_dim),
                        ],
                        &[&state_s, &y_f32],
                        [4 * 128, v_heads, 1],
                        [128, 1, 1],
                    )
                    .unwrap();
                DN_RMSNORM_GATED
                    .run(
                        &kit,
                        batch,
                        &[("OutT", ty(Elem::BF16)), ("USE_SILU", flag(true))],
                        &[
                            Arg::Buf(&y_f32),
                            Arg::Buf(&z),
                            Arg::Buf(&norm_w),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(v_heads),
                            Arg::scalar_u32(v_dim),
                            Arg::scalar_f32(1e-6),
                        ],
                        &[&y_gated],
                        [v_heads * 32, rows, 1],
                        [256, 1, 1],
                    )
                    .unwrap();
            });

            let ms_single_only = run_med(&mut |batch| {
                DN_WY_SINGLE
                    .run(
                        &kit,
                        batch,
                        &[("WRITE_Y", flag(true)), ("QkvT", ty(Elem::BF16))],
                        &[
                            Arg::Buf(&q_norm),
                            Arg::Buf(&k_norm),
                            Arg::Buf(&qkv_act),
                            Arg::Buf(&decay),
                            Arg::Buf(&beta),
                            Arg::scalar_u32(rows),
                            Arg::scalar_u32(k_heads),
                            Arg::scalar_u32(v_heads),
                            Arg::scalar_u32(conv_dim),
                        ],
                        &[&state_s, &y_f32],
                        [4 * 128, v_heads, 1],
                        [128, 1, 1],
                    )
                    .unwrap();
            });

            let win = if ms_split <= ms_single_rms {
                "SPLIT"
            } else {
                "SINGLE"
            };
            println!(
                "  {rows:5} | {ms_split:13.3} | {ms_single_rms:15.3} | {ms_single_only:16.3} | {win}"
            );
        }
    }
}
