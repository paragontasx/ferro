//! GPU Gated DeltaNet Linear Attention (`msl/qwen4_deltanet.metal`).

use gpu_rt::{Arg, Backend, Elem, View};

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
        "qkv_raw",
        "a",
        "b",
        "conv_w",
        "a_log",
        "dt_bias",
        "rows",
        "k_heads",
        "v_heads",
        "conv_dim",
        "conv_k",
        "q_scale",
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

/// GPU recurrent state for one Gated DeltaNet layer: FP32 `S [v_heads, k_dim, v_dim]` and
/// BF16 rolling causal conv1d history `[conv_k - 1, conv_dim]`.
pub(crate) struct DeltaNetGpuState<B: Backend> {
    pub state_s: View<B>,
    pub conv_state: View<B>,
    pub conv_hist: u32,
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

            let (rep_raw_v, rep_act_v, rep_qn_v, rep_kn_v, rep_dec_v, rep_bet_v) = if let Some(r) =
                replay
            {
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

        // 3. Register-resident FP32 delta-rule recurrence updating coalesced S[v_heads, v_dim, k_dim].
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

        // 4. Gated RMSNorm (NO +1.0 on weight!) -> out_proj.
        let y_gated = kit.scratch(batch, act, u64::from(rows) * u64::from(v_total))?;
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
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.v_heads),
                Arg::scalar_u32(self.v_dim),
                Arg::scalar_f32(self.eps),
            ],
            &[&y_gated],
            [gx_gn, rows, 1],
            [256, 1, 1],
        )?;

        let out = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
        self.out_proj.forward(kit, batch, &y_gated, rows, &out)?;
        Ok(out)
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
