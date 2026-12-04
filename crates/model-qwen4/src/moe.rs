//! GPU Sparse MoE + sigmoid-gated Shared Expert (`msl/qwen4_moe.metal`).

use gpu_rt::{Arg, Backend, Elem, View};

use crate::config::TextConfig;
use crate::error::Result;
use crate::gpu::{K, Kit, count, flag, int, ty};
use crate::gpu_weights::{GpuExpertProj, GpuExperts, GpuLinear, GpuPackLoader};

const MOE_MSL: &str = include_str!("../msl/qwen4_moe.metal");

const MOE_ROUTE_TOPK: K = K {
    name: "qwen4_moe_route_topk",
    header: "#define QWEN4_MOE_ROUTE_TOPK 1\n",
    body: MOE_MSL,
    inputs: &["logits", "rows", "num_experts", "top_k"],
    outputs: &["expert_ids", "expert_weights"],
};

const MOE_BF16_LINEAR: K = K {
    name: "qwen4_moe_bf16_linear",
    header: "#define QWEN4_MOE_BF16_LINEAR 1\n",
    body: MOE_MSL,
    inputs: &[
        "weight",
        "x",
        "expert_ids",
        "num_experts",
        "rows",
        "top_k",
        "out_f",
        "in_f",
    ],
    outputs: &["y"],
};

const MOE_SWIGLU_FUSED: K = K {
    name: "qwen4_moe_swiglu_fused",
    header: "#define QWEN4_MOE_SWIGLU_FUSED 1\n",
    body: MOE_MSL,
    inputs: &["gate_up", "slots", "inter"],
    outputs: &["out"],
};

const MOE_SWIGLU_SPLIT: K = K {
    name: "qwen4_moe_swiglu_split",
    header: "#define QWEN4_MOE_SWIGLU_SPLIT 1\n",
    body: MOE_MSL,
    inputs: &["gate", "up", "n"],
    outputs: &["out"],
};

const MOE_COMBINE: K = K {
    name: "qwen4_moe_combine",
    header: "#define QWEN4_MOE_COMBINE 1\n",
    body: MOE_MSL,
    inputs: &[
        "expert_out",
        "expert_weights",
        "shared_out",
        "shared_gate_logit",
        "rows",
        "top_k",
        "d",
    ],
    outputs: &["out"],
};

/// GPU weights for one Sparse MoE + sigmoid-gated shared expert block.
pub(crate) struct MoeGpuWeights<B: Backend> {
    pub hidden_size: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub moe_inter: u32,
    pub shared_inter: u32,
    pub norm_topk_prob: bool,
    pub router: GpuLinear<B>,
    pub experts: GpuExperts<B>,
    pub shared_gate: GpuLinear<B>,
    pub shared_up: GpuLinear<B>,
    pub shared_down: GpuLinear<B>,
    pub shared_expert_gate: GpuLinear<B>,
}

impl<B: Backend> MoeGpuWeights<B> {
    pub fn load(loader: &GpuPackLoader<'_, B>, layer_idx: usize, tc: &TextConfig) -> Result<Self> {
        let h = tc.hidden_size;
        let mlp = format!("layers.{layer_idx}.mlp");

        Ok(Self {
            hidden_size: h,
            num_experts: tc.num_experts,
            top_k: tc.num_experts_per_tok,
            moe_inter: tc.moe_intermediate_size,
            shared_inter: tc.shared_expert_intermediate_size,
            norm_topk_prob: tc.norm_topk_prob,
            router: loader.load_linear_2d(&format!("{mlp}.gate"), tc.num_experts, h)?,
            experts: loader.load_experts(layer_idx, tc)?,
            shared_gate: loader.load_linear_2d(
                &format!("{mlp}.shared_expert.gate_proj"),
                tc.shared_expert_intermediate_size,
                h,
            )?,
            shared_up: loader.load_linear_2d(
                &format!("{mlp}.shared_expert.up_proj"),
                tc.shared_expert_intermediate_size,
                h,
            )?,
            shared_down: loader.load_linear_2d(
                &format!("{mlp}.shared_expert.down_proj"),
                h,
                tc.shared_expert_intermediate_size,
            )?,
            shared_expert_gate: loader.load_linear_2d(
                &format!("{mlp}.shared_expert_gate"),
                1,
                h,
            )?,
        })
    }

    /// Runs Sparse MoE + sigmoid-gated shared expert for `rows` tokens (`x: [rows, hidden_size]` BF16).
    pub fn forward(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
    ) -> Result<View<B>> {
        let total_slots = u64::from(rows) * u64::from(self.top_k);

        // 1. FP32 router logits -> softmax -> deterministic top-k & renorm.
        let router_logits = kit.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(self.num_experts),
        )?;
        self.router.forward(kit, batch, x, rows, &router_logits)?;

        let expert_ids = kit.scratch(batch, Elem::U32, total_slots)?;
        let expert_weights = kit.scratch(batch, Elem::F32, total_slots)?;
        MOE_ROUTE_TOPK.run(
            kit,
            batch,
            &[("NORM_TOPK", flag(self.norm_topk_prob))],
            &[
                Arg::Buf(&router_logits),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.num_experts),
                Arg::scalar_u32(self.top_k),
            ],
            &[&expert_ids, &expert_weights],
            [32, rows, 1],
            [32, 1, 1],
        )?;

        // 2. Routed experts (supports BF16 fused/split, MLX affine split/fused, and mixed).
        let expert_out =
            kit.scratch(batch, Elem::F32, total_slots * u64::from(self.hidden_size))?;
        let inter_buf = kit.scratch(batch, Elem::F32, total_slots * u64::from(self.moe_inter))?;

        match &self.experts {
            GpuExperts::Bf16Fused {
                gate_up,
                down,
                num_experts,
                inter,
                hidden,
            } => {
                let gu_out = kit.scratch(batch, Elem::F32, total_slots * u64::from(2 * *inter))?;
                run_moe_bf16(
                    kit,
                    batch,
                    gate_up,
                    x,
                    &expert_ids,
                    *num_experts,
                    rows,
                    self.top_k,
                    2 * *inter,
                    *hidden,
                    false,
                    &gu_out,
                )?;
                run_swiglu_fused(kit, batch, &gu_out, total_slots as u32, *inter, &inter_buf)?;
                run_moe_bf16(
                    kit,
                    batch,
                    down,
                    &inter_buf,
                    &expert_ids,
                    *num_experts,
                    rows,
                    self.top_k,
                    *hidden,
                    *inter,
                    true,
                    &expert_out,
                )?;
            }
            GpuExperts::Bf16Split {
                gate,
                up,
                down,
                num_experts,
                inter,
                hidden,
            } => {
                let g_out = kit.scratch(batch, Elem::F32, total_slots * u64::from(*inter))?;
                let u_out = kit.scratch(batch, Elem::F32, total_slots * u64::from(*inter))?;
                run_moe_bf16(
                    kit,
                    batch,
                    gate,
                    x,
                    &expert_ids,
                    *num_experts,
                    rows,
                    self.top_k,
                    *inter,
                    *hidden,
                    false,
                    &g_out,
                )?;
                run_moe_bf16(
                    kit,
                    batch,
                    up,
                    x,
                    &expert_ids,
                    *num_experts,
                    rows,
                    self.top_k,
                    *inter,
                    *hidden,
                    false,
                    &u_out,
                )?;
                run_swiglu_split(kit, batch, &g_out, &u_out, &inter_buf)?;
                run_moe_bf16(
                    kit,
                    batch,
                    down,
                    &inter_buf,
                    &expert_ids,
                    *num_experts,
                    rows,
                    self.top_k,
                    *hidden,
                    *inter,
                    true,
                    &expert_out,
                )?;
            }
            GpuExperts::MlxAffineSplit { gate, up, down } => {
                let g_out =
                    kit.scratch(batch, Elem::F32, total_slots * u64::from(self.moe_inter))?;
                let u_out =
                    kit.scratch(batch, Elem::F32, total_slots * u64::from(self.moe_inter))?;
                kit.ops.moe_linear_q_affine_shared(
                    batch,
                    gate,
                    x,
                    &expert_ids,
                    rows,
                    self.top_k,
                    &g_out,
                )?;
                kit.ops.moe_linear_q_affine_shared(
                    batch,
                    up,
                    x,
                    &expert_ids,
                    rows,
                    self.top_k,
                    &u_out,
                )?;
                run_swiglu_split(kit, batch, &g_out, &u_out, &inter_buf)?;
                kit.ops.moe_linear_q_affine_slotted(
                    batch,
                    down,
                    &inter_buf,
                    &expert_ids,
                    rows,
                    self.top_k,
                    &expert_out,
                )?;
            }
            GpuExperts::MlxAffineFused {
                gate_up,
                down,
                inter,
            } => {
                let gu_out = kit.scratch(batch, Elem::F32, total_slots * u64::from(2 * *inter))?;
                kit.ops.moe_linear_q_affine_shared(
                    batch,
                    gate_up,
                    x,
                    &expert_ids,
                    rows,
                    self.top_k,
                    &gu_out,
                )?;
                run_swiglu_fused(kit, batch, &gu_out, total_slots as u32, *inter, &inter_buf)?;
                kit.ops.moe_linear_q_affine_slotted(
                    batch,
                    down,
                    &inter_buf,
                    &expert_ids,
                    rows,
                    self.top_k,
                    &expert_out,
                )?;
            }
            GpuExperts::MixedSplit {
                gate,
                up,
                down,
                inter,
                ..
            } => {
                let g_out = kit.scratch(batch, Elem::F32, total_slots * u64::from(*inter))?;
                let u_out = kit.scratch(batch, Elem::F32, total_slots * u64::from(*inter))?;
                run_expert_proj(
                    kit,
                    batch,
                    gate,
                    x,
                    &expert_ids,
                    rows,
                    self.top_k,
                    false,
                    &g_out,
                )?;
                run_expert_proj(
                    kit,
                    batch,
                    up,
                    x,
                    &expert_ids,
                    rows,
                    self.top_k,
                    false,
                    &u_out,
                )?;
                run_swiglu_split(kit, batch, &g_out, &u_out, &inter_buf)?;
                run_expert_proj(
                    kit,
                    batch,
                    down,
                    &inter_buf,
                    &expert_ids,
                    rows,
                    self.top_k,
                    true,
                    &expert_out,
                )?;
            }
            GpuExperts::MixedFused {
                gate_up,
                down,
                inter,
                ..
            } => {
                let gu_out = kit.scratch(batch, Elem::F32, total_slots * u64::from(2 * *inter))?;
                run_expert_proj(
                    kit,
                    batch,
                    gate_up,
                    x,
                    &expert_ids,
                    rows,
                    self.top_k,
                    false,
                    &gu_out,
                )?;
                run_swiglu_fused(kit, batch, &gu_out, total_slots as u32, *inter, &inter_buf)?;
                run_expert_proj(
                    kit,
                    batch,
                    down,
                    &inter_buf,
                    &expert_ids,
                    rows,
                    self.top_k,
                    true,
                    &expert_out,
                )?;
            }
        }

        // 3. Shared expert + sigmoid(shared_expert_gate(x)).
        let s_elems = u64::from(rows) * u64::from(self.shared_inter);
        let sg = kit.scratch(batch, Elem::F32, s_elems)?;
        let su = kit.scratch(batch, Elem::F32, s_elems)?;
        let sh = kit.scratch(batch, Elem::F32, s_elems)?;
        let shared_out = kit.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(self.hidden_size),
        )?;
        let shared_gate_logit = kit.scratch(batch, Elem::F32, u64::from(rows))?;

        self.shared_gate.forward(kit, batch, x, rows, &sg)?;
        self.shared_up.forward(kit, batch, x, rows, &su)?;
        run_swiglu_split(kit, batch, &sg, &su, &sh)?;
        self.shared_down
            .forward(kit, batch, &sh, rows, &shared_out)?;
        self.shared_expert_gate
            .forward(kit, batch, x, rows, &shared_gate_logit)?;

        // 4. Combine weighted routed experts + sigmoid-gated shared expert.
        let out = kit.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(self.hidden_size),
        )?;
        MOE_COMBINE.run(
            kit,
            batch,
            &[("OutT", ty(out.elem))],
            &[
                Arg::Buf(&expert_out),
                Arg::Buf(&expert_weights),
                Arg::Buf(&shared_out),
                Arg::Buf(&shared_gate_logit),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.top_k),
                Arg::scalar_u32(self.hidden_size),
            ],
            &[&out],
            [self.hidden_size, rows, 1],
            [256, 1, 1],
        )?;
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_expert_proj<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    proj: &GpuExpertProj<B>,
    x: &View<B>,
    expert_ids: &View<B>,
    rows: u32,
    top_k: u32,
    slotted: bool,
    y: &View<B>,
) -> Result<()> {
    match proj {
        GpuExpertProj::Bf16 {
            weight,
            num_experts,
            out_features,
            in_features,
        } => run_moe_bf16(
            kit,
            batch,
            weight,
            x,
            expert_ids,
            *num_experts,
            rows,
            top_k,
            *out_features,
            *in_features,
            slotted,
            y,
        ),
        GpuExpertProj::MlxAffine(qw) => {
            if slotted {
                Ok(kit
                    .ops
                    .moe_linear_q_affine_slotted(batch, qw, x, expert_ids, rows, top_k, y)?)
            } else {
                Ok(kit
                    .ops
                    .moe_linear_q_affine_shared(batch, qw, x, expert_ids, rows, top_k, y)?)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_moe_bf16<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    weight: &View<B>,
    x: &View<B>,
    expert_ids: &View<B>,
    num_experts: u32,
    rows: u32,
    top_k: u32,
    out_f: u32,
    in_f: u32,
    slotted: bool,
    y: &View<B>,
) -> Result<()> {
    let to = 4u32;
    let gx = count("moe_bf16_linear", u64::from(out_f.div_ceil(to)) * 32)?;
    MOE_BF16_LINEAR.run(
        kit,
        batch,
        &[
            ("OutT", ty(y.elem)),
            ("TO", int(to)),
            ("SLOTTED", flag(slotted)),
        ],
        &[
            Arg::Buf(weight),
            Arg::Buf(x),
            Arg::Buf(expert_ids),
            Arg::scalar_u32(num_experts),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(top_k),
            Arg::scalar_u32(out_f),
            Arg::scalar_u32(in_f),
        ],
        &[y],
        [gx, top_k, rows],
        [256, 1, 1],
    )
}

fn run_swiglu_fused<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    gate_up: &View<B>,
    slots: u32,
    inter: u32,
    out: &View<B>,
) -> Result<()> {
    MOE_SWIGLU_FUSED.run(
        kit,
        batch,
        &[("OutT", ty(out.elem))],
        &[
            Arg::Buf(gate_up),
            Arg::scalar_u32(slots),
            Arg::scalar_u32(inter),
        ],
        &[out],
        [inter, slots, 1],
        [256, 1, 1],
    )
}

fn run_swiglu_split<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    gate: &View<B>,
    up: &View<B>,
    out: &View<B>,
) -> Result<()> {
    let n = count("moe_swiglu_split", gate.len)?;
    MOE_SWIGLU_SPLIT.run(
        kit,
        batch,
        &[("OutT", ty(out.elem))],
        &[Arg::Buf(gate), Arg::Buf(up), Arg::scalar_u32(n)],
        &[out],
        [n, 1, 1],
        [256, 1, 1],
    )
}
