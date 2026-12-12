//! GPU Sparse MoE + sigmoid-gated Shared Expert (`msl/qwen4_moe.metal`).

use gpu_rt::{Arg, Backend, Elem, View};
use hrnax_kernels::{HfullGroup, HwClass, Phase, RotatedInput, WaveProj};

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

const MOE_BUCKET_PLAN: K = K {
    name: "qwen4_moe_bucket_plan",
    header: "#define QWEN4_MOE_BUCKET_PLAN 1\n",
    body: MOE_MSL,
    inputs: &[
        "expert_ids",
        "nslots",
        "top_k",
        "num_experts",
        "max_buckets",
    ],
    outputs: &["b_exp", "b_off", "b_cnt", "b_rows", "b_slots"],
};

const MOE_BF16_VEC_M1: K = K {
    name: "qwen4_moe_bf16_vec_m1",
    header: r#"#define QWEN4_MOE_BF16_VEC_M1 1
inline float qwen4_bf16_dot8(uint4 w, float4 xa, float4 xb) {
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
template <typename XT>
inline float4 qwen4_x4(const device XT* p) {
  return float4(*reinterpret_cast<const device vec<XT, 4>*>(p));
}
template <typename XT>
inline void qwen4_bf16_step16(uint4 w0, uint4 w1, const device XT* x_lane, thread float& acc) {
  const float a = qwen4_bf16_dot8(w0, qwen4_x4<XT>(x_lane + 0), qwen4_x4<XT>(x_lane + 4));
  const float b = qwen4_bf16_dot8(w1, qwen4_x4<XT>(x_lane + 8), qwen4_x4<XT>(x_lane + 12));
  acc += a + b;
}
"#,
    body: MOE_MSL,
    inputs: &["weight", "x", "expert_ids", "num_experts", "out_f"],
    outputs: &["y"],
};

const MOE_BF16_BUCKET_VEC: K = K {
    name: "qwen4_moe_bf16_bucket_vec",
    header: r#"#define QWEN4_MOE_BF16_BUCKET_VEC 1
inline float qwen4_bf16_dot8(uint4 w, float4 xa, float4 xb) {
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
template <typename XT>
inline float4 qwen4_x4(const device XT* p) {
  return float4(*reinterpret_cast<const device vec<XT, 4>*>(p));
}
template <typename XT>
inline void qwen4_bf16_step16(uint4 w0, uint4 w1, const device XT* x_lane, thread float& acc) {
  const float a = qwen4_bf16_dot8(w0, qwen4_x4<XT>(x_lane + 0), qwen4_x4<XT>(x_lane + 4));
  const float b = qwen4_bf16_dot8(w1, qwen4_x4<XT>(x_lane + 8), qwen4_x4<XT>(x_lane + 12));
  acc += a + b;
}
"#,
    body: MOE_MSL,
    inputs: &[
        "weight", "x", "b_exp", "b_off", "b_cnt", "b_rows", "b_slots", "out_f",
    ],
    outputs: &["y"],
};

const MOE_GATHER_HALF_PLANES: K = K {
    name: "qwen4_moe_gather_half_planes",
    header: "#define QWEN4_MOE_GATHER_HALF_PLANES 1\n",
    body: MOE_MSL,
    inputs: &["x", "b_rows", "b_slots", "nslots", "k_dim"],
    outputs: &["planes"],
};

const MOE_BF16_BUCKET_NAX: K = K {
    name: "qwen4_moe_bf16_bucket_nax",
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n#define QWEN4_MOE_BF16_BUCKET_NAX 1\n",
    body: MOE_MSL,
    inputs: &[
        "planes", "weight", "b_exp", "b_off", "b_cnt", "b_slots", "out_f", "k_dim", "nslots",
    ],
    outputs: &["y"],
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

const MOE_SWIGLU_HFULL: K = K {
    name: "qwen4_moe_swiglu_hfull",
    header: "#define QWEN4_MOE_SWIGLU_HFULL 1\n",
    body: MOE_MSL,
    inputs: &["gate", "up", "su_inv"],
    outputs: &["y", "c_out"],
};

const MOE_COMBINE_F4: K = K {
    name: "qwen4_moe_combine_f4",
    header: "#define QWEN4_MOE_COMBINE_F4 1\n",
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

const MOE_ADD_SHARED: K = K {
    name: "qwen4_moe_add_shared",
    header: "#define QWEN4_MOE_ADD_SHARED 1\n",
    body: MOE_MSL,
    inputs: &["routed_out", "shared_out", "shared_gate_logit", "rows", "d"],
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
    pub fn uses_hrnax_split(&self) -> bool {
        matches!(self.experts, GpuExperts::HrnaxSplit(_))
    }

    pub fn forward(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
    ) -> Result<View<B>> {
        self.forward_with_persist_buf(kit, batch, x, rows, rows <= 16, None)
    }

    pub fn forward_with_persist(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        persist_out: bool,
    ) -> Result<View<B>> {
        self.forward_with_persist_buf(kit, batch, x, rows, persist_out, None)
    }

    pub fn forward_with_persist_buf(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        persist_out: bool,
        persist_buf: Option<&View<B>>,
    ) -> Result<View<B>> {
        let total_slots = u64::from(rows) * u64::from(self.top_k);

        // 1. Fuse router + shared expert input projections sharing `x [rows, hidden_size]`, then
        //    FP32 router softmax -> deterministic top-k & renorm.
        //    When using `hrnax-v6` `SplitT8T6T4` routed experts, batch `bank.gate_up_su` with
        //    `shared_expert.in.hrq_su` into ONE `hfull_only_batch` dispatch!
        let act = x.elem;
        let router_logits = kit.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(self.num_experts),
        )?;
        let s_elems = u64::from(rows) * u64::from(self.shared_inter);
        let sg = kit.scratch(batch, act, s_elems)?;
        let su = kit.scratch(batch, act, s_elems)?;
        let shared_gate_logit = kit.scratch(batch, Elem::F32, u64::from(rows))?;

        let hrnax_exp_rot = if let GpuExperts::HrnaxSplit(ref bank) = self.experts {
            let phase = if rows > 16 {
                Phase::Prefill
            } else {
                Phase::Decode
            };
            let h = u64::from(self.hidden_size);
            let x_rot_exp = kit.scratch(batch, Elem::F16, u64::from(rows) * h)?;
            let c_exp = kit.scratch(batch, Elem::F32, u64::from(rows))?;

            if let (
                GpuLinear::Hrnax {
                    lin: sg_lin,
                    su_group: sg_grp,
                },
                GpuLinear::Hrnax {
                    lin: su_lin,
                    su_group: su_grp,
                },
            ) = (&self.shared_gate, &self.shared_up)
                && sg_grp.is_some()
                && sg_grp == su_grp
            {
                // Fuse BF16 router + shared_expert_gate in 1 dispatch, batch BOTH `hfull_only`
                // rotations (shared_expert + routed gate_up) in 1 dispatch, then run shared_gate
                // + shared_up in 1 wave dispatch!
                GpuLinear::forward_multi(
                    kit,
                    batch,
                    x,
                    rows,
                    &[
                        (&self.router, &router_logits),
                        (&self.shared_expert_gate, &shared_gate_logit),
                    ],
                )?;
                let x_rot_se = kit.scratch(batch, Elem::F16, u64::from(rows) * h)?;
                let c_se = kit.scratch(batch, Elem::F32, u64::from(rows))?;
                kit.hrnax.hfull_only_batch(
                    batch,
                    &[
                        HfullGroup {
                            x,
                            su_inv: &sg_lin.su,
                            x_rot_out: &x_rot_se,
                            c_out: &c_se,
                        },
                        HfullGroup {
                            x,
                            su_inv: &bank.gate_up_su,
                            x_rot_out: &x_rot_exp,
                            c_out: &c_exp,
                        },
                    ],
                    rows,
                    self.hidden_size,
                )?;
                let se_rot = RotatedInput {
                    x_rot: &x_rot_se,
                    c: &c_se,
                };
                kit.hrnax.project_wave_prerotated(
                    batch,
                    &[
                        WaveProj {
                            lin: sg_lin,
                            rot: se_rot,
                            out: &sg,
                        },
                        WaveProj {
                            lin: su_lin,
                            rot: se_rot,
                            out: &su,
                        },
                    ],
                    rows,
                    phase,
                )?;
            } else {
                GpuLinear::forward_multi(
                    kit,
                    batch,
                    x,
                    rows,
                    &[
                        (&self.router, &router_logits),
                        (&self.shared_gate, &sg),
                        (&self.shared_up, &su),
                        (&self.shared_expert_gate, &shared_gate_logit),
                    ],
                )?;
                kit.hrnax.hfull_only(
                    batch,
                    x,
                    &bank.gate_up_su,
                    rows,
                    self.hidden_size,
                    &x_rot_exp,
                    &c_exp,
                )?;
            }
            Some((x_rot_exp, c_exp))
        } else {
            GpuLinear::forward_multi(
                kit,
                batch,
                x,
                rows,
                &[
                    (&self.router, &router_logits),
                    (&self.shared_gate, &sg),
                    (&self.shared_up, &su),
                    (&self.shared_expert_gate, &shared_gate_logit),
                ],
            )?;
            None
        };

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

        // Fast path for `hrnax-v6` `SplitT8T6T4` routed MoE:
        // - Decode/verify (`rows <= 16`): `routed_split_decode_slots_prerotated` produces F32
        //   per-slot outputs `dn_slots`, fused directly with `shared_out` in ONE `MOE_COMBINE`
        //   launch (saving 40 dispatches/barriers vs `moe_reduce + moe_add_shared`!).
        // - Shared expert `swiglu + hfull_only` fused into ONE `MOE_SWIGLU_HFULL` launch (saving
        //   40 MORE dispatches/barriers across M=1, M=8, AND M=2048!).
        if let GpuExperts::HrnaxSplit(ref bank) = self.experts {
            let (x_rot_exp, c_exp) = hrnax_exp_rot.expect("pre-rotated above");
            let rot_exp = RotatedInput {
                x_rot: &x_rot_exp,
                c: &c_exp,
            };
            let phase = if rows > 16 {
                Phase::Prefill
            } else {
                Phase::Decode
            };

            let shared_out =
                kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
            if let GpuLinear::Hrnax { lin: sd_lin, .. } = &self.shared_down
                && self.shared_inter.is_multiple_of(128)
                && matches!(act, Elem::BF16 | Elem::F32)
            {
                let sh_rot = kit.scratch(batch, Elem::F16, s_elems)?;
                let sh_c = kit.scratch(batch, Elem::F32, u64::from(rows))?;
                let num_sgs = self.shared_inter / 128;
                let tg = num_sgs * 32;
                MOE_SWIGLU_HFULL.run(
                    kit,
                    batch,
                    &[
                        ("K_DIM", int(self.shared_inter)),
                        ("NUM_SGS", int(num_sgs)),
                        ("ActT", ty(act)),
                    ],
                    &[Arg::Buf(&sg), Arg::Buf(&su), Arg::Buf(&sd_lin.su)],
                    &[&sh_rot, &sh_c],
                    [rows * tg, 1, 1],
                    [tg, 1, 1],
                )?;
                kit.hrnax.project_prerotated(
                    batch,
                    sd_lin,
                    RotatedInput {
                        x_rot: &sh_rot,
                        c: &sh_c,
                    },
                    rows,
                    phase,
                    &shared_out,
                )?;
            } else {
                let sh = kit.scratch(batch, act, s_elems)?;
                run_swiglu_split(kit, batch, &sg, &su, &sh, self.shared_down.is_hrnax())?;
                self.shared_down
                    .forward(kit, batch, &sh, rows, &shared_out)?;
            }

            // Allocate `out` from batch-lifetime `ops.scratch` when deferred `mlp_hc` residual
            // writeback needs it to survive `reset_layer_arena()` across layer boundaries.
            let out_elems = u64::from(rows) * u64::from(self.hidden_size);
            let out = if persist_out {
                if let Some(buf) = persist_buf {
                    buf.clone()
                } else {
                    kit.ops.scratch(batch, act, out_elems)?
                }
            } else {
                kit.scratch(batch, act, out_elems)?
            };

            if rows <= 64 {
                let dn_slots =
                    kit.scratch(batch, Elem::F32, total_slots * u64::from(self.hidden_size))?;
                kit.hrnax.routed_split_decode_slots_prerotated(
                    batch,
                    bank,
                    rot_exp,
                    rows,
                    &expert_ids,
                    self.top_k,
                    0.0,
                    0.0,
                    &dn_slots,
                )?;
                let h4 = self.hidden_size / 4;
                MOE_COMBINE_F4.run(
                    kit,
                    batch,
                    &[("OutT", ty(out.elem))],
                    &[
                        Arg::Buf(&dn_slots),
                        Arg::Buf(&expert_weights),
                        Arg::Buf(&shared_out),
                        Arg::Buf(&shared_gate_logit),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.top_k),
                        Arg::scalar_u32(self.hidden_size),
                    ],
                    &[&out],
                    [h4, rows, 1],
                    [h4.min(256), 1, 1],
                )?;
            } else {
                let routed_out =
                    kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
                let sids = kit.scratch(batch, Elem::U32, total_slots)?;
                let ord = kit.scratch(batch, Elem::I32, total_slots)?;
                let x_sorted =
                    kit.scratch(batch, Elem::F16, total_slots * u64::from(bank.hidden))?;
                let use_gumid = kit.hrnax.split_prefill_uses_gumid(total_slots as u32);
                let (gu_sorted, dn_sorted) = if use_gumid && act != Elem::F32 {
                    (
                        kit.scratch(batch, Elem::F16, total_slots * u64::from(bank.inter))?,
                        kit.scratch(batch, Elem::F16, total_slots * u64::from(bank.hidden))?,
                    )
                } else if use_gumid {
                    (
                        kit.scratch(batch, Elem::F32, total_slots * u64::from(bank.inter))?,
                        kit.scratch(batch, Elem::F32, total_slots * u64::from(bank.hidden))?,
                    )
                } else {
                    (
                        kit.scratch(batch, Elem::F32, total_slots * 2 * u64::from(bank.inter))?,
                        kit.scratch(batch, Elem::F32, total_slots * u64::from(bank.hidden))?,
                    )
                };
                let mid_sorted =
                    kit.scratch(batch, Elem::F16, total_slots * u64::from(bank.inter))?;
                kit.ops
                    .sort_slots(batch, &expert_ids, bank.experts, &sids, &ord)?;
                kit.hrnax.routed_split_prefill_sorted_prerotated_in(
                    batch,
                    bank,
                    rot_exp,
                    rows,
                    &expert_weights,
                    self.top_k,
                    0.0,
                    0.0,
                    &sids,
                    &ord,
                    &x_sorted,
                    &gu_sorted,
                    &mid_sorted,
                    &dn_sorted,
                    &routed_out,
                )?;
                MOE_ADD_SHARED.run(
                    kit,
                    batch,
                    &[("OutT", ty(out.elem))],
                    &[
                        Arg::Buf(&routed_out),
                        Arg::Buf(&shared_out),
                        Arg::Buf(&shared_gate_logit),
                        Arg::scalar_u32(rows),
                        Arg::scalar_u32(self.hidden_size),
                    ],
                    &[&out],
                    [self.hidden_size, rows, 1],
                    [256, 1, 1],
                )?;
            }
            return Ok(out);
        }

        // 2. Routed experts (supports BF16 fused/split, MLX affine split/fused, and mixed).
        let expert_out = kit.scratch(batch, act, total_slots * u64::from(self.hidden_size))?;
        let inter_buf = kit.scratch(batch, act, total_slots * u64::from(self.moe_inter))?;

        match &self.experts {
            GpuExperts::Bf16Fused {
                gate_up,
                down,
                num_experts,
                inter,
                hidden,
            } => {
                let gu_out = kit.scratch(batch, act, total_slots * u64::from(2 * *inter))?;
                let plan = maybe_plan_bf16_buckets(
                    kit,
                    batch,
                    &expert_ids,
                    *num_experts,
                    rows,
                    self.top_k,
                    (gate_up.elem == Elem::BF16 && hidden.is_multiple_of(128))
                        || (down.elem == Elem::BF16 && inter.is_multiple_of(128)),
                )?;
                run_moe_bf16(
                    kit,
                    batch,
                    gate_up,
                    x,
                    &expert_ids,
                    plan.as_ref(),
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
                    plan.as_ref(),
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
                let g_out = kit.scratch(batch, act, total_slots * u64::from(*inter))?;
                let u_out = kit.scratch(batch, act, total_slots * u64::from(*inter))?;
                let plan = maybe_plan_bf16_buckets(
                    kit,
                    batch,
                    &expert_ids,
                    *num_experts,
                    rows,
                    self.top_k,
                    (gate.elem == Elem::BF16 && hidden.is_multiple_of(128))
                        || (up.elem == Elem::BF16 && hidden.is_multiple_of(128))
                        || (down.elem == Elem::BF16 && inter.is_multiple_of(128)),
                )?;
                // Reuse the gathered 2-plane F16 input across `gate` and `up` during NAX prefill.
                let shared_planes = if let Some(ref p) = plan
                    && p.use_nax
                    && gate.elem == Elem::BF16
                    && up.elem == Elem::BF16
                    && hidden.is_multiple_of(128)
                {
                    Some(gather_moe_half_planes(kit, batch, x, p, *hidden, false)?)
                } else {
                    None
                };
                if let (Some(p), Some(planes)) = (plan.as_ref(), shared_planes.as_ref()) {
                    run_moe_bf16_nax_presplit(
                        kit,
                        batch,
                        gate,
                        planes,
                        p,
                        *num_experts,
                        *inter,
                        *hidden,
                        &g_out,
                    )?;
                    run_moe_bf16_nax_presplit(
                        kit,
                        batch,
                        up,
                        planes,
                        p,
                        *num_experts,
                        *inter,
                        *hidden,
                        &u_out,
                    )?;
                } else {
                    run_moe_bf16(
                        kit,
                        batch,
                        gate,
                        x,
                        &expert_ids,
                        plan.as_ref(),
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
                        plan.as_ref(),
                        *num_experts,
                        rows,
                        self.top_k,
                        *inter,
                        *hidden,
                        false,
                        &u_out,
                    )?;
                }
                run_swiglu_split(kit, batch, &g_out, &u_out, &inter_buf, false)?;
                run_moe_bf16(
                    kit,
                    batch,
                    down,
                    &inter_buf,
                    &expert_ids,
                    plan.as_ref(),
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
                let g_out = kit.scratch(batch, act, total_slots * u64::from(self.moe_inter))?;
                let u_out = kit.scratch(batch, act, total_slots * u64::from(self.moe_inter))?;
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
                run_swiglu_split(kit, batch, &g_out, &u_out, &inter_buf, false)?;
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
                let gu_out = kit.scratch(batch, act, total_slots * u64::from(2 * *inter))?;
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
                let g_out = kit.scratch(batch, act, total_slots * u64::from(*inter))?;
                let u_out = kit.scratch(batch, act, total_slots * u64::from(*inter))?;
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
                run_swiglu_split(kit, batch, &g_out, &u_out, &inter_buf, false)?;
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
                let gu_out = kit.scratch(batch, act, total_slots * u64::from(2 * *inter))?;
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
            GpuExperts::Exl3Split {
                gate,
                up,
                down,
                num_experts,
                inter,
                ..
            } => {
                let g_out = kit.scratch(batch, act, total_slots * u64::from(*inter))?;
                let u_out = kit.scratch(batch, act, total_slots * u64::from(*inter))?;
                let plan = if rows > 16 {
                    maybe_plan_bf16_buckets(
                        kit,
                        batch,
                        &expert_ids,
                        *num_experts,
                        rows,
                        self.top_k,
                        true,
                    )?
                } else {
                    None
                };
                if let Some(p) = plan {
                    let can_nax = kit.exl3.hw_class() == exl3_kernels::HwClass::Nax
                        && p.use_nax
                        && gate.in_features.is_multiple_of(128)
                        && gate.out_features.is_multiple_of(128)
                        && up.in_features.is_multiple_of(128)
                        && up.out_features.is_multiple_of(128)
                        && down.in_features.is_multiple_of(128)
                        && down.out_features.is_multiple_of(128);
                    if can_nax {
                        let max_in =
                            u64::from(gate.in_features.max(up.in_features).max(down.in_features));
                        let x_sorted_pool = kit.scratch(batch, Elem::F16, total_slots * max_in)?;
                        let x_sorted_gate =
                            x_sorted_pool.slice(0, total_slots * u64::from(gate.in_features));
                        kit.exl3.forward_moe_bucketed_nax_with_scratch(
                            batch,
                            gate,
                            x,
                            &expert_ids,
                            &p.b_exp,
                            &p.b_off,
                            &p.b_cnt,
                            &p.b_slots,
                            rows,
                            self.top_k,
                            p.max_buckets,
                            false,
                            &x_sorted_gate,
                            &g_out,
                        )?;
                        let x_sorted_up =
                            x_sorted_pool.slice(0, total_slots * u64::from(up.in_features));
                        kit.exl3.forward_moe_bucketed_nax_with_scratch(
                            batch,
                            up,
                            x,
                            &expert_ids,
                            &p.b_exp,
                            &p.b_off,
                            &p.b_cnt,
                            &p.b_slots,
                            rows,
                            self.top_k,
                            p.max_buckets,
                            false,
                            &x_sorted_up,
                            &u_out,
                        )?;
                        run_swiglu_split(kit, batch, &g_out, &u_out, &inter_buf, false)?;
                        let x_sorted_dn =
                            x_sorted_pool.slice(0, total_slots * u64::from(down.in_features));
                        kit.exl3.forward_moe_bucketed_nax_with_scratch(
                            batch,
                            down,
                            &inter_buf,
                            &expert_ids,
                            &p.b_exp,
                            &p.b_off,
                            &p.b_cnt,
                            &p.b_slots,
                            rows,
                            self.top_k,
                            p.max_buckets,
                            true,
                            &x_sorted_dn,
                            &expert_out,
                        )?;
                    } else {
                        let k_splits_gu =
                            exl3_kernels::choose_moe_prefill_k_splits(rows, gate.in_features);
                        let k_splits_dn =
                            exl3_kernels::choose_moe_prefill_k_splits(rows, down.in_features);
                        let max_in =
                            u64::from(gate.in_features.max(up.in_features).max(down.in_features));
                        let x_rot_pool = kit.scratch(batch, Elem::F32, total_slots * max_in)?;
                        let part_gu_elems = u64::from(k_splits_gu)
                            * total_slots
                            * u64::from(gate.out_features.max(up.out_features));
                        let part_dn_elems =
                            u64::from(k_splits_dn) * total_slots * u64::from(down.out_features);
                        let part_pool =
                            kit.scratch(batch, Elem::F32, part_gu_elems.max(part_dn_elems))?;

                        let x_rot_gate =
                            x_rot_pool.slice(0, total_slots * u64::from(gate.in_features));
                        let part_gate = part_pool.slice(
                            0,
                            u64::from(k_splits_gu) * total_slots * u64::from(gate.out_features),
                        );
                        kit.exl3.forward_moe_bucketed_with_scratch(
                            batch,
                            gate,
                            x,
                            &expert_ids,
                            &p.b_exp,
                            &p.b_off,
                            &p.b_cnt,
                            &p.b_slots,
                            rows,
                            self.top_k,
                            p.max_buckets,
                            false,
                            k_splits_gu,
                            &x_rot_gate,
                            &part_gate,
                            &g_out,
                        )?;
                        let x_rot_up = x_rot_pool.slice(0, total_slots * u64::from(up.in_features));
                        let part_up = part_pool.slice(
                            0,
                            u64::from(k_splits_gu) * total_slots * u64::from(up.out_features),
                        );
                        kit.exl3.forward_moe_bucketed_with_scratch(
                            batch,
                            up,
                            x,
                            &expert_ids,
                            &p.b_exp,
                            &p.b_off,
                            &p.b_cnt,
                            &p.b_slots,
                            rows,
                            self.top_k,
                            p.max_buckets,
                            false,
                            k_splits_gu,
                            &x_rot_up,
                            &part_up,
                            &u_out,
                        )?;
                        run_swiglu_split(kit, batch, &g_out, &u_out, &inter_buf, false)?;
                        let x_rot_dn =
                            x_rot_pool.slice(0, total_slots * u64::from(down.in_features));
                        let part_dn = part_pool.slice(
                            0,
                            u64::from(k_splits_dn) * total_slots * u64::from(down.out_features),
                        );
                        kit.exl3.forward_moe_bucketed_with_scratch(
                            batch,
                            down,
                            &inter_buf,
                            &expert_ids,
                            &p.b_exp,
                            &p.b_off,
                            &p.b_cnt,
                            &p.b_slots,
                            rows,
                            self.top_k,
                            p.max_buckets,
                            true,
                            k_splits_dn,
                            &x_rot_dn,
                            &part_dn,
                            &expert_out,
                        )?;
                    }
                } else {
                    let c_slots = u64::from(rows.min(8)) * u64::from(self.top_k);
                    let ks_gu = exl3_kernels::choose_moe_k_splits(gate.in_features);
                    let ks_dn = exl3_kernels::choose_moe_k_splits(down.in_features);
                    let max_in =
                        u64::from(gate.in_features.max(up.in_features).max(down.in_features));
                    let x_rot_pool = kit.scratch(batch, Elem::F32, c_slots * max_in)?;
                    let part_elems = (u64::from(ks_gu)
                        * c_slots
                        * u64::from(gate.out_features.max(up.out_features)))
                    .max(u64::from(ks_dn) * c_slots * u64::from(down.out_features));
                    let part_pool = kit.scratch(batch, Elem::F32, part_elems)?;

                    kit.exl3.forward_moe_proj_with_scratch(
                        batch,
                        gate,
                        x,
                        &expert_ids,
                        rows,
                        self.top_k,
                        false,
                        Some(&x_rot_pool),
                        Some(&part_pool),
                        &g_out,
                    )?;
                    kit.exl3.forward_moe_proj_with_scratch(
                        batch,
                        up,
                        x,
                        &expert_ids,
                        rows,
                        self.top_k,
                        false,
                        Some(&x_rot_pool),
                        Some(&part_pool),
                        &u_out,
                    )?;
                    run_swiglu_split(kit, batch, &g_out, &u_out, &inter_buf, false)?;
                    kit.exl3.forward_moe_proj_with_scratch(
                        batch,
                        down,
                        &inter_buf,
                        &expert_ids,
                        rows,
                        self.top_k,
                        true,
                        Some(&x_rot_pool),
                        Some(&part_pool),
                        &expert_out,
                    )?;
                }
            }
            GpuExperts::HrnaxSplit(_) => unreachable!("handled above"),
        }

        // 3. Shared expert SwiGLU + down projection (`sg`, `su`, `shared_gate_logit` already computed).
        let sh = kit.scratch(batch, act, s_elems)?;
        let shared_out = kit.scratch(batch, act, u64::from(rows) * u64::from(self.hidden_size))?;
        run_swiglu_split(kit, batch, &sg, &su, &sh, self.shared_down.is_hrnax())?;
        self.shared_down
            .forward(kit, batch, &sh, rows, &shared_out)?;

        // 4. Combine weighted routed experts + sigmoid-gated shared expert.
        let out_elems = u64::from(rows) * u64::from(self.hidden_size);
        let out = if persist_out {
            if let Some(buf) = persist_buf {
                buf.clone()
            } else {
                kit.ops.scratch(batch, act, out_elems)?
            }
        } else {
            kit.scratch(batch, act, out_elems)?
        };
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
        } => {
            let plan = maybe_plan_bf16_buckets(
                kit,
                batch,
                expert_ids,
                *num_experts,
                rows,
                top_k,
                weight.elem == Elem::BF16 && in_features.is_multiple_of(128),
            )?;
            run_moe_bf16(
                kit,
                batch,
                weight,
                x,
                expert_ids,
                plan.as_ref(),
                *num_experts,
                rows,
                top_k,
                *out_features,
                *in_features,
                slotted,
                y,
            )
        }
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

struct MoeBucketPlan<B: Backend> {
    b_exp: View<B>,
    b_off: View<B>,
    b_cnt: View<B>,
    b_rows: View<B>,
    b_slots: View<B>,
    cap: u32,
    nslots: u32,
    max_buckets: u32,
    use_nax: bool,
}

fn maybe_plan_bf16_buckets<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    expert_ids: &View<B>,
    num_experts: u32,
    rows: u32,
    top_k: u32,
    eligible: bool,
) -> Result<Option<MoeBucketPlan<B>>> {
    if !eligible || rows <= 1 || num_experts == 0 || num_experts > 512 {
        return Ok(None);
    }
    let nslots = rows * top_k;
    let use_nax = rows > 16 && kit.hrnax.hw_class() == HwClass::Nax;
    let cap = if use_nax { 32u32 } else { 8u32 };
    let max_buckets = nslots.min((nslots / cap) + num_experts).max(1);
    let mb = u64::from(max_buckets);
    let ns = u64::from(nslots);

    let b_exp = kit.scratch(batch, Elem::U32, mb)?;
    let b_off = kit.scratch(batch, Elem::U32, mb)?;
    let b_cnt = kit.scratch(batch, Elem::U32, mb)?;
    let b_rows = kit.scratch(batch, Elem::U32, ns)?;
    let b_slots = kit.scratch(batch, Elem::U32, ns)?;

    MOE_BUCKET_PLAN.run(
        kit,
        batch,
        &[("CAP", int(cap))],
        &[
            Arg::Buf(expert_ids),
            Arg::scalar_u32(nslots),
            Arg::scalar_u32(top_k),
            Arg::scalar_u32(num_experts),
            Arg::scalar_u32(max_buckets),
        ],
        &[&b_exp, &b_off, &b_cnt, &b_rows, &b_slots],
        [256, 1, 1],
        [256, 1, 1],
    )?;

    Ok(Some(MoeBucketPlan {
        b_exp,
        b_off,
        b_cnt,
        b_rows,
        b_slots,
        cap,
        nslots,
        max_buckets,
        use_nax,
    }))
}

fn gather_moe_half_planes<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    plan: &MoeBucketPlan<B>,
    in_f: u32,
    slotted: bool,
) -> Result<View<B>> {
    let planes = kit.scratch(
        batch,
        Elem::F16,
        2 * u64::from(plan.nslots) * u64::from(in_f),
    )?;
    let kd4 = in_f / 4;
    let gx = kd4;
    let grp = gx.min(256);
    MOE_GATHER_HALF_PLANES.run(
        kit,
        batch,
        &[("XT", ty(x.elem)), ("SLOTTED", flag(slotted))],
        &[
            Arg::Buf(x),
            Arg::Buf(&plan.b_rows),
            Arg::Buf(&plan.b_slots),
            Arg::scalar_u32(plan.nslots),
            Arg::scalar_u32(in_f),
        ],
        &[&planes],
        [gx, plan.nslots, 1],
        [grp, 1, 1],
    )?;
    Ok(planes)
}

#[allow(clippy::too_many_arguments)]
fn run_moe_bf16_nax_presplit<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    weight: &View<B>,
    planes: &View<B>,
    plan: &MoeBucketPlan<B>,
    num_experts: u32,
    out_f: u32,
    in_f: u32,
    y: &View<B>,
) -> Result<()> {
    let w_u8 = View {
        buf: weight.buf.clone(),
        offset: weight.offset,
        elem: Elem::U8,
        len: u64::from(num_experts) * u64::from(out_f) * u64::from(in_f) * 2,
    };
    let tm = plan.cap;
    let tn = 64u32;
    let nsg = 4u32;
    let tg = nsg * 32;
    let gx = count(
        "moe_bf16_bucket_nax",
        u64::from(out_f.div_ceil(tn)) * u64::from(tg),
    )?;
    MOE_BF16_BUCKET_NAX.run(
        kit,
        batch,
        &[
            ("TM", int(tm)),
            ("TN", int(tn)),
            ("NSG", int(nsg)),
            ("OutT", ty(y.elem)),
        ],
        &[
            Arg::Buf(planes),
            Arg::Buf(&w_u8),
            Arg::Buf(&plan.b_exp),
            Arg::Buf(&plan.b_off),
            Arg::Buf(&plan.b_cnt),
            Arg::Buf(&plan.b_slots),
            Arg::scalar_i32(out_f as i32),
            Arg::scalar_i32(in_f as i32),
            Arg::scalar_u32(plan.nslots),
        ],
        &[y],
        [gx, plan.max_buckets, 1],
        [tg, 1, 1],
    )
}

#[allow(clippy::too_many_arguments)]
fn run_moe_bf16<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    weight: &View<B>,
    x: &View<B>,
    expert_ids: &View<B>,
    plan: Option<&MoeBucketPlan<B>>,
    num_experts: u32,
    rows: u32,
    top_k: u32,
    out_f: u32,
    in_f: u32,
    slotted: bool,
    y: &View<B>,
) -> Result<()> {
    if weight.elem == Elem::BF16
        && in_f > 0
        && in_f.is_multiple_of(128)
        && matches!(x.elem, Elem::F32 | Elem::F16 | Elem::BF16)
    {
        if rows == 1 {
            let w_u8 = View {
                buf: weight.buf.clone(),
                offset: weight.offset,
                elem: Elem::U8,
                len: u64::from(num_experts) * u64::from(out_f) * u64::from(in_f) * 2,
            };
            let gx = count("moe_bf16_vec_m1", u64::from(out_f.div_ceil(16)) * 128)?;
            return MOE_BF16_VEC_M1.run(
                kit,
                batch,
                &[
                    ("K_DIM", int(in_f)),
                    ("XT", ty(x.elem)),
                    ("OutT", ty(y.elem)),
                    ("SLOTTED", flag(slotted)),
                ],
                &[
                    Arg::Buf(&w_u8),
                    Arg::Buf(x),
                    Arg::Buf(expert_ids),
                    Arg::scalar_u32(num_experts),
                    Arg::scalar_u32(out_f),
                ],
                &[y],
                [gx, top_k, 1],
                [128, 1, 1],
            );
        }
        if let Some(p) = plan {
            if p.use_nax {
                let planes = gather_moe_half_planes(kit, batch, x, p, in_f, slotted)?;
                return run_moe_bf16_nax_presplit(
                    kit,
                    batch,
                    weight,
                    &planes,
                    p,
                    num_experts,
                    out_f,
                    in_f,
                    y,
                );
            }
            let w_u8 = View {
                buf: weight.buf.clone(),
                offset: weight.offset,
                elem: Elem::U8,
                len: u64::from(num_experts) * u64::from(out_f) * u64::from(in_f) * 2,
            };
            let gx = count("moe_bf16_bucket_vec", u64::from(out_f.div_ceil(16)) * 128)?;
            return MOE_BF16_BUCKET_VEC.run(
                kit,
                batch,
                &[
                    ("K_DIM", int(in_f)),
                    ("CAP", int(p.cap)),
                    ("XT", ty(x.elem)),
                    ("OutT", ty(y.elem)),
                    ("SLOTTED", flag(slotted)),
                ],
                &[
                    Arg::Buf(&w_u8),
                    Arg::Buf(x),
                    Arg::Buf(&p.b_exp),
                    Arg::Buf(&p.b_off),
                    Arg::Buf(&p.b_cnt),
                    Arg::Buf(&p.b_rows),
                    Arg::Buf(&p.b_slots),
                    Arg::scalar_u32(out_f),
                ],
                &[y],
                [gx, p.max_buckets, 1],
                [128, 1, 1],
            );
        }
    }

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
    clamp_f16: bool,
) -> Result<()> {
    let n = count("moe_swiglu_split", gate.len)?;
    MOE_SWIGLU_SPLIT.run(
        kit,
        batch,
        &[("OutT", ty(out.elem)), ("CLAMP_F16", flag(clamp_f16))],
        &[Arg::Buf(gate), Arg::Buf(up), Arg::scalar_u32(n)],
        &[out],
        [n, 1, 1],
        [256, 1, 1],
    )
}
