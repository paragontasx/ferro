//! Routed MoE forward chains for both `T4` (Candidate A) and `T8` (Candidate B) expert banks:
//! - `Phase::Decode`: zero-host-sync GPU bucketed path (`moe_bucket_plan -> gate_up -> mid_softcap_hfull
//!   -> down -> moe_reduce`), strict 0-ULP row invariance (`M=1 == M=8 == M=16`) even when rows share experts!
//! - `Phase::Prefill`: sorted path (`moe_tile_plan -> moe_gather_rot -> gate_up -> mid_softcap_hfull
//!   -> down -> moe_scatter_reduce`), supporting both `HwClass::Nax` (`matmul2d`) and `HwClass::Simd` fallback,
//!   plus zero-sync `routed_prefill_sorted` for GPU-sorted `ops::sort_slots` callers.

use gpu_rt::{Arg, Backend, Elem, PipelineHints, TemplateValue, View};
use hrnax_format::Tier;

use crate::api::{
    DecodeBuckets, HrnaxExpertBank, HrnaxKernels, HrnaxRouted, HwClass, MoeConvSlice, Phase,
    RotatedInput, check_float_view, check_out_type, check_view,
};
use crate::defs;
use crate::error::{KernelError, Result};

/// Maximum number of experts supported by GPU bucket / tile planners.
pub const MAX_EXPERTS: u32 = 512;
/// Maximum `topk` supported per token.
pub const MAX_TOPK: u32 = 32;
/// Maximum slots per decode expert bucket.
pub const DECODE_BUCKET_CAP: u32 = 64;
/// Maximum concurrent slot slices packed into a single `moe_reduce_conv_resid_multi` launch
/// (`6` fixed buffers + `8` tails + up to `8` pending + up to `8` conv_src = `30 <= 31` Metal limit).
const MOE_CONV_MULTI_MAX_SLOTS: usize = 8;
/// Maximum rows per individual slice in `moe_reduce_conv_resid_multi` (`tg_m[16][32]` = `2 KiB`).
const MOE_CONV_MULTI_MAX_ROWS: u32 = 16;
/// Decode chunk size in rows (keeps bucket scratch tiny while reusing weights across up to 64 batched rows).
const DECODE_CHUNK_ROWS: u32 = 64;
/// Minimum bucket row count to route hot `T4`/`T8` decode buckets (`rows > 16`) through NAX `matmul2d`.
pub const NAX_BUCKET_MIN_ROWS_HR: u32 = 12;
pub(crate) type HotPlan<B> = (View<B>, View<B>, View<B>, u32);

/// Adaptive `(TM, TN, NSG)` tile selection for sorted HR-NAX MoE prefill on Metal 4 NAX.
/// Keeps each simdgroup at its 1,024-accumulator sweet spot (`16x64/1`, `32x64/2`, `64x64/4`),
/// while the kernel further tail-specializes partial tiles (`rows_e <= 8 / 16 / 32`) uniformly.
pub fn choose_prefill_nax_tile(tier: Tier, nslots: u32, experts: u32) -> (u32, u32, u32) {
    if nslots <= 8 {
        return (8, 64, 1);
    }
    let mean_rows = nslots / experts.max(1);
    match tier {
        Tier::T4 => {
            if mean_rows <= 20 {
                (16, 64, 1)
            } else if mean_rows <= 80 {
                (32, 64, 2)
            } else {
                (64, 64, 4)
            }
        }
        Tier::T8 => {
            if mean_rows <= 80 {
                (32, 64, 2)
            } else {
                (64, 64, 4)
            }
        }
    }
}

/// Adaptive `(TM, TN, NSG)` tile selection for the `down` projection in sorted HR-NAX MoE prefill.
///
/// Keeps `TM` aligned with [`choose_prefill_nax_tile`] so the shared `moe_tile_plan` remains valid.
/// Defaults to `TN = 64`; setting `HRNAX_MOE_DN_TN=128` switches `Tier::T4` NAX `down` to `TN = 128`
/// (`8x128/1`, `16x128/2`, `32x128/4`, or `64x128/4`) for A/B benchmarking.
pub fn choose_prefill_down_nax_tile(tier: Tier, nslots: u32, experts: u32) -> (u32, u32, u32) {
    let (tm, tn, nsg) = choose_prefill_nax_tile(tier, nslots, experts);
    if tier == Tier::T4 && std::env::var("HRNAX_MOE_DN_TN").as_deref() == Ok("128") {
        let dn_nsg = match tm {
            8 => 1,
            16 => 2,
            _ => 4,
        };
        (tm, 128, dn_nsg)
    } else {
        (tm, tn, nsg)
    }
}

/// Stable host sort of routed slot expert IDs: returns `(sorted_ids, order)` where
/// `sorted_ids[i] = ids[order[i]]`.
pub fn sort_slots(ids: &[u32]) -> (Vec<u32>, Vec<i32>) {
    let mut order: Vec<i32> = (0..ids.len() as i32).collect();
    order.sort_by_key(|&i| ids[i as usize]);
    (order.iter().map(|&i| ids[i as usize]).collect(), order)
}

fn check_routed_meta<B: Backend>(
    bank: &HrnaxExpertBank<B>,
    rows: u32,
    ids: &View<B>,
    weights: &View<B>,
    topk: u32,
    out: &View<B>,
) -> Result<()> {
    bank.check()?;
    if rows == 0 {
        return Err(KernelError::NoRows);
    }
    if bank.experts > MAX_EXPERTS {
        return Err(KernelError::TooManyExperts(bank.experts));
    }
    if topk == 0 || topk > MAX_TOPK {
        return Err(KernelError::BadTopk(topk));
    }
    let slots = u64::from(rows) * u64::from(topk);
    check_view("ids", ids, Elem::U32, slots)?;
    check_view("weights", weights, Elem::F32, slots)?;
    check_out_type(out.elem)?;
    check_view(
        "out",
        out,
        out.elem,
        u64::from(rows) * u64::from(bank.hidden),
    )
}

impl<B: Backend> HrnaxKernels<B> {
    /// Full routed MoE chain (`hfull_only(x, gate_up_su) -> gate_up -> mid_softcap_hfull -> down -> reduce`).
    ///
    /// - `Phase::Decode`: zero host sync, strict 0-ULP row invariance across `M = 1, 8, 16, ...`.
    /// - `Phase::Prefill`: reads host-written `r.ids` to sort slots on CPU and calls
    ///   [`HrnaxKernels::routed_prefill_sorted_prerotated`]. For GPU-produced `r.ids` (e.g., from
    ///   a router dispatch in the same batch), sort on GPU via `ops::sort_slots` and call
    ///   [`HrnaxKernels::routed_prefill_sorted`] instead.
    pub fn routed(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxExpertBank<B>,
        r: &HrnaxRouted<'_, B>,
        phase: Phase,
    ) -> Result<()> {
        check_routed_meta(bank, r.rows, r.ids, r.weights, r.topk, r.out)?;
        check_float_view("x", r.x, u64::from(r.rows) * u64::from(bank.hidden))?;

        let x_rot = self.scratch(batch, Elem::F16, u64::from(r.rows) * u64::from(bank.hidden))?;
        let c = self.scratch(batch, Elem::F32, u64::from(r.rows))?;
        self.hfull_only(
            batch,
            r.x,
            &bank.gate_up_su,
            r.rows,
            bank.hidden,
            &x_rot,
            &c,
        )?;

        self.routed_prerotated(
            batch,
            bank,
            RotatedInput {
                x_rot: &x_rot,
                c: &c,
            },
            r.rows,
            r.ids,
            r.weights,
            r.topk,
            r.gate_cap,
            r.up_cap,
            phase,
            r.out,
        )
    }

    /// Routed MoE chain on pre-rotated `(x_rot, c)` (e.g., produced directly by `rms_hfull`).
    #[allow(clippy::too_many_arguments)]
    pub fn routed_prerotated(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        phase: Phase,
        out: &View<B>,
    ) -> Result<()> {
        check_routed_meta(bank, rows, ids, weights, topk, out)?;
        check_view(
            "x_rot",
            rot.x_rot,
            Elem::F16,
            u64::from(rows) * u64::from(bank.hidden),
        )?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;

        match phase {
            Phase::Decode => self.routed_decode_prerotated(
                batch, bank, rot, rows, ids, weights, topk, gate_cap, up_cap, out,
            ),
            Phase::Prefill => {
                let nslots = rows * topk;
                let mut raw = vec![0u8; nslots as usize * 4];
                self.b.read(&ids.buf, ids.offset, &mut raw)?;
                let ids_host = gpu_rt::elem::host::bytes_u32(&raw);
                if let Some(&e) = ids_host.iter().find(|&&e| e >= bank.experts) {
                    return Err(KernelError::Shape(format!(
                        "expert id {e} out of bounds for bank of {} experts",
                        bank.experts
                    )));
                }
                let (sorted, order) = sort_slots(&ids_host);
                let sids = self.scratch(batch, Elem::U32, u64::from(nslots))?;
                self.b.write(
                    &sids.buf,
                    sids.offset,
                    &gpu_rt::elem::host::u32_bytes(&sorted),
                )?;
                let ord = self.scratch(batch, Elem::I32, u64::from(nslots))?;
                let ord_bytes: Vec<u8> = order.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.b.write(&ord.buf, ord.offset, &ord_bytes)?;
                self.routed_prefill_sorted_prerotated(
                    batch, bank, rot, rows, weights, topk, gate_cap, up_cap, &sids, &ord, out,
                )
            }
        }
    }

    /// Zero-host-sync routed MoE prefill accepting GPU-sorted `(sids, ord)` (e.g. from `ops::sort_slots`).
    pub fn routed_prefill_sorted(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxExpertBank<B>,
        r: &HrnaxRouted<'_, B>,
        sids: &View<B>,
        ord: &View<B>,
    ) -> Result<()> {
        check_routed_meta(bank, r.rows, r.ids, r.weights, r.topk, r.out)?;
        check_float_view("x", r.x, u64::from(r.rows) * u64::from(bank.hidden))?;
        let x_rot = self.scratch(batch, Elem::F16, u64::from(r.rows) * u64::from(bank.hidden))?;
        let c = self.scratch(batch, Elem::F32, u64::from(r.rows))?;
        self.hfull_only(
            batch,
            r.x,
            &bank.gate_up_su,
            r.rows,
            bank.hidden,
            &x_rot,
            &c,
        )?;
        self.routed_prefill_sorted_prerotated(
            batch,
            bank,
            RotatedInput {
                x_rot: &x_rot,
                c: &c,
            },
            r.rows,
            r.weights,
            r.topk,
            r.gate_cap,
            r.up_cap,
            sids,
            ord,
            r.out,
        )
    }

    /// Zero-host-sync routed MoE prefill on pre-rotated `(x_rot, c)` with GPU-sorted `(sids, ord)`.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_prefill_sorted_prerotated(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        sids: &View<B>,
        ord: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        bank.check()?;
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        if bank.experts > MAX_EXPERTS {
            return Err(KernelError::TooManyExperts(bank.experts));
        }
        if topk == 0 || topk > MAX_TOPK {
            return Err(KernelError::BadTopk(topk));
        }
        let nslots = rows * topk;
        let ns = u64::from(nslots);
        let h = u64::from(bank.hidden);
        let inter = u64::from(bank.inter);
        check_view("x_rot", rot.x_rot, Elem::F16, u64::from(rows) * h)?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;
        check_view("weights", weights, Elem::F32, ns)?;
        check_view("sids", sids, Elem::U32, ns)?;
        check_view("ord", ord, Elem::I32, ns)?;
        check_out_type(out.elem)?;
        check_view("out", out, out.elem, u64::from(rows) * h)?;

        let (tm, tn, nsg) = choose_prefill_nax_tile(bank.tier, nslots, bank.experts);
        let max_tiles = nslots.min(nslots.div_ceil(tm) + bank.experts);
        let use_i8 = (self.prefill_int8 || bank.codec.is_dl1())
            && self.class == HwClass::Nax
            && nslots >= 64;
        let t4_nax =
            bank.tier == Tier::T4 && self.class == HwClass::Nax && !use_i8 && !bank.codec.is_dl1();
        let (dn_elem, (dn_tm, dn_tn, dn_nsg)) = if t4_nax {
            (
                Elem::F16,
                choose_prefill_down_nax_tile(bank.tier, nslots, bank.experts),
            )
        } else {
            (Elem::F32, (tm, tn, nsg))
        };

        // 1. Build expert M-tile table + inverse permutation on GPU (+ indirect grid on NAX).
        let tile_exp = self.scratch(batch, Elem::U32, u64::from(max_tiles))?;
        let tile_off = self.scratch(batch, Elem::U32, u64::from(max_tiles))?;
        let tile_len = self.scratch(batch, Elem::U32, u64::from(max_tiles))?;
        let inv_ord = self.scratch(batch, Elem::U32, ns)?;
        let ind_args = if self.class == HwClass::Nax {
            let ind = self.scratch(batch, Elem::U32, 6)?;
            let plan_pipe = self.pipes.pipe(
                defs::FAM_MOE_TILE_PLAN_IND,
                None,
                defs::moe_tile_plan_ind,
                &[("TM", TemplateValue::Int(tm as i32))],
                &[
                    (Elem::U32, false),
                    (Elem::I32, false),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                &[Elem::U32, Elem::U32, Elem::U32, Elem::U32, Elem::U32],
            )?;
            self.pipes.launch(
                batch,
                defs::FAM_MOE_TILE_PLAN,
                &plan_pipe,
                &[
                    Arg::Buf(sids),
                    Arg::Buf(ord),
                    Arg::scalar_u32(nslots),
                    Arg::scalar_u32(bank.experts),
                    Arg::scalar_u32(max_tiles),
                    Arg::scalar_u32((2 * bank.inter).div_ceil(tn)),
                    Arg::scalar_u32(bank.hidden.div_ceil(dn_tn)),
                ],
                &[&tile_exp, &tile_off, &tile_len, &inv_ord, &ind],
                [256, 1, 1],
                [256, 1, 1],
            )?;
            Some(ind)
        } else {
            let plan_pipe = self.pipes.pipe(
                defs::FAM_MOE_TILE_PLAN,
                None,
                defs::moe_tile_plan,
                &[("TM", TemplateValue::Int(tm as i32))],
                &[
                    (Elem::U32, false),
                    (Elem::I32, false),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                &[Elem::U32, Elem::U32, Elem::U32, Elem::U32],
            )?;
            self.pipes.launch(
                batch,
                defs::FAM_MOE_TILE_PLAN,
                &plan_pipe,
                &[
                    Arg::Buf(sids),
                    Arg::Buf(ord),
                    Arg::scalar_u32(nslots),
                    Arg::scalar_u32(bank.experts),
                    Arg::scalar_u32(max_tiles),
                ],
                &[&tile_exp, &tile_off, &tile_len, &inv_ord],
                [256, 1, 1],
                [256, 1, 1],
            )?;
            None
        };

        // 2. Gather pre-rotated (x_rot, c) into sorted slot order.
        let x_sorted = self.scratch(batch, Elem::F16, ns * h)?;
        let c_sorted = self.scratch(batch, Elem::F32, ns)?;
        let gather_pipe = self.pipes.pipe(
            defs::FAM_MOE_GATHER_ROT,
            None,
            defs::moe_gather_rot,
            &[],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::I32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F16, Elem::F32],
        )?;
        let k8 = bank.hidden / 8;
        self.pipes.launch(
            batch,
            defs::FAM_MOE_GATHER_ROT,
            &gather_pipe,
            &[
                Arg::Buf(rot.x_rot),
                Arg::Buf(rot.c),
                Arg::Buf(ord),
                Arg::scalar_u32(bank.hidden),
                Arg::scalar_u32(topk),
            ],
            &[&x_sorted, &c_sorted],
            [k8, nslots, 1],
            [k8.min(256), 1, 1],
        )?;

        // 3. Sorted gate_up projection + fused mid softcap + rotation.
        let mid_sorted = self.scratch(batch, Elem::F16, ns * inter)?;
        let c_mid_sorted = self.scratch(batch, Elem::F32, ns)?;
        if t4_nax {
            let mid_pre = self.scratch(batch, Elem::F16, ns * inter)?;
            self.t4_moe_prefill_gumid_inner(
                batch,
                &x_sorted,
                &c_sorted,
                &bank.gate_up_w,
                &bank.gate_up_s,
                &bank.down_su,
                &tile_exp,
                &tile_off,
                &tile_len,
                max_tiles,
                tm,
                tn,
                nsg,
                bank.hidden,
                2 * bank.inter,
                gate_cap,
                up_cap,
                ind_args.as_ref().map(|v| (v, 0u64)),
                &mid_pre,
            )?;
            self.hfull_rot_f32(
                batch,
                &mid_pre,
                nslots,
                bank.inter,
                &mid_sorted,
                &c_mid_sorted,
            )?;
        } else {
            let gu_sorted = self.scratch(batch, Elem::F32, ns * 2 * inter)?;
            self.moe_prefill_proj_inner_codec(
                batch,
                bank.tier,
                bank.codec,
                bank.dl1_lut.as_ref(),
                &x_sorted,
                &c_sorted,
                &bank.gate_up_w,
                &bank.gate_up_s,
                sids,
                &tile_exp,
                &tile_off,
                &tile_len,
                nslots,
                max_tiles,
                tm,
                tn,
                nsg,
                bank.hidden,
                2 * bank.inter,
                ind_args.as_ref().map(|v| (v, 0u64)),
                &gu_sorted,
            )?;
            self.mid_softcap_hfull(
                batch,
                &gu_sorted,
                sids,
                &bank.down_su,
                nslots,
                bank.inter,
                gate_cap,
                up_cap,
                &mid_sorted,
                &c_mid_sorted,
            )?;
        }

        // 5. Sorted down projection (`F16` intermediate for T4 NAX, `F32` for T8/SIMD/INT8).
        let dn_sorted = self.scratch(batch, dn_elem, ns * h)?;
        self.moe_prefill_proj_inner_codec(
            batch,
            bank.tier,
            bank.codec,
            bank.dl1_lut.as_ref(),
            &mid_sorted,
            &c_mid_sorted,
            &bank.down_w,
            &bank.down_s,
            sids,
            &tile_exp,
            &tile_off,
            &tile_len,
            nslots,
            max_tiles,
            dn_tm,
            dn_tn,
            dn_nsg,
            bank.inter,
            bank.hidden,
            ind_args.as_ref().map(|v| (v, 12u64)),
            &dn_sorted,
        )?;

        // 6. Fixed-order inverse weighted float4 scatter-reduce to out [rows, hidden].
        let red_pipe = self.pipes.pipe(
            defs::FAM_MOE_SCATTER_REDUCE,
            None,
            defs::moe_scatter_reduce,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (dn_sorted.elem, false),
                (Elem::U32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        let h4 = bank.hidden / 4;
        self.pipes.launch(
            batch,
            defs::FAM_MOE_SCATTER_REDUCE,
            &red_pipe,
            &[
                Arg::Buf(&dn_sorted),
                Arg::Buf(&inv_ord),
                Arg::Buf(weights),
                Arg::scalar_u32(bank.hidden),
                Arg::scalar_u32(topk),
            ],
            &[out],
            [h4, rows, 1],
            [h4.min(256), 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_decode_prerotated(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        out: &View<B>,
    ) -> Result<()> {
        let h = u64::from(bank.hidden);
        let inter = u64::from(bank.inter);
        let topk_u64 = u64::from(topk);

        let mut r0 = 0u32;
        while r0 < rows {
            let chunk = (rows - r0).min(DECODE_CHUNK_ROWS);
            let nslots = chunk * topk;
            let ns = u64::from(nslots);

            let x_c = rot.x_rot.slice(u64::from(r0) * h, u64::from(chunk) * h);
            let c_c = rot.c.slice(u64::from(r0), u64::from(chunk));
            let ids_c = ids.slice(u64::from(r0) * topk_u64, ns);
            let w_c = weights.slice(u64::from(r0) * topk_u64, ns);
            let out_c = out.slice(u64::from(r0) * h, u64::from(chunk) * h);
            let dn_slots = self.scratch(batch, Elem::F32, ns * h)?;

            if chunk == 1 {
                let gu_slots = self.scratch(batch, Elem::F32, ns * 2 * inter)?;
                let mid_rot = self.scratch(batch, Elem::F16, ns * inter)?;
                let c_mid = self.scratch(batch, Elem::F32, ns)?;
                // Zero-planner M=1 fast path: reads ids[bi] directly and compiles ONLY cnt==1
                // math -> minimal registers, zero planner launch, 0-ULP identical to M > 1.
                self.moe_m1_proj_codec(
                    batch,
                    bank.tier,
                    bank.codec,
                    bank.dl1_lut.as_ref(),
                    &x_c,
                    &c_c,
                    &bank.gate_up_w,
                    &bank.gate_up_s,
                    &ids_c,
                    topk,
                    bank.hidden,
                    2 * bank.inter,
                    false,
                    &gu_slots,
                )?;
                self.mid_softcap_hfull(
                    batch,
                    &gu_slots,
                    &ids_c,
                    &bank.down_su,
                    nslots,
                    bank.inter,
                    gate_cap,
                    up_cap,
                    &mid_rot,
                    &c_mid,
                )?;
                self.moe_m1_proj_codec(
                    batch,
                    bank.tier,
                    bank.codec,
                    bank.dl1_lut.as_ref(),
                    &mid_rot,
                    &c_mid,
                    &bank.down_w,
                    &bank.down_s,
                    &ids_c,
                    topk,
                    bank.inter,
                    bank.hidden,
                    true,
                    &dn_slots,
                )?;
            } else {
                let nax_min = if chunk > 16 && self.class == HwClass::Nax {
                    NAX_BUCKET_MIN_ROWS_HR
                } else {
                    0
                };
                self.routed_bucket_chain(
                    batch,
                    bank,
                    RotatedInput {
                        x_rot: &x_c,
                        c: &c_c,
                    },
                    chunk,
                    &ids_c,
                    topk,
                    gate_cap,
                    up_cap,
                    None,
                    nax_min,
                    &dn_slots,
                )?;
            }

            // 5. Fixed-order (k = 0..topk) float4-vectorized weighted reduce to out_c [chunk, hidden].
            let red_pipe = self.pipes.pipe(
                defs::FAM_MOE_REDUCE,
                None,
                defs::moe_reduce,
                &[("OutT", TemplateValue::Type(out.elem))],
                &[
                    (Elem::F32, false),
                    (Elem::F32, false),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                &[out.elem],
            )?;
            let h4 = bank.hidden / 4;
            self.pipes.launch(
                batch,
                defs::FAM_MOE_REDUCE,
                &red_pipe,
                &[
                    Arg::Buf(&dn_slots),
                    Arg::Buf(&w_c),
                    Arg::scalar_u32(bank.hidden),
                    Arg::scalar_u32(topk),
                ],
                &[&out_c],
                [h4, chunk, 1],
                [h4.min(256), 1, 1],
            )?;

            r0 += chunk;
        }
        Ok(())
    }

    /// Fused decode routed MoE chain on pre-rotated `(x_rot, c)` (`1 <= rows <= 16`) with:
    /// - optional pre-planned `buckets` (eliminates `moe_bucket_plan` launch + barrier for `M >= 2`);
    /// - fused static post-MLP `short_conv` + residual add + optional `Mode::Step` pending staging:
    ///   - `rows == 1` (single non-tree slice): fuses `down` + `moe_reduce` + `short_conv(resid)` into
    ///     ONE dispatch (`hrnax_t4/t8_moe_m1_down_reduce_conv`), eliminating `dn_slots`, `m`, and 2 barriers;
    ///   - `rows >= 2` (or tree/multi-slot): runs bucketed `down` followed by per-slice fused
    ///     `hrnax_moe_reduce_conv_resid`, eliminating `m` and 1 barrier per visit.
    ///
    /// Strictly 0-ULP byte-identical across `M = 1, 2, 4, 7, 8, 15, 16`, `VerifyTree`, and multi-slot!
    #[allow(clippy::too_many_arguments)]
    pub fn routed_decode_fused_conv(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        buckets: Option<&DecodeBuckets<'_, B>>,
        slices: &[MoeConvSlice<'_, B>],
    ) -> Result<()> {
        bank.check()?;
        if rows == 0 || rows > DECODE_BUCKET_CAP {
            return Err(KernelError::Shape(format!(
                "routed_decode_fused_conv rows={rows} not in 1..={DECODE_BUCKET_CAP}"
            )));
        }
        if bank.experts > MAX_EXPERTS {
            return Err(KernelError::TooManyExperts(bank.experts));
        }
        if topk == 0 || topk > MAX_TOPK {
            return Err(KernelError::BadTopk(topk));
        }
        let h = u64::from(bank.hidden);
        let inter = u64::from(bank.inter);
        let nslots = rows * topk;
        let ns = u64::from(nslots);
        check_view("x_rot", rot.x_rot, Elem::F16, u64::from(rows) * h)?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;
        check_view("ids", ids, Elem::U32, ns)?;
        check_view("weights", weights, Elem::F32, ns)?;

        if rows == 1 && slices.len() == 1 && slices[0].conv_src.is_none() {
            let gu_slots = self.scratch(batch, Elem::F32, ns * 2 * inter)?;
            let mid_rot = self.scratch(batch, Elem::F16, ns * inter)?;
            let c_mid = self.scratch(batch, Elem::F32, ns)?;
            let sl = &slices[0];
            self.moe_m1_proj_codec(
                batch,
                bank.tier,
                bank.codec,
                bank.dl1_lut.as_ref(),
                rot.x_rot,
                rot.c,
                &bank.gate_up_w,
                &bank.gate_up_s,
                ids,
                topk,
                bank.hidden,
                2 * bank.inter,
                false,
                &gu_slots,
            )?;
            self.mid_softcap_hfull(
                batch,
                &gu_slots,
                ids,
                &bank.down_su,
                nslots,
                bank.inter,
                gate_cap,
                up_cap,
                &mid_rot,
                &c_mid,
            )?;
            self.moe_m1_down_reduce_conv(
                batch,
                bank.tier,
                bank.codec,
                bank.dl1_lut.as_ref(),
                &mid_rot,
                &c_mid,
                &bank.down_w,
                &bank.down_s,
                ids,
                weights,
                sl.tail,
                sl.conv_w,
                sl.resid,
                sl.pending,
                topk,
                bank.inter,
                bank.hidden,
                sl.conv_k,
                sl.conv_div,
                sl.out,
            )?;
            return Ok(());
        }

        let dn_slots = self.scratch(batch, Elem::F32, ns * h)?;
        if rows == 1 {
            let gu_slots = self.scratch(batch, Elem::F32, ns * 2 * inter)?;
            let mid_rot = self.scratch(batch, Elem::F16, ns * inter)?;
            let c_mid = self.scratch(batch, Elem::F32, ns)?;
            self.moe_m1_proj_codec(
                batch,
                bank.tier,
                bank.codec,
                bank.dl1_lut.as_ref(),
                rot.x_rot,
                rot.c,
                &bank.gate_up_w,
                &bank.gate_up_s,
                ids,
                topk,
                bank.hidden,
                2 * bank.inter,
                false,
                &gu_slots,
            )?;
            self.mid_softcap_hfull(
                batch,
                &gu_slots,
                ids,
                &bank.down_su,
                nslots,
                bank.inter,
                gate_cap,
                up_cap,
                &mid_rot,
                &c_mid,
            )?;
            self.moe_m1_proj_codec(
                batch,
                bank.tier,
                bank.codec,
                bank.dl1_lut.as_ref(),
                &mid_rot,
                &c_mid,
                &bank.down_w,
                &bank.down_s,
                ids,
                topk,
                bank.inter,
                bank.hidden,
                true,
                &dn_slots,
            )?;
        } else {
            let nax_min = if rows > 16 && self.class == HwClass::Nax {
                NAX_BUCKET_MIN_ROWS_HR
            } else {
                0
            };
            self.routed_bucket_chain(
                batch, bank, rot, rows, ids, topk, gate_cap, up_cap, buckets, nax_min, &dn_slots,
            )?;
        }

        self.moe_reduce_conv_resid_slices(
            batch,
            &dn_slots,
            weights,
            rows,
            bank.hidden,
            topk,
            slices,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_m1_down_reduce_conv(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        codec: hrnax_format::BaseExpertCodec,
        dl1_lut: Option<&View<B>>,
        x: &View<B>,
        c: &View<B>,
        w: &View<B>,
        s: &View<B>,
        ids: &View<B>,
        weights: &View<B>,
        tail: &View<B>,
        conv_w: &View<B>,
        resid: &View<B>,
        pending: Option<&View<B>>,
        topk: u32,
        k_dim: u32,
        n_dim: u32,
        conv_k: u32,
        conv_div: f32,
        out: &View<B>,
    ) -> Result<()> {
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match tier {
            Tier::T4 => (
                defs::FAM_T4_MOE_M1_DOWN_CONV,
                defs::t4_moe_m1_down_reduce_conv,
            ),
            Tier::T8 => (
                defs::FAM_T8_MOE_M1_DOWN_CONV,
                defs::t8_moe_m1_down_reduce_conv,
            ),
        };
        let stage = pending.is_some();
        let pend_view = pending.unwrap_or(out);
        let sgs: u32 = 4;
        let grid_x = n_dim.div_ceil(sgs * 4) * (sgs * 32);
        if tier == Tier::T4 {
            let dummy_lut = self.scratch(batch, Elem::U8, 4)?;
            let lut = match dl1_lut {
                Some(v) => v,
                None => self.dl1_lut(codec)?.unwrap_or(&dummy_lut),
            };
            let pipe = self.pipes.pipe(
                fam,
                None,
                def_fn,
                &[
                    ("K_DIM", TemplateValue::Int(k_dim as i32)),
                    ("SGS", TemplateValue::Int(sgs as i32)),
                    ("STAGE", TemplateValue::Bool(stage)),
                    ("T4_CODEC", TemplateValue::Int(codec.kernel_id())),
                ],
                &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::F32, false),
                    (Elem::F32, false),
                    (conv_w.elem, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::I32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::F32, true),
                ],
                &[Elem::F32, Elem::F32],
            )?;
            self.pipes.launch(
                batch,
                fam,
                &pipe,
                &[
                    Arg::Buf(x),
                    Arg::Buf(c),
                    Arg::Buf(w),
                    Arg::Buf(s),
                    Arg::Buf(ids),
                    Arg::Buf(weights),
                    Arg::Buf(tail),
                    Arg::Buf(conv_w),
                    Arg::Buf(resid),
                    Arg::Buf(lut),
                    Arg::scalar_i32(n_dim as i32),
                    Arg::scalar_u32(topk),
                    Arg::scalar_u32(conv_k),
                    Arg::scalar_f32(conv_div),
                ],
                &[out, pend_view],
                [grid_x, 1, 1],
                [sgs * 32, 1, 1],
            )?;
        } else {
            let pipe = self.pipes.pipe(
                fam,
                None,
                def_fn,
                &[
                    ("K_DIM", TemplateValue::Int(k_dim as i32)),
                    ("SGS", TemplateValue::Int(sgs as i32)),
                    ("STAGE", TemplateValue::Bool(stage)),
                ],
                &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::F32, false),
                    (Elem::F32, false),
                    (conv_w.elem, false),
                    (Elem::F32, false),
                    (Elem::I32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::F32, true),
                ],
                &[Elem::F32, Elem::F32],
            )?;
            self.pipes.launch(
                batch,
                fam,
                &pipe,
                &[
                    Arg::Buf(x),
                    Arg::Buf(c),
                    Arg::Buf(w),
                    Arg::Buf(s),
                    Arg::Buf(ids),
                    Arg::Buf(weights),
                    Arg::Buf(tail),
                    Arg::Buf(conv_w),
                    Arg::Buf(resid),
                    Arg::scalar_i32(n_dim as i32),
                    Arg::scalar_u32(topk),
                    Arg::scalar_u32(conv_k),
                    Arg::scalar_f32(conv_div),
                ],
                &[out, pend_view],
                [grid_x, 1, 1],
                [sgs * 32, 1, 1],
            )?;
        }
        Ok(())
    }

    /// Fused MoE weighted reduce + static short_conv + residual add across `slices`.
    ///
    /// Uses balanced single-launch `hrnax_moe_reduce_conv_resid_multi` chunks (`<= 8` slices/launch)
    /// whenever `slices.len() >= 2`, `max_slot_rows <= 16`, and all slices in a chunk share contiguous
    /// `resid`/`out` base buffers and the same `conv_w`/`conv_k`/`conv_div`; otherwise falls back
    /// cleanly to per-slice [`Self::moe_reduce_conv_resid`]. Strictly 0-ULP bit-identical.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_reduce_conv_resid_slices(
        &self,
        batch: &mut B::Batch,
        dn: &View<B>,
        weights: &View<B>,
        total_rows: u32,
        hidden: u32,
        topk: u32,
        slices: &[MoeConvSlice<'_, B>],
    ) -> Result<()> {
        if slices.is_empty() {
            return Ok(());
        }
        let h = u64::from(hidden);
        let topk_u64 = u64::from(topk);
        if slices.len() == 1 {
            let sl = &slices[0];
            let ro = u64::from(sl.row_off);
            let s_slots = u64::from(sl.rows) * topk_u64;
            let dn_s = dn.slice(ro * topk_u64 * h, s_slots * h);
            let w_s = weights.slice(ro * topk_u64, s_slots);
            return self.moe_reduce_conv_resid(
                batch,
                &dn_s,
                &w_s,
                sl.tail,
                sl.conv_w,
                sl.resid,
                sl.conv_src,
                sl.pending,
                sl.rows,
                hidden,
                topk,
                sl.conv_k,
                sl.conv_div,
                sl.out,
            );
        }

        let n_chunks = slices.len().div_ceil(MOE_CONV_MULTI_MAX_SLOTS);
        let base = slices.len() / n_chunks;
        let rem = slices.len() % n_chunks;
        let mut start = 0usize;
        for ci in 0..n_chunks {
            let len = base + usize::from(ci < rem);
            let chunk = &slices[start..start + len];
            start += len;
            if self.try_moe_reduce_conv_resid_multi_chunk(
                batch, dn, weights, total_rows, hidden, topk, chunk,
            )? {
                continue;
            }
            for sl in chunk {
                let ro = u64::from(sl.row_off);
                let s_slots = u64::from(sl.rows) * topk_u64;
                let dn_s = dn.slice(ro * topk_u64 * h, s_slots * h);
                let w_s = weights.slice(ro * topk_u64, s_slots);
                self.moe_reduce_conv_resid(
                    batch,
                    &dn_s,
                    &w_s,
                    sl.tail,
                    sl.conv_w,
                    sl.resid,
                    sl.conv_src,
                    sl.pending,
                    sl.rows,
                    hidden,
                    topk,
                    sl.conv_k,
                    sl.conv_div,
                    sl.out,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_moe_reduce_conv_resid_multi_chunk(
        &self,
        batch: &mut B::Batch,
        dn: &View<B>,
        weights: &View<B>,
        total_rows: u32,
        hidden: u32,
        topk: u32,
        chunk: &[MoeConvSlice<'_, B>],
    ) -> Result<bool> {
        if chunk.len() < 2
            || chunk.len() > MOE_CONV_MULTI_MAX_SLOTS
            || hidden == 0
            || topk == 0
            || dn.elem != Elem::F32
            || weights.elem != Elem::F32
        {
            return Ok(false);
        }
        let h = u64::from(hidden);
        let topk_u64 = u64::from(topk);
        let total_slots = u64::from(total_rows) * topk_u64;
        if dn.len != total_slots * h || weights.len != total_slots {
            return Ok(false);
        }

        let conv_k = chunk[0].conv_k;
        if conv_k == 0 {
            return Ok(false);
        }
        let conv_div = chunk[0].conv_div;
        let conv_w = chunk[0].conv_w;
        let conv_w_elem = conv_w.elem;
        let conv_w_len = h * u64::from(conv_k);
        if !conv_w_elem.is_float() || conv_w.len != conv_w_len {
            return Ok(false);
        }
        let Some(conv_w_addr) = self.b.gpu_address(&conv_w.buf) else {
            return Ok(false);
        };
        let conv_w_off = conv_w.offset;

        let tail_min_len = u64::from(conv_k - 1) * h;
        let mut min_row_off = u32::MAX;
        let mut min_idx = 0usize;
        let mut max_row_end = 0u32;
        let mut max_slot_rows = 0u32;
        let mut any_stage = false;
        let mut any_tree = false;
        let mut first_csrc: Option<&View<B>> = None;

        for (i, sl) in chunk.iter().enumerate() {
            if sl.rows == 0 || sl.rows > MOE_CONV_MULTI_MAX_ROWS {
                return Ok(false);
            }
            let Some(end) = sl.row_off.checked_add(sl.rows) else {
                return Ok(false);
            };
            if end > total_rows {
                return Ok(false);
            }
            if sl.conv_k != conv_k || sl.conv_div.to_bits() != conv_div.to_bits() {
                return Ok(false);
            }
            if sl.conv_w.elem != conv_w_elem
                || sl.conv_w.len != conv_w_len
                || sl.conv_w.offset != conv_w_off
                || self.b.gpu_address(&sl.conv_w.buf) != Some(conv_w_addr)
            {
                return Ok(false);
            }
            let sr = u64::from(sl.rows);
            if sl.tail.elem != Elem::F32 || sl.tail.len < tail_min_len {
                return Ok(false);
            }
            if sl.resid.elem != Elem::F32 || sl.resid.len != sr * h {
                return Ok(false);
            }
            if sl.out.elem != Elem::F32 || sl.out.len != sr * h {
                return Ok(false);
            }
            if let Some(p) = sl.pending {
                if p.elem != Elem::F32 || p.len != sr * h {
                    return Ok(false);
                }
                any_stage = true;
            }
            if let Some(cs) = sl.conv_src {
                if cs.elem != Elem::I32 || cs.len < sr * 3 {
                    return Ok(false);
                }
                any_tree = true;
                if first_csrc.is_none() {
                    first_csrc = Some(cs);
                }
            }
            if sl.row_off < min_row_off {
                min_row_off = sl.row_off;
                min_idx = i;
            }
            max_row_end = max_row_end.max(end);
            max_slot_rows = max_slot_rows.max(sl.rows);
        }

        // Require pairwise disjoint row spans across slices so concurrent lanes never race on `out`.
        for i in 0..chunk.len() {
            let (a0, a1) = (chunk[i].row_off, chunk[i].row_off + chunk[i].rows);
            for sl_j in &chunk[i + 1..] {
                let (b0, b1) = (sl_j.row_off, sl_j.row_off + sl_j.rows);
                if a0 < b1 && b0 < a1 {
                    return Ok(false);
                }
            }
        }

        // Verify all slices' `resid` and `out` views point into one contiguous base buffer each at
        // exact `(row_off - min_row_off) * hidden * 4` byte offsets.
        let s_min = &chunk[min_idx];
        let Some(resid_addr) = self.b.gpu_address(&s_min.resid.buf) else {
            return Ok(false);
        };
        let Some(out_addr) = self.b.gpu_address(&s_min.out.buf) else {
            return Ok(false);
        };
        let resid_base_off = s_min.resid.offset;
        let out_base_off = s_min.out.offset;
        let row_bytes = h * 4;
        for sl in chunk {
            let rel = u64::from(sl.row_off - min_row_off);
            let Some(want_resid_off) = resid_base_off.checked_add(rel * row_bytes) else {
                return Ok(false);
            };
            let Some(want_out_off) = out_base_off.checked_add(rel * row_bytes) else {
                return Ok(false);
            };
            if self.b.gpu_address(&sl.resid.buf) != Some(resid_addr)
                || sl.resid.offset != want_resid_off
                || self.b.gpu_address(&sl.out.buf) != Some(out_addr)
                || sl.out.offset != want_out_off
            {
                return Ok(false);
            }
        }

        let span_rows = u64::from(max_row_end - min_row_off);
        let out_span_end = out_base_off + span_rows * row_bytes;
        if any_stage {
            // Ensure active `pending` outputs do not alias `out` or each other.
            for i in 0..chunk.len() {
                let Some(pi) = chunk[i].pending else {
                    continue;
                };
                let Some(ai) = self.b.gpu_address(&pi.buf) else {
                    return Ok(false);
                };
                let (s0, e0) = (pi.offset, pi.offset + pi.bytes());
                if ai == out_addr && s0 < out_span_end && out_base_off < e0 {
                    return Ok(false);
                }
                for sl_j in &chunk[i + 1..] {
                    let Some(pj) = sl_j.pending else {
                        continue;
                    };
                    let Some(aj) = self.b.gpu_address(&pj.buf) else {
                        return Ok(false);
                    };
                    let (s1, e1) = (pj.offset, pj.offset + pj.bytes());
                    if ai == aj && s0 < e1 && s1 < e0 {
                        return Ok(false);
                    }
                }
            }
        }

        let dn_view = dn.slice(
            u64::from(min_row_off) * topk_u64 * h,
            span_rows * topk_u64 * h,
        );
        let w_view = weights.slice(u64::from(min_row_off) * topk_u64, span_rows * topk_u64);
        let resid_view = View {
            buf: s_min.resid.buf.clone(),
            offset: resid_base_off,
            elem: Elem::F32,
            len: span_rows * h,
        };
        let out_view = View {
            buf: s_min.out.buf.clone(),
            offset: out_base_off,
            elem: Elem::F32,
            len: span_rows * h,
        };

        let mut meta = [0u32; 5 + MOE_CONV_MULTI_MAX_SLOTS * 4];
        meta[0] = hidden;
        meta[1] = topk;
        meta[2] = conv_k;
        meta[3] = conv_div.to_bits();
        meta[4] = chunk.len() as u32;
        for (lane, sl) in chunk.iter().enumerate() {
            let mbase = 5 + lane * 4;
            meta[mbase] = sl.row_off - min_row_off;
            meta[mbase + 1] = sl.rows;
            meta[mbase + 2] = u32::from(sl.pending.is_some());
            meta[mbase + 3] = u32::from(sl.conv_src.is_some());
        }
        let meta_view = self.scratch(batch, Elem::U32, meta.len() as u64)?;
        self.b.write(
            &meta_view.buf,
            meta_view.offset,
            &gpu_rt::elem::host::u32_bytes(&meta),
        )?;

        let need_dummy_pend = any_stage
            && (chunk.len() < MOE_CONV_MULTI_MAX_SLOTS
                || chunk.iter().any(|sl| sl.pending.is_none()));
        let dummy_pend = if need_dummy_pend {
            Some(self.scratch(batch, Elem::F32, 4)?)
        } else {
            None
        };

        let mut in_types = Vec::with_capacity(5 + MOE_CONV_MULTI_MAX_SLOTS * 2);
        in_types.extend_from_slice(&[
            (Elem::F32, false),
            (Elem::F32, false),
            (conv_w_elem, false),
            (Elem::F32, false),
            (Elem::U32, false),
        ]);
        for _ in 0..MOE_CONV_MULTI_MAX_SLOTS {
            in_types.push((Elem::F32, false));
        }
        if any_tree {
            for _ in 0..MOE_CONV_MULTI_MAX_SLOTS {
                in_types.push((Elem::I32, false));
            }
        }
        let mut out_types = Vec::with_capacity(1 + MOE_CONV_MULTI_MAX_SLOTS);
        out_types.push(Elem::F32);
        if any_stage {
            for _ in 0..MOE_CONV_MULTI_MAX_SLOTS {
                out_types.push(Elem::F32);
            }
        }
        debug_assert!(
            in_types.len() + out_types.len() <= 30,
            "Metal 31-buffer budget exceeded: {} + {}",
            in_types.len(),
            out_types.len()
        );

        let mut inputs = Vec::with_capacity(in_types.len());
        inputs.push(Arg::Buf(&dn_view));
        inputs.push(Arg::Buf(&w_view));
        inputs.push(Arg::Buf(conv_w));
        inputs.push(Arg::Buf(&resid_view));
        inputs.push(Arg::Buf(&meta_view));
        for i in 0..MOE_CONV_MULTI_MAX_SLOTS {
            let tail_v = chunk.get(i).map_or(chunk[0].tail, |sl| sl.tail);
            inputs.push(Arg::Buf(tail_v));
        }
        if any_tree {
            let fallback_csrc = first_csrc.expect("any_tree implies at least one conv_src");
            for i in 0..MOE_CONV_MULTI_MAX_SLOTS {
                let cs_v = chunk
                    .get(i)
                    .and_then(|sl| sl.conv_src)
                    .unwrap_or(fallback_csrc);
                inputs.push(Arg::Buf(cs_v));
            }
        }

        let mut outputs = Vec::with_capacity(out_types.len());
        outputs.push(&out_view);
        if any_stage {
            for i in 0..MOE_CONV_MULTI_MAX_SLOTS {
                let pend_v = chunk
                    .get(i)
                    .and_then(|sl| sl.pending)
                    .unwrap_or_else(|| dummy_pend.as_ref().expect("dummy_pend allocated"));
                outputs.push(pend_v);
            }
        }

        let max_r = if max_slot_rows <= 4 {
            4u32
        } else if max_slot_rows <= 8 {
            8u32
        } else {
            16u32
        };
        let tag = match (any_stage, any_tree) {
            (false, false) => "s0t0",
            (true, false) => "s1t0",
            (false, true) => "s0t1",
            (true, true) => "s1t1",
        };
        let pipe = self.pipes.pipe(
            defs::FAM_MOE_REDUCE_CONV_RESID_MULTI,
            Some(tag),
            || defs::moe_reduce_conv_resid_multi(any_stage, any_tree),
            &[
                ("MAX_R", TemplateValue::Int(max_r as i32)),
                ("ANY_STAGE", TemplateValue::Bool(any_stage)),
                ("ANY_TREE", TemplateValue::Bool(any_tree)),
            ],
            &in_types,
            &out_types,
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_MOE_REDUCE_CONV_RESID_MULTI,
            &pipe,
            &inputs,
            &outputs,
            [hidden, max_slot_rows, chunk.len() as u32],
            [hidden.min(32), max_slot_rows, 1],
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_reduce_conv_resid(
        &self,
        batch: &mut B::Batch,
        dn: &View<B>,
        weights: &View<B>,
        tail: &View<B>,
        conv_w: &View<B>,
        resid: &View<B>,
        conv_src: Option<&View<B>>,
        pending: Option<&View<B>>,
        rows: u32,
        hidden: u32,
        topk: u32,
        conv_k: u32,
        conv_div: f32,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 || rows > DECODE_BUCKET_CAP {
            return Err(KernelError::Shape(format!(
                "moe_reduce_conv_resid rows={rows} not in 1..={DECODE_BUCKET_CAP}"
            )));
        }
        let max_r = if rows <= 4 {
            4u32
        } else if rows <= 8 {
            8u32
        } else if rows <= 16 {
            16u32
        } else if rows <= 32 {
            32u32
        } else {
            64u32
        };
        let tg_y = rows.min(32);
        let stage = pending.is_some();
        let pend_view = pending.unwrap_or(out);
        let is_tree = conv_src.is_some();
        let cs_view = conv_src.unwrap_or(dn);
        let pipe = self.pipes.pipe(
            defs::FAM_MOE_REDUCE_CONV_RESID,
            None,
            defs::moe_reduce_conv_resid,
            &[
                ("MAX_R", TemplateValue::Int(max_r as i32)),
                ("STAGE", TemplateValue::Bool(stage)),
                ("TREE", TemplateValue::Bool(is_tree)),
            ],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (conv_w.elem, false),
                (Elem::F32, false),
                (cs_view.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[Elem::F32, Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_MOE_REDUCE_CONV_RESID,
            &pipe,
            &[
                Arg::Buf(dn),
                Arg::Buf(weights),
                Arg::Buf(tail),
                Arg::Buf(conv_w),
                Arg::Buf(resid),
                Arg::Buf(cs_view),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(hidden),
                Arg::scalar_u32(topk),
                Arg::scalar_u32(conv_k),
                Arg::scalar_f32(conv_div),
            ],
            &[out, pend_view],
            [hidden, tg_y, 1],
            [hidden.min(32), tg_y, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_m1_proj(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        x: &View<B>,
        c: &View<B>,
        w: &View<B>,
        s: &View<B>,
        ids: &View<B>,
        topk: u32,
        k_dim: u32,
        n_dim: u32,
        in_is_slot: bool,
        out: &View<B>,
    ) -> Result<()> {
        self.moe_m1_proj_codec(
            batch,
            tier,
            hrnax_format::BaseExpertCodec::T4,
            None,
            x,
            c,
            w,
            s,
            ids,
            topk,
            k_dim,
            n_dim,
            in_is_slot,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_m1_proj_codec(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        codec: hrnax_format::BaseExpertCodec,
        dl1_lut: Option<&View<B>>,
        x: &View<B>,
        c: &View<B>,
        w: &View<B>,
        s: &View<B>,
        ids: &View<B>,
        topk: u32,
        k_dim: u32,
        n_dim: u32,
        in_is_slot: bool,
        out: &View<B>,
    ) -> Result<()> {
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match tier {
            Tier::T4 => (defs::FAM_T4_MOE_M1_ROW, defs::t4_moe_m1_row),
            Tier::T8 => (defs::FAM_T8_MOE_M1_ROW, defs::t8_moe_m1_row),
        };
        let grid_x = n_dim.div_ceil(16) * 128;
        if tier == Tier::T4 {
            let dummy_lut = self.scratch(batch, Elem::U8, 4)?;
            let lut = match dl1_lut {
                Some(v) => v,
                None => self.dl1_lut(codec)?.unwrap_or(&dummy_lut),
            };
            let pipe = self.pipes.pipe(
                fam,
                None,
                def_fn,
                &[
                    ("K_DIM", TemplateValue::Int(k_dim as i32)),
                    ("IN_IS_SLOT", TemplateValue::Bool(in_is_slot)),
                    ("T4_CODEC", TemplateValue::Int(codec.kernel_id())),
                ],
                &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::U8, false),
                    (Elem::I32, true),
                ],
                &[Elem::F32],
            )?;
            self.pipes.launch(
                batch,
                fam,
                &pipe,
                &[
                    Arg::Buf(x),
                    Arg::Buf(c),
                    Arg::Buf(w),
                    Arg::Buf(s),
                    Arg::Buf(ids),
                    Arg::Buf(lut),
                    Arg::scalar_i32(n_dim as i32),
                ],
                &[out],
                [grid_x, topk, 1],
                [128, 1, 1],
            )?;
        } else {
            let pipe = self.pipes.pipe(
                fam,
                None,
                def_fn,
                &[
                    ("K_DIM", TemplateValue::Int(k_dim as i32)),
                    ("IN_IS_SLOT", TemplateValue::Bool(in_is_slot)),
                ],
                &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::I32, true),
                ],
                &[Elem::F32],
            )?;
            self.pipes.launch(
                batch,
                fam,
                &pipe,
                &[
                    Arg::Buf(x),
                    Arg::Buf(c),
                    Arg::Buf(w),
                    Arg::Buf(s),
                    Arg::Buf(ids),
                    Arg::scalar_i32(n_dim as i32),
                ],
                &[out],
                [grid_x, topk, 1],
                [128, 1, 1],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_bucket_proj(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        x: &View<B>,
        c: &View<B>,
        w: &View<B>,
        s: &View<B>,
        b_exp: &View<B>,
        b_cnt: &View<B>,
        b_in: &View<B>,
        b_out: &View<B>,
        nslots: u32,
        k_dim: u32,
        n_dim: u32,
        max_cnt: u32,
        out: &View<B>,
    ) -> Result<()> {
        self.moe_bucket_proj_lim(
            batch, tier, x, c, w, s, b_exp, b_cnt, b_in, b_out, nslots, k_dim, n_dim, max_cnt, 0,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_bucket_proj_lim(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        x: &View<B>,
        c: &View<B>,
        w: &View<B>,
        s: &View<B>,
        b_exp: &View<B>,
        b_cnt: &View<B>,
        b_in: &View<B>,
        b_out: &View<B>,
        nslots: u32,
        k_dim: u32,
        n_dim: u32,
        max_cnt: u32,
        nax_min_cnt: u32,
        out: &View<B>,
    ) -> Result<()> {
        self.moe_bucket_proj_lim_ind(
            batch,
            tier,
            x,
            c,
            w,
            s,
            b_exp,
            b_cnt,
            b_in,
            b_out,
            nslots,
            k_dim,
            n_dim,
            max_cnt,
            nax_min_cnt,
            None,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_bucket_proj_lim_ind(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        x: &View<B>,
        c: &View<B>,
        w: &View<B>,
        s: &View<B>,
        b_exp: &View<B>,
        b_cnt: &View<B>,
        b_in: &View<B>,
        b_out: &View<B>,
        nslots: u32,
        k_dim: u32,
        n_dim: u32,
        max_cnt: u32,
        nax_min_cnt: u32,
        indirect: Option<(&View<B>, u64)>,
        out: &View<B>,
    ) -> Result<()> {
        self.moe_bucket_proj_lim_ind_codec(
            batch,
            tier,
            hrnax_format::BaseExpertCodec::T4,
            None,
            x,
            c,
            w,
            s,
            b_exp,
            b_cnt,
            b_in,
            b_out,
            nslots,
            k_dim,
            n_dim,
            max_cnt,
            nax_min_cnt,
            indirect,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_bucket_proj_lim_ind_codec(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        codec: hrnax_format::BaseExpertCodec,
        dl1_lut: Option<&View<B>>,
        x: &View<B>,
        c: &View<B>,
        w: &View<B>,
        s: &View<B>,
        b_exp: &View<B>,
        b_cnt: &View<B>,
        b_in: &View<B>,
        b_out: &View<B>,
        nslots: u32,
        k_dim: u32,
        n_dim: u32,
        max_cnt: u32,
        nax_min_cnt: u32,
        indirect: Option<(&View<B>, u64)>,
        out: &View<B>,
    ) -> Result<()> {
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match tier {
            Tier::T4 => (defs::FAM_T4_MOE_BUCKET_ROW, defs::t4_moe_bucket_row),
            Tier::T8 => (defs::FAM_T8_MOE_BUCKET_ROW, defs::t8_moe_bucket_row),
        };
        if tier == Tier::T4 {
            let dummy_lut = self.scratch(batch, Elem::U8, 4)?;
            let lut = match dl1_lut {
                Some(v) => v,
                None => self.dl1_lut(codec)?.unwrap_or(&dummy_lut),
            };
            let pipe = self.pipes.pipe(
                fam,
                None,
                def_fn,
                &[
                    ("K_DIM", TemplateValue::Int(k_dim as i32)),
                    ("MAX_CNT", TemplateValue::Int(max_cnt as i32)),
                    ("NAX_MIN_CNT", TemplateValue::Int(nax_min_cnt as i32)),
                    ("T4_CODEC", TemplateValue::Int(codec.kernel_id())),
                ],
                &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::U8, false),
                    (Elem::I32, true),
                ],
                &[Elem::F32],
            )?;
            let args = [
                Arg::Buf(x),
                Arg::Buf(c),
                Arg::Buf(w),
                Arg::Buf(s),
                Arg::Buf(b_exp),
                Arg::Buf(b_cnt),
                Arg::Buf(b_in),
                Arg::Buf(b_out),
                Arg::Buf(lut),
                Arg::scalar_i32(n_dim as i32),
            ];
            if let Some((ind_buf, ind_off)) = indirect {
                let ind_view = ind_buf.slice(ind_off / 4, 3);
                self.pipes.launch_indirect(
                    batch,
                    fam,
                    &pipe,
                    &args,
                    &[out],
                    &ind_view,
                    [128, 1, 1],
                )?;
            } else {
                let grid_x = n_dim.div_ceil(16) * 128;
                self.pipes.launch(
                    batch,
                    fam,
                    &pipe,
                    &args,
                    &[out],
                    [grid_x, nslots, 1],
                    [128, 1, 1],
                )?;
            }
        } else {
            let pipe = self.pipes.pipe(
                fam,
                None,
                def_fn,
                &[
                    ("K_DIM", TemplateValue::Int(k_dim as i32)),
                    ("MAX_CNT", TemplateValue::Int(max_cnt as i32)),
                    ("NAX_MIN_CNT", TemplateValue::Int(nax_min_cnt as i32)),
                ],
                &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::I32, true),
                ],
                &[Elem::F32],
            )?;
            let args = [
                Arg::Buf(x),
                Arg::Buf(c),
                Arg::Buf(w),
                Arg::Buf(s),
                Arg::Buf(b_exp),
                Arg::Buf(b_cnt),
                Arg::Buf(b_in),
                Arg::Buf(b_out),
                Arg::scalar_i32(n_dim as i32),
            ];
            if let Some((ind_buf, ind_off)) = indirect {
                let ind_view = ind_buf.slice(ind_off / 4, 3);
                self.pipes.launch_indirect(
                    batch,
                    fam,
                    &pipe,
                    &args,
                    &[out],
                    &ind_view,
                    [128, 1, 1],
                )?;
            } else {
                let grid_x = n_dim.div_ceil(16) * 128;
                self.pipes.launch(
                    batch,
                    fam,
                    &pipe,
                    &args,
                    &[out],
                    [grid_x, nslots, 1],
                    [128, 1, 1],
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_prefill_proj(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        x_sorted: &View<B>,
        c_sorted: &View<B>,
        w: &View<B>,
        s: &View<B>,
        sids: &View<B>,
        tile_exp: &View<B>,
        tile_off: &View<B>,
        tile_len: &View<B>,
        nslots: u32,
        max_tiles: u32,
        tm: u32,
        tn: u32,
        nsg: u32,
        k_dim: u32,
        n_dim: u32,
        out_sorted: &View<B>,
    ) -> Result<()> {
        self.moe_prefill_proj_inner_codec(
            batch,
            tier,
            hrnax_format::BaseExpertCodec::T4,
            None,
            x_sorted,
            c_sorted,
            w,
            s,
            sids,
            tile_exp,
            tile_off,
            tile_len,
            nslots,
            max_tiles,
            tm,
            tn,
            nsg,
            k_dim,
            n_dim,
            None,
            out_sorted,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_prefill_proj_inner_codec(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        codec: hrnax_format::BaseExpertCodec,
        dl1_lut: Option<&View<B>>,
        x_sorted: &View<B>,
        c_sorted: &View<B>,
        w: &View<B>,
        s: &View<B>,
        sids: &View<B>,
        tile_exp: &View<B>,
        tile_off: &View<B>,
        tile_len: &View<B>,
        nslots: u32,
        max_tiles: u32,
        tm: u32,
        tn: u32,
        nsg: u32,
        k_dim: u32,
        n_dim: u32,
        indirect: Option<(&View<B>, u64)>,
        out_sorted: &View<B>,
    ) -> Result<()> {
        match self.class {
            HwClass::Nax if (self.prefill_int8 && nslots >= 64) || codec.is_dl1() => {
                check_out_type(out_sorted.elem)?;
                let (x_i8, _dummy, sx_sorted) =
                    self.rot_f16_to_i8(batch, x_sorted, nslots, k_dim, false)?;
                let dummy_lut = self.scratch(batch, Elem::U8, 4)?;
                let lut = match dl1_lut {
                    Some(v) => v,
                    None => self.dl1_lut(codec)?.unwrap_or(&dummy_lut),
                };
                let t4_codec_id = if tier == Tier::T4 {
                    codec.kernel_id()
                } else {
                    0
                };
                let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match tier {
                    Tier::T4 => (defs::FAM_T4_MOE_PREFILL_I8_NAX, defs::t4_moe_prefill_i8_nax),
                    Tier::T8 => (defs::FAM_T8_MOE_PREFILL_I8_NAX, defs::t8_moe_prefill_i8_nax),
                };
                let tg = nsg * 32;
                let hints = PipelineHints {
                    threadgroup_multiple_of_simd: true,
                    required_threads_per_threadgroup: Some([tg, 1, 1]),
                    max_threads_per_threadgroup: Some(tg),
                    persistent: false,
                };
                let pipe = self.pipes.pipe_with_hints(
                    fam,
                    None,
                    def_fn,
                    &[
                        ("TM", TemplateValue::Int(tm as i32)),
                        ("TN", TemplateValue::Int(tn as i32)),
                        ("NSG", TemplateValue::Int(nsg as i32)),
                        ("T4_CODEC", TemplateValue::Int(t4_codec_id)),
                        ("OutT", TemplateValue::Type(out_sorted.elem)),
                    ],
                    &[
                        (Elem::U8, false),
                        (Elem::F32, false),
                        (Elem::F32, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::U32, false),
                        (Elem::U32, false),
                        (Elem::U32, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    &[out_sorted.elem],
                    hints,
                )?;
                let args = [
                    Arg::Buf(&x_i8),
                    Arg::Buf(&sx_sorted),
                    Arg::Buf(c_sorted),
                    Arg::Buf(w),
                    Arg::Buf(s),
                    Arg::Buf(tile_exp),
                    Arg::Buf(tile_off),
                    Arg::Buf(tile_len),
                    Arg::Buf(lut),
                    Arg::scalar_i32(n_dim as i32),
                    Arg::scalar_i32(k_dim as i32),
                ];
                if let Some((ind_buf, ind_off)) = indirect {
                    let ind_view = ind_buf.slice(ind_off / 4, 3);
                    self.pipes.launch_indirect(
                        batch,
                        fam,
                        &pipe,
                        &args,
                        &[out_sorted],
                        &ind_view,
                        [tg, 1, 1],
                    )?;
                } else {
                    self.pipes.launch(
                        batch,
                        fam,
                        &pipe,
                        &args,
                        &[out_sorted],
                        [max_tiles * tg, n_dim.div_ceil(tn), 1],
                        [tg, 1, 1],
                    )?;
                }
            }
            HwClass::Nax => {
                let mut templates = vec![
                    ("TM", TemplateValue::Int(tm as i32)),
                    ("TN", TemplateValue::Int(tn as i32)),
                    ("NSG", TemplateValue::Int(nsg as i32)),
                ];
                let (fam, def_fn, out_elem): (&'static str, fn() -> gpu_rt::KernelDef, Elem) =
                    match tier {
                        Tier::T4 => {
                            check_out_type(out_sorted.elem)?;
                            templates.push(("OutT", TemplateValue::Type(out_sorted.elem)));
                            (
                                defs::FAM_T4_MOE_PREFILL_NAX,
                                defs::t4_moe_prefill_nax,
                                out_sorted.elem,
                            )
                        }
                        Tier::T8 => {
                            if out_sorted.elem != Elem::F32 {
                                return Err(KernelError::BadOutputType(out_sorted.elem));
                            }
                            (
                                defs::FAM_T8_MOE_PREFILL_NAX,
                                defs::t8_moe_prefill_nax,
                                Elem::F32,
                            )
                        }
                    };
                let tg = nsg * 32;
                let hints = PipelineHints {
                    threadgroup_multiple_of_simd: true,
                    required_threads_per_threadgroup: Some([tg, 1, 1]),
                    max_threads_per_threadgroup: Some(tg),
                    persistent: false,
                };
                let pipe = self.pipes.pipe_with_hints(
                    fam,
                    None,
                    def_fn,
                    &templates,
                    &[
                        (Elem::F16, false),
                        (Elem::F32, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::U32, false),
                        (Elem::U32, false),
                        (Elem::U32, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    &[out_elem],
                    hints,
                )?;
                let n_tiles = n_dim.div_ceil(tn);
                let args = [
                    Arg::Buf(x_sorted),
                    Arg::Buf(c_sorted),
                    Arg::Buf(w),
                    Arg::Buf(s),
                    Arg::Buf(tile_exp),
                    Arg::Buf(tile_off),
                    Arg::Buf(tile_len),
                    Arg::scalar_i32(n_dim as i32),
                    Arg::scalar_i32(k_dim as i32),
                ];
                if let Some((ind_buf, ind_off)) = indirect {
                    let ind_view = ind_buf.slice(ind_off / 4, 3);
                    self.pipes.launch_indirect(
                        batch,
                        fam,
                        &pipe,
                        &args,
                        &[out_sorted],
                        &ind_view,
                        [tg, 1, 1],
                    )?;
                } else {
                    self.pipes.launch(
                        batch,
                        fam,
                        &pipe,
                        &args,
                        &[out_sorted],
                        [max_tiles * tg, n_tiles, 1],
                        [tg, 1, 1],
                    )?;
                }
            }
            HwClass::Simd => {
                if out_sorted.elem != Elem::F32 {
                    return Err(KernelError::BadOutputType(out_sorted.elem));
                }
                let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match tier {
                    Tier::T4 => (defs::FAM_T4_MOE_SORTED_SIMD, defs::t4_moe_sorted_simd),
                    Tier::T8 => (defs::FAM_T8_MOE_SORTED_SIMD, defs::t8_moe_sorted_simd),
                };
                let pipe = self.pipes.pipe(
                    fam,
                    None,
                    def_fn,
                    &[("K_DIM", TemplateValue::Int(k_dim as i32))],
                    &[
                        (Elem::F16, false),
                        (Elem::F32, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::U32, false),
                        (Elem::I32, true),
                    ],
                    &[Elem::F32],
                )?;
                let grid_x = n_dim.div_ceil(16) * 128;
                self.pipes.launch(
                    batch,
                    fam,
                    &pipe,
                    &[
                        Arg::Buf(x_sorted),
                        Arg::Buf(c_sorted),
                        Arg::Buf(w),
                        Arg::Buf(s),
                        Arg::Buf(sids),
                        Arg::scalar_i32(n_dim as i32),
                    ],
                    &[out_sorted],
                    [grid_x, nslots, 1],
                    [128, 1, 1],
                )?;
            }
        }
        Ok(())
    }

    /// 2-stage full-row rotation Q on already-scaled `F32` or `F16` `[rows, k_dim]` input -> `(y F16, c_out F32)`.
    pub fn hfull_rot_f32(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        k_dim: u32,
        y: &View<B>,
        c_out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        if k_dim == 0 || !k_dim.is_multiple_of(128) || k_dim > crate::api::MAX_ROTATION_K {
            return Err(KernelError::Shape(format!(
                "hfull_rot_f32: invalid k_dim={k_dim}"
            )));
        }
        if !matches!(x.elem, Elem::F32 | Elem::F16) {
            return Err(KernelError::BadInputType(x.elem));
        }
        check_view("x", x, x.elem, u64::from(rows) * u64::from(k_dim))?;
        check_view("y", y, Elem::F16, u64::from(rows) * u64::from(k_dim))?;
        check_view("c_out", c_out, Elem::F32, u64::from(rows))?;
        let sgs = k_dim / 128;
        let pipe = self.pipes.pipe(
            defs::FAM_HFULL_ROT_F32,
            None,
            defs::hfull_rot_f32,
            &[
                ("K_DIM", TemplateValue::Int(k_dim as i32)),
                ("NUM_SGS", TemplateValue::Int(sgs as i32)),
                ("InT", TemplateValue::Type(x.elem)),
            ],
            &[(x.elem, false)],
            &[Elem::F16, Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_HFULL_ROT_F32,
            &pipe,
            &[Arg::Buf(x)],
            &[y, c_out],
            [rows * sgs * 32, 1, 1],
            [sgs * 32, 1, 1],
        )?;
        Ok(())
    }

    /// Fused 2-stage full-row Hadamard rotation + block-scaled symmetric INT8 quantization on
    /// pre-scaled `F32` or `F16` `[rows, k_dim]` input -> `(y_i8 U8, sx_out F32, c_out F32)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hfull_rot_to_i8(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        k_dim: u32,
        blk_k: u32,
        y_i8: &View<B>,
        sx_out: &View<B>,
        c_out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        if k_dim == 0 || !k_dim.is_multiple_of(128) || k_dim > crate::api::MAX_ROTATION_K {
            return Err(KernelError::Shape(format!(
                "hfull_rot_to_i8: invalid k_dim={k_dim}"
            )));
        }
        if !matches!(x.elem, Elem::F32 | Elem::F16) {
            return Err(KernelError::BadInputType(x.elem));
        }
        let n_blocks = k_dim.checked_div(blk_k).unwrap_or(1);
        check_view("x", x, x.elem, u64::from(rows) * u64::from(k_dim))?;
        check_view("y_i8", y_i8, Elem::U8, u64::from(rows) * u64::from(k_dim))?;
        check_view(
            "sx_out",
            sx_out,
            Elem::F32,
            u64::from(rows) * u64::from(n_blocks),
        )?;
        check_view("c_out", c_out, Elem::F32, u64::from(rows))?;
        let sgs = k_dim / 128;
        let pipe = self.pipes.pipe(
            defs::FAM_HFULL_ROT_TO_I8,
            None,
            defs::hfull_rot_to_i8,
            &[
                ("K_DIM", TemplateValue::Int(k_dim as i32)),
                ("NUM_SGS", TemplateValue::Int(sgs as i32)),
                ("BLK_K", TemplateValue::Int(blk_k as i32)),
                ("InT", TemplateValue::Type(x.elem)),
            ],
            &[(x.elem, false)],
            &[Elem::U8, Elem::F32, Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_HFULL_ROT_TO_I8,
            &pipe,
            &[Arg::Buf(x)],
            &[y_i8, sx_out, c_out],
            [rows * sgs * 32, 1, 1],
            [sgs * 32, 1, 1],
        )?;
        Ok(())
    }

    /// Register-fused `T4` routed-expert `gate_up` + `softcap_swiglu * down_su` -> `mid_out (F32 or F16)`.
    #[allow(clippy::too_many_arguments)]
    pub fn t4_moe_prefill_gumid(
        &self,
        batch: &mut B::Batch,
        x_sorted: &View<B>,
        c_sorted: &View<B>,
        w: &View<B>,
        s: &View<B>,
        down_su: &View<B>,
        tile_exp: &View<B>,
        tile_off: &View<B>,
        tile_len: &View<B>,
        max_tiles: u32,
        tm: u32,
        tn: u32,
        nsg: u32,
        k_dim: u32,
        n_dim: u32,
        gate_cap: f32,
        up_cap: f32,
        mid_out: &View<B>,
    ) -> Result<()> {
        self.t4_moe_prefill_gumid_inner(
            batch, x_sorted, c_sorted, w, s, down_su, tile_exp, tile_off, tile_len, max_tiles, tm,
            tn, nsg, k_dim, n_dim, gate_cap, up_cap, None, mid_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn t4_moe_prefill_gumid_inner(
        &self,
        batch: &mut B::Batch,
        x_sorted: &View<B>,
        c_sorted: &View<B>,
        w: &View<B>,
        s: &View<B>,
        down_su: &View<B>,
        tile_exp: &View<B>,
        tile_off: &View<B>,
        tile_len: &View<B>,
        max_tiles: u32,
        tm: u32,
        tn: u32,
        nsg: u32,
        k_dim: u32,
        n_dim: u32,
        gate_cap: f32,
        up_cap: f32,
        indirect: Option<(&View<B>, u64)>,
        mid_out: &View<B>,
    ) -> Result<()> {
        if self.class != HwClass::Nax {
            return Err(KernelError::Shape(
                "t4_moe_prefill_gumid requires HwClass::Nax".into(),
            ));
        }
        if !matches!(mid_out.elem, Elem::F32 | Elem::F16) {
            return Err(KernelError::BadOutputType(mid_out.elem));
        }
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let pipe = self.pipes.pipe_with_hints(
            defs::FAM_T4_MOE_PREFILL_GUMID,
            None,
            defs::t4_moe_prefill_gumid,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("MidT", TemplateValue::Type(mid_out.elem)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[mid_out.elem],
            hints,
        )?;
        let n_tiles = n_dim.div_ceil(tn);
        let args = [
            Arg::Buf(x_sorted),
            Arg::Buf(c_sorted),
            Arg::Buf(w),
            Arg::Buf(s),
            Arg::Buf(down_su),
            Arg::Buf(tile_exp),
            Arg::Buf(tile_off),
            Arg::Buf(tile_len),
            Arg::scalar_i32(n_dim as i32),
            Arg::scalar_i32(k_dim as i32),
            Arg::scalar_f32(gate_cap),
            Arg::scalar_f32(up_cap),
        ];
        if let Some((ind_buf, ind_off)) = indirect {
            let ind_view = ind_buf.slice(ind_off / 4, 3);
            self.pipes.launch_indirect(
                batch,
                defs::FAM_T4_MOE_PREFILL_GUMID,
                &pipe,
                &args,
                &[mid_out],
                &ind_view,
                [tg, 1, 1],
            )?;
        } else {
            self.pipes.launch(
                batch,
                defs::FAM_T4_MOE_PREFILL_GUMID,
                &pipe,
                &args,
                &[mid_out],
                [max_tiles * tg, n_tiles, 1],
                [tg, 1, 1],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_hot_plan(
        &self,
        batch: &mut B::Batch,
        b_cnt: &View<B>,
        nslots: u32,
        min_cnt: u32,
    ) -> Result<HotPlan<B>> {
        let max_hot = (nslots / min_cnt).max(1);
        let mh = u64::from(max_hot);
        let hot_bi = self.scratch(batch, Elem::U32, mh)?;
        let hot_off = self.scratch(batch, Elem::U32, mh)?;
        let hot_cnt = self.scratch(batch, Elem::U32, mh)?;
        let pipe = self.pipes.pipe(
            defs::FAM_MOE_HOT_PLAN,
            None,
            defs::moe_hot_plan,
            &[("MIN_CNT", TemplateValue::Int(min_cnt as i32))],
            &[(Elem::U32, false), (Elem::U32, true), (Elem::U32, true)],
            &[Elem::U32, Elem::U32, Elem::U32],
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_MOE_HOT_PLAN,
            &pipe,
            &[
                Arg::Buf(b_cnt),
                Arg::scalar_u32(nslots),
                Arg::scalar_u32(max_hot),
            ],
            &[&hot_bi, &hot_off, &hot_cnt],
            [256, 1, 1],
            [256, 1, 1],
        )?;
        Ok((hot_bi, hot_off, hot_cnt, max_hot))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_hot_gather(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        c: Option<&View<B>>,
        b_in: &View<B>,
        hot_bi: &View<B>,
        hot_off: &View<B>,
        hot_cnt: &View<B>,
        cap: u32,
        k_dim: u32,
        nslots: u32,
        max_hot: u32,
        passes: u32,
        out_elem: Elem,
    ) -> Result<(View<B>, Option<View<B>>)> {
        let has_c = c.is_some();
        let x_hot = self.scratch(
            batch,
            out_elem,
            u64::from(passes) * u64::from(nslots) * u64::from(k_dim),
        )?;
        let c_hot = if has_c {
            Some(self.scratch(batch, Elem::F32, u64::from(nslots))?)
        } else {
            None
        };
        let c_in = c.unwrap_or(hot_cnt);
        let c_out = c_hot.as_ref().unwrap_or(&x_hot);
        let pipe = self.pipes.pipe(
            defs::FAM_MOE_HOT_GATHER,
            None,
            defs::moe_hot_gather,
            &[
                ("CAP", TemplateValue::Int(cap as i32)),
                ("HAS_C", TemplateValue::Bool(has_c)),
                ("PASSES", TemplateValue::Int(passes as i32)),
                ("XT", TemplateValue::Type(x.elem)),
                ("OutT", TemplateValue::Type(out_elem)),
            ],
            &[
                (x.elem, false),
                (c_in.elem, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out_elem, c_out.elem],
        )?;
        let k4 = k_dim / 4;
        self.pipes.launch(
            batch,
            defs::FAM_MOE_HOT_GATHER,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(c_in),
                Arg::Buf(b_in),
                Arg::Buf(hot_bi),
                Arg::Buf(hot_off),
                Arg::Buf(hot_cnt),
                Arg::scalar_u32(k_dim),
                Arg::scalar_u32(nslots),
            ],
            &[&x_hot, c_out],
            [k4, max_hot, 1],
            [k4.min(256), 1, 1],
        )?;
        Ok((x_hot, c_hot))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_bucket_nax(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        x_hot: &View<B>,
        c_hot: &View<B>,
        w: &View<B>,
        s: &View<B>,
        b_exp: &View<B>,
        b_out: &View<B>,
        hot_bi: &View<B>,
        hot_off: &View<B>,
        hot_cnt: &View<B>,
        cap: u32,
        max_hot: u32,
        k_dim: u32,
        n_dim: u32,
        out: &View<B>,
    ) -> Result<()> {
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match tier {
            Tier::T4 => (defs::FAM_T4_MOE_BUCKET_NAX, defs::t4_moe_bucket_nax),
            Tier::T8 => (defs::FAM_T8_MOE_BUCKET_NAX, defs::t8_moe_bucket_nax),
        };
        let tn = 64u32;
        let nsg = 2u32;
        let pipe = self.pipes.pipe(
            fam,
            None,
            def_fn,
            &[
                ("CAP", TemplateValue::Int(cap as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        )?;
        let tg = nsg * 32;
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &[
                Arg::Buf(x_hot),
                Arg::Buf(c_hot),
                Arg::Buf(w),
                Arg::Buf(s),
                Arg::Buf(b_exp),
                Arg::Buf(b_out),
                Arg::Buf(hot_bi),
                Arg::Buf(hot_off),
                Arg::Buf(hot_cnt),
                Arg::scalar_i32(n_dim as i32),
                Arg::scalar_i32(k_dim as i32),
            ],
            &[out],
            [max_hot * tg, n_dim.div_ceil(tn), 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    /// Shared `gate_up -> mid_softcap_hfull -> down` bucketed chain (`2 <= rows <= 64`),
    /// optionally dispatching hot buckets (`cnt >= nax_min_cnt`) via NAX `matmul2d`.
    #[allow(clippy::too_many_arguments)]
    fn routed_bucket_chain(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        ids: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        buckets: Option<&DecodeBuckets<'_, B>>,
        nax_min_cnt: u32,
        dn_slots: &View<B>,
    ) -> Result<()> {
        let inter = u64::from(bank.inter);
        let nslots = rows * topk;
        let ns = u64::from(nslots);

        let planned;
        let ind_owned;
        let (b_exp, b_cnt, b_rows, b_slots, max_cnt, ind_gu, ind_dn) = match buckets {
            Some(bk) => (
                bk.b_exp, bk.b_cnt, bk.b_rows, bk.b_slots, bk.max_cnt, None, None,
            ),
            None => {
                let cap = rows.next_power_of_two().clamp(2, DECODE_BUCKET_CAP);
                let (pl, ind) = self.n0_bucket_plan_indirect(
                    batch,
                    ids,
                    rows,
                    topk,
                    bank.experts,
                    cap,
                    (2 * bank.inter).div_ceil(16),
                    bank.hidden.div_ceil(16),
                )?;
                planned = pl;
                ind_owned = ind;
                (
                    &planned.b_exp,
                    &planned.b_cnt,
                    &planned.b_rows,
                    &planned.b_slots,
                    cap,
                    Some((&ind_owned, 0u64)),
                    Some((&ind_owned, 12u64)),
                )
            }
        };

        let gu_slots = self.scratch(batch, Elem::F32, ns * 2 * inter)?;
        let mid_rot = self.scratch(batch, Elem::F16, ns * inter)?;
        let c_mid = self.scratch(batch, Elem::F32, ns)?;

        let hot = if nax_min_cnt > 0 && self.class == HwClass::Nax && !bank.codec.is_dl1() {
            Some(self.moe_hot_plan(batch, b_cnt, nslots, nax_min_cnt)?)
        } else {
            None
        };
        let eff_min = if hot.is_some() { nax_min_cnt } else { 0 };

        if let Some((ref hot_bi, ref hot_off, ref hot_cnt, max_hot)) = hot {
            let (x_hot_gu, c_hot_gu) = self.moe_hot_gather(
                batch,
                rot.x_rot,
                Some(rot.c),
                b_rows,
                hot_bi,
                hot_off,
                hot_cnt,
                max_cnt,
                bank.hidden,
                nslots,
                max_hot,
                1,
                Elem::F16,
            )?;
            self.moe_bucket_proj_lim_ind(
                batch,
                bank.tier,
                rot.x_rot,
                rot.c,
                &bank.gate_up_w,
                &bank.gate_up_s,
                b_exp,
                b_cnt,
                b_rows,
                b_slots,
                nslots,
                bank.hidden,
                2 * bank.inter,
                max_cnt,
                eff_min,
                ind_gu,
                &gu_slots,
            )?;
            self.moe_bucket_nax(
                batch,
                bank.tier,
                &x_hot_gu,
                c_hot_gu.as_ref().unwrap(),
                &bank.gate_up_w,
                &bank.gate_up_s,
                b_exp,
                b_slots,
                hot_bi,
                hot_off,
                hot_cnt,
                max_cnt,
                max_hot,
                bank.hidden,
                2 * bank.inter,
                &gu_slots,
            )?;
        } else {
            self.moe_bucket_proj_lim_ind_codec(
                batch,
                bank.tier,
                bank.codec,
                bank.dl1_lut.as_ref(),
                rot.x_rot,
                rot.c,
                &bank.gate_up_w,
                &bank.gate_up_s,
                b_exp,
                b_cnt,
                b_rows,
                b_slots,
                nslots,
                bank.hidden,
                2 * bank.inter,
                max_cnt,
                0,
                ind_gu,
                &gu_slots,
            )?;
        }

        self.mid_softcap_hfull(
            batch,
            &gu_slots,
            ids,
            &bank.down_su,
            nslots,
            bank.inter,
            gate_cap,
            up_cap,
            &mid_rot,
            &c_mid,
        )?;

        if let Some((ref hot_bi, ref hot_off, ref hot_cnt, max_hot)) = hot {
            let (x_hot_dn, c_hot_dn) = self.moe_hot_gather(
                batch,
                &mid_rot,
                Some(&c_mid),
                b_slots,
                hot_bi,
                hot_off,
                hot_cnt,
                max_cnt,
                bank.inter,
                nslots,
                max_hot,
                1,
                Elem::F16,
            )?;
            self.moe_bucket_proj_lim_ind(
                batch,
                bank.tier,
                &mid_rot,
                &c_mid,
                &bank.down_w,
                &bank.down_s,
                b_exp,
                b_cnt,
                b_slots,
                b_slots,
                nslots,
                bank.inter,
                bank.hidden,
                max_cnt,
                eff_min,
                ind_dn,
                dn_slots,
            )?;
            self.moe_bucket_nax(
                batch,
                bank.tier,
                &x_hot_dn,
                c_hot_dn.as_ref().unwrap(),
                &bank.down_w,
                &bank.down_s,
                b_exp,
                b_slots,
                hot_bi,
                hot_off,
                hot_cnt,
                max_cnt,
                max_hot,
                bank.inter,
                bank.hidden,
                dn_slots,
            )?;
        } else {
            self.moe_bucket_proj_lim_ind_codec(
                batch,
                bank.tier,
                bank.codec,
                bank.dl1_lut.as_ref(),
                &mid_rot,
                &c_mid,
                &bank.down_w,
                &bank.down_s,
                b_exp,
                b_cnt,
                b_slots,
                b_slots,
                nslots,
                bank.inter,
                bank.hidden,
                max_cnt,
                0,
                ind_dn,
                dn_slots,
            )?;
        }
        Ok(())
    }

    /// Hybrid bucketed SIMD (`cnt < nax_min_cnt`) + hot-bucket NAX (`cnt >= nax_min_cnt`) routed MoE decode.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_decode_hybrid_prerotated(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        nax_min_cnt: u32,
        out: &View<B>,
    ) -> Result<()> {
        check_routed_meta(bank, rows, ids, weights, topk, out)?;
        if rows <= 1 || self.class != HwClass::Nax || nax_min_cnt == 0 {
            return self.routed_prerotated(
                batch,
                bank,
                rot,
                rows,
                ids,
                weights,
                topk,
                gate_cap,
                up_cap,
                Phase::Decode,
                out,
            );
        }
        let h = u64::from(bank.hidden);
        let nslots = rows * topk;
        let dn_slots = self.scratch(batch, Elem::F32, u64::from(nslots) * h)?;
        self.routed_bucket_chain(
            batch,
            bank,
            rot,
            rows,
            ids,
            topk,
            gate_cap,
            up_cap,
            None,
            nax_min_cnt,
            &dn_slots,
        )?;
        let red_pipe = self.pipes.pipe(
            defs::FAM_MOE_REDUCE,
            None,
            defs::moe_reduce,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out.elem],
        )?;
        let h4 = bank.hidden / 4;
        self.pipes.launch(
            batch,
            defs::FAM_MOE_REDUCE,
            &red_pipe,
            &[
                Arg::Buf(&dn_slots),
                Arg::Buf(weights),
                Arg::scalar_u32(bank.hidden),
                Arg::scalar_u32(topk),
            ],
            &[out],
            [h4, rows, 1],
            [h4.min(256), 1, 1],
        )?;
        Ok(())
    }
}
