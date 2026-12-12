//! Clean-room `hrnax-v6` `T6` dense linear and zero-divergence contiguous `SplitT8T6T4` routed MoE
//! dispatchers (`M=1` zero-planner, `M > 1` bucketed verify with strict 0-ULP invariance, and sorted
//! Metal 4 NAX / `HwClass::Simd` prefill).

use gpu_rt::{Arg, Backend, Elem, PipelineHints, TemplateValue, View};

use crate::api::{
    DecodeBuckets, HrnaxKernels, HrnaxRouted, HrnaxSplitExpertBank, HrnaxSplitProj,
    HrnaxT6DenseLinear, HwClass, Phase, RotatedInput, check_float_view, check_out_type, check_view,
};
use crate::defs;
use crate::error::{KernelError, Result};
use crate::routed::{DECODE_BUCKET_CAP, MAX_EXPERTS, MAX_TOPK, sort_slots};

const DECODE_CHUNK_ROWS: u32 = 64;

fn choose_t6_decode_rows_cap(rows: u32) -> u32 {
    match rows {
        1 => 1,
        2 => 2,
        // Cap at 4 rows/TG to avoid FP32 register spills on M=8..16 decode/verify.
        _ => 4,
    }
}

/// Adaptive `(TM, TN, NSG)` tile selection for contiguous `SplitT8T6T4` MoE NAX prefill.
/// Matches `choose_prefill_nax_tile` (`16x64/1`, `32x64/2`, `64x64/4`) while keeping `T6` TG
/// staging (`2 * TN * 64 = 8 KiB`) and direct `T8`/`T4` tiles well-occupied across all M5 Max cores.
pub fn choose_split_prefill_nax_tile(nslots: u32, experts: u32) -> (u32, u32, u32) {
    if nslots <= 8 {
        return (8, 64, 1);
    }
    let mean_rows = nslots / experts.max(1);
    if mean_rows <= 16 {
        (16, 64, 1)
    } else if mean_rows <= 40 {
        (32, 64, 2)
    } else {
        (64, 64, 4)
    }
}

fn check_split_routed_meta<B: Backend>(
    bank: &HrnaxSplitExpertBank<B>,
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
    /// Standalone `T6` dense linear: runs [`HrnaxKernels::hfull_only`] with `lin.su` into scratch,
    /// then [`HrnaxKernels::project_t6_prerotated`].
    pub fn project_t6(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxT6DenseLinear<B>,
        x: &View<B>,
        rows: u32,
        phase: Phase,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        lin.check()?;
        let k = lin.in_features;
        check_float_view("x", x, u64::from(rows) * u64::from(k))?;
        let x_rot = self.scratch(batch, Elem::F16, u64::from(rows) * u64::from(k))?;
        let c = self.scratch(batch, Elem::F32, u64::from(rows))?;
        self.hfull_only(batch, x, &lin.su, rows, k, &x_rot, &c)?;
        self.project_t6_prerotated(
            batch,
            lin,
            RotatedInput {
                x_rot: &x_rot,
                c: &c,
            },
            rows,
            phase,
            out,
        )
    }

    /// Dense `T6` linear `out[m, n] = s[n] * (dot(x_rot[m], q6[n]) + c[m])` using pre-rotated `(x_rot, c)`.
    ///
    /// - `Phase::Decode` (or `HwClass::Simd`): 8-lane coalesced SIMD row kernel with strict 0-ULP
    ///   row invariance (`M=1 == M=8 == M=16`).
    /// - `Phase::Prefill` on `HwClass::Nax`: double-buffered threadgroup `int8_t` unpack + Metal 4
    ///   NAX `matmul2d`.
    pub fn project_t6_prerotated(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxT6DenseLinear<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        phase: Phase,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        lin.check()?;
        let k = lin.in_features;
        let n = lin.out_features;
        check_view(
            "x_rot",
            rot.x_rot,
            Elem::F16,
            u64::from(rows) * u64::from(k),
        )?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;
        check_out_type(out.elem)?;
        check_view("out", out, out.elem, u64::from(rows) * u64::from(n))?;

        if self.class == HwClass::Nax && (phase == Phase::Prefill || rows > 16) {
            self.dense_t6_prefill_nax(batch, lin, rot, rows, out)
        } else {
            self.dense_t6_decode_simd(batch, lin, rot, rows, out)
        }
    }

    fn dense_t6_decode_simd(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxT6DenseLinear<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        let rows_cap = choose_t6_decode_rows_cap(rows);
        let pipe = self.pipes.pipe(
            defs::FAM_T6_DECODE_ROW,
            None,
            defs::t6_decode_row,
            &[
                ("K_DIM", TemplateValue::Int(lin.in_features as i32)),
                ("ROWS", TemplateValue::Int(rows_cap as i32)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
        )?;
        let grid_x = lin.out_features.div_ceil(16) * 128;
        let grid_y = rows.div_ceil(rows_cap);
        self.pipes.launch(
            batch,
            defs::FAM_T6_DECODE_ROW,
            &pipe,
            &[
                Arg::Buf(rot.x_rot),
                Arg::Buf(rot.c),
                Arg::Buf(&lin.w_hi),
                Arg::Buf(&lin.w_lo),
                Arg::Buf(&lin.s),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(lin.out_features as i32),
            ],
            &[out],
            [grid_x, grid_y, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    fn dense_t6_prefill_nax(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxT6DenseLinear<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        if self.prefill_int8 && rows >= 32 && self.b.caps().os_version.0 >= 27 {
            return self.dense_t6_prefill_i8_nax(batch, lin, rot, rows, out);
        }
        let (tm, nsg): (u32, u32) = if rows <= 8 {
            (8, 1)
        } else if rows <= 16 {
            (16, 1)
        } else if rows <= 32 {
            (32, 2)
        } else {
            (64, 4)
        };
        let tn: u32 = 64;
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let pipe = self.pipes.pipe_with_hints(
            defs::FAM_T6_PREFILL_NAX,
            None,
            defs::t6_prefill_nax,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
            hints,
        )?;
        let grid_x = lin.out_features.div_ceil(tn) * tg;
        let grid_y = rows.div_ceil(tm);
        self.pipes.launch(
            batch,
            defs::FAM_T6_PREFILL_NAX,
            &pipe,
            &[
                Arg::Buf(rot.x_rot),
                Arg::Buf(rot.c),
                Arg::Buf(&lin.w_hi),
                Arg::Buf(&lin.w_lo),
                Arg::Buf(&lin.s),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(lin.out_features as i32),
                Arg::scalar_i32(lin.in_features as i32),
            ],
            &[out],
            [grid_x, grid_y, 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    fn dense_t6_prefill_i8_nax(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxT6DenseLinear<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        let (x_i8, x_u8, sx) = self.rot_f16_to_i8(batch, rot.x_rot, rows, lin.in_features, true)?;
        let (tm, nsg): (u32, u32) = if rows <= 32 { (32, 2) } else { (64, 4) };
        let tn: u32 = 64;
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let pipe = self.pipes.pipe_with_hints(
            defs::FAM_T6_PREFILL_I8_NAX,
            None,
            defs::t6_prefill_i8_nax,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
            hints,
        )?;
        let grid_x = lin.out_features.div_ceil(tn) * tg;
        let grid_y = rows.div_ceil(tm);
        self.pipes.launch(
            batch,
            defs::FAM_T6_PREFILL_I8_NAX,
            &pipe,
            &[
                Arg::Buf(&x_i8),
                Arg::Buf(&x_u8),
                Arg::Buf(&sx),
                Arg::Buf(rot.c),
                Arg::Buf(&lin.w_hi),
                Arg::Buf(&lin.w_lo),
                Arg::Buf(&lin.s),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(lin.out_features as i32),
                Arg::scalar_i32(lin.in_features as i32),
            ],
            &[out],
            [grid_x, grid_y, 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    /// Full contiguous `SplitT8T6T4` routed MoE chain:
    /// `hfull_only(x, gate_up_su) -> split gate_up -> mid_softcap_hfull -> split down -> reduce`.
    ///
    /// - `Phase::Decode`: zero host sync, strict 0-ULP row invariance (`M=1 == M=8 == M=16`),
    ///   zero warp divergence across mixed `T8`/`T6`/`T4` tiers.
    /// - `Phase::Prefill`: reads host-written `r.ids` to sort slots and calls
    ///   [`HrnaxKernels::routed_split_prefill_sorted_prerotated`].
    pub fn routed_split(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxSplitExpertBank<B>,
        r: &HrnaxRouted<'_, B>,
        phase: Phase,
    ) -> Result<()> {
        check_split_routed_meta(bank, r.rows, r.ids, r.weights, r.topk, r.out)?;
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
        self.routed_split_prerotated(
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

    /// Contiguous `SplitT8T6T4` routed MoE chain on pre-rotated `(x_rot, c)`.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_split_prerotated(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxSplitExpertBank<B>,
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
        check_split_routed_meta(bank, rows, ids, weights, topk, out)?;
        check_view(
            "x_rot",
            rot.x_rot,
            Elem::F16,
            u64::from(rows) * u64::from(bank.hidden),
        )?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;

        match phase {
            Phase::Decode => self.routed_split_decode_prerotated(
                batch, bank, rot, rows, ids, weights, topk, gate_cap, up_cap, None, out,
            ),
            Phase::Prefill => {
                let nslots = rows * topk;
                let mut raw = vec![0u8; nslots as usize * 4];
                self.b.read(&ids.buf, ids.offset, &mut raw)?;
                let ids_host = gpu_rt::elem::host::bytes_u32(&raw);
                if let Some(&e) = ids_host.iter().find(|&&e| e >= bank.experts) {
                    return Err(KernelError::Shape(format!(
                        "expert id {e} out of bounds for split bank of {} experts",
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
                self.routed_split_prefill_sorted_prerotated(
                    batch, bank, rot, rows, weights, topk, gate_cap, up_cap, &sids, &ord, out,
                )
            }
        }
    }

    /// Decode `SplitT8T6T4` routed MoE producing unreduced per-slot F32 outputs
    /// `dn_slots [rows * topk, hidden]` (`rows <= DECODE_CHUNK_ROWS`), allowing callers to fuse
    /// the weighted `top_k` reduction with shared-expert combine in a single kernel launch.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_split_decode_slots_prerotated(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxSplitExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        ids: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        dn_slots_out: &View<B>,
    ) -> Result<()> {
        bank.check()?;
        if rows == 0 || rows > DECODE_CHUNK_ROWS {
            return Err(KernelError::Shape(format!(
                "routed_split_decode_slots_prerotated requires 1..={DECODE_CHUNK_ROWS} rows, got {rows}"
            )));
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
        check_view("ids", ids, Elem::U32, ns)?;
        check_view("x_rot", rot.x_rot, Elem::F16, u64::from(rows) * h)?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;
        check_view("dn_slots_out", dn_slots_out, Elem::F32, ns * h)?;

        let gu_slots = self.scratch(batch, Elem::F32, ns * 2 * inter)?;
        let mid_rot = self.scratch(batch, Elem::F16, ns * inter)?;
        let c_mid = self.scratch(batch, Elem::F32, ns)?;

        if rows == 1 {
            self.split_moe_m1_proj(
                batch,
                &bank.gate_up,
                rot.x_rot,
                rot.c,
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
            self.split_moe_m1_proj(
                batch,
                &bank.down,
                &mid_rot,
                &c_mid,
                ids,
                topk,
                bank.inter,
                bank.hidden,
                true,
                dn_slots_out,
            )?;
        } else {
            let cap = rows.next_power_of_two().clamp(2, DECODE_BUCKET_CAP);
            let n_tiles_gu = (2 * bank.inter).div_ceil(16);
            let n_tiles_dn = bank.hidden.div_ceil(16);
            let (planned, ind_args) = self.n0_bucket_plan_indirect(
                batch,
                ids,
                rows,
                topk,
                bank.experts,
                cap,
                n_tiles_gu,
                n_tiles_dn,
            )?;
            self.split_moe_bucket_proj(
                batch,
                &bank.gate_up,
                rot.x_rot,
                rot.c,
                &planned.b_exp,
                &planned.b_cnt,
                &planned.b_rows,
                &planned.b_slots,
                nslots,
                bank.hidden,
                2 * bank.inter,
                cap,
                Some((&ind_args, 0)),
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
            self.split_moe_bucket_proj(
                batch,
                &bank.down,
                &mid_rot,
                &c_mid,
                &planned.b_exp,
                &planned.b_cnt,
                &planned.b_slots,
                &planned.b_slots,
                nslots,
                bank.inter,
                bank.hidden,
                cap,
                Some((&ind_args, 12)),
                dn_slots_out,
            )?;
        }
        Ok(())
    }

    /// Decode `SplitT8T6T4` routed MoE with optional pre-planned [`DecodeBuckets`] (for fused router).
    #[allow(clippy::too_many_arguments)]
    pub fn routed_split_decode_with_buckets(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxSplitExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        buckets: Option<&DecodeBuckets<'_, B>>,
        out: &View<B>,
    ) -> Result<()> {
        check_split_routed_meta(bank, rows, ids, weights, topk, out)?;
        check_view(
            "x_rot",
            rot.x_rot,
            Elem::F16,
            u64::from(rows) * u64::from(bank.hidden),
        )?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;
        self.routed_split_decode_prerotated(
            batch, bank, rot, rows, ids, weights, topk, gate_cap, up_cap, buckets, out,
        )
    }

    /// Returns `true` when `routed_split_prefill_sorted_prerotated[_in]` will use the compact
    /// register-fused `gumid` (`F16 mid_pre` + `F16 dn_sorted`) NAX path instead of `F32 gu_sorted`
    /// + `F32 dn_sorted`.
    pub fn split_prefill_uses_gumid(&self, nslots: u32) -> bool {
        self.class == HwClass::Nax
            && (self.prefill_moe_i8().is_enabled() || !(self.prefill_int8 && nslots >= 64))
    }

    /// Caller-owned reusable workspace views for [`HrnaxKernels::routed_split_prefill_sorted_prerotated_in`],
    /// allowing multi-layer prefill loops to reuse one per-layer arena slab across all layers with zero
    /// mid-prefill GPU pipeline drains.
    ///
    /// When [`Self::split_prefill_uses_gumid`] is `true`, `gu_sorted` may be either compact
    /// `Elem::F16 [nslots * inter]` (`mid_pre`) or legacy `Elem::F32 [nslots * 2 * inter]`, and
    /// `dn_sorted` may be `Elem::F16` or `Elem::F32` (`[nslots * hidden]`).
    #[allow(clippy::too_many_arguments)]
    pub fn routed_split_prefill_sorted_prerotated_in(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxSplitExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        sids: &View<B>,
        ord: &View<B>,
        x_sorted: &View<B>,
        gu_sorted: &View<B>,
        mid_sorted: &View<B>,
        dn_sorted: &View<B>,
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
        let use_gumid = self.split_prefill_uses_gumid(nslots);
        check_view("x_rot", rot.x_rot, Elem::F16, u64::from(rows) * h)?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;
        check_view("weights", weights, Elem::F32, ns)?;
        check_view("sids", sids, Elem::U32, ns)?;
        check_view("ord", ord, Elem::I32, ns)?;
        check_view("x_sorted", x_sorted, Elem::F16, ns * h)?;
        if use_gumid && gu_sorted.elem == Elem::F16 {
            check_view("gu_sorted", gu_sorted, Elem::F16, ns * inter)?;
        } else if use_gumid && gu_sorted.elem == Elem::F32 && gu_sorted.len == ns * inter {
            check_view("gu_sorted", gu_sorted, Elem::F32, ns * inter)?;
        } else {
            check_view("gu_sorted", gu_sorted, Elem::F32, ns * 2 * inter)?;
        }
        check_view("mid_sorted", mid_sorted, Elem::F16, ns * inter)?;
        if use_gumid && dn_sorted.elem == Elem::F16 {
            check_view("dn_sorted", dn_sorted, Elem::F16, ns * h)?;
        } else {
            check_view("dn_sorted", dn_sorted, Elem::F32, ns * h)?;
        }
        check_out_type(out.elem)?;
        check_view("out", out, out.elem, u64::from(rows) * h)?;

        let (tm, tn, nsg) = choose_split_prefill_nax_tile(nslots, bank.experts);
        let max_tiles = nslots.min(nslots.div_ceil(tm) + bank.experts);

        // 1. Tile plan + inverse order (+ GPU indirect dispatch triples on NAX).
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
                    Arg::scalar_u32(bank.hidden.div_ceil(tn)),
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

        // 2 & 3. Gather pre-rotated inputs -> gate_up -> mid rotation -> down.
        let c_sorted = self.scratch(batch, Elem::F32, ns)?;
        let c_mid_sorted = self.scratch(batch, Elem::F32, ns)?;
        let moe_i8_mode = self.prefill_moe_i8();
        let use_moe_i8_blk = self.class == HwClass::Nax && moe_i8_mode.is_enabled() && nslots >= 64;

        if use_moe_i8_blk {
            // Tier-2 block-scaled INT8-activation MoE-only NAX prefill with register-fused `gumid`
            // and `F16 dn_sorted` (preserving `F32` when `out.elem == Elem::F32`), aliasing all
            // quantized activation scratch directly inside caller-supplied `dn_sorted`/`x_sorted`/
            // `mid_sorted` for ZERO extra LayerArena / ScratchPool growth across 40L!
            let gu_blk = moe_i8_mode.gate_up_blk(bank.hidden).expect("enabled");
            let n_blk_gu = bank.hidden.checked_div(gu_blk).unwrap_or(1);
            let align256 = |n: u64| (n + 255) & !255;

            // 2a. Quantize unique token rows `[rows, H]` BEFORE gathering (8x less quant work!),
            //     aliasing inside dead `dn_sorted` when it fits.
            let tok_i8_bytes = u64::from(rows) * h;
            let tok_sx_elems = u64::from(rows) * u64::from(n_blk_gu);
            let tok_sx_off = align256(tok_i8_bytes);
            let (x_i8_tok, sx_tok) = if tok_sx_off + tok_sx_elems * 4 <= dn_sorted.bytes() {
                (
                    View {
                        buf: dn_sorted.buf.clone(),
                        offset: dn_sorted.offset,
                        elem: Elem::U8,
                        len: tok_i8_bytes,
                    },
                    View {
                        buf: dn_sorted.buf.clone(),
                        offset: dn_sorted.offset + tok_sx_off,
                        elem: Elem::F32,
                        len: tok_sx_elems,
                    },
                )
            } else {
                // Fallback allocates dedicated scratch if `dn_sorted` is unusually tiny.
                (
                    self.scratch(batch, Elem::U8, tok_i8_bytes)?,
                    self.scratch(batch, Elem::F32, tok_sx_elems)?,
                )
            };
            self.rot_f16_to_i8_blk_into(
                batch,
                rot.x_rot,
                rows,
                bank.hidden,
                gu_blk,
                &x_i8_tok,
                &sx_tok,
            )?;

            // 2b. Gather pre-quantized `(x_i8_tok, sx_tok, rot.c)` in sorted slot order (half DRAM
            //     vs F16 `moe_gather_rot`!), aliasing inside `x_sorted` (`2 * ns * H` bytes).
            let sorted_i8_bytes = ns * h;
            let sorted_sx_elems = ns * u64::from(n_blk_gu);
            let sorted_sx_off = align256(sorted_i8_bytes);
            let (x_i8_sorted, sx_gu_sorted) =
                if sorted_sx_off + sorted_sx_elems * 4 <= x_sorted.bytes() {
                    (
                        View {
                            buf: x_sorted.buf.clone(),
                            offset: x_sorted.offset,
                            elem: Elem::U8,
                            len: sorted_i8_bytes,
                        },
                        View {
                            buf: x_sorted.buf.clone(),
                            offset: x_sorted.offset + sorted_sx_off,
                            elem: Elem::F32,
                            len: sorted_sx_elems,
                        },
                    )
                } else {
                    (
                        View {
                            buf: x_sorted.buf.clone(),
                            offset: x_sorted.offset,
                            elem: Elem::U8,
                            len: sorted_i8_bytes,
                        },
                        self.scratch(batch, Elem::F32, sorted_sx_elems)?,
                    )
                };
            let gather_i8_pipe = self.pipes.pipe(
                defs::FAM_MOE_GATHER_ROT_I8,
                None,
                defs::moe_gather_rot_i8,
                &[],
                &[
                    (Elem::U8, false),
                    (Elem::F32, false),
                    (Elem::F32, false),
                    (Elem::I32, false),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                &[Elem::U8, Elem::F32, Elem::F32],
            )?;
            let k16 = bank.hidden / 16;
            self.pipes.launch(
                batch,
                defs::FAM_MOE_GATHER_ROT_I8,
                &gather_i8_pipe,
                &[
                    Arg::Buf(&x_i8_tok),
                    Arg::Buf(&sx_tok),
                    Arg::Buf(rot.c),
                    Arg::Buf(ord),
                    Arg::scalar_u32(bank.hidden),
                    Arg::scalar_u32(topk),
                    Arg::scalar_u32(n_blk_gu),
                    Arg::scalar_u32(nslots),
                ],
                &[&x_i8_sorted, &sx_gu_sorted, &c_sorted],
                [k16, nslots, 1],
                [k16.min(256), 1, 1],
            )?;

            // 3a. Register-fused block-scaled INT8-act `gate_up` -> `mid_pre` (`F16` or `F32`).
            let mid_pre = if gu_sorted.elem == Elem::F16 {
                gu_sorted.clone()
            } else if out.elem == Elem::F32 {
                View {
                    buf: gu_sorted.buf.clone(),
                    offset: gu_sorted.offset,
                    elem: Elem::F32,
                    len: ns * inter,
                }
            } else {
                View {
                    buf: gu_sorted.buf.clone(),
                    offset: gu_sorted.offset,
                    elem: Elem::F16,
                    len: ns * inter,
                }
            };
            self.split_moe_prefill_i8_blk_gumid_inner(
                batch,
                &bank.gate_up,
                &x_i8_sorted,
                &sx_gu_sorted,
                &c_sorted,
                &bank.down_su,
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
                gu_blk,
                gate_cap,
                up_cap,
                ind_args.as_ref().map(|v| (v, 0u64)),
                &mid_pre,
            )?;

            // 3b & 3c. Mid Hadamard rotation + `down_proj` (either block-scaled INT8-act via fused
            //          `hfull_rot_to_i8`, or exact F16-act when hybrid `*DnF16` is requested).
            if let Some(dn_blk) = moe_i8_mode.down_blk(bank.inter) {
                let n_blk_dn = bank.inter.checked_div(dn_blk).unwrap_or(1);
                let mid_i8_bytes = ns * inter;
                let mid_sx_elems = ns * u64::from(n_blk_dn);
                let mid_sx_off = align256(mid_i8_bytes);
                let (mid_i8_sorted, sx_dn_sorted) =
                    if mid_sx_off + mid_sx_elems * 4 <= mid_sorted.bytes() {
                        (
                            View {
                                buf: mid_sorted.buf.clone(),
                                offset: mid_sorted.offset,
                                elem: Elem::U8,
                                len: mid_i8_bytes,
                            },
                            View {
                                buf: mid_sorted.buf.clone(),
                                offset: mid_sorted.offset + mid_sx_off,
                                elem: Elem::F32,
                                len: mid_sx_elems,
                            },
                        )
                    } else {
                        (
                            View {
                                buf: mid_sorted.buf.clone(),
                                offset: mid_sorted.offset,
                                elem: Elem::U8,
                                len: mid_i8_bytes,
                            },
                            self.scratch(batch, Elem::F32, mid_sx_elems)?,
                        )
                    };
                self.hfull_rot_to_i8(
                    batch,
                    &mid_pre,
                    nslots,
                    bank.inter,
                    dn_blk,
                    &mid_i8_sorted,
                    &sx_dn_sorted,
                    &c_mid_sorted,
                )?;
                self.split_moe_prefill_i8_blk_proj_inner(
                    batch,
                    &bank.down,
                    &mid_i8_sorted,
                    &sx_dn_sorted,
                    &c_mid_sorted,
                    &tile_exp,
                    &tile_off,
                    &tile_len,
                    nslots,
                    max_tiles,
                    tm,
                    tn,
                    nsg,
                    bank.inter,
                    bank.hidden,
                    dn_blk,
                    ind_args.as_ref().map(|v| (v, 12u64)),
                    dn_sorted,
                )?;
            } else {
                self.hfull_rot_f32(
                    batch,
                    &mid_pre,
                    nslots,
                    bank.inter,
                    mid_sorted,
                    &c_mid_sorted,
                )?;
                self.split_moe_prefill_proj_inner(
                    batch,
                    &bank.down,
                    mid_sorted,
                    &c_mid_sorted,
                    &tile_exp,
                    &tile_off,
                    &tile_len,
                    nslots,
                    max_tiles,
                    tm,
                    tn,
                    nsg,
                    bank.inter,
                    bank.hidden,
                    ind_args.as_ref().map(|v| (v, 12u64)),
                    None,
                    true,
                    dn_sorted,
                )?;
            }
        } else {
            // 2. Gather pre-rotated inputs in sorted slot order (default Tier-1 / legacy INT8).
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
                &[x_sorted, &c_sorted],
                [k8, nslots, 1],
                [k8.min(256), 1, 1],
            )?;

            // 3. Sorted split gate_up -> mid rotation -> sorted split down.
            if use_gumid {
                // Register-fused gate_up + softcap SwiGLU + clamp[-65504, 65504] * down_su -> mid_pre,
                // followed by pure Hfull rotation (eliminating F32 gu_sorted R+W and down_su gather!).
                // Preserve full F32 precision whenever `out.elem == Elem::F32`, and use compact F16
                // (`10`-bit mantissa, 8× finer than BF16) for BF16/F16 outputs.
                let mid_pre = if gu_sorted.elem == Elem::F16 {
                    gu_sorted.clone()
                } else if out.elem == Elem::F32 {
                    View {
                        buf: gu_sorted.buf.clone(),
                        offset: gu_sorted.offset,
                        elem: Elem::F32,
                        len: ns * inter,
                    }
                } else {
                    View {
                        buf: gu_sorted.buf.clone(),
                        offset: gu_sorted.offset,
                        elem: Elem::F16,
                        len: ns * inter,
                    }
                };
                self.split_moe_prefill_gumid_inner(
                    batch,
                    &bank.gate_up,
                    x_sorted,
                    &c_sorted,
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
                    mid_sorted,
                    &c_mid_sorted,
                )?;
                self.split_moe_prefill_proj_inner(
                    batch,
                    &bank.down,
                    mid_sorted,
                    &c_mid_sorted,
                    &tile_exp,
                    &tile_off,
                    &tile_len,
                    nslots,
                    max_tiles,
                    tm,
                    tn,
                    nsg,
                    bank.inter,
                    bank.hidden,
                    ind_args.as_ref().map(|v| (v, 12u64)),
                    None,
                    false,
                    dn_sorted,
                )?;
            } else {
                // Zero-alloc aliasing for legacy per-row INT8 activation scratch:
                // - During gate_up (writes gu_sorted), dn_sorted (4*ns*H bytes) is dead -> holds (x_i8, x_u8, sx).
                // - During down (writes dn_sorted), gu_sorted (8*ns*I bytes) is dead -> holds (x_i8, x_u8, sx).
                let gu_i8_alias = (
                    View {
                        buf: dn_sorted.buf.clone(),
                        offset: dn_sorted.offset,
                        elem: Elem::U8,
                        len: ns * h,
                    },
                    View {
                        buf: dn_sorted.buf.clone(),
                        offset: dn_sorted.offset + ns * h,
                        elem: Elem::U8,
                        len: ns * h,
                    },
                    View {
                        buf: dn_sorted.buf.clone(),
                        offset: dn_sorted.offset + 2 * ns * h,
                        elem: Elem::F32,
                        len: ns,
                    },
                );
                self.split_moe_prefill_proj_inner(
                    batch,
                    &bank.gate_up,
                    x_sorted,
                    &c_sorted,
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
                    Some((&gu_i8_alias.0, &gu_i8_alias.1, &gu_i8_alias.2)),
                    false,
                    gu_sorted,
                )?;
                self.mid_softcap_hfull(
                    batch,
                    gu_sorted,
                    sids,
                    &bank.down_su,
                    nslots,
                    bank.inter,
                    gate_cap,
                    up_cap,
                    mid_sorted,
                    &c_mid_sorted,
                )?;
                let dn_i8_alias = (
                    View {
                        buf: gu_sorted.buf.clone(),
                        offset: gu_sorted.offset,
                        elem: Elem::U8,
                        len: ns * inter,
                    },
                    View {
                        buf: gu_sorted.buf.clone(),
                        offset: gu_sorted.offset + ns * inter,
                        elem: Elem::U8,
                        len: ns * inter,
                    },
                    View {
                        buf: gu_sorted.buf.clone(),
                        offset: gu_sorted.offset + 2 * ns * inter,
                        elem: Elem::F32,
                        len: ns,
                    },
                );
                self.split_moe_prefill_proj_inner(
                    batch,
                    &bank.down,
                    mid_sorted,
                    &c_mid_sorted,
                    &tile_exp,
                    &tile_off,
                    &tile_len,
                    nslots,
                    max_tiles,
                    tm,
                    tn,
                    nsg,
                    bank.inter,
                    bank.hidden,
                    ind_args.as_ref().map(|v| (v, 12u64)),
                    Some((&dn_i8_alias.0, &dn_i8_alias.1, &dn_i8_alias.2)),
                    false,
                    dn_sorted,
                )?;
            }
        }

        // 4. Fixed-order weighted scatter-reduce to out [rows, hidden].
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
                Arg::Buf(dn_sorted),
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

    /// Zero-host-sync `SplitT8T6T4` routed MoE prefill on pre-rotated `(x_rot, c)` with GPU-sorted
    /// `(sids, ord)` (`HwClass::Nax` uses single-dispatch mixed `T8`/`T6`/`T4`/`Direct-L1` register-fused
    /// `gumid` + `F16 dn_sorted` NAX `matmul2d`, `HwClass::Simd` uses the SIMD fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn routed_split_prefill_sorted_prerotated(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxSplitExpertBank<B>,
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
        let nslots = rows * topk;
        let ns = u64::from(nslots);
        let h = u64::from(bank.hidden);
        let inter = u64::from(bank.inter);
        let x_sorted = self.scratch(batch, Elem::F16, ns * h)?;
        let use_gumid = self.split_prefill_uses_gumid(nslots);
        let (gu_sorted, dn_sorted) = if use_gumid && out.elem != Elem::F32 {
            (
                self.scratch(batch, Elem::F16, ns * inter)?,
                self.scratch(batch, Elem::F16, ns * h)?,
            )
        } else if use_gumid {
            (
                self.scratch(batch, Elem::F32, ns * inter)?,
                self.scratch(batch, Elem::F32, ns * h)?,
            )
        } else {
            (
                self.scratch(batch, Elem::F32, ns * 2 * inter)?,
                self.scratch(batch, Elem::F32, ns * h)?,
            )
        };
        let mid_sorted = self.scratch(batch, Elem::F16, ns * inter)?;
        self.routed_split_prefill_sorted_prerotated_in(
            batch,
            bank,
            rot,
            rows,
            weights,
            topk,
            gate_cap,
            up_cap,
            sids,
            ord,
            &x_sorted,
            &gu_sorted,
            &mid_sorted,
            &dn_sorted,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_split_decode_prerotated(
        &self,
        batch: &mut B::Batch,
        bank: &HrnaxSplitExpertBank<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        buckets: Option<&DecodeBuckets<'_, B>>,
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

            let gu_slots = self.scratch(batch, Elem::F32, ns * 2 * inter)?;
            let mid_rot = self.scratch(batch, Elem::F16, ns * inter)?;
            let c_mid = self.scratch(batch, Elem::F32, ns)?;
            let dn_slots = self.scratch(batch, Elem::F32, ns * h)?;

            if chunk == 1 {
                self.split_moe_m1_proj(
                    batch,
                    &bank.gate_up,
                    &x_c,
                    &c_c,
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
                self.split_moe_m1_proj(
                    batch,
                    &bank.down,
                    &mid_rot,
                    &c_mid,
                    &ids_c,
                    topk,
                    bank.inter,
                    bank.hidden,
                    true,
                    &dn_slots,
                )?;
            } else {
                let planned;
                let ind_owned;
                let (b_exp, b_cnt, b_rows, b_slots, max_cnt, ind_gu, ind_dn) = match buckets {
                    Some(bk) if r0 == 0 && chunk == rows => (
                        bk.b_exp, bk.b_cnt, bk.b_rows, bk.b_slots, bk.max_cnt, None, None,
                    ),
                    _ => {
                        let cap = chunk.next_power_of_two().clamp(2, DECODE_BUCKET_CAP);
                        let (pl, ind) = self.n0_bucket_plan_indirect(
                            batch,
                            &ids_c,
                            chunk,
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
                self.split_moe_bucket_proj(
                    batch,
                    &bank.gate_up,
                    &x_c,
                    &c_c,
                    b_exp,
                    b_cnt,
                    b_rows,
                    b_slots,
                    nslots,
                    bank.hidden,
                    2 * bank.inter,
                    max_cnt,
                    ind_gu,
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
                self.split_moe_bucket_proj(
                    batch,
                    &bank.down,
                    &mid_rot,
                    &c_mid,
                    b_exp,
                    b_cnt,
                    b_slots,
                    b_slots,
                    nslots,
                    bank.inter,
                    bank.hidden,
                    max_cnt,
                    ind_dn,
                    &dn_slots,
                )?;
            }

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

    /// Low-level `M=1` contiguous `SplitT8T6T4` projection dispatch (used internally and in Gate G0 benches).
    #[allow(clippy::too_many_arguments)]
    pub fn split_moe_m1_proj(
        &self,
        batch: &mut B::Batch,
        proj: &HrnaxSplitProj<B>,
        x: &View<B>,
        c: &View<B>,
        ids: &View<B>,
        topk: u32,
        k_dim: u32,
        n_dim: u32,
        in_is_slot: bool,
        out: &View<B>,
    ) -> Result<()> {
        let dummy = self.scratch(batch, Elem::U8, 4)?;
        let w8 = proj.w_t8.as_ref().unwrap_or(&dummy);
        let w6h = proj.w_t6_hi.as_ref().unwrap_or(&dummy);
        let w6l = proj.w_t6_lo.as_ref().unwrap_or(&dummy);
        let w4 = proj.w_t4.as_ref().unwrap_or(&dummy);
        let w3 = proj.w_t3.as_ref().unwrap_or(&dummy);
        let dl1_lut = self.dl1_lut_decode(proj.t4_codec)?.unwrap_or(&dummy);
        let dl1_lut_t3 = match proj.t3_codec {
            Some(c3) => self.dl1_lut_decode(c3)?.unwrap_or(&dummy),
            None => &dummy,
        };
        let t3_id = proj.t3_codec.map_or(0, |c| c.kernel_id());
        let has_t8 = proj.counts[0] > 0;
        let has_t6 = proj.counts[1] > 0;
        let has_t4 = proj.counts[2] > 0;
        let pipe = self.pipes.pipe(
            defs::FAM_SPLIT_MOE_M1_ROW,
            None,
            defs::split_moe_m1_row,
            &[
                ("K_DIM", TemplateValue::Int(k_dim as i32)),
                ("IN_IS_SLOT", TemplateValue::Bool(in_is_slot)),
                ("HAS_T8", TemplateValue::Bool(has_t8)),
                ("HAS_T6", TemplateValue::Bool(has_t6)),
                ("HAS_T4", TemplateValue::Bool(has_t4)),
                ("T4_CODEC", TemplateValue::Int(proj.t4_codec.kernel_id())),
                ("T3_CODEC", TemplateValue::Int(t3_id)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_SPLIT_MOE_M1_ROW,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(c),
                Arg::Buf(w8),
                Arg::Buf(w6h),
                Arg::Buf(w6l),
                Arg::Buf(w4),
                Arg::Buf(w3),
                Arg::Buf(dl1_lut),
                Arg::Buf(dl1_lut_t3),
                Arg::Buf(&proj.s),
                Arg::Buf(ids),
                Arg::scalar_i32(n_dim as i32),
                Arg::scalar_u32(proj.counts[0]),
                Arg::scalar_u32(proj.counts[1]),
                Arg::scalar_u32(proj.counts[2]),
            ],
            &[out],
            [topk * 128, n_dim.div_ceil(16), 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn split_moe_bucket_proj(
        &self,
        batch: &mut B::Batch,
        proj: &HrnaxSplitProj<B>,
        x: &View<B>,
        c: &View<B>,
        b_exp: &View<B>,
        b_cnt: &View<B>,
        b_in: &View<B>,
        b_out: &View<B>,
        nslots: u32,
        k_dim: u32,
        n_dim: u32,
        max_cnt: u32,
        indirect: Option<(&View<B>, u64)>,
        out: &View<B>,
    ) -> Result<()> {
        let dummy = self.scratch(batch, Elem::U8, 4)?;
        let w8 = proj.w_t8.as_ref().unwrap_or(&dummy);
        let w6h = proj.w_t6_hi.as_ref().unwrap_or(&dummy);
        let w6l = proj.w_t6_lo.as_ref().unwrap_or(&dummy);
        let w4 = proj.w_t4.as_ref().unwrap_or(&dummy);
        let w3 = proj.w_t3.as_ref().unwrap_or(&dummy);
        let dl1_lut = self.dl1_lut_decode(proj.t4_codec)?.unwrap_or(&dummy);
        let dl1_lut_t3 = match proj.t3_codec {
            Some(c3) => self.dl1_lut_decode(c3)?.unwrap_or(&dummy),
            None => &dummy,
        };
        let t3_id = proj.t3_codec.map_or(0, |c| c.kernel_id());
        let has_t8 = proj.counts[0] > 0;
        let has_t6 = proj.counts[1] > 0;
        let has_t4 = proj.counts[2] > 0;
        let pipe = self.pipes.pipe(
            defs::FAM_SPLIT_MOE_BUCKET_ROW,
            None,
            defs::split_moe_bucket_row,
            &[
                ("K_DIM", TemplateValue::Int(k_dim as i32)),
                ("MAX_CNT", TemplateValue::Int(max_cnt as i32)),
                ("HAS_T8", TemplateValue::Bool(has_t8)),
                ("HAS_T6", TemplateValue::Bool(has_t6)),
                ("HAS_T4", TemplateValue::Bool(has_t4)),
                ("T4_CODEC", TemplateValue::Int(proj.t4_codec.kernel_id())),
                ("T3_CODEC", TemplateValue::Int(t3_id)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;
        let args = [
            Arg::Buf(x),
            Arg::Buf(c),
            Arg::Buf(w8),
            Arg::Buf(w6h),
            Arg::Buf(w6l),
            Arg::Buf(w4),
            Arg::Buf(w3),
            Arg::Buf(dl1_lut),
            Arg::Buf(dl1_lut_t3),
            Arg::Buf(&proj.s),
            Arg::Buf(b_exp),
            Arg::Buf(b_cnt),
            Arg::Buf(b_in),
            Arg::Buf(b_out),
            Arg::scalar_i32(n_dim as i32),
            Arg::scalar_u32(proj.counts[0]),
            Arg::scalar_u32(proj.counts[1]),
            Arg::scalar_u32(proj.counts[2]),
        ];
        if let Some((ind_buf, ind_off)) = indirect {
            let ind_view = ind_buf.slice(ind_off / 4, 3);
            self.pipes.launch_indirect(
                batch,
                defs::FAM_SPLIT_MOE_BUCKET_ROW,
                &pipe,
                &args,
                &[out],
                &ind_view,
                [128, 1, 1],
            )?;
        } else {
            self.pipes.launch(
                batch,
                defs::FAM_SPLIT_MOE_BUCKET_ROW,
                &pipe,
                &args,
                &[out],
                [n_dim.div_ceil(16) * 128, nslots, 1],
                [128, 1, 1],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn split_moe_prefill_gumid_inner(
        &self,
        batch: &mut B::Batch,
        proj: &HrnaxSplitProj<B>,
        x_sorted: &View<B>,
        c_sorted: &View<B>,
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
        let dummy = self.scratch(batch, Elem::U8, 4)?;
        let w8 = proj.w_t8.as_ref().unwrap_or(&dummy);
        let w6h = proj.w_t6_hi.as_ref().unwrap_or(&dummy);
        let w6l = proj.w_t6_lo.as_ref().unwrap_or(&dummy);
        let w4 = proj.w_t4.as_ref().unwrap_or(&dummy);
        let w3 = proj.w_t3.as_ref().unwrap_or(&dummy);
        let dl1_lut = self.dl1_lut(proj.t4_codec)?.unwrap_or(&dummy);
        let dl1_lut_t3 = match proj.t3_codec {
            Some(c3) => self.dl1_lut(c3)?.unwrap_or(&dummy),
            None => &dummy,
        };
        let t3_id = proj.t3_codec.map_or(0, |c| c.kernel_id());
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let pipe = self.pipes.pipe_with_hints(
            defs::FAM_SPLIT_MOE_PREFILL_GUMID,
            None,
            defs::split_moe_prefill_gumid,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("T4_CODEC", TemplateValue::Int(proj.t4_codec.kernel_id())),
                ("T3_CODEC", TemplateValue::Int(t3_id)),
                ("MidT", TemplateValue::Type(mid_out.elem)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[mid_out.elem],
            hints,
        )?;
        let args = [
            Arg::Buf(x_sorted),
            Arg::Buf(c_sorted),
            Arg::Buf(w8),
            Arg::Buf(w6h),
            Arg::Buf(w6l),
            Arg::Buf(w4),
            Arg::Buf(w3),
            Arg::Buf(dl1_lut),
            Arg::Buf(dl1_lut_t3),
            Arg::Buf(&proj.s),
            Arg::Buf(down_su),
            Arg::Buf(tile_exp),
            Arg::Buf(tile_off),
            Arg::Buf(tile_len),
            Arg::scalar_i32(n_dim as i32),
            Arg::scalar_i32(k_dim as i32),
            Arg::scalar_u32(proj.counts[0]),
            Arg::scalar_u32(proj.counts[1]),
            Arg::scalar_u32(proj.counts[2]),
            Arg::scalar_f32(gate_cap),
            Arg::scalar_f32(up_cap),
        ];
        if let Some((ind_buf, ind_off)) = indirect {
            let ind_view = ind_buf.slice(ind_off / 4, 3);
            self.pipes.launch_indirect(
                batch,
                defs::FAM_SPLIT_MOE_PREFILL_GUMID,
                &pipe,
                &args,
                &[mid_out],
                &ind_view,
                [tg, 1, 1],
            )?;
        } else {
            self.pipes.launch(
                batch,
                defs::FAM_SPLIT_MOE_PREFILL_GUMID,
                &pipe,
                &args,
                &[mid_out],
                [max_tiles * tg, n_dim.div_ceil(tn), 1],
                [tg, 1, 1],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn split_moe_prefill_i8_blk_gumid_inner(
        &self,
        batch: &mut B::Batch,
        proj: &HrnaxSplitProj<B>,
        x_i8: &View<B>,
        sx_sorted: &View<B>,
        c_sorted: &View<B>,
        down_su: &View<B>,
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
        blk_k: u32,
        gate_cap: f32,
        up_cap: f32,
        indirect: Option<(&View<B>, u64)>,
        mid_out: &View<B>,
    ) -> Result<()> {
        let dummy = self.scratch(batch, Elem::U8, 4)?;
        let w8 = proj.w_t8.as_ref().unwrap_or(&dummy);
        let w6h = proj.w_t6_hi.as_ref().unwrap_or(&dummy);
        let w6l = proj.w_t6_lo.as_ref().unwrap_or(&dummy);
        let w4 = proj.w_t4.as_ref().unwrap_or(&dummy);
        let w3 = proj.w_t3.as_ref().unwrap_or(&dummy);
        let dl1_lut = self.dl1_lut(proj.t4_codec)?.unwrap_or(&dummy);
        let dl1_lut_t3 = match proj.t3_codec {
            Some(c3) => self.dl1_lut(c3)?.unwrap_or(&dummy),
            None => &dummy,
        };
        let t3_id = proj.t3_codec.map_or(0, |c| c.kernel_id());
        let has_t8 = proj.counts[0] > 0;
        let has_t6 = proj.counts[1] > 0;
        let has_t4 = proj.counts[2] > 0;
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let pipe = self.pipes.pipe_with_hints(
            defs::FAM_SPLIT_MOE_PREFILL_I8_BLK_GUMID,
            None,
            defs::split_moe_prefill_i8_blk_gumid,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("BLK_K", TemplateValue::Int(blk_k as i32)),
                ("HAS_T8", TemplateValue::Bool(has_t8)),
                ("HAS_T6", TemplateValue::Bool(has_t6)),
                ("HAS_T4", TemplateValue::Bool(has_t4)),
                ("T4_CODEC", TemplateValue::Int(proj.t4_codec.kernel_id())),
                ("T3_CODEC", TemplateValue::Int(t3_id)),
                ("MidT", TemplateValue::Type(mid_out.elem)),
            ],
            &[
                (Elem::U8, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
                (Elem::U32, true),
            ],
            &[mid_out.elem],
            hints,
        )?;
        let args = [
            Arg::Buf(x_i8),
            Arg::Buf(sx_sorted),
            Arg::Buf(c_sorted),
            Arg::Buf(w8),
            Arg::Buf(w6h),
            Arg::Buf(w6l),
            Arg::Buf(w4),
            Arg::Buf(w3),
            Arg::Buf(dl1_lut),
            Arg::Buf(dl1_lut_t3),
            Arg::Buf(&proj.s),
            Arg::Buf(down_su),
            Arg::Buf(tile_exp),
            Arg::Buf(tile_off),
            Arg::Buf(tile_len),
            Arg::scalar_i32(n_dim as i32),
            Arg::scalar_i32(k_dim as i32),
            Arg::scalar_u32(proj.counts[0]),
            Arg::scalar_u32(proj.counts[1]),
            Arg::scalar_u32(proj.counts[2]),
            Arg::scalar_f32(gate_cap),
            Arg::scalar_f32(up_cap),
            Arg::scalar_u32(nslots),
        ];
        if let Some((ind_buf, ind_off)) = indirect {
            let ind_view = ind_buf.slice(ind_off / 4, 3);
            self.pipes.launch_indirect(
                batch,
                defs::FAM_SPLIT_MOE_PREFILL_I8_BLK_GUMID,
                &pipe,
                &args,
                &[mid_out],
                &ind_view,
                [tg, 1, 1],
            )?;
        } else {
            self.pipes.launch(
                batch,
                defs::FAM_SPLIT_MOE_PREFILL_I8_BLK_GUMID,
                &pipe,
                &args,
                &[mid_out],
                [max_tiles * tg, n_dim.div_ceil(tn), 1],
                [tg, 1, 1],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn split_moe_prefill_i8_blk_proj_inner(
        &self,
        batch: &mut B::Batch,
        proj: &HrnaxSplitProj<B>,
        x_i8: &View<B>,
        sx_sorted: &View<B>,
        c_sorted: &View<B>,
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
        blk_k: u32,
        indirect: Option<(&View<B>, u64)>,
        out_sorted: &View<B>,
    ) -> Result<()> {
        let dummy = self.scratch(batch, Elem::U8, 4)?;
        let w8 = proj.w_t8.as_ref().unwrap_or(&dummy);
        let w6h = proj.w_t6_hi.as_ref().unwrap_or(&dummy);
        let w6l = proj.w_t6_lo.as_ref().unwrap_or(&dummy);
        let w4 = proj.w_t4.as_ref().unwrap_or(&dummy);
        let w3 = proj.w_t3.as_ref().unwrap_or(&dummy);
        let dl1_lut = self.dl1_lut(proj.t4_codec)?.unwrap_or(&dummy);
        let dl1_lut_t3 = match proj.t3_codec {
            Some(c3) => self.dl1_lut(c3)?.unwrap_or(&dummy),
            None => &dummy,
        };
        let t3_id = proj.t3_codec.map_or(0, |c| c.kernel_id());
        let has_t8 = proj.counts[0] > 0;
        let has_t6 = proj.counts[1] > 0;
        let has_t4 = proj.counts[2] > 0;
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let pipe = self.pipes.pipe_with_hints(
            defs::FAM_SPLIT_MOE_PREFILL_I8_BLK_NAX,
            None,
            defs::split_moe_prefill_i8_blk_nax,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("BLK_K", TemplateValue::Int(blk_k as i32)),
                ("HAS_T8", TemplateValue::Bool(has_t8)),
                ("HAS_T6", TemplateValue::Bool(has_t6)),
                ("HAS_T4", TemplateValue::Bool(has_t4)),
                ("T4_CODEC", TemplateValue::Int(proj.t4_codec.kernel_id())),
                ("T3_CODEC", TemplateValue::Int(t3_id)),
                ("OutT", TemplateValue::Type(out_sorted.elem)),
            ],
            &[
                (Elem::U8, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[out_sorted.elem],
            hints,
        )?;
        let args = [
            Arg::Buf(x_i8),
            Arg::Buf(sx_sorted),
            Arg::Buf(c_sorted),
            Arg::Buf(w8),
            Arg::Buf(w6h),
            Arg::Buf(w6l),
            Arg::Buf(w4),
            Arg::Buf(w3),
            Arg::Buf(dl1_lut),
            Arg::Buf(dl1_lut_t3),
            Arg::Buf(&proj.s),
            Arg::Buf(tile_exp),
            Arg::Buf(tile_off),
            Arg::Buf(tile_len),
            Arg::scalar_i32(n_dim as i32),
            Arg::scalar_i32(k_dim as i32),
            Arg::scalar_u32(proj.counts[0]),
            Arg::scalar_u32(proj.counts[1]),
            Arg::scalar_u32(proj.counts[2]),
            Arg::scalar_u32(nslots),
        ];
        if let Some((ind_buf, ind_off)) = indirect {
            let ind_view = ind_buf.slice(ind_off / 4, 3);
            self.pipes.launch_indirect(
                batch,
                defs::FAM_SPLIT_MOE_PREFILL_I8_BLK_NAX,
                &pipe,
                &args,
                &[out_sorted],
                &ind_view,
                [tg, 1, 1],
            )?;
        } else {
            self.pipes.launch(
                batch,
                defs::FAM_SPLIT_MOE_PREFILL_I8_BLK_NAX,
                &pipe,
                &args,
                &[out_sorted],
                [max_tiles * tg, n_dim.div_ceil(tn), 1],
                [tg, 1, 1],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_moe_prefill_proj(
        &self,
        batch: &mut B::Batch,
        proj: &HrnaxSplitProj<B>,
        x_sorted: &View<B>,
        c_sorted: &View<B>,
        tile_exp: &View<B>,
        tile_off: &View<B>,
        tile_len: &View<B>,
        max_tiles: u32,
        tm: u32,
        tn: u32,
        nsg: u32,
        k_dim: u32,
        n_dim: u32,
        out_sorted: &View<B>,
    ) -> Result<()> {
        let nslots = c_sorted.len as u32;
        self.split_moe_prefill_proj_inner(
            batch, proj, x_sorted, c_sorted, tile_exp, tile_off, tile_len, nslots, max_tiles, tm,
            tn, nsg, k_dim, n_dim, None, None, false, out_sorted,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn split_moe_prefill_proj_inner(
        &self,
        batch: &mut B::Batch,
        proj: &HrnaxSplitProj<B>,
        x_sorted: &View<B>,
        c_sorted: &View<B>,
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
        i8_alias: Option<(&View<B>, &View<B>, &View<B>)>,
        force_f16: bool,
        out_sorted: &View<B>,
    ) -> Result<()> {
        let dummy = self.scratch(batch, Elem::U8, 4)?;
        let w8 = proj.w_t8.as_ref().unwrap_or(&dummy);
        let w6h = proj.w_t6_hi.as_ref().unwrap_or(&dummy);
        let w6l = proj.w_t6_lo.as_ref().unwrap_or(&dummy);
        let w4 = proj.w_t4.as_ref().unwrap_or(&dummy);
        let w3 = proj.w_t3.as_ref().unwrap_or(&dummy);
        let dl1_lut_dec = self.dl1_lut_decode(proj.t4_codec)?.unwrap_or(&dummy);
        let dl1_lut_dec_t3 = match proj.t3_codec {
            Some(c3) => self.dl1_lut_decode(c3)?.unwrap_or(&dummy),
            None => &dummy,
        };
        let dl1_lut = self.dl1_lut(proj.t4_codec)?.unwrap_or(&dummy);
        let dl1_lut_t3 = match proj.t3_codec {
            Some(c3) => self.dl1_lut(c3)?.unwrap_or(&dummy),
            None => &dummy,
        };
        let t3_id = proj.t3_codec.map_or(0, |c| c.kernel_id());

        let has_t8 = proj.counts[0] > 0;
        let has_t6 = proj.counts[1] > 0;
        let has_t4 = proj.counts[2] > 0;
        let can_i8 = !force_f16
            && self.prefill_int8
            && self.class == HwClass::Nax
            && nslots >= 64
            && (!has_t6 || self.b.caps().os_version.0 >= 27);

        if can_i8 {
            // Decode-once pays write + read of int8 weights; only amortizes when experts run >= 2 M-tiles.
            let n_experts = proj
                .counts
                .iter()
                .map(|&c| u64::from(c))
                .sum::<u64>()
                .max(1);
            let dl1_decode_once = tm >= 32
                && u64::from(nslots) >= 2 * u64::from(tm) * n_experts
                && (proj.t4_codec.is_dl1() || proj.t3_codec.is_some());
            let w4_deq;
            let w4_eff = if dl1_decode_once && proj.t4_codec.is_dl1() && proj.counts[2] > 0 {
                let n_rows = proj.counts[2] * n_dim;
                w4_deq = self.scratch(batch, Elem::U8, u64::from(n_rows) * u64::from(k_dim))?;
                let pipe_deq = self.pipes.pipe(
                    defs::FAM_DL1_DEQUANT_I8,
                    None,
                    defs::dl1_dequant_i8,
                    &[("T4_CODEC", TemplateValue::Int(proj.t4_codec.kernel_id()))],
                    &[
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    &[Elem::U8],
                )?;
                let gx = (k_dim / 256) * 8;
                let tg_x = gx.min(128);
                let tg_y = (128 / tg_x).clamp(1, n_rows.max(1));
                self.pipes.launch(
                    batch,
                    defs::FAM_DL1_DEQUANT_I8,
                    &pipe_deq,
                    &[
                        Arg::Buf(w4),
                        Arg::Buf(dl1_lut),
                        Arg::scalar_i32(n_rows as i32),
                        Arg::scalar_i32(k_dim as i32),
                    ],
                    &[&w4_deq],
                    [gx, n_rows, 1],
                    [tg_x, tg_y, 1],
                )?;
                &w4_deq
            } else {
                w4
            };
            let w3_deq;
            let w3_eff = if dl1_decode_once && proj.t3_codec.is_some() && proj.counts[3] > 0 {
                let n_rows = proj.counts[3] * n_dim;
                w3_deq = self.scratch(batch, Elem::U8, u64::from(n_rows) * u64::from(k_dim))?;
                let pipe_deq = self.pipes.pipe(
                    defs::FAM_DL1_DEQUANT_I8,
                    None,
                    defs::dl1_dequant_i8,
                    &[("T4_CODEC", TemplateValue::Int(t3_id))],
                    &[
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    &[Elem::U8],
                )?;
                let gx = (k_dim / 256) * 8;
                let tg_x = gx.min(128);
                let tg_y = (128 / tg_x).clamp(1, n_rows.max(1));
                self.pipes.launch(
                    batch,
                    defs::FAM_DL1_DEQUANT_I8,
                    &pipe_deq,
                    &[
                        Arg::Buf(w3),
                        Arg::Buf(dl1_lut_t3),
                        Arg::scalar_i32(n_rows as i32),
                        Arg::scalar_i32(k_dim as i32),
                    ],
                    &[&w3_deq],
                    [gx, n_rows, 1],
                    [tg_x, tg_y, 1],
                )?;
                &w3_deq
            } else {
                w3
            };
            let owned_i8;
            let (x_i8, x_u8, sx_sorted) = if let Some((ai, au, asx)) = i8_alias {
                self.rot_f16_to_i8_into(batch, x_sorted, nslots, k_dim, has_t6, ai, au, asx)?;
                (ai, au, asx)
            } else {
                owned_i8 = self.rot_f16_to_i8(batch, x_sorted, nslots, k_dim, has_t6)?;
                (&owned_i8.0, &owned_i8.1, &owned_i8.2)
            };
            let tg = nsg * 32;
            let hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([tg, 1, 1]),
                max_threads_per_threadgroup: Some(tg),
                persistent: false,
            };
            let pipe = self.pipes.pipe_with_hints(
                defs::FAM_SPLIT_MOE_PREFILL_I8_NAX,
                None,
                defs::split_moe_prefill_i8_nax,
                &[
                    ("TM", TemplateValue::Int(tm as i32)),
                    ("TN", TemplateValue::Int(tn as i32)),
                    ("NSG", TemplateValue::Int(nsg as i32)),
                    ("HAS_T8", TemplateValue::Bool(has_t8)),
                    ("HAS_T6", TemplateValue::Bool(has_t6)),
                    ("HAS_T4", TemplateValue::Bool(has_t4)),
                    ("T4_CODEC", TemplateValue::Int(proj.t4_codec.kernel_id())),
                    ("T3_CODEC", TemplateValue::Int(t3_id)),
                    ("DL1_DECODE_ONCE", TemplateValue::Bool(dl1_decode_once)),
                ],
                &[
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::F32, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                &[Elem::F32],
                hints,
            )?;
            let args = [
                Arg::Buf(x_i8),
                Arg::Buf(x_u8),
                Arg::Buf(sx_sorted),
                Arg::Buf(c_sorted),
                Arg::Buf(w8),
                Arg::Buf(w6h),
                Arg::Buf(w6l),
                Arg::Buf(w4_eff),
                Arg::Buf(w3_eff),
                Arg::Buf(dl1_lut),
                Arg::Buf(dl1_lut_t3),
                Arg::Buf(&proj.s),
                Arg::Buf(tile_exp),
                Arg::Buf(tile_off),
                Arg::Buf(tile_len),
                Arg::scalar_i32(n_dim as i32),
                Arg::scalar_i32(k_dim as i32),
                Arg::scalar_u32(proj.counts[0]),
                Arg::scalar_u32(proj.counts[1]),
                Arg::scalar_u32(proj.counts[2]),
            ];
            if let Some((ind_buf, ind_off)) = indirect {
                let ind_view = ind_buf.slice(ind_off / 4, 3);
                self.pipes.launch_indirect(
                    batch,
                    defs::FAM_SPLIT_MOE_PREFILL_I8_NAX,
                    &pipe,
                    &args,
                    &[out_sorted],
                    &ind_view,
                    [tg, 1, 1],
                )?;
            } else {
                self.pipes.launch(
                    batch,
                    defs::FAM_SPLIT_MOE_PREFILL_I8_NAX,
                    &pipe,
                    &args,
                    &[out_sorted],
                    [max_tiles * tg, n_dim.div_ceil(tn), 1],
                    [tg, 1, 1],
                )?;
            }
            return Ok(());
        }

        if self.class == HwClass::Nax {
            let tg = nsg * 32;
            let hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([tg, 1, 1]),
                max_threads_per_threadgroup: Some(tg),
                persistent: false,
            };
            let pipe = self.pipes.pipe_with_hints(
                defs::FAM_SPLIT_MOE_PREFILL_NAX,
                None,
                defs::split_moe_prefill_nax,
                &[
                    ("TM", TemplateValue::Int(tm as i32)),
                    ("TN", TemplateValue::Int(tn as i32)),
                    ("NSG", TemplateValue::Int(nsg as i32)),
                    ("HAS_T8", TemplateValue::Bool(has_t8)),
                    ("HAS_T6", TemplateValue::Bool(has_t6)),
                    ("HAS_T4", TemplateValue::Bool(has_t4)),
                    ("T4_CODEC", TemplateValue::Int(proj.t4_codec.kernel_id())),
                    ("T3_CODEC", TemplateValue::Int(t3_id)),
                    ("OutT", TemplateValue::Type(out_sorted.elem)),
                ],
                &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                &[out_sorted.elem],
                hints,
            )?;
            let args = [
                Arg::Buf(x_sorted),
                Arg::Buf(c_sorted),
                Arg::Buf(w8),
                Arg::Buf(w6h),
                Arg::Buf(w6l),
                Arg::Buf(w4),
                Arg::Buf(w3),
                Arg::Buf(dl1_lut),
                Arg::Buf(dl1_lut_t3),
                Arg::Buf(&proj.s),
                Arg::Buf(tile_exp),
                Arg::Buf(tile_off),
                Arg::Buf(tile_len),
                Arg::scalar_i32(n_dim as i32),
                Arg::scalar_i32(k_dim as i32),
                Arg::scalar_u32(proj.counts[0]),
                Arg::scalar_u32(proj.counts[1]),
                Arg::scalar_u32(proj.counts[2]),
            ];
            if let Some((ind_buf, ind_off)) = indirect {
                let ind_view = ind_buf.slice(ind_off / 4, 3);
                self.pipes.launch_indirect(
                    batch,
                    defs::FAM_SPLIT_MOE_PREFILL_NAX,
                    &pipe,
                    &args,
                    &[out_sorted],
                    &ind_view,
                    [tg, 1, 1],
                )?;
            } else {
                self.pipes.launch(
                    batch,
                    defs::FAM_SPLIT_MOE_PREFILL_NAX,
                    &pipe,
                    &args,
                    &[out_sorted],
                    [max_tiles * tg, n_dim.div_ceil(tn), 1],
                    [tg, 1, 1],
                )?;
            }
        } else {
            let pipe = self.pipes.pipe(
                defs::FAM_SPLIT_MOE_SORTED_SIMD,
                None,
                defs::split_moe_sorted_simd,
                &[
                    ("K_DIM", TemplateValue::Int(k_dim as i32)),
                    ("T4_CODEC", TemplateValue::Int(proj.t4_codec.kernel_id())),
                    ("T3_CODEC", TemplateValue::Int(t3_id)),
                ],
                &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::I32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                &[Elem::F32],
            )?;
            self.pipes.launch(
                batch,
                defs::FAM_SPLIT_MOE_SORTED_SIMD,
                &pipe,
                &[
                    Arg::Buf(x_sorted),
                    Arg::Buf(c_sorted),
                    Arg::Buf(w8),
                    Arg::Buf(w6h),
                    Arg::Buf(w6l),
                    Arg::Buf(w4),
                    Arg::Buf(w3),
                    Arg::Buf(dl1_lut_dec),
                    Arg::Buf(dl1_lut_dec_t3),
                    Arg::Buf(&proj.s),
                    Arg::Buf(tile_exp),
                    Arg::Buf(tile_off),
                    Arg::Buf(tile_len),
                    Arg::scalar_i32(n_dim as i32),
                    Arg::scalar_u32(proj.counts[0]),
                    Arg::scalar_u32(proj.counts[1]),
                    Arg::scalar_u32(proj.counts[2]),
                ],
                &[out_sorted],
                [n_dim.div_ceil(16) * 128, max_tiles, 1],
                [128, 1, 1],
            )?;
        }
        Ok(())
    }
}
