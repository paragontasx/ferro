//! Fused full-row orthogonal rotation kernels: `rms_hfull`, `hfull_only`, and `mid_softcap_hfull`.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::api::{HfullGroup, HrnaxKernels, check_float_view, check_k_128, check_view};
use crate::defs;
use crate::error::{KernelError, Result};

impl<B: Backend> HrnaxKernels<B> {
    /// Fused `RMSNorm(x, w, eps) -> (* su_inv) -> Q(H_128 -> P -> H_128)` writing `F16`
    /// `x_rot_out [rows, k]` and `F32` mid-riser row scalar `c_out [rows]`.
    ///
    /// Strict 0-ULP row invariance across arbitrary `rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_hfull(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        norm_w: &View<B>,
        su_inv: &View<B>,
        eps: f32,
        rows: u32,
        k: u32,
        x_rot_out: &View<B>,
        c_out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        check_k_128("k", k)?;
        let n_el = u64::from(rows) * u64::from(k);
        let in_elem = check_float_view("x", x, n_el)?;
        let w_elem = check_float_view("norm_w", norm_w, u64::from(k))?;
        check_view("su_inv", su_inv, Elem::F16, u64::from(k))?;
        check_view("x_rot_out", x_rot_out, Elem::F16, n_el)?;
        check_view("c_out", c_out, Elem::F32, u64::from(rows))?;

        let num_sgs = k / 128;
        let pipe = self.pipes.pipe(
            defs::FAM_RMS_HFULL,
            None,
            defs::rms_hfull,
            &[
                ("K_DIM", TemplateValue::Int(k as i32)),
                ("NUM_SGS", TemplateValue::Int(num_sgs as i32)),
            ],
            &[
                (in_elem, false),
                (w_elem, false),
                (Elem::F16, false),
                (Elem::F32, true),
            ],
            &[Elem::F16, Elem::F32],
        )?;
        let tg = num_sgs * 32;
        self.pipes.launch(
            batch,
            defs::FAM_RMS_HFULL,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(norm_w),
                Arg::Buf(su_inv),
                Arg::scalar_f32(eps),
            ],
            &[x_rot_out, c_out],
            [rows * tg, 1, 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    /// Fused `(* su_inv) -> Q(H_128 -> P -> H_128)` without RMSNorm, writing `F16`
    /// `x_rot_out [rows, k]` and `F32` `c_out [rows]`.
    ///
    /// Strict 0-ULP row invariance across arbitrary `rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn hfull_only(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        su_inv: &View<B>,
        rows: u32,
        k: u32,
        x_rot_out: &View<B>,
        c_out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        check_k_128("k", k)?;
        let n_el = u64::from(rows) * u64::from(k);
        let in_elem = check_float_view("x", x, n_el)?;
        check_view("su_inv", su_inv, Elem::F16, u64::from(k))?;
        check_view("x_rot_out", x_rot_out, Elem::F16, n_el)?;
        check_view("c_out", c_out, Elem::F32, u64::from(rows))?;

        let num_sgs = k / 128;
        let pipe = self.pipes.pipe(
            defs::FAM_HFULL_ONLY,
            None,
            defs::hfull_only,
            &[
                ("K_DIM", TemplateValue::Int(k as i32)),
                ("NUM_SGS", TemplateValue::Int(num_sgs as i32)),
            ],
            &[(in_elem, false), (Elem::F16, false)],
            &[Elem::F16, Elem::F32],
        )?;
        let tg = num_sgs * 32;
        self.pipes.launch(
            batch,
            defs::FAM_HFULL_ONLY,
            &pipe,
            &[Arg::Buf(x), Arg::Buf(su_inv)],
            &[x_rot_out, c_out],
            [rows * tg, 1, 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    /// Batched `(* su_inv) -> Q(H_128 -> P -> H_128)` for multiple groups sharing `(rows, k, x.elem)`
    /// in one Metal dispatch (`2..=3` groups per launch via `grid.y`), strictly 0-ULP byte-identical
    /// to calling [`HrnaxKernels::hfull_only`] separately per group.
    pub fn hfull_only_batch(
        &self,
        batch: &mut B::Batch,
        groups: &[HfullGroup<'_, B>],
        rows: u32,
        k: u32,
    ) -> Result<()> {
        if groups.is_empty() {
            return Ok(());
        }
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        check_k_128("k", k)?;
        let n_el = u64::from(rows) * u64::from(k);
        let first_in = check_float_view("x", groups[0].x, n_el)?;
        let mut same_in_elem = true;
        for g in groups {
            let elem = check_float_view("x", g.x, n_el)?;
            if elem != first_in {
                same_in_elem = false;
            }
            check_view("su_inv", g.su_inv, Elem::F16, u64::from(k))?;
            check_view("x_rot_out", g.x_rot_out, Elem::F16, n_el)?;
            check_view("c_out", g.c_out, Elem::F32, u64::from(rows))?;
        }
        if !same_in_elem {
            for g in groups {
                self.hfull_only(batch, g.x, g.su_inv, rows, k, g.x_rot_out, g.c_out)?;
            }
            return Ok(());
        }

        let num_sgs = k / 128;
        let tg = num_sgs * 32;
        for chunk in groups.chunks(3) {
            if chunk.len() == 1 {
                let g = chunk[0];
                self.hfull_only(batch, g.x, g.su_inv, rows, k, g.x_rot_out, g.c_out)?;
                continue;
            }
            let cnt = chunk.len();
            let tag = match cnt {
                2 => Some("g2"),
                3 => Some("g3"),
                _ => unreachable!(),
            };
            let mut ins = Vec::with_capacity(cnt * 2);
            let mut outs = Vec::with_capacity(cnt * 2);
            let mut args = Vec::with_capacity(cnt * 2);
            let mut out_views = Vec::with_capacity(cnt * 2);
            for g in chunk {
                ins.push((first_in, false));
                ins.push((Elem::F16, false));
                outs.push(Elem::F16);
                outs.push(Elem::F32);
                args.push(Arg::Buf(g.x));
                args.push(Arg::Buf(g.su_inv));
                out_views.push(g.x_rot_out);
                out_views.push(g.c_out);
            }
            let pipe = self.pipes.pipe(
                defs::FAM_HFULL_ONLY_MULTI,
                tag,
                || defs::hfull_only_multi(cnt),
                &[
                    ("K_DIM", TemplateValue::Int(k as i32)),
                    ("NUM_SGS", TemplateValue::Int(num_sgs as i32)),
                    ("InT", TemplateValue::Type(first_in)),
                ],
                &ins,
                &outs,
            )?;
            self.pipes.launch(
                batch,
                defs::FAM_HFULL_ONLY_MULTI,
                &pipe,
                &args,
                &out_views,
                [rows * tg, cnt as u32, 1],
                [tg, 1, 1],
            )?;
        }
        Ok(())
    }

    /// Fused MoE mid activation + per-expert `down_su` + full-row rotation `Q`:
    /// reads interleaved `gu [slots, 2 * inter]` (`F32`, even = gate, odd = up), `slot_experts [slots]` (`U32`),
    /// and `down_su [E, inter]` (`F16`), writing `mid_rot_out [slots, inter]` (`F16`) and `c_mid_out [slots]` (`F32`).
    ///
    /// Pass `gate_cap <= 0.0` / `up_cap <= 0.0` to disable soft-capping (plain SwiGLU).
    /// Strict 0-ULP slot invariance across arbitrary `slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn mid_softcap_hfull(
        &self,
        batch: &mut B::Batch,
        gu: &View<B>,
        slot_experts: &View<B>,
        down_su: &View<B>,
        slots: u32,
        inter: u32,
        gate_cap: f32,
        up_cap: f32,
        mid_rot_out: &View<B>,
        c_mid_out: &View<B>,
    ) -> Result<()> {
        if slots == 0 {
            return Err(KernelError::NoRows);
        }
        check_k_128("inter", inter)?;
        let ns = u64::from(slots);
        let i_u64 = u64::from(inter);
        check_view("gu", gu, Elem::F32, ns * 2 * i_u64)?;
        check_view("slot_experts", slot_experts, Elem::U32, ns)?;
        if down_su.elem != Elem::F16 || down_su.len == 0 || !down_su.len.is_multiple_of(i_u64) {
            return Err(KernelError::ViewMismatch {
                what: "down_su",
                detail: format!(
                    "{} x {:?}, want [E * {inter}] x F16",
                    down_su.len, down_su.elem
                ),
            });
        }
        check_view("mid_rot_out", mid_rot_out, Elem::F16, ns * i_u64)?;
        check_view("c_mid_out", c_mid_out, Elem::F32, ns)?;

        let num_sgs = inter / 128;
        let pipe = self.pipes.pipe(
            defs::FAM_MID_SOFTCAP_HFULL,
            None,
            defs::mid_softcap_hfull,
            &[
                ("K_DIM", TemplateValue::Int(inter as i32)),
                ("NUM_SGS", TemplateValue::Int(num_sgs as i32)),
            ],
            &[
                (Elem::F32, false),
                (Elem::U32, false),
                (Elem::F16, false),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[Elem::F16, Elem::F32],
        )?;
        let tg = num_sgs * 32;
        self.pipes.launch(
            batch,
            defs::FAM_MID_SOFTCAP_HFULL,
            &pipe,
            &[
                Arg::Buf(gu),
                Arg::Buf(slot_experts),
                Arg::Buf(down_su),
                Arg::scalar_f32(gate_cap),
                Arg::scalar_f32(up_cap),
            ],
            &[mid_rot_out, c_mid_out],
            [slots * tg, 1, 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }
}
