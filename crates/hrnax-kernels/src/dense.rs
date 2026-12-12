//! Dense `T8` and `T4` linear projections (`project` and `project_prerotated`), supporting
//! strict 0-ULP decode/verify and Metal 4 NAX prefill (with automatic `HwClass::Simd` fallback).

use gpu_rt::{Arg, Backend, Elem, PipelineHints, TemplateValue, View};
use hrnax_format::Tier;

use crate::api::{
    HrnaxDenseLinear, HrnaxKernels, HrnaxZipfHead, HwClass, Phase, RotatedInput, WaveProj,
    check_float_view, check_out_type, check_view,
};
use crate::defs;
use crate::error::{KernelError, Result};

fn choose_decode_rows_cap(rows: u32) -> u32 {
    match rows {
        1 => 1,
        2 => 2,
        3..=4 => 4,
        // Cap at 8 rows/TG to avoid ROWS=16 register spills on M=9..=16 tree verify.
        _ => 8,
    }
}

impl<B: Backend> HrnaxKernels<B> {
    /// Dense linear `out[m, n] = s[n] * (dot(x_rot[m], q[n]) + c[m])` using pre-computed
    /// `(x_rot, c)` from [`HrnaxKernels::rms_hfull`] or [`HrnaxKernels::hfull_only`].
    ///
    /// - `Phase::Decode`: uses 8-lane coalesced SIMD row kernel with strict 0-ULP row invariance
    ///   (`M=1 == M=8 == M=16`) for both `T8` and `T4`.
    /// - `Phase::Prefill` on `HwClass::Nax`: uses 0-break Metal 4 NAX `matmul2d` (`TM=8` for `M<=8`,
    ///   `TM=64` for `M>8`, `TN=64`).
    /// - `Phase::Prefill` on `HwClass::Simd`: routes cleanly to the SIMD row kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn project_prerotated(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxDenseLinear<B>,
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
            self.dense_prefill_nax(batch, lin, rot, rows, out)
        } else {
            self.dense_decode_simd(batch, lin, rot, rows, out)
        }
    }

    /// Dense `T8` decode linear with fused column cut (`0..keep_cols`) and optional FP32 logit
    /// softcapping (`tanh(v / cap) * cap` when `cap > 0.0`, skipped when `cap <= 0.0`).
    /// 0-ULP byte-identical to [`Self::project_prerotated`] (followed by `softcap_cut` when `cap > 0.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn project_prerotated_softcap(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxDenseLinear<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        keep_cols: u32,
        cap: f32,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        lin.check()?;
        if lin.tier != Tier::T8 || keep_cols == 0 || keep_cols > lin.out_features {
            return Err(KernelError::Shape(format!(
                "project_prerotated_softcap: tier={:?} keep_cols={keep_cols} out_features={}",
                lin.tier, lin.out_features
            )));
        }
        let k = lin.in_features;
        check_view(
            "x_rot",
            rot.x_rot,
            Elem::F16,
            u64::from(rows) * u64::from(k),
        )?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;
        check_out_type(out.elem)?;
        check_view("out", out, out.elem, u64::from(rows) * u64::from(keep_cols))?;

        if self.class == HwClass::Nax && rows > 16 {
            return self.dense_prefill_nax_softcap(batch, lin, rot, rows, keep_cols, cap, out);
        }

        let rows_cap = choose_decode_rows_cap(rows);
        if cap <= 0.0 || cap.is_nan() {
            // Skip `tanh` softcap cleanly via the un-capped T8 row kernel sliced to `0..keep_cols`.
            let pipe = self.pipes.pipe(
                defs::FAM_T8_DECODE_ROW,
                None,
                defs::t8_decode_row,
                &[
                    ("K_DIM", TemplateValue::Int(k as i32)),
                    ("ROWS", TemplateValue::Int(rows_cap as i32)),
                    ("OutT", TemplateValue::Type(out.elem)),
                ],
                &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                ],
                &[out.elem],
            )?;
            let grid_x = keep_cols.div_ceil(16) * 128;
            let grid_y = rows.div_ceil(rows_cap);
            self.pipes.launch(
                batch,
                defs::FAM_T8_DECODE_ROW,
                &pipe,
                &[
                    Arg::Buf(rot.x_rot),
                    Arg::Buf(rot.c),
                    Arg::Buf(&lin.w),
                    Arg::Buf(&lin.s),
                    Arg::scalar_i32(rows as i32),
                    Arg::scalar_i32(keep_cols as i32),
                ],
                &[out],
                [grid_x, grid_y, 1],
                [128, 1, 1],
            )?;
            return Ok(());
        }
        let pipe = self.pipes.pipe(
            defs::FAM_T8_DECODE_ROW_SOFTCAP,
            None,
            defs::t8_decode_row_softcap,
            &[
                ("K_DIM", TemplateValue::Int(k as i32)),
                ("ROWS", TemplateValue::Int(rows_cap as i32)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
        )?;
        let grid_x = keep_cols.div_ceil(16) * 128;
        let grid_y = rows.div_ceil(rows_cap);
        self.pipes.launch(
            batch,
            defs::FAM_T8_DECODE_ROW_SOFTCAP,
            &pipe,
            &[
                Arg::Buf(rot.x_rot),
                Arg::Buf(rot.c),
                Arg::Buf(&lin.w),
                Arg::Buf(&lin.s),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(keep_cols as i32),
                Arg::scalar_f32(cap),
            ],
            &[out],
            [grid_x, grid_y, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    /// Fuses `2..=5` same-tier (`T8` or `T4`) decode projections sharing `(in_features, rows,
    /// out.elem)` into ONE Metal dispatch (`hrnax_t8_decode_multi` or `hrnax_t4_decode_multi`),
    /// supporting both shared `(x_rot, c)` and per-projection `(x_rot_i, c_i)` inputs. Strictly
    /// 0-ULP byte-identical to sequential [`HrnaxKernels::project_prerotated`] calls across all
    /// `rows`.
    ///
    /// Falls back cleanly to sequential `project_prerotated` when `phase != Phase::Decode`,
    /// `projs.len()` is outside `2..=5`, tiers mix, or `(in_features, out.elem)` differ.
    pub fn project_wave_prerotated(
        &self,
        batch: &mut B::Batch,
        projs: &[WaveProj<'_, B>],
        rows: u32,
        phase: Phase,
    ) -> Result<()> {
        if projs.is_empty() {
            return Ok(());
        }
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        let first_k = projs[0].lin.in_features;
        let first_out = projs[0].out.elem;
        let first_tier = projs[0].lin.tier;
        let mut fusable = phase == Phase::Decode
            && (rows <= 16 || self.class != HwClass::Nax)
            && (2..=5).contains(&projs.len());
        for p in projs {
            p.lin.check()?;
            check_view(
                "x_rot",
                p.rot.x_rot,
                Elem::F16,
                u64::from(rows) * u64::from(p.lin.in_features),
            )?;
            check_view("c", p.rot.c, Elem::F32, u64::from(rows))?;
            check_out_type(p.out.elem)?;
            check_view(
                "out",
                p.out,
                p.out.elem,
                u64::from(rows) * u64::from(p.lin.out_features),
            )?;
            if p.lin.tier != first_tier || p.lin.in_features != first_k || p.out.elem != first_out {
                fusable = false;
            }
        }
        if !fusable {
            if self.prefill_int8
                && self.class == HwClass::Nax
                && (phase == Phase::Prefill || rows > 16)
                && rows >= 32
                && projs.len() >= 2
                && projs
                    .iter()
                    .all(|p| std::ptr::eq(p.rot.x_rot, projs[0].rot.x_rot))
            {
                let (x_i8, _dummy_u8, sx) =
                    self.rot_f16_to_i8(batch, projs[0].rot.x_rot, rows, first_k, false)?;
                for p in projs {
                    self.dense_prefill_i8_nax_with_quant(
                        batch,
                        p.lin.tier,
                        &x_i8,
                        &sx,
                        p.rot.c,
                        rows,
                        p.lin.in_features,
                        p.lin.out_features,
                        &p.lin.w,
                        &p.lin.s,
                        p.out,
                    )?;
                }
                return Ok(());
            }
            for p in projs {
                self.project_prerotated(batch, p.lin, p.rot, rows, phase, p.out)?;
            }
            return Ok(());
        }

        const N_NAMES: [&str; 5] = ["N0", "N1", "N2", "N3", "N4"];
        let count = projs.len();
        let tag = match count {
            2 => Some("n2"),
            3 => Some("n3"),
            4 => Some("n4"),
            5 => Some("n5"),
            _ => unreachable!(),
        };
        let rows_cap = choose_decode_rows_cap(rows);
        let mut templates = Vec::with_capacity(3 + count);
        templates.push(("K_DIM", TemplateValue::Int(first_k as i32)));
        templates.push(("ROWS", TemplateValue::Int(rows_cap as i32)));
        templates.push(("OutT", TemplateValue::Type(first_out)));
        for (i, p) in projs.iter().enumerate() {
            templates.push((N_NAMES[i], TemplateValue::Int(p.lin.out_features as i32)));
        }

        let mut ins = Vec::with_capacity(count * 4 + 1);
        let mut outs = Vec::with_capacity(count);
        let mut args = Vec::with_capacity(count * 4 + 1);
        let mut out_views = Vec::with_capacity(count);
        let mut total_tiles = 0u32;
        for p in projs {
            ins.push((Elem::F16, false));
            ins.push((Elem::F32, false));
            ins.push((Elem::U8, false));
            ins.push((Elem::F16, false));
            outs.push(first_out);
            args.push(Arg::Buf(p.rot.x_rot));
            args.push(Arg::Buf(p.rot.c));
            args.push(Arg::Buf(&p.lin.w));
            args.push(Arg::Buf(&p.lin.s));
            out_views.push(p.out);
            total_tiles += p.lin.out_features.div_ceil(16);
        }
        ins.push((Elem::I32, true));
        args.push(Arg::scalar_i32(rows as i32));

        let (fam, def_fn): (&'static str, fn(usize) -> gpu_rt::KernelDef) = match first_tier {
            Tier::T8 => (defs::FAM_T8_DECODE_MULTI, defs::t8_decode_multi),
            Tier::T4 => (defs::FAM_T4_DECODE_MULTI, defs::t4_decode_multi),
        };
        let pipe = self
            .pipes
            .pipe(fam, tag, || def_fn(count), &templates, &ins, &outs)?;
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &args,
            &out_views,
            [total_tiles * 128, rows.div_ceil(rows_cap), 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    /// `hrnax-v4` Zipf-split T8/T4 output unembed head with canonical `vocab_perm` scatter and
    /// optional FP32 tanh softcapping (`cap > 0.0`) from pre-rotated `(x_rot, c)`.
    ///
    /// - `Phase::Decode` (or `HwClass::Simd`): single dispatch with strict `0-ULP` row invariance
    ///   across `M = 1..=16`.
    /// - `Phase::Prefill` on `HwClass::Nax`: runs NAX `T8` and `T4` `matmul2d` splits + single
    ///   scatter-softcap epilogue (chunk-invariant).
    #[allow(clippy::too_many_arguments)]
    pub fn project_zipf_head_prerotated(
        &self,
        batch: &mut B::Batch,
        head: &HrnaxZipfHead<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        phase: Phase,
        keep_cols: u32,
        cap: f32,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        head.check()?;
        if keep_cols == 0 || keep_cols > head.vocab_size {
            return Err(KernelError::Shape(format!(
                "project_zipf_head: keep_cols={keep_cols} out of 1..={}",
                head.vocab_size
            )));
        }
        let k = head.in_features;
        check_view(
            "x_rot",
            rot.x_rot,
            Elem::F16,
            u64::from(rows) * u64::from(k),
        )?;
        check_view("c", rot.c, Elem::F32, u64::from(rows))?;
        check_out_type(out.elem)?;
        check_view("out", out, out.elem, u64::from(rows) * u64::from(keep_cols))?;

        if self.class == HwClass::Nax
            && (phase == Phase::Prefill || rows > 16)
            && head.tail_codec == hrnax_format::BaseExpertCodec::T4
        {
            let t8_raw =
                self.scratch(batch, Elem::F32, u64::from(rows) * u64::from(head.t8_rows))?;
            let t4_raw =
                self.scratch(batch, Elem::F32, u64::from(rows) * u64::from(head.t4_rows))?;
            self.dense_prefill_nax_raw(
                batch,
                Tier::T8,
                rot,
                rows,
                k,
                head.t8_rows,
                &head.w_t8,
                &head.s_t8,
                &t8_raw,
            )?;
            self.dense_prefill_nax_raw(
                batch,
                Tier::T4,
                rot,
                rows,
                k,
                head.t4_rows,
                &head.w_t4,
                &head.s_t4,
                &t4_raw,
            )?;
            let scat = self.pipes.pipe(
                defs::FAM_ZIPF_SCATTER_SOFTCAP,
                None,
                defs::zipf_scatter_softcap,
                &[("OutT", TemplateValue::Type(out.elem))],
                &[
                    (Elem::F32, false),
                    (Elem::F32, false),
                    (Elem::U32, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                    (Elem::I32, true),
                    (Elem::F32, true),
                    (Elem::I32, true),
                ],
                &[out.elem],
            )?;
            self.pipes.launch(
                batch,
                defs::FAM_ZIPF_SCATTER_SOFTCAP,
                &scat,
                &[
                    Arg::Buf(&t8_raw),
                    Arg::Buf(&t4_raw),
                    Arg::Buf(&head.vocab_perm),
                    Arg::scalar_i32(head.t8_rows as i32),
                    Arg::scalar_i32(head.t4_rows as i32),
                    Arg::scalar_i32(keep_cols as i32),
                    Arg::scalar_f32(cap),
                    Arg::scalar_i32(rows as i32),
                ],
                &[out],
                [head.vocab_size.div_ceil(256) * 256, rows, 1],
                [256, 1, 1],
            )?;
            return Ok(());
        }

        let dummy_lut = self.scratch(batch, Elem::U8, 4)?;
        let dl1_lut = self.dl1_lut(head.tail_codec)?.unwrap_or(&dummy_lut);
        let rows_cap = choose_decode_rows_cap(rows);
        let pipe = self.pipes.pipe(
            defs::FAM_HEAD_ZIPF_SOFTCAP,
            None,
            defs::head_zipf_softcap,
            &[
                ("K_DIM", TemplateValue::Int(k as i32)),
                ("ROWS", TemplateValue::Int(rows_cap as i32)),
                (
                    "TAIL_CODEC",
                    TemplateValue::Int(match head.tail_codec {
                        hrnax_ref::BaseExpertCodec::Dl1_4b
                        | hrnax_ref::BaseExpertCodec::Dl1_4bT12 => 1,
                        _ => 0,
                    }),
                ),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U8, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
        )?;
        let grid_x = (head.t8_rows / 16 + head.t4_rows.div_ceil(16)) * 128;
        let grid_y = rows.div_ceil(rows_cap);
        self.pipes.launch(
            batch,
            defs::FAM_HEAD_ZIPF_SOFTCAP,
            &pipe,
            &[
                Arg::Buf(rot.x_rot),
                Arg::Buf(rot.c),
                Arg::Buf(&head.w_t8),
                Arg::Buf(&head.s_t8),
                Arg::Buf(&head.w_t4),
                Arg::Buf(&head.s_t4),
                Arg::Buf(&head.vocab_perm),
                Arg::Buf(dl1_lut),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(head.t8_rows as i32),
                Arg::scalar_i32(head.t4_rows as i32),
                Arg::scalar_i32(keep_cols as i32),
                Arg::scalar_f32(cap),
            ],
            &[out],
            [grid_x, grid_y, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    /// Standalone `hrnax-v4` Zipf head forward: rotates `x` with `head.su`, then projects + softcaps.
    #[allow(clippy::too_many_arguments)]
    pub fn project_zipf_head(
        &self,
        batch: &mut B::Batch,
        head: &HrnaxZipfHead<B>,
        x: &View<B>,
        rows: u32,
        phase: Phase,
        keep_cols: u32,
        cap: f32,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        head.check()?;
        let k = head.in_features;
        check_float_view("x", x, u64::from(rows) * u64::from(k))?;
        let x_rot = self.scratch(batch, Elem::F16, u64::from(rows) * u64::from(k))?;
        let c = self.scratch(batch, Elem::F32, u64::from(rows))?;
        self.hfull_only(batch, x, &head.su, rows, k, &x_rot, &c)?;
        self.project_zipf_head_prerotated(
            batch,
            head,
            RotatedInput {
                x_rot: &x_rot,
                c: &c,
            },
            rows,
            phase,
            keep_cols,
            cap,
            out,
        )
    }

    /// Standalone dense linear: runs [`HrnaxKernels::hfull_only`] with `lin.su` into scratch,
    /// then [`HrnaxKernels::project_prerotated`].
    pub fn project(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxDenseLinear<B>,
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
        self.project_prerotated(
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

    fn dense_decode_simd(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxDenseLinear<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        let rows_cap = choose_decode_rows_cap(rows);
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match lin.tier {
            Tier::T8 => (defs::FAM_T8_DECODE_ROW, defs::t8_decode_row),
            Tier::T4 => (defs::FAM_T4_DECODE_ROW, defs::t4_decode_row),
        };
        let pipe = self.pipes.pipe(
            fam,
            None,
            def_fn,
            &[
                ("K_DIM", TemplateValue::Int(lin.in_features as i32)),
                ("ROWS", TemplateValue::Int(rows_cap as i32)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F32, false),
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
            fam,
            &pipe,
            &[
                Arg::Buf(rot.x_rot),
                Arg::Buf(rot.c),
                Arg::Buf(&lin.w),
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

    fn dense_prefill_nax(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxDenseLinear<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        self.dense_prefill_nax_raw(
            batch,
            lin.tier,
            rot,
            rows,
            lin.in_features,
            lin.out_features,
            &lin.w,
            &lin.s,
            out,
        )
    }

    /// Quantizes pre-rotated `F16` activations `[rows, k]` into caller-supplied `(x_i8, x_u8, sx)`
    /// views. When `emit_u8 == true`, `x_u8 = x_i8 ^ 0x80` (`= x_i8 + 128`) is also written.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rot_f16_to_i8_into(
        &self,
        batch: &mut B::Batch,
        x_rot: &View<B>,
        rows: u32,
        k: u32,
        emit_u8: bool,
        x_i8: &View<B>,
        x_u8: &View<B>,
        sx: &View<B>,
    ) -> Result<()> {
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([256, 1, 1]),
            max_threads_per_threadgroup: Some(256),
            persistent: false,
        };
        let pipe = self.pipes.pipe_with_hints(
            defs::FAM_ROT_F16_TO_I8,
            None,
            defs::rot_f16_to_i8,
            &[("EMIT_U8", TemplateValue::Bool(emit_u8))],
            &[(Elem::F16, false), (Elem::I32, true), (Elem::I32, true)],
            &[Elem::U8, Elem::U8, Elem::F32],
            hints,
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_ROT_F16_TO_I8,
            &pipe,
            &[
                Arg::Buf(x_rot),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(k as i32),
            ],
            &[x_i8, x_u8, sx],
            [256, rows, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    /// Quantizes pre-rotated `F16` activations `[rows, k]` to symmetric per-token `int8_t`
    /// `(x_i8, x_u8, sx)` in scratch memory.
    pub(crate) fn rot_f16_to_i8(
        &self,
        batch: &mut B::Batch,
        x_rot: &View<B>,
        rows: u32,
        k: u32,
        emit_u8: bool,
    ) -> Result<(View<B>, View<B>, View<B>)> {
        let len = u64::from(rows) * u64::from(k);
        let x_i8 = self.scratch(batch, Elem::U8, len)?;
        let x_u8 = if emit_u8 {
            self.scratch(batch, Elem::U8, len)?
        } else {
            self.scratch(batch, Elem::U8, 4)?
        };
        let sx = self.scratch(batch, Elem::F32, u64::from(rows))?;
        self.rot_f16_to_i8_into(batch, x_rot, rows, k, emit_u8, &x_i8, &x_u8, &sx)?;
        Ok((x_i8, x_u8, sx))
    }

    /// Quantizes pre-rotated `F16` activations `[rows, k]` into caller-supplied block-scaled
    /// symmetric `int8_t` `(x_i8 [rows, k], sx [rows, n_blocks])` where `blk_k` is `0`, `128`, or `256`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rot_f16_to_i8_blk_into(
        &self,
        batch: &mut B::Batch,
        x_rot: &View<B>,
        rows: u32,
        k: u32,
        blk_k: u32,
        x_i8: &View<B>,
        sx: &View<B>,
    ) -> Result<()> {
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([256, 1, 1]),
            max_threads_per_threadgroup: Some(256),
            persistent: false,
        };
        let pipe = self.pipes.pipe_with_hints(
            defs::FAM_ROT_F16_TO_I8_BLK,
            None,
            defs::rot_f16_to_i8_blk,
            &[("BLK_K", TemplateValue::Int(blk_k as i32))],
            &[(Elem::F16, false), (Elem::I32, true), (Elem::I32, true)],
            &[Elem::U8, Elem::F32],
            hints,
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_ROT_F16_TO_I8_BLK,
            &pipe,
            &[
                Arg::Buf(x_rot),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(k as i32),
            ],
            &[x_i8, sx],
            [256, rows, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_prefill_i8_nax_raw(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        rot: RotatedInput<'_, B>,
        rows: u32,
        k: u32,
        n: u32,
        w: &View<B>,
        s: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        let (x_i8, _dummy_u8, sx) = self.rot_f16_to_i8(batch, rot.x_rot, rows, k, false)?;
        self.dense_prefill_i8_nax_with_quant(batch, tier, &x_i8, &sx, rot.c, rows, k, n, w, s, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_prefill_i8_nax_with_quant(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        x_i8: &View<B>,
        sx: &View<B>,
        c: &View<B>,
        rows: u32,
        k: u32,
        n: u32,
        w: &View<B>,
        s: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        let (tm, nsg): (u32, u32) = if rows <= 32 { (32, 2) } else { (64, 4) };
        let tn: u32 = 64;
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match tier {
            Tier::T8 => (defs::FAM_T8_PREFILL_I8_NAX, defs::t8_prefill_i8_nax),
            Tier::T4 => (defs::FAM_T4_PREFILL_I8_NAX, defs::t4_prefill_i8_nax),
        };
        let pipe = self.pipes.pipe_with_hints(
            fam,
            None,
            def_fn,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::U8, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
            hints,
        )?;
        let grid_x = n.div_ceil(tn) * tg;
        let grid_y = rows.div_ceil(tm);
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &[
                Arg::Buf(x_i8),
                Arg::Buf(sx),
                Arg::Buf(c),
                Arg::Buf(w),
                Arg::Buf(s),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(n as i32),
                Arg::scalar_i32(k as i32),
            ],
            &[out],
            [grid_x, grid_y, 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_prefill_nax_raw(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        rot: RotatedInput<'_, B>,
        rows: u32,
        k: u32,
        n: u32,
        w: &View<B>,
        s: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        if self.prefill_int8 && rows >= 32 {
            return self.dense_prefill_i8_nax_raw(batch, tier, rot, rows, k, n, w, s, out);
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
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match tier {
            Tier::T8 => (defs::FAM_T8_PREFILL_NAX, defs::t8_prefill_nax),
            Tier::T4 => (defs::FAM_T4_PREFILL_NAX, defs::t4_prefill_nax),
        };
        let pipe = self.pipes.pipe_with_hints(
            fam,
            None,
            def_fn,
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
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
            hints,
        )?;
        let grid_x = n.div_ceil(tn) * tg;
        let grid_y = rows.div_ceil(tm);
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &[
                Arg::Buf(rot.x_rot),
                Arg::Buf(rot.c),
                Arg::Buf(w),
                Arg::Buf(s),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(n as i32),
                Arg::scalar_i32(k as i32),
            ],
            &[out],
            [grid_x, grid_y, 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_prefill_nax_softcap(
        &self,
        batch: &mut B::Batch,
        lin: &HrnaxDenseLinear<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        keep_cols: u32,
        cap: f32,
        out: &View<B>,
    ) -> Result<()> {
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
            defs::FAM_T8_PREFILL_NAX_SOFTCAP,
            None,
            defs::t8_prefill_nax_softcap,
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
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::F32, true),
            ],
            &[out.elem],
            hints,
        )?;
        let grid_x = keep_cols.div_ceil(tn) * tg;
        let grid_y = rows.div_ceil(tm);
        self.pipes.launch(
            batch,
            defs::FAM_T8_PREFILL_NAX_SOFTCAP,
            &pipe,
            &[
                Arg::Buf(rot.x_rot),
                Arg::Buf(rot.c),
                Arg::Buf(&lin.w),
                Arg::Buf(&lin.s),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(keep_cols as i32),
                Arg::scalar_i32(lin.in_features as i32),
                Arg::scalar_f32(cap),
            ],
            &[out],
            [grid_x, grid_y, 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod softcap_readout_tests {
    use std::sync::Arc;

    use gpu_rt::elem::host;
    use gpu_rt::{Backend, BufKind, Elem, MetalBackend, View, metal};
    use hrnax_format::{BaseExpertCodec, Tier};
    use hrnax_ref::rng::SplitMix64;

    use crate::{HrnaxDenseLinear, HrnaxKernels, HrnaxZipfHead, KernelOpts, Phase, RotatedInput};

    fn upload_bytes(b: &MetalBackend, elem: Elem, bytes: &[u8]) -> View<MetalBackend> {
        let buf = b
            .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
            .unwrap();
        b.write(&buf, 0, bytes).unwrap();
        View::new(buf, elem, (bytes.len() / elem.size()) as u64)
    }

    fn read_f32(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<f32> {
        let mut raw = vec![0u8; v.bytes() as usize];
        b.read(&v.buf, v.offset, &mut raw).unwrap();
        host::decode_f32(v.elem, &raw)
    }

    fn alloc_out(b: &MetalBackend, elem: Elem, len: usize) -> View<MetalBackend> {
        let buf = b
            .alloc((len * elem.size()).max(4) as u64, BufKind::Scratch)
            .unwrap();
        View::new(buf, elem, len as u64)
    }

    fn argmax_row(xs: &[f32]) -> usize {
        xs.iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0
    }

    #[test]
    fn t8_and_zipf_softcap_skip_and_f16_output_parity() {
        let b = Arc::new(metal().expect("Metal device"));
        let k_ctx = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default()).unwrap();

        let k_dim = 128u32;
        let out_n = 256u32;
        let keep = 200u32;
        let mut rng = SplitMix64::new(0x0075_50F7_0CA9);

        // Build synthetic T8 dense head.
        let w_bytes: Vec<u8> = (0..(out_n * k_dim) as usize)
            .map(|_| ((rng.below(255) as i32) - 127) as i8 as u8)
            .collect();
        let s_f32: Vec<f32> = (0..out_n as usize)
            .map(|_| 0.01 + (rng.below(40) as f32) * 0.002)
            .collect();
        let su_f32: Vec<f32> = (0..k_dim as usize)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();

        let lin = HrnaxDenseLinear {
            w: upload_bytes(&b, Elem::U8, &w_bytes),
            s: upload_bytes(&b, Elem::F16, &host::encode_f32(Elem::F16, &s_f32)),
            su: upload_bytes(&b, Elem::F16, &host::encode_f32(Elem::F16, &su_f32)),
            in_features: k_dim,
            out_features: out_n,
            tier: Tier::T8,
        };

        // Build synthetic Zipf T8/T4 head (128 T8 + 128 T4 = 256 vocab).
        let n8 = 128u32;
        let n4 = 128u32;
        let w_t8_bytes: Vec<u8> = (0..(n8 * k_dim) as usize)
            .map(|_| ((rng.below(255) as i32) - 127) as i8 as u8)
            .collect();
        let w_t4_bytes: Vec<u8> = (0..(n4 * (k_dim / 2)) as usize)
            .map(|_| rng.below(256) as u8)
            .collect();
        let s_t8: Vec<f32> = (0..n8 as usize)
            .map(|_| 0.01 + (rng.below(40) as f32) * 0.002)
            .collect();
        let s_t4: Vec<f32> = (0..n4 as usize)
            .map(|_| 0.02 + (rng.below(40) as f32) * 0.003)
            .collect();
        let mut perm: Vec<u32> = (0..out_n).collect();
        perm.reverse();
        let zipf = HrnaxZipfHead {
            w_t8: upload_bytes(&b, Elem::U8, &w_t8_bytes),
            s_t8: upload_bytes(&b, Elem::F16, &host::encode_f32(Elem::F16, &s_t8)),
            w_t4: upload_bytes(&b, Elem::U8, &w_t4_bytes),
            s_t4: upload_bytes(&b, Elem::F16, &host::encode_f32(Elem::F16, &s_t4)),
            su: upload_bytes(&b, Elem::F16, &host::encode_f32(Elem::F16, &su_f32)),
            vocab_perm: upload_bytes(&b, Elem::U32, &host::u32_bytes(&perm)),
            in_features: k_dim,
            vocab_size: out_n,
            t8_rows: n8,
            t4_rows: n4,
            tail_codec: BaseExpertCodec::T4,
        };

        for rows in [1u32, 8, 24] {
            let x_f32: Vec<f32> = (0..(rows * k_dim) as usize)
                .map(|_| (rng.normal_f64() as f32) * 0.5)
                .collect();
            let c_f32: Vec<f32> = (0..rows as usize)
                .map(|_| (rng.normal_f64() as f32) * 0.1)
                .collect();
            let x_rot = upload_bytes(&b, Elem::F16, &host::encode_f32(Elem::F16, &x_f32));
            let c_v = upload_bytes(&b, Elem::F32, &host::encode_f32(Elem::F32, &c_f32));
            let rot = RotatedInput {
                x_rot: &x_rot,
                c: &c_v,
            };

            let out_elems = (rows * keep) as usize;
            let t8_cap30_f32 = alloc_out(&b, Elem::F32, out_elems);
            let t8_cap0_f32 = alloc_out(&b, Elem::F32, out_elems);
            let t8_cap30_f16 = alloc_out(&b, Elem::F16, out_elems);

            let z_cap30_f32 = alloc_out(&b, Elem::F32, out_elems);
            let z_cap0_f32 = alloc_out(&b, Elem::F32, out_elems);
            let z_cap30_f16 = alloc_out(&b, Elem::F16, out_elems);

            let mut batch = b.begin();
            k_ctx
                .project_prerotated_softcap(&mut batch, &lin, rot, rows, keep, 30.0, &t8_cap30_f32)
                .unwrap();
            k_ctx
                .project_prerotated_softcap(&mut batch, &lin, rot, rows, keep, 0.0, &t8_cap0_f32)
                .unwrap();
            k_ctx
                .project_prerotated_softcap(&mut batch, &lin, rot, rows, keep, 30.0, &t8_cap30_f16)
                .unwrap();

            k_ctx
                .project_zipf_head_prerotated(
                    &mut batch,
                    &zipf,
                    rot,
                    rows,
                    Phase::Decode,
                    keep,
                    30.0,
                    &z_cap30_f32,
                )
                .unwrap();
            k_ctx
                .project_zipf_head_prerotated(
                    &mut batch,
                    &zipf,
                    rot,
                    rows,
                    Phase::Decode,
                    keep,
                    0.0,
                    &z_cap0_f32,
                )
                .unwrap();
            k_ctx
                .project_zipf_head_prerotated(
                    &mut batch,
                    &zipf,
                    rot,
                    rows,
                    Phase::Decode,
                    keep,
                    30.0,
                    &z_cap30_f16,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();

            for (label, cap30_f32_v, cap0_f32_v, cap30_f16_v) in [
                ("T8", &t8_cap30_f32, &t8_cap0_f32, &t8_cap30_f16),
                ("Zipf", &z_cap30_f32, &z_cap0_f32, &z_cap30_f16),
            ] {
                let v30 = read_f32(&b, cap30_f32_v);
                let v0 = read_f32(&b, cap0_f32_v);
                let v16 = read_f32(&b, cap30_f16_v);
                assert!(
                    v0.iter().all(|x| x.is_finite()),
                    "{label} rows={rows}: NaN in cap=0"
                );
                for r in 0..rows as usize {
                    let s30 = &v30[r * keep as usize..(r + 1) * keep as usize];
                    let s0 = &v0[r * keep as usize..(r + 1) * keep as usize];
                    let s16 = &v16[r * keep as usize..(r + 1) * keep as usize];
                    assert_eq!(
                        argmax_row(s0),
                        argmax_row(s30),
                        "{label} rows={rows} row={r}: cap=0 argmax != cap=30 argmax"
                    );
                    for c in 0..keep as usize {
                        let ref_soft = (s0[c] / 30.0).tanh() * 30.0;
                        assert!(
                            (s30[c] - ref_soft).abs() <= 1e-4,
                            "{label} rows={rows} ({r},{c}): cap=30 {} vs tanh(cap=0) {}",
                            s30[c],
                            ref_soft
                        );
                        let want_f16 =
                            host::decode_f32(Elem::F16, &host::encode_f32(Elem::F16, &[s30[c]]))[0];
                        assert_eq!(
                            s16[c].to_bits(),
                            want_f16.to_bits(),
                            "{label} rows={rows} ({r},{c}): F16 out {} != rounded F32 {}",
                            s16[c],
                            want_f16
                        );
                    }
                }
            }
        }
    }
}
